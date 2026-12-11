package dev.celestia.clearsight.engine.metrics

import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.algorithms.RetinalSimulation
import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.OpticalModelReliability
import dev.celestia.clearsight.engine.optics.Psf
import dev.celestia.clearsight.engine.optics.PsfResult
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.CpuReference
import dev.celestia.clearsight.engine.pipeline.DesignContext
import kotlin.math.PI
import kotlin.math.atan
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.round

/**
 * Readability guard: predicts, with the computational letter-acuity observer (sharp observer, the
 * one that penalises ringing and shape distortion), whether text of a given size stays readable
 * for the reader the filter is designed for, and for a sharp-sighted viewer of the same screen.
 *
 * Compensation cannot restore detail beyond the eye's optical cut-off (docs/COMPENSATION_EFFECTIVENESS.md
 * section 4), so when text is close to or below the predicted threshold the honest fix is larger
 * text. Fluent reading needs text about twice the threshold size (an acuity reserve of ~2:1,
 * i.e. 0.3 log units; Whittaker & Lovie-Kitchin 1993), which sets the recommended size.
 *
 * Text size uses the MNREAD convention: print size (logMAR) is set by the lowercase x-height, and
 * an x-height subtending 5 arcmin is logMAR 0, matching the 5-MAR Sloan letter height of the observer.
 *
 * All outputs are simulated predictions for screening settings, not human acuity or reading results.
 */
object Readability {
    /** Acuity reserve for comfortable (fluent) reading, log10 units (~2:1). */
    const val COMFORT_RESERVE_LOG = 0.3
    /** Below this reserve, reading is slow and effortful: warn. */
    const val LIMIT_RESERVE_LOG = 0.12
    /** Typical lowercase x-height of Android UI sans-serif fonts (Roboto: 1082/2048 em). */
    const val X_HEIGHT_EM = 0.528
    /** Android's font-size steps (Settings > Display > Font size). */
    val ANDROID_FONT_SCALES = listOf(0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.0)
    private const val MIN_LOGMAR = -0.3
    private const val MAX_LOGMAR = 1.4

    enum class Verdict {
        /** Text is comfortably above the predicted threshold with the filter. */
        COMFORTABLE,
        /** Readable, but larger text would read more easily. */
        SMALL,
        /** At or near the limit even with the filter: warn and suggest larger text. */
        NEAR_LIMIT,
        /** Below the predicted threshold even with the filter: compensation cannot make it readable. */
        TOO_SMALL,
    }

    class Result(
        val textLogMar: Double,
        /** Predicted thresholds (logMAR, sharp observer) for the design reader. */
        val originalThreshold: LetterAcuity.Threshold,
        val compensatedThreshold: LetterAcuity.Threshold,
        /** The filtered screen seen in sharp focus (someone with clear sight, or the user with glasses). */
        val compensatedInFocusThreshold: LetterAcuity.Threshold,
        val verdict: Verdict,
        /** Whether the filter improves the predicted threshold at all for the design reader. */
        val compensationHelps: Boolean,
        /** Sharp-sighted viewers would find the filtered text hard to read at this size. */
        val hardForSharpEyes: Boolean,
        /** Smallest Android font scale (relative, may exceed 2.0) that reaches comfortable reading, or null if already comfortable. */
        val recommendedFontScale: Double?,
        val reliability: OpticalModelReliability,
        val computeMs: Double,
    ) {
        val reserveLog get() = textLogMar - compensatedThreshold.logMar
    }

    /** logMAR of text whose font size is `fontSizeDp` dp (CSS px in Chrome) on a display with `dpPpi` dp per inch. */
    fun textLogMar(fontSizeDp: Double, dpPpi: Double, viewingDistanceCm: Double, xHeightEm: Double = X_HEIGHT_EM): Double {
        val xHeightMm = fontSizeDp * xHeightEm * 25.4 / dpPpi
        val arcmin = 2 * atan(xHeightMm / 2 / (viewingDistanceCm * 10)) * 180 / PI * 60
        return log10(arcmin / 5)
    }

    /**
     * Evaluate one profile. `config` uses the 1x (dp) display grid; the observer runs at `pixelScale`
     * processing pixels per dp (the shipped design rule applies: maxKernel = min(129, round(65 s) | 1)).
     */
    fun evaluate(
        config: OpticalConfig,
        strength: Double,
        pixelScale: Double,
        fontSizeDp: Double = 16.0,
        fontScale: Double = 1.0,
        noise: LetterAcuity.NoiseModel = LetterAcuity.SHARP_NOISE,
        gridStep: Double = 0.1,
        trials: Int = 200,
        parallelism: Int = max(1, minOf(4, Runtime.getRuntime().availableProcessors() - 1)),
    ): Result {
        val t0 = System.nanoTime()
        val ev = Evaluator(config, strength, pixelScale, noise, trials)
        val text = textLogMar(fontSizeDp * fontScale, config.displayPpi, config.viewingDistanceCm)

        // The threshold is the first criterion crossing scanning from large to small sizes
        // (thresholdFromPsychometric), so sizes below the point where every condition has failed cannot
        // change it. Start a little above the text size, scan down until all conditions fail, and extend
        // upwards only while some condition still fails at the largest size evaluated. Sizes are
        // evaluated `parallelism` at a time (each size is independent).
        val step = gridStep
        fun snap(v: Double) = round(v / step) * step
        val results = java.util.TreeMap<Double, DoubleArray>()
        fun evalBatch(lms: List<Double>) {
            val done = lms.parallelStream().map { lm -> lm to ev.proportionsCorrect(lm) }.toList()
            for ((lm, p) in done) if (p != null) results[lm] = p
        }
        val start = snap(max(text, 0.3) + 0.2).coerceAtMost(MAX_LOGMAR)
        var next = start
        while (next >= MIN_LOGMAR - 1e-9) {
            val batch = (0 until parallelism).map { snap(next - it * step) }.filter { it >= MIN_LOGMAR - 1e-9 }
            evalBatch(batch)
            next = snap(batch.last() - step)
            val smallest = results.firstEntry()?.value ?: break
            if (results.size < batch.size || smallest.all { it < 0.5 }) break
        }
        var top = results.lastKey() ?: start
        while (top < MAX_LOGMAR - 1e-9 && results.lastEntry().value.any { it < 0.5 }) {
            val batch = (1..parallelism).map { snap(top + it * step) }.filter { it <= MAX_LOGMAR + 1e-9 }
            evalBatch(batch)
            top = batch.last()
            // Stop once every condition passes at some evaluated size above its failures.
            if (batch.any { lm -> results[lm]?.all { it >= 0.5 } == true }) break
        }
        val sizes = results.keys.toList()
        val pcs = Array(3) { i -> results.values.map { it[i] } }
        val (orig, comp, compFocus) = pcs.map { LetterAcuity.thresholdFromPsychometric(sizes, it) }
        val reserve = text - comp.logMar
        val verdict = when {
            comp.censored == LetterAcuity.Censoring.CEILING || reserve < 0 -> Verdict.TOO_SMALL
            reserve < LIMIT_RESERVE_LOG -> Verdict.NEAR_LIMIT
            reserve < COMFORT_RESERVE_LOG -> Verdict.SMALL
            else -> Verdict.COMFORTABLE
        }
        val needed = if (verdict == Verdict.COMFORTABLE) null else fontScale * 10.0.pow(comp.logMar + COMFORT_RESERVE_LOG - text)
        return Result(
            textLogMar = text, originalThreshold = orig, compensatedThreshold = comp, compensatedInFocusThreshold = compFocus,
            verdict = verdict,
            compensationHelps = comp.logMar < orig.logMar - 0.02,
            hardForSharpEyes = text - compFocus.logMar < LIMIT_RESERVE_LOG,
            recommendedFontScale = needed?.let { n -> ANDROID_FONT_SCALES.firstOrNull { it >= n - 1e-9 } ?: n },
            reliability = ev.design.modelReliability,
            computeMs = (System.nanoTime() - t0) / 1e6,
        )
    }

    /**
     * Per-size observer signals for one profile: proportion correct (sharp observer, templates = the
     * original letters in focus) for [original seen with the blur, filtered seen with the blur,
     * filtered seen in focus]. Mirrors computeSignals + pcFromSignals in scripts/effectiveness/harness.ts.
     */
    class Evaluator(config: OpticalConfig, strength: Double, pixelScale: Double, private val noise: LetterAcuity.NoiseModel, private val trials: Int) {
        private val ctx = DesignContext.create(config, pixelScale)
        val design: PsfResult = ctx.psf
        val focus: PsfResult = Psf.generate(Calibration.configForResidual(ctx.previewConfig, 0.0), ctx.maxKernel)
        private val plan = Compensators.legibility.plan(ctx, strength)
        val ppd = design.residual.pixelsPerDegree
        private val lum = config.displayLuminanceCdM2
        private val kernel = max(design.size, focus.size)

        fun neural(img: LinearImage, psf: PsfResult, chart: LetterAcuity.LetterChart) =
            LetterAcuity.extractWindows(LetterAcuity.neuralContrastImage(RetinalSimulation.simulate(img, psf), ppd, lum, psf.effectivePupilMm), chart)

        /** Null when the letter is too small to rasterise (< 2.5 px), as in the reference harness. */
        fun signals(logMar: Double): Signals? {
            val h = LetterAcuity.letterHeightPxForLogMar(logMar, ppd)
            if (h < 2.5) return null
            val chart = LetterAcuity.buildChart(h, kernel)
            val displayed = CpuReference.execute(chart.image, plan).image
            return Signals(h, neural(chart.image, focus, chart), listOf(neural(chart.image, design, chart), neural(displayed, design, chart), neural(displayed, focus, chart)))
        }

        fun proportionsCorrect(logMar: Double): DoubleArray? = signals(logMar)?.let { s ->
            DoubleArray(3) { i -> LetterAcuity.proportionCorrect(s.views[i], s.templates, LetterAcuity.Observer.SHARP, noise.density(s.views[i], s.heightPx), ppd, trials) }
        }
    }

    class Signals(val heightPx: Double, val templates: List<DoubleArray>, val views: List<List<DoubleArray>>)
}
