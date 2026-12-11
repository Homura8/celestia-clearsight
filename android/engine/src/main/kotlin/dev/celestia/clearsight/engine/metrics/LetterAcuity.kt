package dev.celestia.clearsight.engine.metrics

import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.optics.Csf
import dev.celestia.clearsight.engine.optics.Fft
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Port of src/metrics/letterAcuity.ts: the computational Sloan-letter observer
 * (display -> ocular PSF -> retinal contrast -> neural CSF -> internal noise -> template matching).
 *
 * Its outputs are simulated predictions used to screen settings, never human acuity results.
 */
object LetterAcuity {
    const val LETTER_COUNT = 10

    private fun interface Shape { fun inside(u: Double, v: Double): Boolean }

    private fun ring(cx: Double, cy: Double, rOut: Double, rIn: Double): Shape {
        val o2 = rOut * rOut; val i2 = rIn * rIn
        return Shape { u, v -> val d2 = (u - cx) * (u - cx) + (v - cy) * (v - cy); d2 <= o2 && d2 >= i2 }
    }

    private fun rect(x0: Double, y0: Double, x1: Double, y1: Double) = Shape { u, v -> u >= x0 && u <= x1 && v >= y0 && v <= y1 }

    private fun stroke(ax: Double, ay: Double, bx: Double, by: Double, halfWidth: Double = 0.5): Shape {
        val dx = bx - ax; val dy = by - ay; val len2 = dx * dx + dy * dy; val hw2 = halfWidth * halfWidth
        return Shape { u, v ->
            val t = max(0.0, min(1.0, ((u - ax) * dx + (v - ay) * dy) / len2))
            val px = ax + t * dx - u; val py = ay + t * dy - v
            px * px + py * py <= hw2
        }
    }

    private fun union(vararg s: Shape) = Shape { u, v -> s.any { it.inside(u, v) } }
    private fun clip(s: Shape, pred: (Double, Double) -> Boolean) = Shape { u, v -> pred(u, v) && s.inside(u, v) }

    /** C D H K N O R S V Z on a 5x5 stroke grid (letter height = 5 MAR), as in the TS reference. */
    private val shapes: List<Shape> = listOf(
        clip(ring(2.5, 2.5, 2.5, 1.5)) { u, v -> !(u > 2.5 && kotlin.math.abs(v - 2.5) < 0.5) },
        union(rect(0.0, 0.0, 1.0, 5.0), rect(0.0, 0.0, 2.5, 1.0), rect(0.0, 4.0, 2.5, 5.0), clip(ring(2.5, 2.5, 2.5, 1.5)) { u, _ -> u >= 2.5 }),
        union(rect(0.0, 0.0, 1.0, 5.0), rect(4.0, 0.0, 5.0, 5.0), rect(0.0, 2.0, 5.0, 3.0)),
        union(rect(0.0, 0.0, 1.0, 5.0), stroke(1.0, 3.0, 4.55, 0.45), stroke(2.0, 2.2, 4.55, 4.55)),
        union(rect(0.0, 0.0, 1.0, 5.0), rect(4.0, 0.0, 5.0, 5.0), stroke(0.55, 0.3, 4.45, 4.7, 0.55)),
        ring(2.5, 2.5, 2.5, 1.5),
        union(
            rect(0.0, 0.0, 1.0, 5.0), rect(0.0, 0.0, 3.25, 1.0), rect(0.0, 2.0, 3.25, 3.0),
            clip(ring(3.25, 1.5, 1.5, 0.5)) { u, _ -> u >= 3.25 }, stroke(2.6, 2.9, 4.5, 4.55),
        ),
        union(
            rect(1.5, 0.0, 4.75, 1.0), rect(1.5, 2.0, 3.5, 3.0), rect(0.25, 4.0, 3.5, 5.0),
            clip(ring(1.5, 1.5, 1.5, 0.5)) { u, _ -> u <= 1.5 }, clip(ring(3.5, 3.5, 1.5, 0.5)) { u, _ -> u >= 3.5 },
        ),
        clip(union(stroke(0.5, 0.0, 2.5, 4.6), stroke(4.5, 0.0, 2.5, 4.6))) { _, v -> v >= 0 && v <= 5 },
        union(rect(0.0, 0.0, 5.0, 1.0), rect(0.0, 4.0, 5.0, 5.0), stroke(4.4, 0.8, 0.6, 4.2, 0.55)),
    )

    fun rasterize(letter: Int, heightPx: Double, cx: Double, cy: Double, out: FloatArray, width: Int, height: Int, supersample: Int = 6) {
        val shape = shapes[letter]
        val scale = heightPx / 5
        val x0 = max(0, floor(cx - heightPx / 2).toInt() - 1); val x1 = min(width - 1, ceil(cx + heightPx / 2).toInt() + 1)
        val y0 = max(0, floor(cy - heightPx / 2).toInt() - 1); val y1 = min(height - 1, ceil(cy + heightPx / 2).toInt() + 1)
        val inv = 1.0 / (supersample * supersample)
        for (py in y0..y1) for (px in x0..x1) {
            var hits = 0
            for (sy in 0 until supersample) {
                val v = (py + (sy + 0.5) / supersample - (cy - heightPx / 2)) / scale
                if (v < 0 || v > 5) continue
                for (sx in 0 until supersample) {
                    val u = (px + (sx + 0.5) / supersample - (cx - heightPx / 2)) / scale
                    if (u < 0 || u > 5) continue
                    if (shape.inside(u, v)) hits++
                }
            }
            if (hits > 0) out[py * width + px] = max(out[py * width + px], (hits * inv).toFloat())
        }
    }

    class LetterChart(val image: LinearImage, val cellSize: Int, val corners: List<Pair<Int, Int>>, val letterHeightPx: Double)

    /** Uncrowded 5x2 chart of dark letters on a white background, cells wide enough for the kernel support. */
    fun buildChart(letterHeightPx: Double, kernelSize: Int): LetterChart {
        val cell = max(16, ceil(max(letterHeightPx * 2.2, letterHeightPx + kernelSize + 6)).toInt())
        val w = 5 * cell; val h = 2 * cell
        val coverage = FloatArray(w * h)
        val corners = ArrayList<Pair<Int, Int>>()
        for (i in 0 until LETTER_COUNT) {
            val ox = (i % 5) * cell; val oy = (i / 5) * cell
            corners += ox to oy
            rasterize(i, letterHeightPx, ox + cell / 2.0, oy + cell / 2.0, coverage, w, h)
        }
        val plane = FloatArray(w * h) { (1.0 + (0.0 - 1.0) * coverage[it]).toFloat() }
        return LetterChart(LinearImage(w, h, plane, plane.copyOf(), plane.copyOf()), cell, corners, letterHeightPx)
    }

    fun letterHeightPxForLogMar(logMar: Double, pixelsPerDegree: Double) = 5 * 10.0.pow(logMar) * pixelsPerDegree / 60

    fun neuralCsfWeight(freqCpd: Double, luminanceCdM2: Double, pupilMm: Double): Double {
        if (freqCpd <= 0) return 0.0
        val f = min(60.0, freqCpd)
        val sigmaDeg = sqrt(0.25 + (0.08 * pupilMm) * (0.08 * pupilMm)) / 60
        val mOpt = exp(-2 * PI * PI * sigmaDeg * sigmaDeg * f * f)
        return Csf.bartenCsf(f, luminanceCdM2) / max(1e-3, mOpt)
    }

    private fun neuralPeak(luminanceCdM2: Double, pupilMm: Double): Double {
        var peak = 1e-9
        var f = 0.25
        while (f <= 40) { peak = max(peak, neuralCsfWeight(f, luminanceCdM2, pupilMm)); f += 0.25 }
        return peak
    }

    /** Weber contrast relative to the mean luminance, filtered by the neural CSF (zero-padded FFT). */
    fun neuralContrastImage(retinal: LinearImage, pixelsPerDegree: Double, luminanceCdM2: Double, pupilMm: Double): DoubleArray {
        val w = retinal.width; val h = retinal.height; val n = w * h
        val lum = DoubleArray(n)
        var mean = 0.0
        for (i in 0 until n) {
            val y = 0.2126 * retinal.r[i] + 0.7152 * retinal.g[i] + 0.0722 * retinal.b[i]
            lum[i] = y; mean += y
        }
        mean /= n
        val pad = ceil(0.5 * pixelsPerDegree).toInt()
        val fw = Fft.nextPowerOfTwo(w + pad); val fh = Fft.nextPowerOfTwo(h + pad)
        val re = DoubleArray(fw * fh); val im = DoubleArray(fw * fh)
        val invMean = 1 / max(1e-6, mean)
        for (y in 0 until h) for (x in 0 until w) re[y * fw + x] = lum[y * w + x] * invMean - 1
        Fft.fft2d(re, im, fw, fh, false)
        val peak = neuralPeak(luminanceCdM2, pupilMm)
        val effLum = luminanceCdM2 * max(0.05, mean)
        for (y in 0 until fh) {
            val sy = if (y <= fh / 2) y else y - fh
            val fy = sy * pixelsPerDegree / fh
            for (x in 0 until fw) {
                val sx = if (x <= fw / 2) x else x - fw
                val wgt = neuralCsfWeight(hypot(sx * pixelsPerDegree / fw, fy), effLum, pupilMm) / peak
                re[y * fw + x] *= wgt; im[y * fw + x] *= wgt
            }
        }
        Fft.fft2d(re, im, fw, fh, true)
        return DoubleArray(n) { re[(it / w) * fw + it % w] }
    }

    fun extractWindows(plane: DoubleArray, chart: LetterChart): List<DoubleArray> {
        val c = chart.cellSize; val w = chart.image.width
        return chart.corners.map { (x, y) -> DoubleArray(c * c) { plane[(y + it / c) * w + x + it % c] } }
    }

    /** mulberry32 + Box-Muller, bit-identical to createGaussianRng in the TS reference. */
    class GaussianRng(seed: Int) {
        private var a = seed
        private var spare = Double.NaN
        private fun uniform(): Double {
            a += 0x6d2b79f5
            var t = a
            t = (t xor (t ushr 15)) * (t or 1)
            t = t xor (t + (t xor (t ushr 7)) * (t or 61))
            return ((t xor (t ushr 14)).toLong() and 0xffffffffL) / 4294967296.0
        }
        fun next(): Double {
            if (!spare.isNaN()) { val s = spare; spare = Double.NaN; return s }
            var u = 0.0
            while (u <= 1e-12) u = uniform()
            val v = uniform()
            val mag = sqrt(-2 * ln(u))
            spare = mag * sin(2 * PI * v)
            return mag * cos(2 * PI * v)
        }
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double { var s = 0.0; for (i in a.indices) s += a[i] * b[i]; return s }

    private fun choleskyPsd(g: Array<DoubleArray>): Array<DoubleArray> {
        val m = g.size
        var trace = 0.0
        for (i in 0 until m) trace += g[i][i]
        val jitter = max(1e-15, 1e-10 * (trace / m))
        val l = Array(m) { DoubleArray(m) }
        for (i in 0 until m) for (j in 0..i) {
            var s = g[i][j] + if (i == j) jitter else 0.0
            for (k in 0 until j) s -= l[i][k] * l[j][k]
            l[i][j] = if (i == j) sqrt(max(s, jitter)) else s / l[j][j]
        }
        return l
    }

    enum class Observer { IDEAL, SHARP }

    /** Monte-Carlo 10-AFC proportion correct (see letterProportionCorrect in the TS reference). */
    fun proportionCorrect(
        observed: List<DoubleArray>, templates: List<DoubleArray>, kind: Observer,
        noiseDensity: Double, pixelsPerDegree: Double, trialsPerLetter: Int = 300, seed: Int = 9001,
    ): Double {
        val m = templates.size
        val sigma = sqrt(noiseDensity) * pixelsPerDegree
        val gram = Array(m) { i -> DoubleArray(m) { j -> dot(templates[i], templates[j]) } }
        val norms = DoubleArray(m) { sqrt(max(1e-30, gram[it][it])) }
        val chol = choleskyPsd(gram)
        val signal = observed.map { o -> DoubleArray(m) { dot(o, templates[it]) } }
        val rng = GaussianRng(seed)
        val z = DoubleArray(m); val eta = DoubleArray(m)
        var correct = 0
        for (i in observed.indices) repeat(trialsPerLetter) {
            for (k in 0 until m) z[k] = rng.next()
            for (r in 0 until m) { var s = 0.0; val row = chol[r]; for (k in 0..r) s += row[k] * z[k]; eta[r] = sigma * s }
            var best = Double.NEGATIVE_INFINITY; var bestJ = -1
            for (j in 0 until m) {
                val resp = signal[i][j] + eta[j]
                val score = if (kind == Observer.IDEAL) resp - 0.5 * gram[j][j] else resp / norms[j]
                if (score > best) { best = score; bestJ = j }
            }
            if (bestJ == i) correct++
        }
        return correct.toDouble() / (observed.size * trialsPerLetter)
    }

    /** Observer internal noise: additive density plus a contrast-gain-control term (harness.ts NoiseModel). */
    data class NoiseModel(val add: Double, val mult: Double) {
        fun density(observed: List<DoubleArray>, heightPx: Double): Double {
            var e = 0.0
            for (o in observed) for (v in o) e += v * v
            return add + mult * (e / observed.size / (heightPx * heightPx))
        }
        fun scaled(k2: Double) = NoiseModel(add * k2, mult * k2)
    }

    /**
     * Sharp-observer noise calibrated by scripts/effectiveness/harness.ts calibrateNoise() (in-focus
     * -0.10 logMAR at 100% and +0.15 at 10% contrast, 3.5 mm reference pupil), exported to the parity
     * study results ("observerNoise.sharp" in the scripts/effectiveness/results JSON files).
     */
    val SHARP_NOISE = NoiseModel(add = 1.2117160083587913e-6, mult = 7.482887463989677e-5)

    enum class Censoring { NONE, FLOOR, CEILING }
    data class Threshold(val logMar: Double, val censored: Censoring)

    /** Scan from the largest size down for the first criterion crossing (thresholdFromPsychometric). */
    fun thresholdFromPsychometric(logMars: List<Double>, pc: List<Double>, criterion: Double = 0.5): Threshold {
        val n = logMars.size
        if (n == 0) return Threshold(Double.NaN, Censoring.CEILING)
        if (pc[n - 1] < criterion) return Threshold(logMars[n - 1], Censoring.CEILING)
        for (i in n - 1 downTo 1) {
            if (pc[i - 1] < criterion) {
                val t = (criterion - pc[i - 1]) / max(1e-9, pc[i] - pc[i - 1])
                return Threshold(logMars[i - 1] + t * (logMars[i] - logMars[i - 1]), Censoring.NONE)
            }
        }
        return Threshold(logMars[0], Censoring.FLOOR)
    }
}
