package dev.celestia.clearsight.engine.pipeline

import dev.celestia.clearsight.engine.algorithms.CompactInverseKernel
import dev.celestia.clearsight.engine.algorithms.CompactKernelFilter
import dev.celestia.clearsight.engine.algorithms.Legibility
import dev.celestia.clearsight.engine.algorithms.LegibilityAdmm
import dev.celestia.clearsight.engine.algorithms.LegibilityRealtime
import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.algorithms.PsfEnsembleMember
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.OpticalModelReliability
import dev.celestia.clearsight.engine.optics.Psf
import dev.celestia.clearsight.engine.optics.PsfResult
import java.util.concurrent.ConcurrentHashMap
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Control-rate optical design for one processing grid, mirroring the web preview worker contract:
 *   previewConfig.displayPpi = config.displayPpi (1x reference grid: dp on Android, CSS px on the web) * pixelScale,
 *   maxKernel = min(129, round(65 * pixelScale) | 1),  pixelScale = processing pixels per reference pixel.
 * PSFs are cached so ensembles and repeated frames never recompute wave optics.
 */
class DesignContext private constructor(
    val config: OpticalConfig,
    val pixelScale: Double,
    val maxDisplayRadiance: Double,
) {
    val previewConfig: OpticalConfig = if (pixelScale > 1) config.copy(displayPpi = config.displayPpi * pixelScale) else config
    val maxKernel: Int = if (pixelScale > 1) min(MAX_KERNEL, (65 * pixelScale).roundToInt() or 1) else 65
    private val cache = ConcurrentHashMap<Double, PsfResult>()

    /** The active preview PSF (reliability must be propagated from this PSF wherever results are shown). */
    val psf: PsfResult get() = psfAt(0.0)

    fun psfAt(defocusOffsetD: Double): PsfResult = cache.getOrPut(defocusOffsetD) { Psf.generate(previewConfig, maxKernel, defocusOffsetD = defocusOffsetD) }

    fun ensemble(tier: Legibility.Tier): List<PsfEnsembleMember> =
        Legibility.contextEnsemble(tier, previewConfig, maxKernel, psf) { _, _, d -> psfAt(d) }

    val reliability: OpticalModelReliability get() = psf.modelReliability

    companion object {
        const val MAX_KERNEL = 129
        fun create(config: OpticalConfig, pixelScale: Double, maxDisplayRadiance: Double = 1.0) =
            DesignContext(config, max(1.0, pixelScale), max(1.0, maxDisplayRadiance))
    }
}

/** A backend-neutral, image-size-independent description of what to compute. */
interface CompensationPlan {
    val compensatorId: String
    val isIdentity: Boolean
}

class IdentityPlan(override val compensatorId: String) : CompensationPlan { override val isIdentity = true }

/** Single-pass spatial FIR in linear light with explicit display affine and soft knee. */
class FirPlan(override val compensatorId: String, val kernel: CompactInverseKernel) : CompensationPlan {
    override val isIdentity get() = kernel.isIdentity
}

/** Bounded luminance-plane ADMM against an ensemble of luminance PSFs (Legibility v2). */
class LuminanceAdmmPlan(
    override val compensatorId: String,
    val options: LegibilityAdmm.Options,
    val ensemble: List<PsfEnsembleMember>,
    val centerPsf: PsfResult,
) : CompensationPlan {
    override val isIdentity get() = options.strength <= 1e-4
    val coefficients = LegibilityAdmm.coefficients(options)
    val kernelSize: Int get() = ensemble.maxOf { it.psf.size }
}

class CompensationOutput(
    val image: LinearImage,
    val computeTimeMs: Double,
    val preClipMin: Double = 0.0,
    val preClipMax: Double = 1.0,
    val clippedFraction: Double = 0.0,
    val iterationsUsed: Int = 0,
    val primalResidual: Double? = null,
    val backend: String = "cpu-reference",
)

/** A compensation algorithm: designs a plan at control rate. Execution lives in backends. */
interface Compensator {
    val id: String
    val label: String
    val summary: String
    val quality: QualityTier
    fun plan(ctx: DesignContext, strength: Double): CompensationPlan

    enum class QualityTier { REFERENCE_QUALITY, REAL_TIME, NONE }
}

/** Executes plans of one type. Backends register executors; unknown plan types fall back to the CPU reference. */
interface PlanExecutor<P : CompensationPlan> {
    val backend: String
    fun execute(src: LinearImage, plan: P): CompensationOutput
}

object Compensators {
    val original = object : Compensator {
        override val id = "unmodified"
        override val label = "Original"
        override val summary = "No processing (exact pass-through)."
        override val quality = Compensator.QualityTier.NONE
        override fun plan(ctx: DesignContext, strength: Double) = IdentityPlan(id)
    }

    val legibility = object : Compensator {
        override val id = "clearsight-legibility"
        override val label = "Legibility (quality)"
        override val summary = "Achromatic, contrast-targeted, ±0.125 D defocus-robust bounded ADMM (8 iterations) with true-black text."
        override val quality = Compensator.QualityTier.REFERENCE_QUALITY
        override fun plan(ctx: DesignContext, strength: Double): CompensationPlan {
            val s = max(0.0, min(1.0, strength))
            if (s <= 1e-4) return IdentityPlan(id)
            val ens = ctx.ensemble(Legibility.Tier.ADMM)
            return LuminanceAdmmPlan(id, Legibility.admmOptions(s, ens, ctx.previewConfig.displayLuminanceCdM2, ctx.maxDisplayRadiance, ctx.pixelScale), ens, ctx.psf)
        }
    }

    /**
     * Legibility-RT. `maxFir` defaults to the reference/WebGL cap (29). Backends that execute FIRs by
     * FFT may raise it so the support follows the study's 2.3 x blur-diameter rule at phone pixel
     * densities (see docs/ANDROID.md, "Real-time tier at 520 ppi").
     */
    fun legibilityRealtime(maxFir: Int = LegibilityRealtime.MAX_FIR) = object : Compensator {
        override val id = "legibility-realtime"
        override val label = "Legibility (real-time)"
        override val summary = "Closed-form ±0.25 D ensemble Legibility filter as one achromatic FIR shared by R, G and B."
        override val quality = Compensator.QualityTier.REAL_TIME
        override fun plan(ctx: DesignContext, strength: Double): CompensationPlan {
            val psf = ctx.psf
            val fir = LegibilityRealtime.resolveFirSize(psf, maxFir)
            val s = max(0.0, min(1.0, strength))
            val ens = if (s > 1e-4) ctx.ensemble(Legibility.Tier.REALTIME) else null
            return FirPlan(id, LegibilityRealtime.buildKernel(psf, s, ctx.previewConfig.displayLuminanceCdM2, ens, ctx.maxDisplayRadiance, ctx.pixelScale, fir))
        }
    }

    val all: List<Compensator> get() = listOf(legibility, legibilityRealtime(), original)
}

/** CPU reference executors (double-precision ports of the TypeScript reference engine). */
object CpuReference {
    fun execute(src: LinearImage, plan: CompensationPlan): CompensationOutput {
        val t0 = System.nanoTime()
        fun ms() = (System.nanoTime() - t0) / 1e6
        return when (plan) {
            is IdentityPlan -> CompensationOutput(src.copy(), 0.0)
            is FirPlan -> if (plan.kernel.isIdentity) CompensationOutput(src.copy(), 0.0) else {
                val r = CompactKernelFilter.apply(src, plan.kernel)
                CompensationOutput(r.image, ms(), r.preClipMin, r.preClipMax, r.clippedFraction, 1)
            }
            is LuminanceAdmmPlan -> if (plan.isIdentity) CompensationOutput(src.copy(), 0.0) else {
                val r = LegibilityAdmm.run(src, plan.centerPsf, plan.options)
                CompensationOutput(r.displayed, ms(), r.preClipMin, r.preClipMax, r.clippedFraction, r.iterationsUsed, r.primalResidual)
            }
            else -> error("No CPU reference for plan ${plan::class.simpleName}")
        }
    }
}
