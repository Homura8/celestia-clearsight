package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.Psf
import dev.celestia.clearsight.engine.optics.PsfResult
import kotlin.math.max
import kotlin.math.min

/** Shared ClearSight Legibility design constants (port of legibility.ts / legibilityConstants.ts). */
object Legibility {
    const val ENSEMBLE_SPREAD_RT_D = 0.25
    const val ADMM_SPREAD_D = 0.125
    const val TV_WEIGHT = 0.001
    const val ADMM_ITERATIONS = 8
    const val LOWER_HEADROOM_FRACTION = 0.0
    /** Polarity-aware target (legibilityConstants.ts): dark local backgrounds lifted by up to 20% of (1 - alpha). */
    const val DARK_BACKGROUND_LIFT = 0.2
    /** Contrast cap on the lift (legibilityConstants.ts): reference #9AA0A6 on #202124 keeps >= 4.5:1 in the target. */
    const val DARK_LIFT_MIN_CONTRAST = 4.5
    const val DARK_LIFT_REF_TEXT_Y = 0.34764809944555625
    const val DARK_LIFT_REF_BACKGROUND_Y = 0.015221639777857775
    const val DARK_LIFT_FLARE = 0.01
    const val BACKGROUND_SIGMA_PX = 8.0
    const val BACKGROUND_EDGE_LO = 0.1
    const val BACKGROUND_EDGE_HI = 0.4

    /** alpha = 1 - 0.6 strength (identity at 0); identical on every backend. */
    fun targetContrast(strength: Double): Double = 1 - 0.6 * max(0.0, min(1.0, strength))

    enum class Tier(val id: String, val spreadD: Double) {
        ADMM("clearsight-legibility", ADMM_SPREAD_D),
        REALTIME("legibility-realtime", ENSEMBLE_SPREAD_RT_D),
    }

    /**
     * The design ensemble {M - d, M, M + d} (equal weights), built through one function for every
     * execution path exactly like legibilityContextEnsemble(). Members share the pixel scale of `psf`.
     */
    fun contextEnsemble(
        tier: Tier, config: OpticalConfig, maxKernelSize: Int, psf: PsfResult,
        psfAt: (OpticalConfig, Int, Double) -> PsfResult = { c, k, d -> Psf.generate(c, k, defocusOffsetD = d) },
    ): List<PsfEnsembleMember> = listOf(
        PsfEnsembleMember(psfAt(config, maxKernelSize, -tier.spreadD), 1.0),
        PsfEnsembleMember(psf, 1.0),
        PsfEnsembleMember(psfAt(config, maxKernelSize, tier.spreadD), 1.0),
    )

    /** ADMM options exactly as runClearSightLegibility() dispatches them. */
    fun admmOptions(strength: Double, ensemble: List<PsfEnsembleMember>, luminanceCdM2: Double, maxDisplayRadiance: Double, pixelScale: Double) =
        LegibilityAdmm.Options(
            targetContrast = targetContrast(strength),
            lowerHeadroomFraction = LOWER_HEADROOM_FRACTION,
            darkBackgroundLift = DARK_BACKGROUND_LIFT,
            ensemble = ensemble,
            luminanceCdM2 = luminanceCdM2,
            maxDisplayRadiance = maxDisplayRadiance,
            pixelScale = pixelScale,
            iterations = ADMM_ITERATIONS,
            tvWeight = TV_WEIGHT,
            strength = if (strength < 0.2) strength / 0.2 else 1.0,
        )
}
