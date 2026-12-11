package dev.celestia.clearsight.settings

import android.content.Context
import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.Prescription
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig

/**
 * The user-facing vision profile, persisted locally (SharedPreferences, never backed up or sent
 * anywhere). The live pipeline consumes it as a [CompensationSettings] in physical units.
 */
/** How the user describes their vision. */
enum class VisionInput(val id: String) {
    /** Blur type (nearsighted / farsighted) and amount: residual defocus at the reading distance. */
    BLUR("blur"),
    /** Glasses prescription and age, read without glasses: the optical model derives the residual. */
    PRESCRIPTION("prescription");
    companion object { fun of(id: String?) = entries.firstOrNull { it.id == id } ?: BLUR }
}

data class VisionProfile(
    val input: VisionInput = VisionInput.BLUR,
    /**
     * Experimental filter setting: residual defocus (D) at the reading distance, not a prescription.
     * Positive = nearsighted (eye focused in front of the screen), negative = farsighted / presbyopic.
     */
    val residualD: Double = CompensationSettings.DEFAULT_RESIDUAL_D,
    /** Spectacle sphere (D) for [VisionInput.PRESCRIPTION]; negative for myopia. */
    val sphereD: Double = -2.0,
    val ageYears: Double = 35.0,
    val cylinderD: Double = 0.0,
    val axisDeg: Double = 0.0,
    val strength: Double = CompensationSettings.DEFAULT_STRENGTH,
    val viewingDistanceCm: Double = 35.0,
    val mode: CompensationMode = CompensationMode.QUALITY,
    val enabled: Boolean = true,
    val highContrastUi: Boolean = false,
) {
    fun opticalConfig(dpPpi: Double): OpticalConfig {
        val base = OpticalConfig(
            eye = EyePrescription(0.0, 0.0, 0.0, null, 12.0), ageYears = 40.0,
            viewingDistanceCm = viewingDistanceCm, displayPpi = dpPpi, displayLuminanceCdM2 = 250.0, pupilDiameterMm = 3.0,
        )
        return when (input) {
            VisionInput.BLUR -> Calibration.configForResidual(base, residualD, cylinderD, axisDeg)
            // Reading without glasses; sustained near work uses the comfortable (~55%) accommodation rule.
            VisionInput.PRESCRIPTION -> base.copy(
                eye = EyePrescription(sphereD, cylinderD, axisDeg, null, 12.0), ageYears = ageYears,
                accommodationMode = AccommodationMode.COMFORTABLE,
            )
        }
    }

    /** Residual spherical-equivalent defocus at the reading distance (+ nearsighted, − farsighted). */
    fun residualAtDistance(): Double =
        if (input == VisionInput.BLUR) residualD
        else Prescription.computeResidualRefraction(opticalConfig(139.0)).residualVectors.mD

    fun toSettings(dpPpi: Double) = CompensationSettings(config = opticalConfig(dpPpi), strength = strength, mode = mode, enabled = enabled)
}

object SettingsStore {
    private const val PREFS = "clearsight_profile"

    fun load(ctx: Context): VisionProfile {
        val p = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
        val d = VisionProfile()
        fun dbl(k: String, def: Double, lo: Double, hi: Double) =
            p.getFloat(k, def.toFloat()).toDouble().takeIf { it.isFinite() }?.coerceIn(lo, hi) ?: def
        return VisionProfile(
            input = VisionInput.of(p.getString("input", null)),
            residualD = dbl("residualD", d.residualD, -3.0, 3.0),
            sphereD = dbl("sphereD", d.sphereD, -12.0, 8.0),
            ageYears = dbl("ageYears", d.ageYears, 10.0, 90.0),
            cylinderD = dbl("cylinderD", d.cylinderD, -3.0, 0.0),
            axisDeg = dbl("axisDeg", d.axisDeg, 0.0, 180.0),
            strength = dbl("strength", d.strength, 0.0, 1.0),
            viewingDistanceCm = dbl("distanceCm", d.viewingDistanceCm, 20.0, 80.0),
            mode = CompensationMode.of(p.getString("mode", null)),
            enabled = p.getBoolean("enabled", true),
            highContrastUi = p.getBoolean("highContrastUi", false),
        )
    }

    fun save(ctx: Context, v: VisionProfile) {
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString("input", v.input.id).putFloat("sphereD", v.sphereD.toFloat()).putFloat("ageYears", v.ageYears.toFloat())
            .putFloat("residualD", v.residualD.toFloat()).putFloat("cylinderD", v.cylinderD.toFloat())
            .putFloat("axisDeg", v.axisDeg.toFloat()).putFloat("strength", v.strength.toFloat())
            .putFloat("distanceCm", v.viewingDistanceCm.toFloat()).putString("mode", v.mode.id)
            .putBoolean("enabled", v.enabled).putBoolean("highContrastUi", v.highContrastUi)
            .apply()
    }

    /** Calibrated pixels per inch of one dp on this display (until card calibration exists: OS-reported xdpi). */
    fun dpPpi(ctx: Context): Double { val m = ctx.resources.displayMetrics; return m.xdpi.toDouble() / m.density }

    /** Load, publish to the live pipeline, and return the profile. */
    fun publish(ctx: Context, v: VisionProfile = load(ctx)): VisionProfile {
        CompensationState.update(v.toSettings(dpPpi(ctx)))
        return v
    }
}
