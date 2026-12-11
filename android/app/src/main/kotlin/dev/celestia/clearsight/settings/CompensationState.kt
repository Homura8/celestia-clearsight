package dev.celestia.clearsight.settings

import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig
import java.util.concurrent.CopyOnWriteArrayList

/** How live compensation trades quality for responsiveness. */
enum class CompensationMode(val id: String, val label: String) {
    /** Legibility-RT while content moves, then a full Legibility v2 (ADMM) solve once it settles. */
    QUALITY("quality", "Quality"),
    /** Legibility-RT only, on a half-resolution processing grid: lowest latency. */
    PERFORMANCE("performance", "Performance");
    companion object { fun of(id: String?) = entries.firstOrNull { it.id == id } ?: QUALITY }
}

/**
 * Everything the compensation pipeline needs, in physical units. `config.displayPpi` is the
 * calibrated pixels-per-inch of the 1 dp reference grid; processing pixels per dp = density / factor.
 */
data class CompensationSettings(
    val config: OpticalConfig,
    val strength: Double = DEFAULT_STRENGTH,
    val mode: CompensationMode = CompensationMode.QUALITY,
    /** Integer box-downsampling factor of the processing grid relative to the captured device pixels. */
    val qualityFactor: Int = 1,
    val performanceFactor: Int = 2,
    val enabled: Boolean = true,
) {
    val processingFactor get() = if (mode == CompensationMode.PERFORMANCE) performanceFactor else qualityFactor

    companion object {
        /** Residual defocus (D) the default profile is designed for, until the user calibrates. */
        const val DEFAULT_RESIDUAL_D = 0.75
        const val DEFAULT_STRENGTH = 0.6

        /**
         * Starting point for users who have not calibrated: mild (+0.75 D) blur at 35 cm,
         * strength 0.6. Visible but legible: a clear-sighted reader is predicted to keep ~20/23 acuity
         * (scripts/effectiveness/android_defaults.ts; docs/ANDROID.md); +1.00 D began closing letter bowls.
         */
        fun example(dpPpi: Double): CompensationSettings {
            val base = OpticalConfig(
                eye = EyePrescription(0.0, 0.0, 0.0, null, 12.0), ageYears = 40.0,
                viewingDistanceCm = 35.0, displayPpi = dpPpi, displayLuminanceCdM2 = 250.0, pupilDiameterMm = 3.0,
            )
            return CompensationSettings(Calibration.configForResidual(base, DEFAULT_RESIDUAL_D), strength = DEFAULT_STRENGTH)
        }
    }
}

/** Process-wide live settings shared by the UI, the capture services and the GL thread. */
object CompensationState {
    @Volatile var settings: CompensationSettings? = null
        private set
    private val listeners = CopyOnWriteArrayList<(CompensationSettings) -> Unit>()

    fun update(s: CompensationSettings) { settings = s; listeners.forEach { it(s) } }
    fun addListener(l: (CompensationSettings) -> Unit) { listeners += l }
    fun removeListener(l: (CompensationSettings) -> Unit) { listeners -= l }
}
