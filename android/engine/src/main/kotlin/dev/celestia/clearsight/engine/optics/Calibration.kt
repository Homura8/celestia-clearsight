package dev.celestia.clearsight.engine.optics

import kotlin.math.max
import kotlin.math.min

/** Port of src/optics/calibration.ts (perceptual calibration helpers). */
object Calibration {
    private fun normalizeAxisDeg(a: Double): Double { val r = ((a % 180) + 180) % 180; return r }

    /**
     * A configuration whose residual refraction at the viewing distance is exactly [targetResidualMD]
     * (and [targetCylinderD] x [axisDeg]), with relaxed accommodation and a corneal-plane prescription
     * (port of buildCalibrationConfigForResidual). Used for "how blurry is it" calibration when the
     * user does not know their prescription. An experimental filter setting, never a refraction.
     */
    fun configForResidual(base: OpticalConfig, targetResidualMD: Double, targetCylinderD: Double = 0.0, axisDeg: Double = 0.0): OpticalConfig {
        val viewingDistanceM = max(0.1, base.viewingDistanceCm * 1e-2)
        val demandD = 1 / viewingDistanceM
        val safeCyl = min(0.0, max(-4.0, targetCylinderD))
        val targetMc = -(targetResidualMD + demandD)
        val cornealSphereD = targetMc - 0.5 * safeCyl
        fun r4(v: Double) = Math.round(v * 1e4) / 1e4
        return base.copy(
            eye = EyePrescription(sphereD = r4(cornealSphereD), cylinderD = r4(safeCyl), axisDeg = normalizeAxisDeg(axisDeg), addD = null, vertexDistanceMm = 0.0),
            otherEye = null,
            accommodationMode = AccommodationMode.RELAXED,
            manualAccommodationD = 0.0,
        )
    }
}
