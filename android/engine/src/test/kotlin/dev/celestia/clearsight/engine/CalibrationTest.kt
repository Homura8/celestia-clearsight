package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.Prescription
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CalibrationTest {
    @Test
    fun configForResidualProducesTheRequestedResidual() {
        val base = OpticalConfig(eye = EyePrescription(-2.0, 0.0, 0.0, null, 12.0), ageYears = 30.0, viewingDistanceCm = 35.0, displayPpi = 139.1)
        for (m in listOf(-1.5, 0.0, 0.25, 0.5, 1.0)) for (cyl in listOf(0.0, -0.75)) {
            val r = Prescription.computeResidualRefraction(Calibration.configForResidual(base, m, cyl, 20.0))
            assertEquals("M for $m/$cyl", m, r.residualVectors.mD, 1e-3)
        }
    }

    /** Sign convention the app's vision UI relies on: + = nearsighted residual, − = farsighted at near. */
    @Test
    fun prescriptionResidualSignAtReadingDistance() {
        fun residual(sphere: Double, age: Double, cm: Double) = Prescription.computeResidualRefraction(
            OpticalConfig(eye = EyePrescription(sphere, 0.0, 0.0, null, 12.0), ageYears = age, accommodationMode = AccommodationMode.COMFORTABLE,
                viewingDistanceCm = cm, displayPpi = 139.1)).residualVectors.mD
        val myope = residual(-4.0, 35.0, 35.0)
        assertTrue("−4 D myope at 35 cm is nearsighted-blurred ($myope)", myope > 0.9)
        val mildMyope = residual(-2.0, 35.0, 35.0)
        assertTrue("−2 D myope sees 35 cm sharply ($mildMyope)", kotlin.math.abs(mildMyope) < 0.15)
        val presbyope = residual(1.0, 60.0, 35.0)
        assertTrue("+1 D presbyope at 35 cm is farsighted-blurred ($presbyope)", presbyope < -1.0)
    }
}
