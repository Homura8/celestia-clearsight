package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.metrics.Readability
import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Behaviour of the readability guard on the phone geometry (Xiaomi 15 Pro: 139.1 dp per inch). */
class ReadabilityTest {
    private val base = OpticalConfig(
        eye = EyePrescription(0.0, 0.0, 0.0, null, 12.0), ageYears = 40.0,
        viewingDistanceCm = 35.0, displayPpi = 521.7689 / 3.75, displayLuminanceCdM2 = 250.0, pupilDiameterMm = 3.0,
    )

    private fun eval(residual: Double, fontScale: Double, strength: Double = 0.6) =
        Readability.evaluate(Calibration.configForResidual(base, residual), strength, 1.875, fontScale = fontScale).also {
            println("residual $residual fontScale $fontScale: text %.2f orig %.2f comp %.2f focus %.2f -> %s, rec %s, helps %s, sharpHard %s (%.0f ms)".format(
                it.textLogMar, it.originalThreshold.logMar, it.compensatedThreshold.logMar, it.compensatedInFocusThreshold.logMar,
                it.verdict, it.recommendedFontScale, it.compensationHelps, it.hardForSharpEyes, it.computeMs))
        }

    @Test
    fun textSizeUsesMnreadXHeight() {
        // 16 dp body text: x-height 8.45 dp = 1.54 mm, 15.2 arcmin at 35 cm -> logMAR 0.48.
        assertEquals(0.48, Readability.textLogMar(16.0, 139.14, 35.0), 0.01)
    }

    @Test
    fun defaultProfileIsReadableAtDefaultFontSize() {
        val r = eval(0.75, 1.0)
        assertTrue(r.compensationHelps)
        assertTrue("default profile should not be flagged (${r.verdict})", r.verdict <= Readability.Verdict.SMALL)
    }

    @Test
    fun largeBlurWithSmallTextAsksForLargerText() {
        val r = eval(2.0, 1.0)
        assertTrue(r.verdict >= Readability.Verdict.NEAR_LIMIT)
        assertNotNull(r.recommendedFontScale)
        assertTrue(r.recommendedFontScale!! > 1.0)
        val bigger = eval(2.0, r.recommendedFontScale!!)
        assertTrue("recommended scale should be comfortable (${bigger.verdict}, reserve ${bigger.reserveLog})", bigger.reserveLog >= Readability.COMFORT_RESERVE_LOG - 0.06)
    }
}
