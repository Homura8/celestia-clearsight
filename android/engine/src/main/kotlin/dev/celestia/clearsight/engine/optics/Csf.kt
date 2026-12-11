package dev.celestia.clearsight.engine.optics

import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/** Port of src/optics/csf.ts: Barten (1999/2003) CSF and Watson & Yellott (2012) pupil model. */
object Csf {
    fun estimatePupilDiameterMm(luminanceCdM2: Double, ageYears: Double = 30.0, fieldAreaDeg2: Double = 400.0): Double {
        val l = max(0.01, luminanceCdM2)
        val f = l * fieldAreaDeg2
        val p = (f / 846).pow(0.41)
        val dSd = 7.75 - 5.75 * (p / (p + 2))
        val age = max(15.0, min(85.0, ageYears))
        val ageSlope = 0.021323 - 0.0095623 * dSd
        val d = dSd + (age - 28.58) * ageSlope
        return max(2.0, min(8.0, d))
    }

    fun bartenCsf(spatialFreqCpd: Double, luminanceCdM2: Double = 180.0, fieldSizeDeg: Double = 10.0): Double {
        if (spatialFreqCpd <= 0) return 0.0
        val u = spatialFreqCpd
        val l = max(0.1, luminanceCdM2)
        val x0 = max(1.0, fieldSizeDeg)
        val a = (540 * (1 + 0.7 / l).pow(-0.2)) / (1 + 12 / (x0 * (1 + u / 3).pow(2)))
        val b = 0.3 * (1 + 100 / l).pow(0.15)
        val c = 0.06
        val expBu = exp(b * u)
        if (!expBu.isFinite() || b * u > 100) return 0.0
        return a * u * exp(-b * u) * sqrt(1 + c * expBu)
    }

    /** Peak normaliser cached per luminance (the reference recomputes it per call; values are identical). */
    private val peaks = java.util.concurrent.ConcurrentHashMap<Double, Double>()

    private fun peak(l: Double): Double = peaks.getOrPut(l) {
        max(max(bartenCsf(2.0, l), bartenCsf(3.0, l)), max(bartenCsf(4.0, l), 1e-6))
    }

    fun normalizedCsfWeight(spatialFreqCpd: Double, luminanceCdM2: Double = 180.0, floorWeight: Double = 0.08): Double {
        if (spatialFreqCpd <= 0) return 1.0
        val raw = bartenCsf(spatialFreqCpd, luminanceCdM2) / peak(luminanceCdM2)
        return max(floorWeight, min(1.0, raw))
    }
}
