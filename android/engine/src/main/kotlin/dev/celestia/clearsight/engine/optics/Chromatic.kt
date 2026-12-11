package dev.celestia.clearsight.engine.optics

import kotlin.math.pow

/** Port of src/optics/chromatic.ts: exact IEC 61966-2-1 sRGB transfer and Thibos (1992) LCA. */
object Chromatic {
    val SRGB_PRIMARY_WAVELENGTHS_NM = doubleArrayOf(612.0, 549.0, 464.0)
    const val PHOTOPIC_REFERENCE_WAVELENGTH_NM = 555.0
    const val LUMA_R = 0.2126
    const val LUMA_G = 0.7152
    const val LUMA_B = 0.0722

    fun srgbToLinear(c: Double): Double {
        val x = if (c < 0) 0.0 else if (c > 1) 1.0 else c
        return if (x <= 0.04045) x / 12.92 else ((x + 0.055) / 1.055).pow(2.4)
    }

    fun linearToSrgb(l: Double): Double {
        val x = if (l < 0) 0.0 else if (l > 1) 1.0 else l
        return if (x <= 0.0031308) 12.92 * x else 1.055 * x.pow(1 / 2.4) - 0.055
    }

    /** Exact 8-bit decode table (same as the reference SRGB_TO_LINEAR_LUT, Float32). */
    val SRGB_U8_TO_LINEAR: FloatArray = FloatArray(256) { srgbToLinear(it / 255.0).toFloat() }

    fun thibosChromaticDefocusD(wavelengthNm: Double): Double = 1.7312 - 0.63346 / (wavelengthNm * 1e-3 - 0.2141)

    fun ocularLcaExcessPowerD(wavelengthNm: Double, referenceNm: Double = PHOTOPIC_REFERENCE_WAVELENGTH_NM): Double =
        -(thibosChromaticDefocusD(wavelengthNm) - thibosChromaticDefocusD(referenceNm))
}
