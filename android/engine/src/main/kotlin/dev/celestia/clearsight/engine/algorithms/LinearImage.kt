package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.Chromatic

/** Planar linear-light RGB image (port of LinearRgbImage). Values are display radiance in [0, H]. */
class LinearImage(val width: Int, val height: Int, val r: FloatArray, val g: FloatArray, val b: FloatArray) {
    init { require(r.size == width * height && g.size == r.size && b.size == r.size) }

    fun copy() = LinearImage(width, height, r.copyOf(), g.copyOf(), b.copyOf())

    fun luminance(): FloatArray = FloatArray(width * height) { i ->
        (Chromatic.LUMA_R * r[i] + Chromatic.LUMA_G * g[i] + Chromatic.LUMA_B * b[i]).toFloat()
    }

    companion object {
        fun zeros(w: Int, h: Int) = LinearImage(w, h, FloatArray(w * h), FloatArray(w * h), FloatArray(w * h))

        /** Decode packed ARGB_8888 sRGB pixels with the exact IEC 61966-2-1 EOTF. */
        fun fromArgb(pixels: IntArray, w: Int, h: Int): LinearImage {
            val lut = Chromatic.SRGB_U8_TO_LINEAR
            val img = zeros(w, h)
            for (i in 0 until w * h) {
                val p = pixels[i]
                img.r[i] = lut[p shr 16 and 255]; img.g[i] = lut[p shr 8 and 255]; img.b[i] = lut[p and 255]
            }
            return img
        }
    }

    /** Encode to packed ARGB_8888 with the exact OETF (rounded, matching linearToSrgbU8 within 1 LSB). */
    fun toArgb(out: IntArray = IntArray(width * height)): IntArray {
        fun enc(v: Float): Int = Math.round(Chromatic.linearToSrgb(v.toDouble()) * 255).toInt().coerceIn(0, 255)
        for (i in 0 until width * height) out[i] = (0xFF shl 24) or (enc(r[i]) shl 16) or (enc(g[i]) shl 8) or enc(b[i])
        return out
    }
}
