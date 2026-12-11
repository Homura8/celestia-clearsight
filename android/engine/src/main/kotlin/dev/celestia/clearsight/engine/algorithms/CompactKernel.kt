package dev.celestia.clearsight.engine.algorithms

/**
 * Port of CompactInverseKernel / compactKernelAffine / applyCompactKernel (src/algorithms/realtimeKernel.ts).
 * The CPU reference of the single-pass FIR shader: true 2D convolution with clamped borders,
 * display affine out = cLow + cSpan (K * src), then a 0.04 soft knee into [0, H].
 */
class CompactInverseKernel(
    val size: Int,
    val channels: Array<FloatArray>,
    val headroom: Double,
    val maxRadiance: Double,
    val isIdentity: Boolean,
    val affine: Affine? = null,
) {
    data class Affine(val cLow: Double, val cSpan: Double)

    fun resolveAffine(): Affine {
        affine?.let { return it }
        val maxVal = maxOf(1.0, maxRadiance)
        val cLow = headroom * 0.65
        val topReserve = maxOf(0.0, headroom - (maxVal - 1.0))
        return Affine(cLow, 1 - topReserve - cLow)
    }
}

object CompactKernelFilter {
    fun softKneeRange(v: Double, maxVal: Double, knee: Double): Double {
        if (v <= 0) return 0.0
        if (v >= maxVal) return maxVal
        if (v < knee) { val t = v / knee; return knee * (t * t * (2 - t)) }
        if (v > maxVal - knee) { val t = (maxVal - v) / knee; return maxVal - knee * (t * t * (2 - t)) }
        return v
    }

    class Result(val image: LinearImage, val preClipMin: Double, val preClipMax: Double, val clippedFraction: Double)

    fun apply(src: LinearImage, k: CompactInverseKernel): Result {
        val w = src.width; val h = src.height
        val half = (k.size - 1) shr 1
        val (cLow, cSpan) = k.resolveAffine()
        val maxVal = k.maxRadiance
        var mn = Double.POSITIVE_INFINITY; var mx = Double.NEGATIVE_INFINITY; var clipped = 0
        val out = LinearImage.zeros(w, h)
        val planes = arrayOf(src.r to out.r, src.g to out.g, src.b to out.b)
        for (c in 0 until 3) {
            val (plane, dst) = planes[c]
            val kernel = k.channels[c]
            for (y in 0 until h) for (x in 0 until w) {
                var conv = 0.0
                for (ky in 0 until k.size) {
                    val sy = (y - (ky - half)).coerceIn(0, h - 1) * w
                    val kr = ky * k.size
                    for (kx in 0 until k.size) {
                        val sx = (x - (kx - half)).coerceIn(0, w - 1)
                        conv += plane[sy + sx].toDouble() * kernel[kr + kx]
                    }
                }
                val sum = cLow + cSpan * conv
                if (sum < mn) mn = sum
                if (sum > mx) mx = sum
                if (sum <= 0 || sum >= maxVal) clipped++
                dst[y * w + x] = softKneeRange(sum, maxVal, 0.04).toFloat()
            }
        }
        return Result(out, mn, mx, clipped / (3.0 * w * h))
    }
}
