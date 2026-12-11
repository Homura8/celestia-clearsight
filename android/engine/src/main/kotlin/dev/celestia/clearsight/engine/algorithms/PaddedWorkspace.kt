package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.Fft

/**
 * Port of the reflect-padded FFT workspace helpers in src/algorithms/linearConvolve.ts.
 * pad = floor(k/2) + 4; FFT grid = next powers of two of (w + 2 pad, h + 2 pad).
 */
class PaddedWorkspace(val width: Int, val height: Int, kernelSize: Int) {
    val pad = kernelSize / 2 + 4
    val fftW = Fft.nextPowerOfTwo(width + 2 * pad)
    val fftH = Fft.nextPowerOfTwo(height + 2 * pad)
    val total get() = fftW * fftH

    /** Source-pixel index of every padded-grid sample under mirror reflection (shared by pad/projection). */
    val reflectMap: IntArray by lazy {
        IntArray(fftW * fftH) { i -> reflectIndex(i / fftW - pad, height) * width + reflectIndex(i % fftW - pad, width) }
    }

    fun reflectPad(src: FloatArray, out: DoubleArray = DoubleArray(total)): DoubleArray {
        val m = reflectMap
        for (i in 0 until total) out[i] = src[m[i]].toDouble()
        return out
    }

    fun crop(buf: DoubleArray, clamp: Boolean = false, maxVal: Double = 1.0): FloatArray {
        val out = FloatArray(width * height)
        val hi = maxOf(1.0, maxVal)
        for (y in 0 until height) {
            val s = (y + pad) * fftW + pad
            for (x in 0 until width) {
                val v = buf[s + x]
                out[y * width + x] = (if (clamp) (if (v < 0) 0.0 else if (v > hi) hi else v) else v).toFloat()
            }
        }
        return out
    }

    /**
     * Exact Euclidean projection onto C = { R x : x in [0, H]^N } (port of projectReflectBoxInPlace):
     * average each pixel's reflected copies, clip, and broadcast back.
     */
    fun projectReflectBox(v: DoubleArray, outZ: DoubleArray, maxVal: Double, sums: DoubleArray = DoubleArray(width * height), counts: DoubleArray = DoubleArray(width * height)) {
        val hi = maxOf(1.0, maxVal)
        java.util.Arrays.fill(sums, 0.0); java.util.Arrays.fill(counts, 0.0)
        val m = reflectMap
        for (i in 0 until total) { val p = m[i]; sums[p] += v[i]; counts[p] += 1.0 }
        for (p in 0 until width * height) { val a = sums[p] / counts[p]; sums[p] = if (a < 0) 0.0 else if (a > hi) hi else a }
        for (i in 0 until total) outZ[i] = sums[m[i]]
    }

    /** Multiplicity m_p of each source pixel on the padded grid (used by GPU projection kernels). */
    fun reflectCounts(): IntArray {
        val c = IntArray(width * height)
        for (p in reflectMap) c[p]++
        return c
    }

    companion object {
        fun reflectIndex(i: Int, len: Int): Int {
            if (len <= 1) return 0
            var idx = i
            while (idx < 0 || idx >= len) {
                if (idx < 0) idx = -idx
                if (idx >= len) idx = 2 * len - 2 - idx
            }
            return idx
        }

        /** Zero-phase OTF of an odd kernel on an fftW x fftH grid (port of kernelToOtf). */
        fun kernelToOtf(kernel: FloatArray, kSize: Int, fftW: Int, fftH: Int): Pair<DoubleArray, DoubleArray> {
            val re = DoubleArray(fftW * fftH); val im = DoubleArray(fftW * fftH)
            val half = (kSize - 1) shr 1
            for (y in 0 until kSize) {
                val ty = (((y - half) % fftH) + fftH) % fftH
                for (x in 0 until kSize) {
                    val tx = (((x - half) % fftW) + fftW) % fftW
                    re[ty * fftW + tx] = kernel[y * kSize + x].toDouble()
                }
            }
            Fft.fft2d(re, im, fftW, fftH, false)
            return re to im
        }
    }
}
