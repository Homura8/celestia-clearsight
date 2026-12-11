package dev.celestia.clearsight.engine.optics

import java.util.concurrent.ConcurrentHashMap
import kotlin.math.cos
import kotlin.math.sin

/**
 * Port of src/optics/fft.ts: radix-2 Cooley-Tukey FFT in double precision with the identical
 * butterfly order and twiddle tables, so results match the TypeScript reference to ~1 ulp.
 * Forward: X[k] = sum x[n] e^{-2 pi i k n / N}; inverse scales by 1/N.
 */
object Fft {
    private class Plan(val n: Int) {
        val bitRev = IntArray(n)
        val cosT = DoubleArray(n / 2)
        val sinFwd = DoubleArray(n / 2)
        val sinInv = DoubleArray(n / 2)
        init {
            val bits = Integer.numberOfTrailingZeros(n)
            for (i in 0 until n) {
                var x = i; var r = 0
                for (b in 0 until bits) { r = (r shl 1) or (x and 1); x = x shr 1 }
                bitRev[i] = r
            }
            for (k in 0 until n / 2) {
                val a = 2 * Math.PI * k / n
                cosT[k] = cos(a); sinFwd[k] = -sin(a); sinInv[k] = sin(a)
            }
        }
    }

    private val plans = ConcurrentHashMap<Int, Plan>()

    fun isPowerOfTwo(n: Int) = n > 0 && (n and (n - 1)) == 0
    fun nextPowerOfTwo(n: Int): Int { var p = 1; while (p < n) p = p shl 1; return p }

    private fun plan(n: Int): Plan {
        require(isPowerOfTwo(n)) { "FFT size must be a power of 2, got $n" }
        return plans.getOrPut(n) { Plan(n) }
    }

    /** In-place 1D FFT on re/im[off + k*stride], k in [0, n). */
    fun fft1d(re: DoubleArray, im: DoubleArray, n: Int, inverse: Boolean, off: Int = 0, stride: Int = 1) {
        if (n <= 1) return
        val p = plan(n)
        for (i in 0 until n) {
            val j = p.bitRev[i]
            if (j > i) {
                val a = off + i * stride; val b = off + j * stride
                val tr = re[a]; re[a] = re[b]; re[b] = tr
                val ti = im[a]; im[a] = im[b]; im[b] = ti
            }
        }
        val sinT = if (inverse) p.sinInv else p.sinFwd
        var size = 2
        while (size <= n) {
            val half = size shr 1
            val step = n / size
            var i = 0
            while (i < n) {
                var k = 0
                for (j in 0 until half) {
                    val i1 = off + (i + j) * stride
                    val i2 = i1 + half * stride
                    val wr = p.cosT[k]; val wi = sinT[k]
                    val vr = re[i2] * wr - im[i2] * wi
                    val vi = re[i2] * wi + im[i2] * wr
                    re[i2] = re[i1] - vr; im[i2] = im[i1] - vi
                    re[i1] += vr; im[i1] += vi
                    k += step
                }
                i += size
            }
            size = size shl 1
        }
        if (inverse) {
            val inv = 1.0 / n
            for (i in 0 until n) { val a = off + i * stride; re[a] *= inv; im[a] *= inv }
        }
    }

    /** In-place 2D FFT (rows then columns, like the reference). */
    fun fft2d(re: DoubleArray, im: DoubleArray, width: Int, height: Int, inverse: Boolean) {
        require(isPowerOfTwo(width) && isPowerOfTwo(height)) { "2D FFT dims must be powers of 2: ${width}x$height" }
        for (y in 0 until height) fft1d(re, im, width, inverse, y * width, 1)
        // Columns through a contiguous scratch (cache friendly, identical arithmetic)
        val cr = DoubleArray(height); val ci = DoubleArray(height)
        for (x in 0 until width) {
            for (y in 0 until height) { cr[y] = re[y * width + x]; ci[y] = im[y * width + x] }
            fft1d(cr, ci, height, inverse)
            for (y in 0 until height) { re[y * width + x] = cr[y]; im[y * width + x] = ci[y] }
        }
    }

    fun fftShift2d(src: DoubleArray, w: Int, h: Int): DoubleArray {
        val dst = DoubleArray(w * h); val hw = w shr 1; val hh = h shr 1
        for (y in 0 until h) { val sy = (y + hh) % h; for (x in 0 until w) dst[sy * w + (x + hw) % w] = src[y * w + x] }
        return dst
    }

    fun ifftShift2d(src: DoubleArray, w: Int, h: Int): DoubleArray {
        val dst = DoubleArray(w * h); val hw = (w + 1) shr 1; val hh = (h + 1) shr 1
        for (y in 0 until h) { val sy = (y + hh) % h; for (x in 0 until w) dst[sy * w + (x + hw) % w] = src[y * w + x] }
        return dst
    }
}
