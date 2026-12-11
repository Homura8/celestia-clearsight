package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.Csf
import dev.celestia.clearsight.engine.optics.Fft
import dev.celestia.clearsight.engine.optics.PsfResult
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/** Port of src/algorithms/legibilityRealtime.ts (closed-form, ensemble-robust achromatic FIR tier). */
object LegibilityRealtime {
    const val MIN_FIR = 15
    const val MAX_FIR = 29

    /** odd(ceil(2.3 x blur diameter px)) clamped to [15, 29] (the web shader cap). */
    fun resolveFirSize(psf: PsfResult, maxFir: Int = MAX_FIR): Int {
        val blur = max(0.0, psf.residual.geometricBlurDiameterPx)
        var taps = ceil(2.3 * blur).toInt()
        if (taps % 2 == 0) taps += 1
        return max(MIN_FIR, min(maxFir, taps))
    }

    fun designKernel(
        psf: PsfResult, targetContrast: Double, ensemble: List<PsfEnsembleMember>?, luminanceCdM2: Double,
        maxDisplayRadiance: Double, pixelScale: Double, firSize: Int,
        identityPrior: Double = 0.08, smoothness: Double = 0.01, csfFloor: Double = 0.12,
        lowerHeadroomFraction: Double = Legibility.LOWER_HEADROOM_FRACTION,
    ): CompactInverseKernel {
        val odd = if (firSize % 2 == 1) firSize else firSize + 1
        val maxVal = max(1.0, maxDisplayRadiance)
        val scale = max(1.0, pixelScale)
        val alpha = max(0.05, min(1.0, targetContrast))
        val ens = ensemble?.takeIf { it.isNotEmpty() } ?: listOf(PsfEnsembleMember(psf, 1.0))
        val maxPsf = ens.maxOf { it.psf.size }
        val n = Fft.nextPowerOfTwo(max(64, max(maxPsf * 2, odd * 2)))
        val halfN = n shr 1
        val halfFir = (odd - 1) shr 1
        val df = psf.residual.pixelsPerDegree / n
        val mu = identityPrior
        val gamma = smoothness * scale * scale
        val h2 = DoubleArray(n * n); val kRe = DoubleArray(n * n); val kIm = DoubleArray(n * n)
        var wSum = 0.0
        for (m in ens) wSum += max(0.0, m.weight)
        for (m in ens) {
            val p = max(0.0, m.weight) / max(1e-12, wSum)
            if (p <= 0) continue
            val (re, im) = PaddedWorkspace.kernelToOtf(m.psf.luminancePsf, m.psf.size, n, n)
            for (i in 0 until n * n) { h2[i] += p * (re[i] * re[i] + im[i] * im[i]); kRe[i] += p * re[i]; kIm[i] += p * im[i] }
        }
        val gRe = DoubleArray(n * n); val gIm = DoubleArray(n * n)
        for (y in 0 until n) {
            val sy = if (y <= halfN) y else y - n
            val dy2 = 2 - 2 * cos(2 * PI * y / n)
            for (x in 0 until n) {
                val sx = if (x <= halfN) x else x - n
                val dx2 = 2 - 2 * cos(2 * PI * x / n)
                val idx = y * n + x
                val w = Csf.normalizedCsfWeight(hypot(sx * df, sy * df), luminanceCdM2, csfFloor)
                val w2 = w * w
                val denom = w2 * h2[idx] + mu + gamma * (dx2 + dy2)
                gRe[idx] = (w2 * kRe[idx] + mu) / denom
                gIm[idx] = (-w2 * kIm[idx]) / denom
            }
        }
        gRe[0] = 1.0; gIm[0] = 0.0
        Fft.fft2d(gRe, gIm, n, n, true)
        val centered = Fft.fftShift2d(gRe, n, n)
        val fir = FloatArray(odd * odd)
        var sum = 0.0
        val maxR = halfFir + 0.5
        for (ky in 0 until odd) {
            val dy = ky - halfFir
            for (kx in 0 until odd) {
                val dx = kx - halfFir
                val r = hypot(dx.toDouble(), dy.toDouble()) / maxR
                val win = if (r >= 1) 0.0 else 0.5 * (1 + cos(PI * max(0.0, (r - 0.6) / 0.4)))
                val v = centered[(halfN + dy) * n + (halfN + dx)] * win
                fir[ky * odd + kx] = v.toFloat()
                sum += v
            }
        }
        fir[halfFir * odd + halfFir] = (fir[halfFir * odd + halfFir] + (1 - sum)).toFloat()
        val lowFrac = max(0.0, min(1.0, lowerHeadroomFraction))
        return CompactInverseKernel(odd, arrayOf(fir, fir, fir), 1 - alpha, maxVal, false, CompactInverseKernel.Affine(lowFrac * (1 - alpha), alpha))
    }

    /** Port of buildLegibilityRealtimeKernel: exact identity at 0, linear blend toward identity below 20%. */
    fun buildKernel(psf: PsfResult, strength: Double, luminanceCdM2: Double, ensemble: List<PsfEnsembleMember>?, maxDisplayRadiance: Double, pixelScale: Double, firSize: Int): CompactInverseKernel {
        val s = max(0.0, min(1.0, strength))
        val odd = if (firSize % 2 == 1) firSize else firSize + 1
        val half = (odd - 1) shr 1
        if (s <= 1e-4) {
            val d = FloatArray(odd * odd).also { it[half * odd + half] = 1f }
            return CompactInverseKernel(odd, arrayOf(d, d, d), 0.0, max(1.0, maxDisplayRadiance), true)
        }
        val k = designKernel(psf, Legibility.targetContrast(s), ensemble, luminanceCdM2, maxDisplayRadiance, pixelScale, odd)
        val b = if (s < 0.2) s / 0.2 else 1.0
        if (b < 1) {
            val fir = k.channels[0]
            for (i in fir.indices) fir[i] = (fir[i] * b).toFloat()
            fir[half * odd + half] = (fir[half * odd + half] + (1 - b)).toFloat()
        }
        return k
    }
}
