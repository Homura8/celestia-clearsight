package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.Chromatic
import dev.celestia.clearsight.engine.optics.Csf
import dev.celestia.clearsight.engine.optics.Fft
import dev.celestia.clearsight.engine.optics.PsfResult
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** One member of a defocus-uncertainty PSF ensemble with its prior weight. */
class PsfEnsembleMember(val psf: PsfResult, val weight: Double)

/** Ensemble spectra E[|K|^2] and E[K] of the luminance PSFs (port of buildEnsembleSpectra). */
class EnsembleSpectra(val h2: DoubleArray, val kRe: DoubleArray, val kIm: DoubleArray) {
    companion object {
        fun build(members: List<PsfEnsembleMember>, fftW: Int, fftH: Int): EnsembleSpectra {
            val total = fftW * fftH
            val h2 = DoubleArray(total); val kr = DoubleArray(total); val ki = DoubleArray(total)
            var wSum = 0.0
            for (m in members) wSum += max(0.0, m.weight)
            for (m in members) {
                val p = max(0.0, m.weight) / max(1e-12, wSum)
                if (p <= 0) continue
                val (re, im) = PaddedWorkspace.kernelToOtf(m.psf.luminancePsf, m.psf.size, fftW, fftH)
                for (i in 0 until total) {
                    h2[i] += p * (re[i] * re[i] + im[i] * im[i])
                    kr[i] += p * re[i]; ki[i] += p * im[i]
                }
            }
            return EnsembleSpectra(h2, kr, ki)
        }
    }
}

/**
 * Port of runLegibilityAdmm (src/algorithms/legibilityAdmm.ts): achromatic, contrast-targeted,
 * defocus-robust bounded ADMM on one luminance plane in double precision.
 *
 *   min_{Z in C} E_m 0.5 || W_csf (K_m Z - T) ||^2 + lambda alpha TV(Z),  T = R(lo + lift + alpha Y_src)
 * where lift lifts dark local backgrounds (polarity-aware target, see [backgroundLift]).
 *
 * This is the numerical reference for the GPU executor; it is far too slow for full-screen use on a
 * phone CPU and is used by tests, parity checks and small-image fallbacks.
 */
object LegibilityAdmm {
    class Options(
        val targetContrast: Double,
        val lowerHeadroomFraction: Double = 0.4,
        /** Polarity-aware target: lift dark local backgrounds by up to this fraction of (1 - alpha); 0 disables. */
        val darkBackgroundLift: Double = 0.0,
        /** Contrast cap on the lift (see [darkLiftAmplitude]); <= 1 disables it. */
        val darkLiftMinContrast: Double = Legibility.DARK_LIFT_MIN_CONTRAST,
        val ensemble: List<PsfEnsembleMember>? = null,
        val luminanceCdM2: Double,
        val maxDisplayRadiance: Double = 1.0,
        val pixelScale: Double = 1.0,
        val iterations: Int = 24,
        val tvWeight: Double = 0.004,
        val strength: Double = 1.0,
        val csfFloor: Double = 0.12,
    )

    class Result(
        val displayed: LinearImage,
        val luminancePlane: FloatArray,
        val preClipMin: Double,
        val preClipMax: Double,
        val clippedFraction: Double,
        val iterationsUsed: Int,
        val primalResidual: Double,
    )

    /** Solver constants shared with the GPU executor so both derive identical coefficients. */
    class Coefficients(
        val lambdaTv: Double, val rhoZ: Double, val rhoW: Double, val alpha: Double, val lo: Double, val maxVal: Double, val strength: Double, val iterations: Int,
        /** Maximum dark-background lift, darkBackgroundLift * (1 - alpha); 0 = disabled. */
        val liftAmp: Double = 0.0,
        /** Background-estimate Gaussian sigma in processing pixels. */
        val backgroundSigmaPx: Double = Legibility.BACKGROUND_SIGMA_PX,
    ) {
        val tvThresh get() = lambdaTv / rhoW
    }

    fun coefficients(o: Options): Coefficients {
        val alpha = max(0.05, min(1.0, o.targetContrast))
        val lowFrac = max(0.0, min(1.0, o.lowerHeadroomFraction))
        val scale = max(1.0, o.pixelScale)
        val tvBase = max(1e-5, o.tvWeight)
        return Coefficients(
            lambdaTv = tvBase * alpha * scale, rhoZ = 0.08, rhoW = max(0.02, tvBase * 14 * scale * scale),
            alpha = alpha, lo = (1 - alpha) * lowFrac, maxVal = max(1.0, o.maxDisplayRadiance),
            strength = max(0.0, min(1.0, o.strength)), iterations = max(3, min(200, o.iterations)),
            liftAmp = darkLiftAmplitude(alpha, o.darkBackgroundLift, o.darkLiftMinContrast),
            backgroundSigmaPx = Legibility.BACKGROUND_SIGMA_PX * scale,
        )
    }

    /** Port of legibilityDarkLiftAmplitude: liftFraction (1 - alpha), capped for the reference text contrast. */
    fun darkLiftAmplitude(alpha: Double, liftFraction: Double, minContrast: Double = Legibility.DARK_LIFT_MIN_CONTRAST): Double {
        val amp = max(0.0, min(1.0, liftFraction)) * (1 - alpha)
        if (!(minContrast > 1)) return amp
        val f = Legibility.DARK_LIFT_FLARE
        val cap = (alpha * Legibility.DARK_LIFT_REF_TEXT_Y + f - minContrast * (alpha * Legibility.DARK_LIFT_REF_BACKGROUND_Y + f)) / (minContrast - 1)
        return max(0.0, min(amp, cap))
    }

    /** Gaussian transfer function exp(-2 pi^2 sigma^2 |f|^2) (f in cycles per sample) of the background estimate. */
    fun backgroundGaussian(fx: Double, fy: Double, sigmaPx: Double) = exp(-2 * PI * PI * sigmaPx * sigmaPx * (fx * fx + fy * fy))

    /** Lift for a local mean luminance b: amp * (1 - smoothstep(EDGE_LO, EDGE_HI, b)). */
    fun liftFor(b: Double, amp: Double): Double {
        val t = max(0.0, min(1.0, (b - Legibility.BACKGROUND_EDGE_LO) / (Legibility.BACKGROUND_EDGE_HI - Legibility.BACKGROUND_EDGE_LO)))
        return amp * (1 - t * t * (3 - 2 * t))
    }

    /** Port of legibilityBackgroundLift: null when disabled. */
    fun backgroundLift(srcY: FloatArray, ws: PaddedWorkspace, c: Coefficients): FloatArray? {
        if (c.liftAmp <= 0) return null
        val fw = ws.fftW; val fh = ws.fftH
        val re = ws.reflectPad(srcY); val im = DoubleArray(ws.total)
        Fft.fft2d(re, im, fw, fh, false)
        for (y in 0 until fh) {
            val fy = (if (y <= fh shr 1) y else y - fh).toDouble() / fh
            for (x in 0 until fw) {
                val g = backgroundGaussian((if (x <= fw shr 1) x else x - fw).toDouble() / fw, fy, c.backgroundSigmaPx)
                re[y * fw + x] *= g; im[y * fw + x] *= g
            }
        }
        Fft.fft2d(re, im, fw, fh, true)
        val b = ws.crop(re)
        return FloatArray(b.size) { liftFor(b[it].toDouble(), c.liftAmp).toFloat() }
    }

    /** Fourier-domain solver terms: rhs = W^2 conj(E[K]) T_hat (needs T_hat) and invDenom. */
    fun invDenominator(spectra: EnsembleSpectra, fftW: Int, fftH: Int, ppd: Double, luminance: Double, csfFloor: Double, rhoZ: Double, rhoW: Double, w2Out: DoubleArray? = null): DoubleArray {
        val inv = DoubleArray(fftW * fftH)
        val dfX = ppd / fftW; val dfY = ppd / fftH
        for (y in 0 until fftH) {
            val sy = if (y <= fftH shr 1) y else y - fftH
            val dy2 = 2 - 2 * cos(2 * PI * y / fftH)
            for (x in 0 until fftW) {
                val sx = if (x <= fftW shr 1) x else x - fftW
                val dx2 = 2 - 2 * cos(2 * PI * x / fftW)
                val idx = y * fftW + x
                val w = Csf.normalizedCsfWeight(hypot(sx * dfX, sy * dfY), luminance, csfFloor)
                val w2 = w * w
                w2Out?.set(idx, w2)
                inv[idx] = 1 / (w2 * spectra.h2[idx] + rhoZ + rhoW * (dx2 + dy2))
            }
        }
        return inv
    }

    fun run(src: LinearImage, psf: PsfResult, o: Options): Result {
        val w = src.width; val h = src.height; val n = w * h
        val c = coefficients(o)
        val srcY = FloatArray(n) { i -> (Chromatic.LUMA_R * src.r[i] + Chromatic.LUMA_G * src.g[i] + Chromatic.LUMA_B * src.b[i]).toFloat() }
        if (c.strength <= 1e-4) return Result(src.copy(), srcY, 0.0, 1.0, 0.0, 0, 0.0)
        val ensemble = o.ensemble?.takeIf { it.isNotEmpty() } ?: listOf(PsfEnsembleMember(psf, 1.0))
        val ws = PaddedWorkspace(w, h, ensemble.maxOf { it.psf.size })
        val lift = backgroundLift(srcY, ws, c)
        val target = FloatArray(n) { i -> (c.lo + (lift?.get(i) ?: 0f) + c.alpha * srcY[i]).toFloat() }
        val fw = ws.fftW; val fh = ws.fftH; val total = ws.total
        val targetPad = ws.reflectPad(target)
        val tRe = targetPad.copyOf(); val tIm = DoubleArray(total)
        Fft.fft2d(tRe, tIm, fw, fh, false)
        val spectra = EnsembleSpectra.build(ensemble, fw, fh)
        val w2 = DoubleArray(total)
        val invDenom = invDenominator(spectra, fw, fh, psf.residual.pixelsPerDegree, o.luminanceCdM2, o.csfFloor, c.rhoZ, c.rhoW, w2)
        val rhsRe = DoubleArray(total); val rhsIm = DoubleArray(total)
        for (i in 0 until total) {
            val kr = spectra.kRe[i]; val ki = spectra.kIm[i]
            rhsRe[i] = w2[i] * (kr * tRe[i] + ki * tIm[i])
            rhsIm[i] = w2[i] * (kr * tIm[i] - ki * tRe[i])
        }
        val xCur = targetPad.copyOf(); val zCur = targetPad.copyOf()
        val uZ = DoubleArray(total); val wX = DoubleArray(total); val wY = DoubleArray(total)
        val uX = DoubleArray(total); val uY = DoubleArray(total); val vZ = DoubleArray(total)
        val bRe = DoubleArray(total); val bIm = DoubleArray(total)
        val sums = DoubleArray(n); val counts = DoubleArray(n)
        val thr = c.tvThresh
        var rawMin = Double.POSITIVE_INFINITY; var rawMax = Double.NEGATIVE_INFINITY
        var primal = 0.0
        for (iter in 0 until c.iterations) {
            for (y in 0 until fh) {
                val yPrev = if (y == 0) fh - 1 else y - 1
                for (x in 0 until fw) {
                    val xPrev = if (x == 0) fw - 1 else x - 1
                    val idx = y * fw + x
                    val l = y * fw + xPrev; val u = yPrev * fw + x
                    val divX = wX[l] - uX[l] - (wX[idx] - uX[idx])
                    val divY = wY[u] - uY[u] - (wY[idx] - uY[idx])
                    bRe[idx] = c.rhoZ * (zCur[idx] - uZ[idx]) + c.rhoW * (divX + divY)
                    bIm[idx] = 0.0
                }
            }
            Fft.fft2d(bRe, bIm, fw, fh, false)
            for (i in 0 until total) { val d = invDenom[i]; bRe[i] = (rhsRe[i] + bRe[i]) * d; bIm[i] = (rhsIm[i] + bIm[i]) * d }
            Fft.fft2d(bRe, bIm, fw, fh, true)
            System.arraycopy(bRe, 0, xCur, 0, total)
            if (iter == 0) {
                for (y in 0 until h) { val off = (y + ws.pad) * fw + ws.pad; for (x in 0 until w) { val v = xCur[off + x]; if (v < rawMin) rawMin = v; if (v > rawMax) rawMax = v } }
            }
            for (i in 0 until total) vZ[i] = xCur[i] + uZ[i]
            ws.projectReflectBox(vZ, zCur, c.maxVal, sums, counts)
            var p2 = 0.0
            for (i in 0 until total) { val d = xCur[i] - zCur[i]; uZ[i] += d; p2 += d * d }
            for (y in 0 until fh) {
                val yNext = if (y == fh - 1) 0 else y + 1
                for (x in 0 until fw) {
                    val xNext = if (x == fw - 1) 0 else x + 1
                    val idx = y * fw + x
                    val gx = xCur[y * fw + xNext] - xCur[idx]
                    val gy = xCur[yNext * fw + x] - xCur[idx]
                    val vx = gx + uX[idx]; val vy = gy + uY[idx]
                    val mag = hypot(vx, vy)
                    var nx = 0.0; var ny = 0.0
                    if (mag > thr) { val s = (mag - thr) / mag; nx = vx * s; ny = vy * s }
                    wX[idx] = nx; wY[idx] = ny
                    uX[idx] += gx - nx; uY[idx] += gy - ny
                    p2 += (gx - nx) * (gx - nx) + (gy - ny) * (gy - ny)
                }
            }
            primal = sqrt(p2 / (3.0 * total))
        }
        val yOut = ws.crop(zCur, true, c.maxVal)
        return finalize(src, srcY, yOut, c, rawMin, rawMax, primal)
    }

    /** Low-strength identity blend + achromatic recombination (shared with the GPU executor's CPU check). */
    fun finalize(src: LinearImage, srcY: FloatArray, yOut: FloatArray, c: Coefficients, rawMin: Double, rawMax: Double, primal: Double): Result {
        val n = src.width * src.height
        val s = c.strength
        if (s < 1) for (i in 0 until n) yOut[i] = (srcY[i] * (1 - s) + yOut[i] * s).toFloat()
        val out = LinearImage.zeros(src.width, src.height)
        val chroma = c.alpha * s + (1 - s)
        var clipped = 0
        val mv = c.maxVal
        for (i in 0 until n) {
            val yv = yOut[i].toDouble()
            out.r[i] = min(mv, max(0.0, yv + (src.r[i].toDouble() - srcY[i]) * chroma)).toFloat()
            out.g[i] = min(mv, max(0.0, yv + (src.g[i].toDouble() - srcY[i]) * chroma)).toFloat()
            out.b[i] = min(mv, max(0.0, yv + (src.b[i].toDouble() - srcY[i]) * chroma)).toFloat()
            if (yv <= 0.001 || yv >= mv - 0.001) clipped++
        }
        return Result(out, yOut, rawMin, rawMax, clipped.toDouble() / n, c.iterations, primal)
    }
}
