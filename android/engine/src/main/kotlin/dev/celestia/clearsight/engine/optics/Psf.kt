package dev.celestia.clearsight.engine.optics

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Port of src/optics/psf.ts: polychromatic Fraunhofer wave-optics PSF with Thibos LCA, exact symmetric
 * pixel-bin integration, pre-renormalisation captured-energy / Nyquist reliability reporting, MTF and
 * feasibility assessment. Loop structure and arithmetic order follow the reference for numerical parity.
 */
object Psf {
    private fun fmt1(v: Double) = String.format(java.util.Locale.ROOT, "%.1f", v)
    private fun fmt2(v: Double) = String.format(java.util.Locale.ROOT, "%.2f", v)

    private class Tap(val index: Int, val weight: Double)

    private fun symmetricBinWeights(center: Double, oversample: Int, gridSize: Int): List<Tap> {
        val lo = center - oversample * 0.5
        val hi = center + oversample * 0.5
        val iStart = max(1, floor(lo + 0.5).toInt())
        val iEnd = min(gridSize - 1, ceil(hi - 0.5).toInt())
        val taps = ArrayList<Tap>()
        for (i in iStart..iEnd) {
            val overlap = min(hi, i + 0.5) - max(lo, i - 0.5)
            if (overlap > 1e-12) taps += Tap(i, overlap)
        }
        return taps
    }

    private fun erfApprox(x: Double): Double {
        val sign = if (x < 0) -1.0 else 1.0
        val ax = abs(x)
        val t = 1 / (1 + 0.3275911 * ax)
        val y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * exp(-ax * ax)
        return sign * y
    }

    private class Mono(
        val psf: FloatArray, val strehl: Double, val gridSize: Int, val pupilDiameterSamples: Double,
        val oversample: Int, val maxPhaseStep: Double, val nyquistSafe: Boolean, val captured: Double,
    )

    private fun monochromaticWavePsf(
        wavelengthNm: Double, pupilDiameterMm: Double, so: ZernikeSecondOrder, config: OpticalConfig,
        ppd: Double, outSize: Int, maxAbsMeridianD: Double,
    ): Mono {
        val lambdaM = wavelengthNm * 1e-9
        val lambdaUm = wavelengthNm * 1e-3
        val pupilRadiusM = pupilDiameterMm * 0.5e-3
        val radPerPixel = PI / (180 * ppd)
        val blurDiamPx = (pupilDiameterMm * 1e-3 * maxAbsMeridianD) / radPerPixel
        val h = config.hoa
        val hoaRms = sqrt(h.c3m3 * h.c3m3 + h.c3m1 * h.c3m1 + h.c3p1 * h.c3p1 + h.c3p3 * h.c3p3 + h.c40 * h.c40 + h.c4m2 * h.c4m2 + h.c4p2 * h.c4p2)
        val hoaExtraPx = ((hoaRms * 1e-6 * 12) / pupilRadiusM) / radPerPixel
        val est = blurDiamPx + hoaExtraPx

        var oversample = if (est < 14) 2 else 1
        var gridSize = Fft.nextPowerOfTwo(max(max(128, ceil((outSize + 8.0) * oversample).toInt()), ceil(est * oversample * 2.2).toInt()))
        if (gridSize > 512) {
            oversample = 1
            gridSize = Fft.nextPowerOfTwo(max(max(128, outSize + 8), ceil(est * 2.1).toInt()))
            if (gridSize > 512) gridSize = 512
        }
        var pupilRadiusSamples = pupilRadiusM / (lambdaM / (gridSize * (radPerPixel / oversample)))
        while (pupilRadiusSamples > gridSize * 0.45 && oversample < 8) {
            oversample *= 2
            if (gridSize < 512 && outSize * oversample > gridSize - 4) gridSize = min(512, gridSize * 2)
            pupilRadiusSamples = (pupilRadiusM * gridSize * (radPerPixel / oversample)) / lambdaM
        }
        val finalDu = lambdaM / (gridSize * (radPerPixel / oversample))
        pupilRadiusSamples = pupilRadiusM / finalDu

        val total = gridSize * gridSize
        val re = DoubleArray(total)
        val im = DoubleArray(total)
        val diffRe = DoubleArray(total)
        val phaseGrid = DoubleArray(total)
        val inside = BooleanArray(total)
        val half = gridSize / 2
        val kPhase = 2 * PI / lambdaUm
        val scBeta = 0.05
        for (row in 0 until gridSize) {
            val ySample = (row - half).toDouble()
            val yMath = -ySample
            for (col in 0 until gridSize) {
                val xSample = (col - half).toDouble()
                val r = hypot(xSample, ySample)
                val rho = r / pupilRadiusSamples
                if (rho <= 1.0) {
                    val idx = row * gridSize + col
                    val edge = if (r > pupilRadiusSamples - 0.5) max(0.0, min(1.0, pupilRadiusSamples + 0.5 - r)) else 1.0
                    var amp = edge
                    if (config.enableStilesCrawford) {
                        val rMm = rho * (pupilDiameterMm * 0.5)
                        amp *= 10.0.pow(-0.5 * scBeta * rMm * rMm)
                    }
                    val theta = atan2(yMath, xSample)
                    val phase = kPhase * Zernike.evalWavefrontUm(rho, theta, so, config.hoa)
                    re[idx] = amp * cos(phase)
                    im[idx] = amp * sin(phase)
                    diffRe[idx] = amp
                    phaseGrid[idx] = phase
                    inside[idx] = true
                }
            }
        }
        var maxStep = 0.0
        for (row in 1 until gridSize) for (col in 1 until gridSize) {
            val idx = row * gridSize + col
            if (!inside[idx]) continue
            if (inside[idx - 1]) maxStep = max(maxStep, abs(phaseGrid[idx] - phaseGrid[idx - 1]))
            val up = (row - 1) * gridSize + col
            if (inside[up]) maxStep = max(maxStep, abs(phaseGrid[idx] - phaseGrid[up]))
        }
        val pupilDiameterSamples = pupilRadiusSamples * 2
        val nyquistSafe = maxStep < PI && pupilRadiusSamples <= gridSize * 0.49 && pupilDiameterSamples >= 8

        val pr = Fft.ifftShift2d(re, gridSize, gridSize)
        val pi = Fft.ifftShift2d(im, gridSize, gridSize)
        Fft.fft2d(pr, pi, gridSize, gridSize, false)
        val intensity = DoubleArray(total)
        var sumAll = 0.0
        var peak = 0.0
        for (i in 0 until total) {
            val v = pr[i] * pr[i] + pi[i] * pi[i]
            intensity[i] = v; sumAll += v; if (v > peak) peak = v
        }
        var sumAmp = 0.0
        for (i in 0 until total) sumAmp += diffRe[i]
        val peakDiff = sumAmp * sumAmp
        val strehl = if (peakDiff > 0) min(1.0, peak / peakDiff) else 1.0
        val centered = Fft.fftShift2d(intensity, gridSize, gridSize)

        val psf = FloatArray(outSize * outSize)
        val outHalf = (outSize - 1) / 2.0
        val bins = Array(outSize) { o -> symmetricBinWeights(half + (o - outHalf) * oversample, oversample, gridSize) }
        var cropSum = 0.0
        for (oy in 0 until outSize) {
            val yt = bins[oy]
            for (ox in 0 until outSize) {
                val xt = bins[ox]
                var acc = 0.0
                for (a in yt) {
                    val base = a.index * gridSize
                    for (b in xt) acc += centered[base + b.index] * a.weight * b.weight
                }
                psf[oy * outSize + ox] = acc.toFloat()
                cropSum += acc
            }
        }
        val captured = if (sumAll > 1e-18) max(0.0, min(1.0, cropSum / sumAll)) else 1.0
        if (cropSum > 1e-18) {
            val norm = 1 / cropSum
            for (i in psf.indices) psf[i] = (psf[i] * norm).toFloat()
        } else {
            psf[(outSize / 2) * outSize + outSize / 2] = 1f
        }
        return Mono(psf, strehl, gridSize, pupilDiameterSamples, oversample, maxStep, nyquistSafe, captured)
    }

    private fun geometricEllipsePsf(r: ResidualRefractiveState, pupilMm: Double, outSize: Int): Pair<FloatArray, Double> {
        val radPerPixel = PI / (180 * r.pixelsPerDegree)
        val radiusM = pupilMm * 0.5e-3
        val aPx = (radiusM * abs(r.residualMeridian1D)) / radPerPixel
        val bPx = (radiusM * abs(r.residualMeridian2D)) / radPerPixel
        val psf = FloatArray(outSize * outSize)
        val half = (outSize - 1) / 2
        if (aPx < 0.35 && bPx < 0.35) { psf[half * outSize + half] = 1f; return psf to 1.0 }
        val effA = max(0.45, aPx); val effB = max(0.45, bPx)
        val ax = r.axisDeg * PI / 180
        val cosA = cos(ax); val sinA = sin(ax)
        val sub = 4
        var sum = 0.0
        for (y in 0 until outSize) for (x in 0 until outSize) {
            var hits = 0
            for (sy in 0 until sub) {
                val py = -((y - half) + (sy + 0.5) / sub - 0.5)
                for (sx in 0 until sub) {
                    val px = (x - half) + (sx + 0.5) / sub - 0.5
                    val u = px * cosA + py * sinA
                    val v = -px * sinA + py * cosA
                    if ((u * u) / (effA * effA) + (v * v) / (effB * effB) <= 1) hits++
                }
            }
            val v = hits.toDouble() / (sub * sub)
            psf[y * outSize + x] = v.toFloat(); sum += v
        }
        val area = PI * effA * effB
        val captured = if (area > 0) max(0.0, min(1.0, sum / area)) else 1.0
        if (sum > 0) for (i in psf.indices) psf[i] = (psf[i] / sum).toFloat() else psf[half * outSize + half] = 1f
        return psf to captured
    }

    private fun gaussianApproxPsf(r: ResidualRefractiveState, pupilMm: Double, outSize: Int): Pair<FloatArray, Double> {
        val radPerPixel = PI / (180 * r.pixelsPerDegree)
        val radiusM = pupilMm * 0.5e-3
        val sA = max(0.35, ((radiusM * abs(r.residualMeridian1D)) / radPerPixel) * 0.5)
        val sB = max(0.35, ((radiusM * abs(r.residualMeridian2D)) / radPerPixel) * 0.5)
        val psf = FloatArray(outSize * outSize)
        val half = (outSize - 1) / 2
        val ax = r.axisDeg * PI / 180
        val cosA = cos(ax); val sinA = sin(ax)
        var sum = 0.0
        for (y in 0 until outSize) {
            val py = -(y - half).toDouble()
            for (x in 0 until outSize) {
                val px = (x - half).toDouble()
                val u = px * cosA + py * sinA
                val v = -px * sinA + py * cosA
                val value = exp(-0.5 * ((u * u) / (sA * sA) + (v * v) / (sB * sB)))
                psf[y * outSize + x] = value.toFloat(); sum += value
            }
        }
        for (i in psf.indices) psf[i] = (psf[i] / sum).toFloat()
        val hb = half + 0.5
        val captured = max(0.0, min(1.0, erfApprox(hb / (sqrt(2.0) * max(sA, sB))) * erfApprox(hb / (sqrt(2.0) * min(sA, sB)))))
        return psf to captured
    }

    fun analyticalDiffractionMtf(u: Double, pupilMm: Double, wavelengthNm: Double = Chromatic.PHOTOPIC_REFERENCE_WAVELENGTH_NM): Double {
        if (u <= 0) return 1.0
        val cutoff = (pupilMm * 1e-3) / (wavelengthNm * 1e-9) * (PI / 180)
        val ratio = u / cutoff
        if (ratio >= 1) return 0.0
        return (2 / PI) * (acos(ratio) - ratio * sqrt(1 - ratio * ratio))
    }

    private fun mtfProfile(lum: FloatArray, size: Int, ppd: Double): MtfProfile {
        val n = Fft.nextPowerOfTwo(max(128, size * 2))
        val re = DoubleArray(n * n); val im = DoubleArray(n * n)
        val hp = (size - 1) shr 1
        for (y in 0 until size) {
            val ty = (((y - hp) % n) + n) % n
            for (x in 0 until size) {
                val tx = (((x - hp) % n) + n) % n
                re[ty * n + tx] = lum[y * size + x].toDouble()
            }
        }
        Fft.fft2d(re, im, n, n, false)
        val dc = hypot(re[0], im[0]).takeIf { it != 0.0 } ?: 1.0
        val maxBin = n shr 1
        val df = ppd / n
        val nb = maxBin
        val freqs = DoubleArray(nb); val radial = DoubleArray(nb); val radialReal = DoubleArray(nb); val counts = IntArray(nb)
        val hM = DoubleArray(nb); val vM = DoubleArray(nb)
        for (ky in 0 until n) {
            val sy = if (ky <= maxBin) ky else ky - n
            for (kx in 0 until n) {
                val sx = if (kx <= maxBin) kx else kx - n
                val rb = Math.round(hypot(sx.toDouble(), sy.toDouble())).toInt()
                if (rb < nb) {
                    val idx = ky * n + kx
                    radial[rb] += hypot(re[idx], im[idx]) / dc
                    radialReal[rb] += re[idx] / dc
                    counts[rb]++
                }
            }
        }
        var hasRev = false
        var firstNull: Double? = null
        var firstRev: Double? = null
        var c50 = ppd * 0.5; var c10 = ppd * 0.5; var f50 = false; var f10 = false
        for (i in 0 until nb) {
            val f = i * df
            freqs[i] = f
            radial[i] = if (counts[i] > 0) radial[i] / counts[i] else 0.0
            val meanReal = if (counts[i] > 0) radialReal[i] / counts[i] else 0.0
            hM[i] = hypot(re[i], im[i]) / dc
            vM[i] = hypot(re[i * n], im[i * n]) / dc
            if (!f50 && i > 0 && radial[i] < 0.5) { c50 = f; f50 = true }
            if (!f10 && i > 0 && radial[i] < 0.1) { c10 = f; f10 = true }
            val hReal = re[i] / dc; val vReal = re[i * n] / dc
            if (i > 0 && (meanReal < -0.015 || hReal < -0.015 || vReal < -0.015)) { hasRev = true; if (firstRev == null) firstRev = f }
            if (i > 1 && i < nb - 1 && firstNull == null) {
                val hMag = hM[i]; val vMag = vM[i]
                val hPrev = hypot(re[i - 1], im[i - 1]) / dc; val hNext = hypot(re[i + 1], im[i + 1]) / dc
                val vPrev = hypot(re[(i - 1) * n], im[(i - 1) * n]) / dc; val vNext = hypot(re[(i + 1) * n], im[(i + 1) * n]) / dc
                val isH = hMag < 0.045 && ((hMag < hPrev && hNext - hMag > 0.005) || (re[i - 1] > 0.005 && re[i + 1] < -0.005 && abs(im[i]) / dc < 0.04))
                val isV = vMag < 0.045 && ((vMag < vPrev && vNext - vMag > 0.005) || (re[(i - 1) * n] > 0.005 && re[(i + 1) * n] < -0.005 && abs(im[i * n]) / dc < 0.04))
                val nextMean = if (counts[i + 1] > 0) radialReal[i + 1] / counts[i + 1] else 0.0
                val prevMean = if (counts[i - 1] > 0) radialReal[i - 1] / counts[i - 1] else 0.0
                val isR = radial[i] < 0.045 && prevMean > 0.005 && nextMean < -0.005
                if (isH || isV || isR) firstNull = f
            }
        }
        return MtfProfile(freqs, radial, hM, vM, firstNull, firstRev, c50, c10, hasRev)
    }

    private fun feasibility(r: ResidualRefractiveState, mtf: MtfProfile, pupilMm: Double, rel: OpticalModelReliability, truncated: Double): FeasibilityAssessment {
        val blur = r.residualVectors.blurStrengthD
        val lim = ArrayList<String>()
        val note = "Heuristic model index only (not a clinical predictor). Real accommodation amplitude varies by roughly ±1.5–2.0 D around Hofstetter age averages and pupil diameter by ±0.8 mm across individuals."
        if (rel != OpticalModelReliability.RELIABLE) lim += "Optical model reliability is ${rel.id} (${fmt1(truncated * 100)}% PSF energy outside kernel support or phase-sampling limit exceeded)."
        if (blur < 0.18 && r.geometricBlurDiameterArcmin < 2.2) {
            return FeasibilityAssessment(FeasibilityRegime.NEAR_CLEAR, 96,
                "Residual refractive error at this viewing distance is minimal (<0.20 D). Pre-compensation acts as a near-identity filter; no aggressive processing is required.",
                listOf("Near diffraction-limited focus at current distance"), note)
        }
        val nf = mtf.firstNearNullCpd
        if (nf != null && nf < 12) lim += "First complex OTF near-null at ${fmt1(nf)} cpd (spatial information near this frequency cannot be inverted on a 2D screen)"
        else if (mtf.firstPhaseReversalCpd != null && mtf.firstPhaseReversalCpd < 12) lim += "OTF phase rotation >90° starting near ${fmt1(mtf.firstPhaseReversalCpd)} cpd (asymmetric wavefront phase shift)"
        if (pupilMm >= 5.0) lim += "Large pupil (${fmt1(pupilMm)} mm) enlarges blur circle and reduces depth of field — positive polarity / brighter ambient light helps"
        if (hypot(r.residualVectors.j0D, r.residualVectors.j45D) >= 0.5) lim += "Anisotropic astigmatic OTF: directional pre-compensation outperforms isotropic sharpening, but remains sensitive to head tilt"
        if (r.geometricBlurDiameterPx > 14) lim += "Large blur footprint (${fmt1(r.geometricBlurDiameterPx)} px) increases contrast-vs-ringing trade-off"
        val nullPenalty = if (nf != null) max(0.0, (12 - nf) * 5.5) else 0.0
        val score = max(8, min(95, (100 - blur * 24 - nullPenalty).roundToInt()))
        if (blur <= 1.35 && (nf == null || nf >= 5.5)) {
            return FeasibilityAssessment(FeasibilityRegime.FAVORABLE, score,
                "Favorable 2D optical pre-compensation regime (model estimate). Moderate bounded contrast boost can recover mid-frequency text edges while keeping ringing manageable.",
                lim.ifEmpty { listOf("Bounded [0, 1] display radiance limits full high-frequency recovery") }, note)
        }
        if (blur <= 2.35 && (nf == null || nf >= 3.0)) {
            return FeasibilityAssessment(FeasibilityRegime.CHALLENGING, score,
                "Challenging 2D regime. OTF near-nulls enter primary reading frequencies; expect noticeable contrast loss or halo ringing. Combining gentle pre-compensation with magnification or bold text often improves real reading comfort.",
                lim, note)
        }
        return FeasibilityAssessment(FeasibilityRegime.BEYOND_2D_LIMIT, score,
            "Severe residual defocus beyond practical single-layer 2D display inversion limits. Multiple OTF nulls destroy fine letter strokes; magnification, closer viewing distance, or corrective eyewear will strongly outperform optical pre-filtering.",
            lim + "Fundamental 2D display physics limit (non-negative radiance & OTF null collapse)", note)
    }

    /** Port of generatePsf(config, { maxKernelSize, eyeOverride, defocusOffsetD }). */
    fun generate(config: OpticalConfig, maxKernelSize: Int = 65, eyeOverride: EyePrescription? = null, defocusOffsetD: Double = 0.0): PsfResult {
        val pupil = Prescription.resolveEffectivePupilMm(config)
        val residual = Prescription.offsetResidualDefocus(Prescription.computeResidualRefraction(config, eyeOverride), defocusOffsetD, pupil)
        val zso = Zernike.powerVectorsToZernikeUm(residual.residualVectors, pupil)
        val wl = Chromatic.SRGB_PRIMARY_WAVELENGTHS_NM.copyOf()
        val lca = if (config.psfModel == PsfModelType.WAVE_POLYCHROMATIC) DoubleArray(3) { Chromatic.ocularLcaExcessPowerD(wl[it]) } else DoubleArray(3)
        val maxLca = max(abs(lca[0]), max(abs(lca[1]), abs(lca[2])))
        val maxMer = max(abs(residual.residualMeridian1D), abs(residual.residualMeridian2D)) + maxLca
        val radPerPixel = PI / (180 * residual.pixelsPerDegree)
        val worstPx = (pupil * 1e-3 * maxMer) / radPerPixel
        var required = ceil(worstPx * 1.55).toInt() + 11
        if (required % 2 == 0) required += 1
        required = max(15, required)
        var size = min(maxKernelSize, required)
        if (size % 2 == 0) size -= 1

        val channels: Array<FloatArray>
        var capE = doubleArrayOf(1.0, 1.0, 1.0)
        var strehl = 1.0; var grid = 128; var pds = 32.0; var os = 1; var maxStep = 0.0; var nyq = true
        when (config.psfModel) {
            PsfModelType.WAVE_POLYCHROMATIC -> {
                val res = Array(3) { c ->
                    val mD = residual.residualVectors.mD + lca[c]
                    val sv = residual.residualVectors.copy(mD = mD, blurStrengthD = Prescription.hypot3(mD, residual.residualVectors.j0D, residual.residualVectors.j45D))
                    val chMax = max(abs(residual.residualMeridian1D + lca[c]), abs(residual.residualMeridian2D + lca[c]))
                    monochromaticWavePsf(wl[c], pupil, Zernike.powerVectorsToZernikeUm(sv, pupil), config, residual.pixelsPerDegree, size, chMax)
                }
                channels = Array(3) { res[it].psf }
                capE = DoubleArray(3) { res[it].captured }
                for (r in res) { if (r.maxPhaseStep > maxStep) maxStep = r.maxPhaseStep; if (!r.nyquistSafe) nyq = false }
                strehl = res[1].strehl; grid = res[1].gridSize; pds = res[1].pupilDiameterSamples; os = res[1].oversample
            }
            PsfModelType.WAVE_MONOCHROMATIC -> {
                val r = monochromaticWavePsf(Chromatic.PHOTOPIC_REFERENCE_WAVELENGTH_NM, pupil, zso, config, residual.pixelsPerDegree, size, maxMer)
                channels = arrayOf(r.psf, r.psf, r.psf); capE = doubleArrayOf(r.captured, r.captured, r.captured)
                strehl = r.strehl; grid = r.gridSize; pds = r.pupilDiameterSamples; os = r.oversample; maxStep = r.maxPhaseStep; nyq = r.nyquistSafe
            }
            PsfModelType.GEOMETRIC_PILLBOX -> {
                val (p, c) = geometricEllipsePsf(residual, pupil, size)
                channels = arrayOf(p, p, p); capE = doubleArrayOf(c, c, c)
                strehl = min(1.0, p[((size - 1) shr 1) * size + ((size - 1) shr 1)].toDouble())
            }
            PsfModelType.GAUSSIAN_APPROX -> {
                val (p, c) = gaussianApproxPsf(residual, pupil, size)
                channels = arrayOf(p, p, p); capE = doubleArrayOf(c, c, c)
                strehl = min(1.0, p[((size - 1) shr 1) * size + ((size - 1) shr 1)].toDouble())
            }
        }
        val captured = min(capE[0], min(capE[1], capE[2]))
        val truncated = max(0.0, 1 - captured)
        val notes = ArrayList<String>()
        var rel = OpticalModelReliability.RELIABLE
        if (!nyq) {
            rel = OpticalModelReliability.UNRELIABLE
            notes += "Wavefront phase gradient (${fmt2(maxStep)} rad/sample) exceeds Nyquist limit (π rad) or pupil aperture is undersampled."
        }
        if (truncated > 0.15) {
            rel = OpticalModelReliability.UNRELIABLE
            notes += "Severe PSF kernel truncation: ${fmt1(truncated * 100)}% of optical energy fell outside ${size}×$size px support (recommended ≥${required}×$required px). Simulated blur is understated."
        } else if (truncated > 0.05) {
            if (rel == OpticalModelReliability.RELIABLE) rel = OpticalModelReliability.DEGRADED
            notes += "Moderate PSF truncation: ${fmt1(truncated * 100)}% of outer PSF energy cropped at ${size}×$size px (recommended ≥${required}×$required px)."
        }
        if (config.psfModel == PsfModelType.GAUSSIAN_APPROX) notes += "Gaussian approximation omits ocular OTF nulls and phase reversals (educational baseline only)."

        val lum = FloatArray(size * size)
        var lumSum = 0.0
        for (i in lum.indices) {
            val v = Chromatic.LUMA_R * channels[0][i] + Chromatic.LUMA_G * channels[1][i] + Chromatic.LUMA_B * channels[2][i]
            lum[i] = v.toFloat(); lumSum += v
        }
        if (lumSum > 0) for (i in lum.indices) lum[i] = (lum[i] / lumSum).toFloat()
        val mtf = mtfProfile(lum, size, residual.pixelsPerDegree)
        return PsfResult(
            size = size, requiredKernelSize = required, channels = channels, luminancePsf = lum, wavelengthsNm = wl, lcaOffsetsD = lca,
            strehlRatio = strehl, pupilGridSize = grid, pupilDiameterSamples = pds, oversampleFactor = os, maxPhaseStepRad = maxStep,
            nyquistSafe = nyq, capturedEnergyFraction = captured, channelCapturedEnergy = capE, truncatedEnergyFraction = truncated,
            isTruncated = truncated > 0.05, modelReliability = rel, reliabilityNotes = notes, effectivePupilMm = pupil,
            residual = residual, zernikeSecondOrder = zso, mtf = mtf, feasibility = feasibility(residual, mtf, pupil, rel, truncated),
        )
    }
}
