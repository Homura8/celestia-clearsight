import {
  FeasibilityAssessment,
  MtfProfile,
  OpticalConfig,
  OpticalModelReliability,
  PsfResult,
  ResidualRefractiveState,
  ZernikeSecondOrder,
} from './types';
import {
  ocularLcaExcessPowerD,
  PHOTOPIC_REFERENCE_WAVELENGTH_NM,
  SRGB_PRIMARY_WAVELENGTHS_NM,
} from './chromatic';
import { bartenCsf } from './csf';
import { fft2d, fftShift2d, ifftShift2d, nextPowerOfTwo } from './fft';
import { computeResidualRefraction, resolveEffectivePupilMm } from './prescription';
import { evalWavefrontUm, powerVectorsToZernikeUm } from './zernike';

/**
 * Analytical diffraction-limited incoherent MTF for a circular pupil of diameter D (mm)
 * at wavelength lambda (nm) and spatial frequency u (cycles per degree):
 *   cutoff u_c = (D_m / lambda_m) * (pi / 180)  [cycles/deg]
 *   MTF(u) = (2 / pi) * [arccos(u / u_c) - (u / u_c) * sqrt(1 - (u / u_c)^2)]  for u < u_c, else 0.
 */
export function analyticalDiffractionMtf(
  spatialFreqCpd: number,
  pupilDiameterMm: number,
  wavelengthNm: number = PHOTOPIC_REFERENCE_WAVELENGTH_NM
): number {
  if (spatialFreqCpd <= 0) return 1;
  const cutoffCyclesPerRad = (pupilDiameterMm * 1e-3) / (wavelengthNm * 1e-9);
  const cutoffCpd = cutoffCyclesPerRad * (Math.PI / 180);
  const ratio = spatialFreqCpd / cutoffCpd;
  if (ratio >= 1) return 0;
  return (2 / Math.PI) * (Math.acos(ratio) - ratio * Math.sqrt(1 - ratio * ratio));
}

/**
 * Analytical first Airy disk zero angular radius (radians):
 *   theta_1 = 1.2196698912665045 * lambda / D
 */
export function analyticalAiryFirstZeroRad(
  pupilDiameterMm: number,
  wavelengthNm: number = PHOTOPIC_REFERENCE_WAVELENGTH_NM
): number {
  return (1.2196698912665045 * (wavelengthNm * 1e-9)) / (pupilDiameterMm * 1e-3);
}

/**
 * Analytical geometric-optics defocus MTF (Hopkins approximation via J1 Bessel):
 *   MTF_geom(u) = |2 * J1(pi * u_rad * D * |Delta_P|) / (pi * u_rad * D * |Delta_P|)|
 * First zero occurs at pi * u_rad * D * |Delta_P| = 3.83170597...
 *   ==> u_0 (cpd) = (1.21967 / (D_m * |Delta_P|)) * (pi / 180)
 */
export function analyticalGeometricFirstZeroCpd(
  pupilDiameterMm: number,
  defocusD: number
): number | null {
  const absD = Math.abs(defocusD);
  if (absD < 1e-4) return null;
  const blurDiamRad = pupilDiameterMm * 1e-3 * absD;
  const firstZeroCyclesPerRad = 1.2196698912665045 / blurDiamRad;
  return firstZeroCyclesPerRad * (Math.PI / 180);
}

/**
 * Compute exact 1D box-overlap integration weights for a pixel bin centered at `center`
 * with width `oversample` over integer sample centers `i` (representing [i - 0.5, i + 0.5]).
 *
 * Strictly symmetric around `center` for BOTH even and odd oversample factors:
 * e.g., for oversample = 2 and center = half, weights are [0.5, 1.0, 0.5] at [half-1, half, half+1].
 * Forms an exact partition of unity across adjacent output pixels (zero centroid shift, exact energy conservation).
 */
function buildSymmetricBinWeights(
  center: number,
  oversample: number,
  gridSize: number
): Array<{ index: number; weight: number }> {
  const lo = center - oversample * 0.5;
  const hi = center + oversample * 0.5;
  // Restrict to [1, gridSize - 1] so the unpaired index-0 Nyquist bin of an even FFT
  // can never break exact left-right symmetry around half = gridSize / 2.
  const iStart = Math.max(1, Math.floor(lo + 0.5));
  const iEnd = Math.min(gridSize - 1, Math.ceil(hi - 0.5));
  const taps: Array<{ index: number; weight: number }> = [];
  for (let i = iStart; i <= iEnd; i++) {
    const overlap = Math.min(hi, i + 0.5) - Math.max(lo, i - 0.5);
    if (overlap > 1e-12) {
      taps.push({ index: i, weight: overlap });
    }
  }
  return taps;
}

/**
 * Error function approximation (Abramowitz & Stegun 7.1.26, max error < 1.5e-7)
 * used to quantify analytical truncation energy of Gaussian reference PSFs.
 */
function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

interface MonochromaticWaveResult {
  psf: Float32Array;
  strehlRatio: number;
  gridSize: number;
  pupilDiameterSamples: number;
  oversample: number;
  maxPhaseStepRad: number;
  nyquistSafe: boolean;
  capturedEnergyFraction: number;
}

/**
 * Compute monochromatic wave-optics PSF via Fraunhofer diffraction of the generalized pupil function:
 *   P(u, v) = A(u, v) * exp(i * 2*pi * W(u, v) / lambda)
 *   PSF = |FFT{P}|^2
 *
 * Improvements over naive sampling:
 * - Exact symmetric fractional box integration (zero centroid shift for even oversample factors)
 * - Direct numerical measurement of max adjacent-sample wavefront phase step (captures all HOAs)
 * - Exact quantification of optical energy captured inside `outSize x outSize` before renormalization
 */
function computeMonochromaticWavePsf(
  wavelengthNm: number,
  pupilDiameterMm: number,
  secondOrder: ZernikeSecondOrder,
  config: OpticalConfig,
  pixelsPerDegree: number,
  outSize: number,
  maxAbsMeridianD: number
): MonochromaticWaveResult {
  const lambdaM = wavelengthNm * 1e-9;
  const lambdaUm = wavelengthNm * 1e-3;
  const pupilRadiusM = pupilDiameterMm * 0.5e-3;
  const radPerPixel = Math.PI / (180 * pixelsPerDegree);

  const blurDiamPx = (pupilDiameterMm * 1e-3 * maxAbsMeridianD) / radPerPixel;
  // Account for HOA wavefront slope heuristically when sizing initial grid
  const hoaRmsUm = Math.hypot(
    config.hoa.c3m3,
    config.hoa.c3m1,
    config.hoa.c3p1,
    config.hoa.c3p3,
    config.hoa.c40,
    config.hoa.c4m2,
    config.hoa.c4p2
  );
  const hoaExtraPx = ((hoaRmsUm * 1e-6 * 12) / pupilRadiusM) / radPerPixel;
  const estExtentPx = blurDiamPx + hoaExtraPx;

  let oversample = estExtentPx < 14 ? 2 : 1;
  let gridSize = nextPowerOfTwo(
    Math.max(128, Math.ceil((outSize + 8) * oversample), Math.ceil(estExtentPx * oversample * 2.2))
  );

  if (gridSize > 512) {
    oversample = 1;
    gridSize = nextPowerOfTwo(Math.max(128, outSize + 8, Math.ceil(estExtentPx * 2.1)));
    if (gridSize > 512) gridSize = 512;
  }

  const dTheta = radPerPixel / oversample;
  const du = lambdaM / (gridSize * dTheta);
  let pupilRadiusSamples = pupilRadiusM / du;

  while (pupilRadiusSamples > gridSize * 0.45 && oversample < 8) {
    oversample *= 2;
    if (gridSize < 512 && outSize * oversample > gridSize - 4) {
      gridSize = Math.min(512, gridSize * 2);
    }
    const newDTheta = radPerPixel / oversample;
    pupilRadiusSamples = (pupilRadiusM * gridSize * newDTheta) / lambdaM;
  }

  const finalDTheta = radPerPixel / oversample;
  const finalDu = lambdaM / (gridSize * finalDTheta);
  pupilRadiusSamples = pupilRadiusM / finalDu;

  const total = gridSize * gridSize;
  const re = new Float64Array(total);
  const im = new Float64Array(total);
  const diffRe = new Float64Array(total);
  const phaseGrid = new Float64Array(total);
  const insideMask = new Uint8Array(total);

  const half = gridSize / 2;
  const kPhase = (2 * Math.PI) / lambdaUm;
  const scBeta = 0.05; // Stiles-Crawford directional exponent (mm^-2, Applegate & Lakshminarayanan 1993)

  for (let row = 0; row < gridSize; row++) {
    const ySample = row - half;
    const yMath = -ySample;
    const rowOff = row * gridSize;
    for (let col = 0; col < gridSize; col++) {
      const xSample = col - half;
      const rSample = Math.hypot(xSample, ySample);
      const rho = rSample / pupilRadiusSamples;
      if (rho <= 1.0) {
        const idx = rowOff + col;
        const edgeWeight =
          rSample > pupilRadiusSamples - 0.5
            ? Math.max(0, Math.min(1, pupilRadiusSamples + 0.5 - rSample))
            : 1.0;

        let amp = edgeWeight;
        if (config.enableStilesCrawford) {
          const rMm = rho * (pupilDiameterMm * 0.5);
          amp *= Math.pow(10, -0.5 * scBeta * rMm * rMm);
        }

        const theta = Math.atan2(yMath, xSample);
        const wUm = evalWavefrontUm(rho, theta, secondOrder, config.hoa);
        const phase = kPhase * wUm;

        re[idx] = amp * Math.cos(phase);
        im[idx] = amp * Math.sin(phase);
        diffRe[idx] = amp;
        phaseGrid[idx] = phase;
        insideMask[idx] = 1;
      }
    }
  }

  // Measure actual maximum adjacent-sample unwrapped wavefront phase gradient across interior pupil
  // Captures ALL aberration orders (defocus, astigmatism, coma, trefoil, spherical aberration)
  let maxPhaseStepRad = 0;
  for (let row = 1; row < gridSize; row++) {
    const rowOff = row * gridSize;
    const prevOff = (row - 1) * gridSize;
    for (let col = 1; col < gridSize; col++) {
      const idx = rowOff + col;
      if (!insideMask[idx]) continue;
      if (insideMask[idx - 1]) {
        const dp = Math.abs(phaseGrid[idx] - phaseGrid[idx - 1]);
        if (dp > maxPhaseStepRad) maxPhaseStepRad = dp;
      }
      if (insideMask[prevOff + col]) {
        const dp = Math.abs(phaseGrid[idx] - phaseGrid[prevOff + col]);
        if (dp > maxPhaseStepRad) maxPhaseStepRad = dp;
      }
    }
  }

  const pupilDiameterSamples = pupilRadiusSamples * 2;
  const nyquistSafe =
    maxPhaseStepRad < Math.PI &&
    pupilRadiusSamples <= gridSize * 0.49 &&
    pupilDiameterSamples >= 8;

  // Shift pupil center to (0,0), FFT, take squared magnitude, shift DC to center
  const pReShifted = ifftShift2d(re, gridSize, gridSize);
  const pImShifted = ifftShift2d(im, gridSize, gridSize);
  fft2d(pReShifted, pImShifted, gridSize, gridSize, false);

  const rawIntensity = new Float64Array(total);
  let sumAll = 0;
  let peakAberrated = 0;
  for (let i = 0; i < total; i++) {
    const val = pReShifted[i] * pReShifted[i] + pImShifted[i] * pImShifted[i];
    rawIntensity[i] = val;
    sumAll += val;
    if (val > peakAberrated) peakAberrated = val;
  }

  let sumAmp = 0;
  for (let i = 0; i < total; i++) sumAmp += diffRe[i];
  const peakDiffraction = sumAmp * sumAmp;
  const strehlRatio = peakDiffraction > 0 ? Math.min(1, peakAberrated / peakDiffraction) : 1;

  const centered = fftShift2d(rawIntensity, gridSize, gridSize);

  // Exact symmetric pixel-bin integration around exact center (half, half)
  const psf = new Float32Array(outSize * outSize);
  const outHalf = (outSize - 1) / 2;
  const xBins: Array<Array<{ index: number; weight: number }>> = [];
  const yBins: Array<Array<{ index: number; weight: number }>> = [];
  for (let o = 0; o < outSize; o++) {
    const offset = o - outHalf;
    xBins.push(buildSymmetricBinWeights(half + offset * oversample, oversample, gridSize));
    yBins.push(buildSymmetricBinWeights(half + offset * oversample, oversample, gridSize));
  }

  let cropSum = 0;
  for (let oy = 0; oy < outSize; oy++) {
    const yTaps = yBins[oy];
    const outRow = oy * outSize;
    for (let ox = 0; ox < outSize; ox++) {
      const xTaps = xBins[ox];
      let accum = 0;
      for (let yt = 0; yt < yTaps.length; yt++) {
        const rowBase = yTaps[yt].index * gridSize;
        const wy = yTaps[yt].weight;
        for (let xt = 0; xt < xTaps.length; xt++) {
          accum += centered[rowBase + xTaps[xt].index] * wy * xTaps[xt].weight;
        }
      }
      psf[outRow + ox] = accum;
      cropSum += accum;
    }
  }

  // Exact fraction of total wave-optics energy captured inside the cropped support
  const capturedEnergyFraction =
    sumAll > 1e-18 ? Math.max(0, Math.min(1, cropSum / sumAll)) : 1.0;

  const norm = cropSum > 1e-18 ? 1 / cropSum : 1;
  if (cropSum > 1e-18) {
    for (let i = 0; i < psf.length; i++) psf[i] *= norm;
  } else {
    psf[Math.floor(outSize / 2) * outSize + Math.floor(outSize / 2)] = 1;
  }

  return {
    psf,
    strehlRatio,
    gridSize,
    pupilDiameterSamples,
    oversample,
    maxPhaseStepRad,
    nyquistSafe,
    capturedEnergyFraction,
  };
}

/**
 * Supersampled geometric-optics pillbox / astigmatic ellipse PSF (no diffraction or LCA).
 * Properly handles zero-defocus meridian without division-by-zero (unlike PyOLimp PSFSCA).
 */
function computeGeometricEllipsePsf(
  residual: ResidualRefractiveState,
  pupilDiameterMm: number,
  outSize: number
): { psf: Float32Array; capturedEnergyFraction: number } {
  const radPerPixel = Math.PI / (180 * residual.pixelsPerDegree);
  const radiusM = pupilDiameterMm * 0.5e-3;

  const aPx = (radiusM * Math.abs(residual.residualMeridian1D)) / radPerPixel;
  const bPx = (radiusM * Math.abs(residual.residualMeridian2D)) / radPerPixel;

  const psf = new Float32Array(outSize * outSize);
  const half = (outSize - 1) / 2;

  if (aPx < 0.35 && bPx < 0.35) {
    psf[half * outSize + half] = 1;
    return { psf, capturedEnergyFraction: 1.0 };
  }

  const effA = Math.max(0.45, aPx);
  const effB = Math.max(0.45, bPx);
  const axisRad = (residual.axisDeg * Math.PI) / 180;
  const cosA = Math.cos(axisRad);
  const sinA = Math.sin(axisRad);

  const sub = 4;
  let sum = 0;
  for (let y = 0; y < outSize; y++) {
    for (let x = 0; x < outSize; x++) {
      let hits = 0;
      for (let sy = 0; sy < sub; sy++) {
        const py = -((y - half) + (sy + 0.5) / sub - 0.5);
        for (let sx = 0; sx < sub; sx++) {
          const px = (x - half) + (sx + 0.5) / sub - 0.5;
          const u = px * cosA + py * sinA;
          const v = -px * sinA + py * cosA;
          const d2 = (u * u) / (effA * effA) + (v * v) / (effB * effB);
          if (d2 <= 1) hits++;
        }
      }
      const val = hits / (sub * sub);
      psf[y * outSize + x] = val;
      sum += val;
    }
  }

  const analyticArea = Math.PI * effA * effB;
  const capturedEnergyFraction = analyticArea > 0 ? Math.max(0, Math.min(1, sum / analyticArea)) : 1.0;

  if (sum > 0) {
    for (let i = 0; i < psf.length; i++) psf[i] /= sum;
  } else {
    psf[half * outSize + half] = 1;
  }
  return { psf, capturedEnergyFraction };
}

/**
 * Educational comparison model: RMS-matched Gaussian blur approximation.
 * For a uniform disk of radius R, RMS radius is R / sqrt(2), so sigma = R / 2 along each axis.
 * Note: Gaussian OTF is strictly positive everywhere — it fails to capture real ocular
 * MTF zero crossings and phase reversals (spurious resolution)!
 */
function computeGaussianApproxPsf(
  residual: ResidualRefractiveState,
  pupilDiameterMm: number,
  outSize: number
): { psf: Float32Array; capturedEnergyFraction: number } {
  const radPerPixel = Math.PI / (180 * residual.pixelsPerDegree);
  const radiusM = pupilDiameterMm * 0.5e-3;
  const sigmaA = Math.max(0.35, ((radiusM * Math.abs(residual.residualMeridian1D)) / radPerPixel) * 0.5);
  const sigmaB = Math.max(0.35, ((radiusM * Math.abs(residual.residualMeridian2D)) / radPerPixel) * 0.5);

  const psf = new Float32Array(outSize * outSize);
  const half = (outSize - 1) / 2;
  const axisRad = (residual.axisDeg * Math.PI) / 180;
  const cosA = Math.cos(axisRad);
  const sinA = Math.sin(axisRad);

  let sum = 0;
  for (let y = 0; y < outSize; y++) {
    const py = -(y - half);
    for (let x = 0; x < outSize; x++) {
      const px = x - half;
      const u = px * cosA + py * sinA;
      const v = -px * sinA + py * cosA;
      const val = Math.exp(-0.5 * ((u * u) / (sigmaA * sigmaA) + (v * v) / (sigmaB * sigmaB)));
      psf[y * outSize + x] = val;
      sum += val;
    }
  }
  for (let i = 0; i < psf.length; i++) psf[i] /= sum;

  // Approximate captured fraction of continuous 2D Gaussian within [-half-0.5, +half+0.5]^2
  const halfBox = half + 0.5;
  const maxSigma = Math.max(sigmaA, sigmaB);
  const minSigma = Math.min(sigmaA, sigmaB);
  const capturedEnergyFraction = Math.max(
    0,
    Math.min(
      1,
      erfApprox(halfBox / (Math.SQRT2 * maxSigma)) * erfApprox(halfBox / (Math.SQRT2 * minSigma))
    )
  );
  return { psf, capturedEnergyFraction };
}

/**
 * Extract 2D OTF, azimuthal MTF, horizontal/vertical MTF slices, analytical diffraction MTF,
 * Barten CSF detection threshold, and OTF zero-crossing detection from the luminance PSF.
 */
function computeMtfProfile(
  luminancePsf: Float32Array,
  psfSize: number,
  pixelsPerDegree: number,
  pupilDiameterMm: number,
  luminanceCdM2: number
): MtfProfile {
  // Zero-pad PSF to at least 128x128 for smooth high-resolution MTF sampling
  const n = nextPowerOfTwo(Math.max(128, psfSize * 2));
  const re = new Float64Array(n * n);
  const im = new Float64Array(n * n);
  const halfPsf = (psfSize - 1) >> 1;

  // Place PSF with its center at (0, 0) using wrap-around so OTF has zero linear phase shift
  for (let y = 0; y < psfSize; y++) {
    const dy = y - halfPsf;
    const ty = ((dy % n) + n) % n;
    for (let x = 0; x < psfSize; x++) {
      const dx = x - halfPsf;
      const tx = ((dx % n) + n) % n;
      re[ty * n + tx] = luminancePsf[y * psfSize + x];
    }
  }

  fft2d(re, im, n, n, false);

  // DC value should be ~1.0 (sum of normalized PSF)
  const dc = Math.hypot(re[0], im[0]) || 1;
  const maxBin = n >> 1; // Nyquist = pixelsPerDegree / 2 cpd
  const dfCpd = pixelsPerDegree / n;

  const numBins = maxBin;
  const frequenciesCpd = new Float64Array(numBins);
  const radialMtf = new Float64Array(numBins);
  const radialRealOtf = new Float64Array(numBins);
  const radialCounts = new Uint32Array(numBins);
  const horizontalMtf = new Float64Array(numBins);
  const verticalMtf = new Float64Array(numBins);
  const diffractionMtf = new Float64Array(numBins);
  const bartenThresholdModulation = new Float64Array(numBins);

  // Accumulate azimuthally averaged MTF & signed real(OTF)
  for (let ky = 0; ky < n; ky++) {
    const sy = ky <= maxBin ? ky : ky - n;
    for (let kx = 0; kx < n; kx++) {
      const sx = kx <= maxBin ? kx : kx - n;
      const rBin = Math.round(Math.hypot(sx, sy));
      if (rBin < numBins) {
        const idx = ky * n + kx;
        const mag = Math.hypot(re[idx], im[idx]) / dc;
        radialMtf[rBin] += mag;
        radialRealOtf[rBin] += re[idx] / dc;
        radialCounts[rBin]++;
      }
    }
  }

  let hasPhaseReversal = false;
  let firstNearNullCpd: number | null = null;
  let firstPhaseReversalCpd: number | null = null;
  let cutoff50Cpd = pixelsPerDegree * 0.5;
  let cutoff10Cpd = pixelsPerDegree * 0.5;
  let found50 = false;
  let found10 = false;

  for (let i = 0; i < numBins; i++) {
    const freq = i * dfCpd;
    frequenciesCpd[i] = freq;
    radialMtf[i] = radialCounts[i] > 0 ? radialMtf[i] / radialCounts[i] : 0;
    const meanReal = radialCounts[i] > 0 ? radialRealOtf[i] / radialCounts[i] : 0;

    horizontalMtf[i] = Math.hypot(re[i], im[i]) / dc;
    verticalMtf[i] = Math.hypot(re[i * n], im[i * n]) / dc;
    diffractionMtf[i] = analyticalDiffractionMtf(freq, pupilDiameterMm);

    const csf = bartenCsf(freq, luminanceCdM2);
    bartenThresholdModulation[i] = csf > 1e-4 ? Math.min(1, 1 / csf) : 1;

    if (!found50 && i > 0 && radialMtf[i] < 0.5) {
      cutoff50Cpd = freq;
      found50 = true;
    }
    if (!found10 && i > 0 && radialMtf[i] < 0.1) {
      cutoff10Cpd = freq;
      found10 = true;
    }

    // 1. Distinguish phase reversal (Re(OTF) < -0.015: spurious contrast flip or >90 deg phase rotation)
    const hReal = re[i] / dc;
    const vReal = re[i * n] / dc;
    if (i > 0 && (meanReal < -0.015 || hReal < -0.015 || vReal < -0.015)) {
      hasPhaseReversal = true;
      if (firstPhaseReversalCpd === null) {
        firstPhaseReversalCpd = freq;
      }
    }

    // 2. True complex OTF near-null: |OTF| drops below 0.045 AND either real(OTF) crosses zero
    // with small imaginary part OR |OTF| forms a genuine sidelobe trough (rebounds on next bin).
    // Never falsely triggers on strictly positive monotonic Gaussian decay.
    if (i > 1 && i < numBins - 1 && firstNearNullCpd === null) {
      const hMag = horizontalMtf[i];
      const vMag = verticalMtf[i];
      const hPrev = Math.hypot(re[i - 1], im[i - 1]) / dc;
      const hNext = Math.hypot(re[i + 1], im[i + 1]) / dc;
      const vPrev = Math.hypot(re[(i - 1) * n], im[(i - 1) * n]) / dc;
      const vNext = Math.hypot(re[(i + 1) * n], im[(i + 1) * n]) / dc;

      const isHNull =
        hMag < 0.045 &&
        ((hMag < hPrev && hNext - hMag > 0.005) ||
          (re[i - 1] > 0.005 && re[i + 1] < -0.005 && Math.abs(im[i]) / dc < 0.04));
      const isVNull =
        vMag < 0.045 &&
        ((vMag < vPrev && vNext - vMag > 0.005) ||
          (re[(i - 1) * n] > 0.005 && re[(i + 1) * n] < -0.005 && Math.abs(im[i * n]) / dc < 0.04));
      const nextMeanReal = radialCounts[i + 1] > 0 ? radialRealOtf[i + 1] / radialCounts[i + 1] : 0;
      const prevMeanReal = radialCounts[i - 1] > 0 ? radialRealOtf[i - 1] / radialCounts[i - 1] : 0;
      const isRadialNull =
        radialMtf[i] < 0.045 && prevMeanReal > 0.005 && nextMeanReal < -0.005;

      if (isHNull || isVNull || isRadialNull) {
        firstNearNullCpd = freq;
      }
    }
  }

  return {
    frequenciesCpd,
    radialMtf,
    horizontalMtf,
    verticalMtf,
    diffractionMtf,
    bartenThresholdModulation,
    firstNearNullCpd,
    firstPhaseReversalCpd,
    firstZeroCrossingCpd: firstNearNullCpd,
    cutoff50Cpd,
    cutoff10Cpd,
    hasPhaseReversal,
  };
}

/**
 * Honest, physics-grounded heuristic assessment of 2D pre-compensation feasibility
 * on an ordinary display (bounded [0, 1] radiance, no angular/phase control).
 * Explicitly reports model reliability & population uncertainty rather than clinical efficacy.
 */
function assessPrecompensationFeasibility(
  residual: ResidualRefractiveState,
  mtf: MtfProfile,
  effectivePupilMm: number,
  modelReliability: OpticalModelReliability,
  truncatedEnergyFraction: number
): FeasibilityAssessment {
  const blurStrength = residual.residualVectors.blurStrengthD;
  const blurArcmin = residual.geometricBlurDiameterArcmin;
  const keyLimiters: string[] = [];
  const uncertaintyNote =
    'Heuristic model index only (not a clinical predictor). Real accommodation amplitude varies by roughly ±1.5–2.0 D around Hofstetter age averages and pupil diameter by ±0.8 mm across individuals.';

  if (modelReliability !== 'reliable') {
    keyLimiters.push(
      `Optical model reliability is ${modelReliability} (${(truncatedEnergyFraction * 100).toFixed(1)}% PSF energy outside kernel support or phase-sampling limit exceeded).`
    );
  }

  if (blurStrength < 0.18 && blurArcmin < 2.2) {
    return {
      regime: 'near-clear',
      score: 96,
      summary:
        'Residual refractive error at this viewing distance is minimal (<0.20 D). Pre-compensation acts as a near-identity filter; no aggressive processing is required.',
      keyLimiters: ['Near diffraction-limited focus at current distance'],
      uncertaintyNote,
    };
  }

  const nullFreq = mtf.firstNearNullCpd;
  if (nullFreq !== null && nullFreq < 12) {
    keyLimiters.push(
      `First complex OTF near-null at ${nullFreq.toFixed(1)} cpd (spatial information near this frequency cannot be inverted on a 2D screen)`
    );
  } else if (mtf.firstPhaseReversalCpd !== null && mtf.firstPhaseReversalCpd < 12) {
    keyLimiters.push(
      `OTF phase rotation >90° starting near ${mtf.firstPhaseReversalCpd.toFixed(1)} cpd (asymmetric wavefront phase shift)`
    );
  }
  if (effectivePupilMm >= 5.0) {
    keyLimiters.push(
      `Large pupil (${effectivePupilMm.toFixed(1)} mm) enlarges blur circle and reduces depth of field — positive polarity / brighter ambient light helps`
    );
  }
  if (Math.hypot(residual.residualVectors.j0D, residual.residualVectors.j45D) >= 0.5) {
    keyLimiters.push(
      'Anisotropic astigmatic OTF: directional pre-compensation outperforms isotropic sharpening, but remains sensitive to head tilt'
    );
  }
  if (residual.geometricBlurDiameterPx > 14) {
    keyLimiters.push(
      `Large blur footprint (${residual.geometricBlurDiameterPx.toFixed(1)} px) increases contrast-vs-ringing trade-off`
    );
  }

  const nullPenalty = nullFreq !== null ? Math.max(0, (12 - nullFreq) * 5.5) : 0;
  const blurPenalty = blurStrength * 24;
  const score = Math.max(8, Math.min(95, Math.round(100 - blurPenalty - nullPenalty)));

  if (blurStrength <= 1.35 && (nullFreq === null || nullFreq >= 5.5)) {
    return {
      regime: 'favorable',
      score,
      summary:
        'Favorable 2D optical pre-compensation regime (model estimate). Moderate bounded contrast boost can recover mid-frequency text edges while keeping ringing manageable.',
      keyLimiters: keyLimiters.length
        ? keyLimiters
        : ['Bounded [0, 1] display radiance limits full high-frequency recovery'],
      uncertaintyNote,
    };
  }

  if (blurStrength <= 2.35 && (nullFreq === null || nullFreq >= 3.0)) {
    return {
      regime: 'challenging',
      score,
      summary:
        'Challenging 2D regime. OTF near-nulls enter primary reading frequencies; expect noticeable contrast loss or halo ringing. Combining gentle pre-compensation with magnification or bold text often improves real reading comfort.',
      keyLimiters,
      uncertaintyNote,
    };
  }

  return {
    regime: 'beyond-2d-limit',
    score,
    summary:
      'Severe residual defocus beyond practical single-layer 2D display inversion limits. Multiple OTF nulls destroy fine letter strokes; magnification, closer viewing distance, or corrective eyewear will strongly outperform optical pre-filtering.',
    keyLimiters: [
      ...keyLimiters,
      'Fundamental 2D display physics limit (non-negative radiance & OTF null collapse)',
    ],
    uncertaintyNote,
  };
}

/**
 * Generate the full optical PSF bundle (R, G, B + luminance PSFs, OTF/MTF, Strehl, truncation & reliability)
 * for a given OpticalConfig (and optional eye override, e.g., to simulate fellow eye OS).
 */
/**
 * Shift a residual refractive state by a pure spherical defocus offset (diopters, + = more myopic),
 * keeping astigmatism, accommodation and display geometry fixed. Used to build defocus-uncertainty
 * PSF ensembles for robust pre-compensation (accommodation microfluctuation, distance drift and
 * prescription error are all approximately pure spherical defocus perturbations).
 */
export function offsetResidualDefocus(
  residual: ResidualRefractiveState,
  defocusOffsetD: number,
  pupilMm: number
): ResidualRefractiveState {
  if (!defocusOffsetD) return residual;
  const m1 = residual.residualMeridian1D + defocusOffsetD;
  const m2 = residual.residualMeridian2D + defocusOffsetD;
  const mD = residual.residualVectors.mD + defocusOffsetD;
  const radToArcmin = (180 / Math.PI) * 60;
  const b1 = pupilMm * 1e-3 * Math.abs(m1) * radToArcmin;
  const b2 = pupilMm * 1e-3 * Math.abs(m2) * radToArcmin;
  const major = Math.max(b1, b2);
  return {
    ...residual,
    residualMeridian1D: m1,
    residualMeridian2D: m2,
    residualVectors: {
      ...residual.residualVectors,
      mD,
      blurStrengthD: Math.hypot(mD, residual.residualVectors.j0D, residual.residualVectors.j45D),
    },
    geometricBlurDiameterArcmin: major,
    geometricBlurMinorArcmin: Math.min(b1, b2),
    geometricBlurDiameterPx: major / residual.arcminPerPixel,
  };
}

export function generatePsf(
  config: OpticalConfig,
  options?: { maxKernelSize?: number; eyeOverride?: OpticalConfig['eye']; defocusOffsetD?: number }
): PsfResult {
  const residual = offsetResidualDefocus(
    computeResidualRefraction(config, options?.eyeOverride),
    options?.defocusOffsetD ?? 0,
    resolveEffectivePupilMm(config)
  );
  const effectivePupilMm = resolveEffectivePupilMm(config);
  const zernikeSecondOrder = powerVectorsToZernikeUm(residual.residualVectors, effectivePupilMm);

  const wavelengthsNm: [number, number, number] = [...SRGB_PRIMARY_WAVELENGTHS_NM];
  const lcaOffsetsD: [number, number, number] =
    config.psfModel === 'wave-polychromatic'
      ? [
          ocularLcaExcessPowerD(wavelengthsNm[0]),
          ocularLcaExcessPowerD(wavelengthsNm[1]),
          ocularLcaExcessPowerD(wavelengthsNm[2]),
        ]
      : [0, 0, 0];

  const maxLcaAbs = Math.max(
    Math.abs(lcaOffsetsD[0]),
    Math.abs(lcaOffsetsD[1]),
    Math.abs(lcaOffsetsD[2])
  );
  const maxAbsMeridianD =
    Math.max(Math.abs(residual.residualMeridian1D), Math.abs(residual.residualMeridian2D)) +
    maxLcaAbs;

  const radPerPixel = Math.PI / (180 * residual.pixelsPerDegree);
  const worstBlurDiamPx = (effectivePupilMm * 1e-3 * maxAbsMeridianD) / radPerPixel;
  const maxKernelCap = options?.maxKernelSize ?? 65;

  let requiredKernelSize = Math.ceil(worstBlurDiamPx * 1.55) + 11;
  if (requiredKernelSize % 2 === 0) requiredKernelSize += 1;
  requiredKernelSize = Math.max(15, requiredKernelSize);

  let size = Math.min(maxKernelCap, requiredKernelSize);
  if (size % 2 === 0) size -= 1;

  let channels: [Float32Array, Float32Array, Float32Array];
  let channelCapturedEnergy: [number, number, number] = [1, 1, 1];
  let strehlRatio = 1.0;
  let pupilGridSize = 128;
  let pupilDiameterSamples = 32;
  let oversampleFactor = 1;
  let maxPhaseStepRad = 0;
  let nyquistSafe = true;

  if (config.psfModel === 'wave-polychromatic') {
    const channelPsfs: Float32Array[] = [];
    const capEnergies: number[] = [];
    for (let c = 0; c < 3; c++) {
      const shiftedVectors = {
        ...residual.residualVectors,
        mD: residual.residualVectors.mD + lcaOffsetsD[c],
        blurStrengthD: Math.hypot(
          residual.residualVectors.mD + lcaOffsetsD[c],
          residual.residualVectors.j0D,
          residual.residualVectors.j45D
        ),
      };
      const chZernike = powerVectorsToZernikeUm(shiftedVectors, effectivePupilMm);
      const chMaxD = Math.max(
        Math.abs(residual.residualMeridian1D + lcaOffsetsD[c]),
        Math.abs(residual.residualMeridian2D + lcaOffsetsD[c])
      );
      const res = computeMonochromaticWavePsf(
        wavelengthsNm[c],
        effectivePupilMm,
        chZernike,
        config,
        residual.pixelsPerDegree,
        size,
        chMaxD
      );
      channelPsfs.push(res.psf);
      capEnergies.push(res.capturedEnergyFraction);
      if (res.maxPhaseStepRad > maxPhaseStepRad) maxPhaseStepRad = res.maxPhaseStepRad;
      if (c === 1) {
        strehlRatio = res.strehlRatio;
        pupilGridSize = res.gridSize;
        pupilDiameterSamples = res.pupilDiameterSamples;
        oversampleFactor = res.oversample;
      }
      if (!res.nyquistSafe) nyquistSafe = false;
    }
    channels = [channelPsfs[0], channelPsfs[1], channelPsfs[2]];
    channelCapturedEnergy = [capEnergies[0], capEnergies[1], capEnergies[2]];
  } else if (config.psfModel === 'wave-monochromatic') {
    const res = computeMonochromaticWavePsf(
      PHOTOPIC_REFERENCE_WAVELENGTH_NM,
      effectivePupilMm,
      zernikeSecondOrder,
      config,
      residual.pixelsPerDegree,
      size,
      maxAbsMeridianD
    );
    channels = [res.psf, res.psf, res.psf];
    channelCapturedEnergy = [
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
    ];
    strehlRatio = res.strehlRatio;
    pupilGridSize = res.gridSize;
    pupilDiameterSamples = res.pupilDiameterSamples;
    oversampleFactor = res.oversample;
    maxPhaseStepRad = res.maxPhaseStepRad;
    nyquistSafe = res.nyquistSafe;
  } else if (config.psfModel === 'geometric-pillbox') {
    const res = computeGeometricEllipsePsf(residual, effectivePupilMm, size);
    channels = [res.psf, res.psf, res.psf];
    channelCapturedEnergy = [
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
    ];
    const center = res.psf[((size - 1) >> 1) * size + ((size - 1) >> 1)];
    strehlRatio = Math.min(1, center);
  } else {
    const res = computeGaussianApproxPsf(residual, effectivePupilMm, size);
    channels = [res.psf, res.psf, res.psf];
    channelCapturedEnergy = [
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
      res.capturedEnergyFraction,
    ];
    const center = res.psf[((size - 1) >> 1) * size + ((size - 1) >> 1)];
    strehlRatio = Math.min(1, center);
  }

  const capturedEnergyFraction = Math.min(
    channelCapturedEnergy[0],
    channelCapturedEnergy[1],
    channelCapturedEnergy[2]
  );
  const truncatedEnergyFraction = Math.max(0, 1 - capturedEnergyFraction);
  const isTruncated = truncatedEnergyFraction > 0.05;

  const reliabilityNotes: string[] = [];
  let modelReliability: OpticalModelReliability = 'reliable';
  if (!nyquistSafe) {
    modelReliability = 'unreliable';
    reliabilityNotes.push(
      `Wavefront phase gradient (${maxPhaseStepRad.toFixed(2)} rad/sample) exceeds Nyquist limit (π rad) or pupil aperture is undersampled.`
    );
  }
  if (truncatedEnergyFraction > 0.15) {
    modelReliability = 'unreliable';
    reliabilityNotes.push(
      `Severe PSF kernel truncation: ${(truncatedEnergyFraction * 100).toFixed(1)}% of optical energy fell outside ${size}×${size} px support (recommended ≥${requiredKernelSize}×${requiredKernelSize} px). Simulated blur is understated.`
    );
  } else if (truncatedEnergyFraction > 0.05) {
    if (modelReliability === 'reliable') modelReliability = 'degraded';
    reliabilityNotes.push(
      `Moderate PSF truncation: ${(truncatedEnergyFraction * 100).toFixed(1)}% of outer PSF energy cropped at ${size}×${size} px (recommended ≥${requiredKernelSize}×${requiredKernelSize} px).`
    );
  }
  if (config.psfModel === 'gaussian-approx') {
    reliabilityNotes.push(
      'Gaussian approximation omits ocular OTF nulls and phase reversals (educational baseline only).'
    );
  }

  // Photopic luminance PSF (weighted sum of RGB PSFs)
  const luminancePsf = new Float32Array(size * size);
  let lumSum = 0;
  for (let i = 0; i < luminancePsf.length; i++) {
    const v = 0.2126 * channels[0][i] + 0.7152 * channels[1][i] + 0.0722 * channels[2][i];
    luminancePsf[i] = v;
    lumSum += v;
  }
  if (lumSum > 0) {
    for (let i = 0; i < luminancePsf.length; i++) luminancePsf[i] /= lumSum;
  }

  const mtf = computeMtfProfile(
    luminancePsf,
    size,
    residual.pixelsPerDegree,
    effectivePupilMm,
    config.displayLuminanceCdM2
  );
  const feasibility = assessPrecompensationFeasibility(
    residual,
    mtf,
    effectivePupilMm,
    modelReliability,
    truncatedEnergyFraction
  );

  return {
    size,
    requiredKernelSize,
    channels,
    luminancePsf,
    wavelengthsNm,
    lcaOffsetsD,
    strehlRatio,
    pupilGridSize,
    pupilDiameterSamples,
    oversampleFactor,
    maxPhaseStepRad,
    nyquistSafe,
    capturedEnergyFraction,
    channelCapturedEnergy,
    truncatedEnergyFraction,
    isTruncated,
    modelReliability,
    reliabilityNotes,
    effectivePupilMm,
    residual,
    zernikeSecondOrder,
    mtf,
    feasibility,
  };
}
