import {
  FeasibilityAssessment,
  MtfProfile,
  OpticalConfig,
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
 * Compute monochromatic wave-optics PSF via Fraunhofer diffraction of the generalized pupil function:
 *   P(u, v) = A(u, v) * exp(i * 2*pi * W(u, v) / lambda)
 *   PSF = |FFT{P}|^2
 *
 * Uses automatic pupil grid sizing and optional oversampling to guarantee Nyquist phase sampling
 * (max phase step < pi across pupil) and exact angular pixel pitch (1 / PPD deg per output pixel).
 */
function computeMonochromaticWavePsf(
  wavelengthNm: number,
  pupilDiameterMm: number,
  secondOrder: ZernikeSecondOrder,
  config: OpticalConfig,
  pixelsPerDegree: number,
  outSize: number,
  maxAbsMeridianD: number
): { psf: Float32Array; strehlRatio: number; gridSize: number; oversample: number; nyquistSafe: boolean } {
  const lambdaM = wavelengthNm * 1e-9;
  const lambdaUm = wavelengthNm * 1e-3;
  const pupilRadiusM = pupilDiameterMm * 0.5e-3;
  const radPerPixel = Math.PI / (180 * pixelsPerDegree);

  // Choose oversampling factor s so both pupil diameter (>= 24 samples) and blur diameter fit cleanly
  // Pupil diameter in samples = (D * N * (radPerPixel / s)) / lambdaM
  // Nyquist requires: N > blurDiamRad / (radPerPixel / s) = blurDiamPx * s
  const blurDiamPx = (pupilDiameterMm * 1e-3 * maxAbsMeridianD) / radPerPixel;

  // Start with s = 2 for sub-pixel accuracy unless blur is very large
  let oversample = blurDiamPx < 14 ? 2 : 1;
  let gridSize = nextPowerOfTwo(Math.max(128, Math.ceil((outSize + 8) * oversample), Math.ceil(blurDiamPx * oversample * 2.2)));

  // Cap grid size at 512 for interactive responsiveness while adjusting oversampling to keep Nyquist safe
  if (gridSize > 512) {
    oversample = 1;
    gridSize = nextPowerOfTwo(Math.max(128, outSize + 8, Math.ceil(blurDiamPx * 2.1)));
    if (gridSize > 512) gridSize = 512;
  }

  const dTheta = radPerPixel / oversample; // radians per internal PSF sample
  const du = lambdaM / (gridSize * dTheta); // meters per pupil sample
  let pupilRadiusSamples = pupilRadiusM / du;

  // If pupil fits outside grid (> 46% of grid), reduce gridSize? Actually pupilRadiusSamples scales linearly with gridSize!
  // Check: pupilRadiusSamples = R * N * dTheta / lambdaM.
  // If pupilRadiusSamples > gridSize * 0.45, then dTheta > 0.9 * lambdaM / D (undersampled Airy disk); increase oversample!
  while (pupilRadiusSamples > gridSize * 0.45 && oversample < 8) {
    oversample *= 2;
    const newDTheta = radPerPixel / oversample;
    pupilRadiusSamples = (pupilRadiusM * gridSize * newDTheta) / lambdaM;
  }

  const finalDTheta = radPerPixel / oversample;
  const finalDu = lambdaM / (gridSize * finalDTheta);
  pupilRadiusSamples = pupilRadiusM / finalDu;

  // Check Nyquist phase gradient at pupil edge: max |dphi/du| * du < pi
  const maxPhaseStepRad = ((2 * Math.PI) / lambdaM) * pupilRadiusM * maxAbsMeridianD * finalDu;
  const nyquistSafe = maxPhaseStepRad < Math.PI && pupilRadiusSamples <= gridSize * 0.49;

  const total = gridSize * gridSize;
  const re = new Float64Array(total);
  const im = new Float64Array(total);
  const diffRe = new Float64Array(total);
  const diffIm = new Float64Array(total);

  const half = gridSize / 2;
  const kPhase = (2 * Math.PI) / lambdaUm;
  const scBeta = 0.05; // Stiles-Crawford directional exponent (mm^-2, Applegate & Lakshminarayanan 1993)

  // Sample generalized pupil function on centered grid
  for (let row = 0; row < gridSize; row++) {
    // Screen downward y -> math upward y = -(row - half)
    const ySample = row - half;
    const yMath = -ySample;
    const rowOff = row * gridSize;
    for (let col = 0; col < gridSize; col++) {
      const xSample = col - half;
      const rSample = Math.hypot(xSample, ySample);
      const rho = rSample / pupilRadiusSamples;
      if (rho <= 1.0) {
        // Soft anti-aliased edge over 1 pupil sample to reduce jagged aperture discretization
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

        re[rowOff + col] = amp * Math.cos(phase);
        im[rowOff + col] = amp * Math.sin(phase);
        diffRe[rowOff + col] = amp;
      }
    }
  }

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

  // Diffraction-limited peak for exact Strehl ratio (at DC = index 0 of unshifted FFT!)
  // Because diffRe >= 0 and diffIm == 0, peak of |FFT(diffRe)|^2 is literally (sum(diffRe))^2!
  let sumAmp = 0;
  for (let i = 0; i < total; i++) sumAmp += diffRe[i];
  const peakDiffraction = sumAmp * sumAmp;
  const strehlRatio = peakDiffraction > 0 ? Math.min(1, peakAberrated / peakDiffraction) : 1;

  // Center intensity map
  const centered = fftShift2d(rawIntensity, gridSize, gridSize);

  // Downsample/integrate over oversample x oversample pixel pitch around center to outSize x outSize
  const psf = new Float32Array(outSize * outSize);
  const outHalf = (outSize - 1) / 2;
  let cropSum = 0;

  for (let oy = 0; oy < outSize; oy++) {
    const dyPx = oy - outHalf;
    const centerY = half + dyPx * oversample;
    for (let ox = 0; ox < outSize; ox++) {
      const dxPx = ox - outHalf;
      const centerX = half + dxPx * oversample;

      let accum = 0;
      const halfSpan = (oversample - 1) * 0.5;
      for (let sy = 0; sy < oversample; sy++) {
        const iy = Math.round(centerY + (sy - halfSpan));
        if (iy < 0 || iy >= gridSize) continue;
        for (let sx = 0; sx < oversample; sx++) {
          const ix = Math.round(centerX + (sx - halfSpan));
          if (ix < 0 || ix >= gridSize) continue;
          accum += centered[iy * gridSize + ix];
        }
      }
      psf[oy * outSize + ox] = accum;
      cropSum += accum;
    }
  }

  // Normalize strictly to unit energy
  const norm = cropSum > 1e-18 ? 1 / cropSum : 1;
  if (cropSum > 1e-18) {
    for (let i = 0; i < psf.length; i++) psf[i] *= norm;
  } else {
    psf[Math.floor(outSize / 2) * outSize + Math.floor(outSize / 2)] = 1;
  }

  void sumAll;
  void diffIm;

  return { psf, strehlRatio, gridSize, oversample, nyquistSafe };
}

/**
 * Supersampled geometric-optics pillbox / astigmatic ellipse PSF (no diffraction or LCA).
 * Properly handles zero-defocus meridian without division-by-zero (unlike PyOLimp PSFSCA).
 */
function computeGeometricEllipsePsf(
  residual: ResidualRefractiveState,
  pupilDiameterMm: number,
  outSize: number
): Float32Array {
  const radPerPixel = Math.PI / (180 * residual.pixelsPerDegree);
  const radiusM = pupilDiameterMm * 0.5e-3;

  // Semi-axes in pixels along axis (meridian 1) and axis + 90 deg (meridian 2)
  // Wait: meridian 1 (along axis) blurs rays ALONG meridian 1, i.e., along axis!
  const aPx = (radiusM * Math.abs(residual.residualMeridian1D)) / radPerPixel;
  const bPx = (radiusM * Math.abs(residual.residualMeridian2D)) / radPerPixel;

  const psf = new Float32Array(outSize * outSize);
  const half = (outSize - 1) / 2;

  // Handle near-zero blur gracefully (delta kernel)
  if (aPx < 0.35 && bPx < 0.35) {
    psf[half * outSize + half] = 1;
    return psf;
  }

  const effA = Math.max(0.45, aPx);
  const effB = Math.max(0.45, bPx);
  const axisRad = (residual.axisDeg * Math.PI) / 180;
  const cosA = Math.cos(axisRad);
  const sinA = Math.sin(axisRad);

  // 4x4 subpixel supersampling for smooth anti-aliased ellipse
  const sub = 4;
  let sum = 0;
  for (let y = 0; y < outSize; y++) {
    for (let x = 0; x < outSize; x++) {
      let hits = 0;
      for (let sy = 0; sy < sub; sy++) {
        // Screen downward y -> math upward y
        const py = -((y - half) + (sy + 0.5) / sub - 0.5);
        for (let sx = 0; sx < sub; sx++) {
          const px = (x - half) + (sx + 0.5) / sub - 0.5;
          // Rotate into principal meridian frame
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

  if (sum > 0) {
    for (let i = 0; i < psf.length; i++) psf[i] /= sum;
  } else {
    psf[half * outSize + half] = 1;
  }
  return psf;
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
): Float32Array {
  const radPerPixel = Math.PI / (180 * residual.pixelsPerDegree);
  const radiusM = pupilDiameterMm * 0.5e-3;
  // Standard deviation matched to second moment of uniform blur ellipse (sigma = semiAxis / 2)
  const sigmaA = Math.max(0.35, (radiusM * Math.abs(residual.residualMeridian1D)) / radPerPixel * 0.5);
  const sigmaB = Math.max(0.35, (radiusM * Math.abs(residual.residualMeridian2D)) / radPerPixel * 0.5);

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
  return psf;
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
  let firstZeroCrossingCpd: number | null = null;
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

    // Detect OTF zero crossing / phase reversal (real(OTF) crosses from + to - along radial or principal axis)
    const hReal = re[i] / dc;
    const vReal = re[i * n] / dc;
    if (i > 0 && (meanReal < -0.015 || hReal < -0.015 || vReal < -0.015)) {
      hasPhaseReversal = true;
      if (firstZeroCrossingCpd === null) {
        firstZeroCrossingCpd = freq;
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
    firstZeroCrossingCpd,
    cutoff50Cpd,
    cutoff10Cpd,
    hasPhaseReversal,
  };
}

/**
 * Honest, physics-grounded assessment of how well 2D optical pre-compensation can help
 * on an ordinary display (bounded [0, 1] radiance, no angular/phase control).
 */
function assessPrecompensationFeasibility(
  residual: ResidualRefractiveState,
  mtf: MtfProfile,
  effectivePupilMm: number
): FeasibilityAssessment {
  const blurStrength = residual.residualVectors.blurStrengthD;
  const blurArcmin = residual.geometricBlurDiameterArcmin;
  const keyLimiters: string[] = [];

  if (blurStrength < 0.18 && blurArcmin < 2.2) {
    return {
      regime: 'near-clear',
      score: 96,
      summary:
        'Residual refractive error at this viewing distance is minimal (<0.20 D). Pre-compensation acts as a near-identity filter; no aggressive processing is required.',
      keyLimiters: ['Near diffraction-limited focus at current distance'],
    };
  }

  if (mtf.firstZeroCrossingCpd !== null && mtf.firstZeroCrossingCpd < 12) {
    keyLimiters.push(
      `First OTF null at ${mtf.firstZeroCrossingCpd.toFixed(1)} cpd (spatial information near this frequency cannot be inverted on a 2D screen)`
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

  // Score based on blur strength and OTF null frequency relative to typical reading band (3-12 cpd)
  const nullPenalty =
    mtf.firstZeroCrossingCpd !== null
      ? Math.max(0, (12 - mtf.firstZeroCrossingCpd) * 5.5)
      : 0;
  const blurPenalty = blurStrength * 24;
  const score = Math.max(8, Math.min(95, Math.round(100 - blurPenalty - nullPenalty)));

  if (blurStrength <= 1.35 && (mtf.firstZeroCrossingCpd === null || mtf.firstZeroCrossingCpd >= 5.5)) {
    return {
      regime: 'favorable',
      score,
      summary:
        'Favorable 2D optical pre-compensation regime. Moderate bounded contrast boost can noticeably recover mid-frequency text edges while keeping ringing manageable.',
      keyLimiters: keyLimiters.length
        ? keyLimiters
        : ['Bounded [0, 1] display radiance limits full high-frequency recovery'],
    };
  }

  if (blurStrength <= 2.35 && (mtf.firstZeroCrossingCpd === null || mtf.firstZeroCrossingCpd >= 3.0)) {
    return {
      regime: 'challenging',
      score,
      summary:
        'Challenging 2D regime. OTF nulls enter primary reading frequencies; expect noticeable contrast loss or halo ringing. Combining gentle pre-compensation with magnification or bold text often improves real reading comfort.',
      keyLimiters,
    };
  }

  return {
    regime: 'beyond-2d-limit',
    score,
    summary:
      'Severe residual defocus beyond practical single-layer 2D display inversion limits. Multiple OTF zero crossings destroy fine letter strokes; magnification, closer viewing distance, or corrective eyewear will strongly outperform optical pre-filtering.',
    keyLimiters: [
      ...keyLimiters,
      'Fundamental 2D display physics limit (non-negative radiance & OTF null collapse)',
    ],
  };
}

/**
 * Generate the full optical PSF bundle (R, G, B + luminance PSFs, OTF/MTF, Strehl, feasibility)
 * for a given OpticalConfig (and optional eye override, e.g., to simulate fellow eye OS).
 */
export function generatePsf(
  config: OpticalConfig,
  options?: { maxKernelSize?: number; eyeOverride?: OpticalConfig['eye'] }
): PsfResult {
  const residual = computeResidualRefraction(config, options?.eyeOverride);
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

  // Worst-case effective meridian defocus including LCA (for kernel support sizing)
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

  // Choose odd kernel size large enough to hold full blur disk + diffraction fringes
  let size = Math.ceil(worstBlurDiamPx * 1.55) + 11;
  if (size % 2 === 0) size += 1;
  size = Math.max(15, Math.min(maxKernelCap, size));
  if (size % 2 === 0) size -= 1;

  let channels: [Float32Array, Float32Array, Float32Array];
  let strehlRatio = 1.0;
  let pupilGridSize = 128;
  let oversampleFactor = 1;
  let nyquistSafe = true;

  if (config.psfModel === 'wave-polychromatic') {
    const channelPsfs: Float32Array[] = [];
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
      if (c === 1) {
        strehlRatio = res.strehlRatio;
        pupilGridSize = res.gridSize;
        oversampleFactor = res.oversample;
      }
      if (!res.nyquistSafe) nyquistSafe = false;
    }
    channels = [channelPsfs[0], channelPsfs[1], channelPsfs[2]];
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
    strehlRatio = res.strehlRatio;
    pupilGridSize = res.gridSize;
    oversampleFactor = res.oversample;
    nyquistSafe = res.nyquistSafe;
  } else if (config.psfModel === 'geometric-pillbox') {
    const psf = computeGeometricEllipsePsf(residual, effectivePupilMm, size);
    channels = [psf, psf, psf];
    // Approximate Strehl ratio from peak relative to unity delta
    const center = psf[((size - 1) >> 1) * size + ((size - 1) >> 1)];
    strehlRatio = Math.min(1, center);
  } else {
    const psf = computeGaussianApproxPsf(residual, effectivePupilMm, size);
    channels = [psf, psf, psf];
    const center = psf[((size - 1) >> 1) * size + ((size - 1) >> 1)];
    strehlRatio = Math.min(1, center);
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
  const feasibility = assessPrecompensationFeasibility(residual, mtf, effectivePupilMm);

  return {
    size,
    channels,
    luminancePsf,
    wavelengthsNm,
    lcaOffsetsD,
    strehlRatio,
    pupilGridSize,
    oversampleFactor,
    nyquistSafe,
    effectivePupilMm,
    residual,
    zernikeSecondOrder,
    mtf,
    feasibility,
  };
}
