import { LinearRgbImage, linearRgbToLuminance, linearToSrgb } from '../optics/chromatic';
import { normalizedCsfWeight } from '../optics/csf';
import { fft2d, nextPowerOfTwo } from '../optics/fft';
import { OpticalConfig, OpticalModelReliability, PsfResult } from '../optics/types';
import { generatePsf } from '../optics/psf';
import { simulateRetinalImage } from '../algorithms/linearConvolve';

export interface RetinalQualityMetrics {
  psnrDb: number; // Perceptual sRGB-domain retinal PSNR (dB)
  ssim: number; // Windowed luminance SSIM (Wang et al. 2004, [0..1])
  csfWeightedError: number; // Barten CSF-weighted spectral RMSE (lower is better)
  csfFidelityScore: number; // 1 / (1 + 12 * csfWeightedError) in [0..1] (higher is better)
  edgeSharpnessRatio: number; // Retinal Sobel gradient energy / Ground-truth gradient energy
  contrastRetentionRatio: number; // Retinal RMS contrast / Ground-truth RMS contrast
  ringingOvershootIndex: number; // Mean overshoot outside local 5x5 ground-truth min/max envelope
  clippedDisplayedFraction: number; // Fraction of displayed pixels pinned at 0 or 1
  computeTimeMs: number;
}

/**
 * Convert a LinearRgbImage to perceptual sRGB luminance plane [0, 1].
 */
function toPerceptualLuminance(img: LinearRgbImage): Float32Array {
  const n = img.width * img.height;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const linY = linearRgbToLuminance(img.r[i], img.g[i], img.b[i]);
    out[i] = linearToSrgb(linY);
  }
  return out;
}

/**
 * Windowed SSIM (Wang et al. 2004) over 8x8 blocks on perceptual luminance [0, 1].
 */
export function computeSsim(
  refLum: Float32Array,
  testLum: Float32Array,
  width: number,
  height: number
): number {
  const win = 8;
  const c1 = 0.01 * 0.01;
  const c2 = 0.03 * 0.03;

  let ssimSum = 0;
  let blocks = 0;
  const step = 4; // Overlapping 50% stride for accuracy + speed

  for (let y = 0; y <= height - win; y += step) {
    for (let x = 0; x <= width - win; x += step) {
      let muX = 0;
      let muY = 0;
      for (let dy = 0; dy < win; dy++) {
        const row = (y + dy) * width + x;
        for (let dx = 0; dx < win; dx++) {
          muX += refLum[row + dx];
          muY += testLum[row + dx];
        }
      }
      const n = win * win;
      muX /= n;
      muY /= n;

      let varX = 0;
      let varY = 0;
      let covXY = 0;
      for (let dy = 0; dy < win; dy++) {
        const row = (y + dy) * width + x;
        for (let dx = 0; dx < win; dx++) {
          const ex = refLum[row + dx] - muX;
          const ey = testLum[row + dx] - muY;
          varX += ex * ex;
          varY += ey * ey;
          covXY += ex * ey;
        }
      }
      varX /= n - 1;
      varY /= n - 1;
      covXY /= n - 1;

      const num = (2 * muX * muY + c1) * (2 * covXY + c2);
      const den = (muX * muX + muY * muY + c1) * (varX + varY + c2);
      ssimSum += num / den;
      blocks++;
    }
  }

  return blocks > 0 ? Math.max(0, Math.min(1, ssimSum / blocks)) : 1;
}

/**
 * Perceptual sRGB-space PSNR across R, G, B channels (dB).
 */
export function computePerceptualPsnr(ref: LinearRgbImage, test: LinearRgbImage): number {
  const n = ref.width * ref.height;
  let mse = 0;
  for (let i = 0; i < n; i++) {
    const dr = linearToSrgb(ref.r[i]) - linearToSrgb(test.r[i]);
    const dg = linearToSrgb(ref.g[i]) - linearToSrgb(test.g[i]);
    const db = linearToSrgb(ref.b[i]) - linearToSrgb(test.b[i]);
    mse += dr * dr + dg * dg + db * db;
  }
  mse /= 3 * n;
  if (mse < 1e-12) return 60;
  return Math.min(60, 10 * Math.log10(1 / mse));
}

/**
 * Sobel edge gradient mean magnitude (measures surviving text/edge definition).
 */
function meanSobelGradient(lum: Float32Array, width: number, height: number): number {
  if (width < 3 || height < 3) return 0;
  let sum = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    const r0 = (y - 1) * width;
    const r1 = y * width;
    const r2 = (y + 1) * width;
    for (let x = 1; x < width - 1; x++) {
      const gx =
        -lum[r0 + x - 1] +
        lum[r0 + x + 1] -
        2 * lum[r1 + x - 1] +
        2 * lum[r1 + x + 1] -
        lum[r2 + x - 1] +
        lum[r2 + x + 1];
      const gy =
        -lum[r0 + x - 1] -
        2 * lum[r0 + x] -
        lum[r0 + x + 1] +
        lum[r2 + x - 1] +
        2 * lum[r2 + x] +
        lum[r2 + x + 1];
      sum += Math.hypot(gx, gy) * 0.25;
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

/**
 * RMS contrast (standard deviation of perceptual luminance).
 */
function rmsContrast(lum: Float32Array): number {
  const n = lum.length;
  if (n === 0) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += lum[i];
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    const d = lum[i] - mean;
    v += d * d;
  }
  return Math.sqrt(v / n);
}

/**
 * Ringing / Halo Overshoot Index:
 * For each pixel in the simulated retinal image, checks if its luminance exceeds the local
 * 5x5 [min, max] envelope of the ground-truth image (ignoring DC contrast compression).
 * Positive values indicate false halo fringes / Gibbs ringing introduced by pre-compensation.
 */
function computeRingingOvershootIndex(
  refLum: Float32Array,
  testLum: Float32Array,
  width: number,
  height: number
): number {
  if (width < 5 || height < 5) return 0;
  let overshootSum = 0;
  let count = 0;

  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      let localMin = 1;
      let localMax = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const row = (y + dy) * width;
        for (let dx = -2; dx <= 2; dx++) {
          const v = refLum[row + x + dx];
          if (v < localMin) localMin = v;
          if (v > localMax) localMax = v;
        }
      }
      const tv = testLum[y * width + x];
      if (tv > localMax) {
        overshootSum += tv - localMax;
      } else if (tv < localMin) {
        overshootSum += localMin - tv;
      }
      count++;
    }
  }

  return count > 0 ? overshootSum / count : 0;
}

/**
 * Barten CSF-weighted spectral RMSE between ground-truth and simulated retinal luminance.
 * Directly evaluates visual fidelity across the human-visible spatial frequency band (cpd).
 */
function computeCsfWeightedError(
  refLum: Float32Array,
  testLum: Float32Array,
  width: number,
  height: number,
  pixelsPerDegree: number,
  luminanceCdM2: number
): number {
  // Compute on centered power-of-2 crop or zero-padded grid up to 256x256 for speed
  const fftW = Math.min(256, nextPowerOfTwo(width));
  const fftH = Math.min(256, nextPowerOfTwo(height));
  const total = fftW * fftH;
  const re = new Float64Array(total);
  const im = new Float64Array(total);

  const scaleX = width / fftW;
  const scaleY = height / fftH;
  for (let y = 0; y < fftH; y++) {
    const sy = Math.min(height - 1, Math.floor(y * scaleY));
    for (let x = 0; x < fftW; x++) {
      const sx = Math.min(width - 1, Math.floor(x * scaleX));
      const idx = sy * width + sx;
      re[y * fftW + x] = testLum[idx] - refLum[idx];
    }
  }

  fft2d(re, im, fftW, fftH, false);

  const effPpdX = pixelsPerDegree / scaleX;
  const effPpdY = pixelsPerDegree / scaleY;
  const dfX = effPpdX / fftW;
  const dfY = effPpdY / fftH;
  const halfW = fftW >> 1;
  const halfH = fftH >> 1;

  let weightedEnergy = 0;
  let weightNorm = 0;
  for (let y = 0; y < fftH; y++) {
    const sy = y <= halfH ? y : y - fftH;
    const fy = sy * dfY;
    for (let x = 0; x < fftW; x++) {
      const sx = x <= halfW ? x : x - fftW;
      const fx = sx * dfX;
      const freqCpd = Math.hypot(fx, fy);
      const w = normalizedCsfWeight(freqCpd, luminanceCdM2, 0.05);
      const idx = y * fftW + x;
      const mag2 = re[idx] * re[idx] + im[idx] * im[idx];
      weightedEnergy += w * w * mag2;
      weightNorm += w * w;
    }
  }

  // Parseval normalization: divide by N^2 for spatial-domain equivalent MSE
  const meanWeight = weightNorm / total || 1;
  const mse = weightedEnergy / (total * total * meanWeight);
  return Math.sqrt(Math.max(0, mse));
}

/**
 * Evaluate full simulated retinal quality metrics comparing ground-truth reference
 * against simulated retinal perception of a displayed image.
 */
export function evaluateRetinalMetrics(
  referenceLinear: LinearRgbImage,
  simulatedRetinalLinear: LinearRgbImage,
  psf: PsfResult,
  luminanceCdM2: number,
  clippedDisplayedFraction: number,
  computeTimeMs: number
): RetinalQualityMetrics {
  const { width, height } = referenceLinear;
  const refLum = toPerceptualLuminance(referenceLinear);
  const retLum = toPerceptualLuminance(simulatedRetinalLinear);

  const psnrDb = computePerceptualPsnr(referenceLinear, simulatedRetinalLinear);
  const ssim = computeSsim(refLum, retLum, width, height);

  const refGrad = meanSobelGradient(refLum, width, height);
  const retGrad = meanSobelGradient(retLum, width, height);
  const edgeSharpnessRatio = refGrad > 1e-6 ? retGrad / refGrad : 1.0;

  const refContrast = rmsContrast(refLum);
  const retContrast = rmsContrast(retLum);
  const contrastRetentionRatio = refContrast > 1e-6 ? retContrast / refContrast : 1.0;

  const ringingOvershootIndex = computeRingingOvershootIndex(refLum, retLum, width, height);
  const csfWeightedError = computeCsfWeightedError(
    refLum,
    retLum,
    width,
    height,
    psf.residual.pixelsPerDegree,
    luminanceCdM2
  );
  const csfFidelityScore = 1 / (1 + 12 * csfWeightedError);

  return {
    psnrDb,
    ssim,
    csfWeightedError,
    csfFidelityScore,
    edgeSharpnessRatio,
    contrastRetentionRatio,
    ringingOvershootIndex,
    clippedDisplayedFraction,
    computeTimeMs,
  };
}

export interface SensitivityPoint {
  deltaLabel: string;
  deltaValue: number;
  unmodifiedSsim: number;
  compensatedSsim: number;
  unmodifiedSharpness: number;
  compensatedSharpness: number;
  ringingIndex: number;
  psfReliability: OpticalModelReliability;
  capturedEnergyFraction: number;
  nyquistSafe: boolean;
}

/**
 * Parameter Mismatch Robustness Analyzer:
 * Keeps the displayed pre-compensated image fixed (tuned to `assumedConfig`),
 * then simulates viewing through perturbed true ocular conditions (defocus mismatch,
 * viewing distance shift, or pupil size change) to quantify real-world robustness.
 */
export function runMismatchSensitivitySweep(
  referenceLinear: LinearRgbImage,
  displayedPrecompLinear: LinearRgbImage,
  assumedConfig: OpticalConfig,
  axis: 'defocusD' | 'distanceCm' | 'pupilMm'
): SensitivityPoint[] {
  const deltas =
    axis === 'defocusD'
      ? [-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75]
      : axis === 'distanceCm'
        ? [-15, -10, -5, 0, 5, 10, 15]
        : [-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5];

  const results: SensitivityPoint[] = [];

  for (const delta of deltas) {
    let perturbed: OpticalConfig;
    let deltaLabel: string;
    if (axis === 'defocusD') {
      perturbed = {
        ...assumedConfig,
        eye: { ...assumedConfig.eye, sphereD: assumedConfig.eye.sphereD + delta },
      };
      deltaLabel = `${delta >= 0 ? '+' : ''}${delta.toFixed(2)} D`;
    } else if (axis === 'distanceCm') {
      const dist = Math.max(15, assumedConfig.viewingDistanceCm + delta);
      perturbed = { ...assumedConfig, viewingDistanceCm: dist };
      deltaLabel = `${delta >= 0 ? '+' : ''}${delta} cm`;
    } else {
      const pupil = Math.max(2.0, Math.min(8.0, assumedConfig.pupilDiameterMm + delta));
      perturbed = {
        ...assumedConfig,
        autoPupilFromLuminance: false,
        pupilDiameterMm: pupil,
      };
      deltaLabel = `${delta >= 0 ? '+' : ''}${delta.toFixed(1)} mm`;
    }

    const truePsf = generatePsf(perturbed, { maxKernelSize: 45 });
    const unmodRet = simulateRetinalImage(referenceLinear, truePsf);
    const compRet = simulateRetinalImage(displayedPrecompLinear, truePsf);

    const mUnmod = evaluateRetinalMetrics(
      referenceLinear,
      unmodRet,
      truePsf,
      perturbed.displayLuminanceCdM2,
      0,
      0
    );
    const mComp = evaluateRetinalMetrics(
      referenceLinear,
      compRet,
      truePsf,
      perturbed.displayLuminanceCdM2,
      0,
      0
    );

    results.push({
      deltaLabel,
      deltaValue: delta,
      unmodifiedSsim: mUnmod.ssim,
      compensatedSsim: mComp.ssim,
      unmodifiedSharpness: mUnmod.edgeSharpnessRatio,
      compensatedSharpness: mComp.edgeSharpnessRatio,
      ringingIndex: mComp.ringingOvershootIndex,
      psfReliability: truePsf.modelReliability,
      capturedEnergyFraction: truePsf.capturedEnergyFraction,
      nyquistSafe: truePsf.nyquistSafe,
    });
  }

  return results;
}

/**
 * MNREAD-Style Experimental Reading Performance Measures.
 *
 * Each sentence is strictly 60 characters (= 10.0 standard 6-char words, Mansfield et al. 1993).
 *
 * Distinction between ClearSight experimental metrics and clinical Calabrèse (2016) ACC:
 * - Published Calabrèse Reading Accessibility Index (ACC, JAMA Ophthalmology 2016, PMC5369600)
 *   is defined strictly as the mean reading speed across the 10 largest MNREAD print sizes
 *   spanning **0.4 to 1.3 logMAR** in 0.1 logMAR steps at **40 cm** viewing distance, divided
 *   by 200 wpm (normal young-adult reference).
 * - ClearSight browser sessions typically span smaller ranges (e.g. 0.0–0.7 logMAR at desktop
 *   distances) and therefore report `experimentalSpeedIndex` (mean wpm / 200 across the tested
 *   range), reserving `calabreseAcc` strictly for runs covering 0.4–1.3 logMAR at 40 cm.
 */
export interface MnreadTrial {
  nominalLogMar: number; // Nominal target print size in logMAR
  actualLogMar?: number; // Actual rendered angular logMAR (from measured 'x' height & PPD)
  displayLimited?: boolean; // True when screen pixel pitch cannot faithfully render nominalLogMar
  clipped?: boolean; // True if canvas hit hard ceiling and clipped text (invalidates trial)
  durationSec: number; // Measured reading time in seconds (must be > 0 unless abandoned)
  errorsWords: number; // Number of words missed/misread (0..10)
  abandoned?: boolean; // True if user could not read the sentence
}

export interface MnreadSummary {
  readingAcuityLogMar: number; // Step-aware RA using actual rendered logMAR: smallestRead + (step/10) * totalErrors
  maxReadingSpeedWpm: number; // MRS = mean speed on fluent plateau
  criticalPrintSizeLogMar: number; // CPS = smallest actual print size sustaining >= 80% of MRS
  calabreseAcc: number | null; // Published Calabrèse (2016) ACC (0.4..1.3 logMAR @ 40 cm), null otherwise
  experimentalSpeedIndex: number; // ClearSight experimental mean speed across tested range / 200 wpm
  coversCalabreseAccRange: boolean; // True iff 0.4..1.3 logMAR in 0.1 steps @ ~40 cm & unclipped
  anyDisplayLimited: boolean; // True if any trial was pixel-density limited
  anyClipped: boolean; // True if any trial hit clipping
  stepSizeLogMar: number;
  testedRangeLabel: string;
  snellenEquivalent: string;
  trialSpeedsWpm: Array<{
    nominalLogMar: number;
    actualLogMar: number;
    logMar: number;
    wpm: number;
    errors: number;
    displayLimited: boolean;
  }>;
}

/**
 * Convert angular logMAR to Snellen 20/x notation (exact: denom = 20 * 10^logMAR).
 */
export function logMarToSnellen(logMar: number): string {
  const denom = Math.round(20 * Math.pow(10, logMar));
  return `20/${Math.max(10, denom)}`;
}

/**
 * Exact MNREAD distance correction (logMAR) when viewing distance differs from 40 cm
 * if print sizes were calibrated for 40 cm.
 */
export function mnreadDistanceCorrectionLogMar(viewingDistanceCm: number): number {
  return Math.log10(40 / Math.max(10, viewingDistanceCm));
}

export function computeMnreadMetrics(
  trials: MnreadTrial[],
  viewingDistanceCm?: number
): MnreadSummary {
  if (trials.length === 0) {
    return {
      readingAcuityLogMar: 1.0,
      maxReadingSpeedWpm: 0,
      criticalPrintSizeLogMar: 1.0,
      calabreseAcc: null,
      experimentalSpeedIndex: 0,
      coversCalabreseAccRange: false,
      anyDisplayLimited: false,
      anyClipped: false,
      stepSizeLogMar: 0.1,
      testedRangeLabel: 'none',
      snellenEquivalent: '20/200',
      trialSpeedsWpm: [],
    };
  }

  // Sort from largest actual print (highest logMAR) to smallest actual print
  const enriched = trials.map((t) => ({
    ...t,
    effLogMar: t.actualLogMar ?? t.nominalLogMar,
  }));
  const sorted = [...enriched].sort((a, b) => b.effLogMar - a.effLogMar);
  const anyDisplayLimited = sorted.some((t) => t.displayLimited === true);
  const anyClipped = sorted.some((t) => t.clipped === true);

  // Use median adjacent nominal step size (robust to single display-limited endpoints)
  const nomSorted = [...sorted].sort((a, b) => b.nominalLogMar - a.nominalLogMar);
  const stepSizeLogMar =
    nomSorted.length >= 2
      ? Math.max(0.05, Number(Math.abs(nomSorted[0].nominalLogMar - nomSorted[1].nominalLogMar).toFixed(3)))
      : 0.1;

  const minEff = sorted[sorted.length - 1].effLogMar;
  const maxEff = sorted[0].effLogMar;
  const testedRangeLabel = `${minEff.toFixed(2)}–${maxEff.toFixed(2)} logMAR`;

  const completed = sorted.filter(
    (t) => !t.abandoned && !t.clipped && t.errorsWords < 10 && t.durationSec > 0.1
  );

  if (completed.length === 0) {
    const largest = sorted[0].effLogMar;
    return {
      readingAcuityLogMar: Number((largest + stepSizeLogMar).toFixed(3)),
      maxReadingSpeedWpm: 0,
      criticalPrintSizeLogMar: Number((largest + stepSizeLogMar).toFixed(2)),
      calabreseAcc: null,
      experimentalSpeedIndex: 0,
      coversCalabreseAccRange: false,
      anyDisplayLimited,
      anyClipped,
      stepSizeLogMar,
      testedRangeLabel,
      snellenEquivalent: logMarToSnellen(largest + stepSizeLogMar),
      trialSpeedsWpm: sorted.map((t) => ({
        nominalLogMar: t.nominalLogMar,
        actualLogMar: t.effLogMar,
        logMar: t.effLogMar,
        wpm: 0,
        errors: t.errorsWords,
        displayLimited: Boolean(t.displayLimited),
      })),
    };
  }

  // Reading speed per MNREAD formula (60-char = 10 standard words): WPM = 60 * (10 - errors) / durationSec
  const trialSpeedsWpm = sorted.map((t) => {
    const correctWords = t.abandoned || t.clipped ? 0 : Math.max(0, 10 - t.errorsWords);
    const wpm = !t.abandoned && !t.clipped && t.durationSec > 0.1 ? (60 * correctWords) / t.durationSec : 0;
    return {
      nominalLogMar: t.nominalLogMar,
      actualLogMar: t.effLogMar,
      logMar: t.effLogMar,
      wpm,
      errors: t.errorsWords,
      displayLimited: Boolean(t.displayLimited),
    };
  });

  // Step-aware Reading Acuity using ACTUAL rendered smallest read print size:
  const perWordPenalty = stepSizeLogMar / 10;
  const smallestRead = completed[completed.length - 1].effLogMar;
  const totalErrors = completed.reduce((acc, t) => acc + Math.max(0, Math.min(10, t.errorsWords)), 0);
  const readingAcuityLogMar = Number((smallestRead + perWordPenalty * totalErrors).toFixed(3));

  // Maximum Reading Speed (MRS): mean of top 3 (or available) fluent sentence speeds
  const speedsDesc = completed
    .map((t) => (60 * Math.max(0, 10 - t.errorsWords)) / t.durationSec)
    .sort((a, b) => b - a);
  const topK = speedsDesc.slice(0, Math.min(3, speedsDesc.length));
  const maxReadingSpeedWpm = topK.reduce((a, b) => a + b, 0) / topK.length;

  // Critical Print Size (CPS): smallest actual print size supporting >= 80% of MRS
  const thresholdWpm = 0.8 * maxReadingSpeedWpm;
  let criticalPrintSizeLogMar = completed[0].effLogMar;
  for (const row of trialSpeedsWpm) {
    if (row.wpm >= thresholdWpm) {
      criticalPrintSizeLogMar = row.actualLogMar;
    }
  }

  // Published Calabrèse et al. (2016, PMC5369600) Reading Accessibility Index (ACC):
  // Exact 10 print sizes 0.4, 0.5, ..., 1.3 logMAR at 40 cm viewing distance.
  const CALABRESE_SIZES = [1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4];
  const distanceIs40Cm =
    viewingDistanceCm !== undefined && Math.abs(viewingDistanceCm - 40) <= 2.0;
  const calabreseMatches = CALABRESE_SIZES.map((targetLm) =>
    trialSpeedsWpm.find((row) => Math.abs(row.actualLogMar - targetLm) <= 0.025)
  );
  const coversCalabreseAccRange =
    distanceIs40Cm && !anyClipped && calabreseMatches.every((m) => m !== undefined);

  const calabreseAcc = coversCalabreseAccRange
    ? Number(
        (
          calabreseMatches.reduce((acc, m) => acc + (m?.wpm ?? 0), 0) /
          (CALABRESE_SIZES.length * 200)
        ).toFixed(3)
      )
    : null;

  // ClearSight Experimental Speed Index (mean reading speed across tested range / 200 wpm)
  const validRows = trialSpeedsWpm;
  const meanTestedWpm =
    validRows.length > 0
      ? validRows.reduce((a, b) => a + b.wpm, 0) / validRows.length
      : 0;
  const experimentalSpeedIndex = Number((meanTestedWpm / 200).toFixed(3));

  return {
    readingAcuityLogMar,
    maxReadingSpeedWpm: Math.round(maxReadingSpeedWpm),
    criticalPrintSizeLogMar: Number(criticalPrintSizeLogMar.toFixed(2)),
    calabreseAcc,
    experimentalSpeedIndex,
    coversCalabreseAccRange,
    anyDisplayLimited,
    anyClipped,
    stepSizeLogMar,
    testedRangeLabel,
    snellenEquivalent: logMarToSnellen(readingAcuityLogMar),
    trialSpeedsWpm,
  };
}
