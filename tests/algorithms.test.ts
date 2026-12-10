import { describe, expect, it } from 'vitest';
import {
  ALGORITHM_CATALOG,
  convolvePlaneCircular,
  convolvePlaneFft,
  convolvePlaneReflectAdjoint,
  createPaddedWorkspace,
  DEFAULT_ALGORITHM_PARAMS,
  designCompactInverseKernel,
  projectReflectBoxInPlace,
  reflectIndex,
  reflectPadPlane,
  resolveScaledFirSize,
  runAlgorithm,
  runRealtimeFirPrecompensation,
  simulateRetinalImage,
  syncReflectHaloInPlace,
  type AlgorithmId,
} from '../src/algorithms';
import {
  clampHdrHeadroom,
  DEFAULT_CONSERVATIVE_HDR_HEADROOM,
  readLinearScreenHeadroom,
  resolveEffectiveHdrState,
} from '../src/gpu/hdrDisplay';
import {
  evaluateWebGpuParityResult,
  isSoftwareWebGpuAdapter,
  LatestWinsAsyncQueue,
} from '../src/gpu/webgpuOpticalEngine';
import {
  computeMnreadMetrics,
  evaluateCanonicalRetinalMetrics,
  evaluateRetinalMetrics,
  logMarToSnellen,
  mnreadDistanceCorrectionLogMar,
  resampleLinearToSize,
  runMismatchSensitivitySweep,
} from '../src/metrics/metrics';
import { SupersededRequestError } from '../src/worker/client';
import {
  binomialTailProbability,
  drawIidUniform,
  fisherYatesShuffle,
  scoreLandolt4Afc,
} from '../src/metrics/psychophysics';
import {
  CLINICAL_PRESETS,
  computeLinearHdrStats,
  DEFAULT_HOA,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  linearRgbToFloat32Rgba,
  linearRgbToRgba,
  linearToExtendedSrgb,
  linearToSrgb,
  type LinearRgbImage,
  type OpticalConfig,
} from '../src/optics';
import {
  logMarToRawPixels,
  MNREAD_SENTENCES,
  pixelsToLogMar,
} from '../src/stimuli/generators';

/**
 * Deterministic high-contrast synthetic text-like bar & glyph pattern (64x64) in linear light.
 */
function createSyntheticTextPattern(width: number = 64, height: number = 64): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n).fill(0.95);
  const g = new Float32Array(n).fill(0.95);
  const b = new Float32Array(n).fill(0.95);

  // Draw crisp vertical & horizontal letter-like strokes (simulating E / H / bars)
  const drawRect = (x0: number, y0: number, w: number, h: number, val: number) => {
    for (let y = y0; y < Math.min(height, y0 + h); y++) {
      for (let x = x0; x < Math.min(width, x0 + w); x++) {
        const idx = y * width + x;
        r[idx] = val;
        g[idx] = val;
        b[idx] = val;
      }
    }
  };

  // Simulated "E" glyph
  drawRect(8, 10, 3, 20, 0.02);
  drawRect(8, 10, 14, 3, 0.02);
  drawRect(8, 18, 11, 3, 0.02);
  drawRect(8, 27, 14, 3, 0.02);

  // Simulated "H" glyph
  drawRect(28, 10, 3, 20, 0.02);
  drawRect(40, 10, 3, 20, 0.02);
  drawRect(28, 18, 15, 3, 0.02);

  // Fine vertical & horizontal resolution bars
  for (let i = 0; i < 6; i++) {
    drawRect(8 + i * 4, 38, 2, 16, 0.03);
    drawRect(36, 38 + i * 3, 20, 1, 0.03);
  }

  return { width, height, r, g, b };
}

describe('Convolution adjoint consistency & physical display bounds', () => {
  it('satisfies exact adjoint inner-product identity <K*x, y> == <x, K^T*y>', () => {
    const W = 24;
    const H = 24;
    const n = W * H;
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = Math.sin(i * 0.41) + 0.5;
      y[i] = Math.cos(i * 0.29) + 0.5;
    }

    // Asymmetric kernel (tests adjoint flip K(-x, -y) non-trivially!)
    const kSize = 5;
    const k = new Float32Array(kSize * kSize);
    let sum = 0;
    for (let i = 0; i < k.length; i++) {
      k[i] = (i % 7) + 1 + (i < 10 ? 3 : 0);
      sum += k[i];
    }
    for (let i = 0; i < k.length; i++) k[i] /= sum;

    const kx = convolvePlaneCircular(x, W, H, k, kSize, false);
    const kty = convolvePlaneCircular(y, W, H, k, kSize, true);

    let dot1 = 0;
    let dot2 = 0;
    for (let i = 0; i < n; i++) {
      dot1 += kx[i] * y[i];
      dot2 += x[i] * kty[i];
    }
    expect(dot1).toBeCloseTo(dot2, 4);
  });

  it('keeps EVERY algorithm output strictly in physical [0, 1] radiance without NaN/Inf across edge cases', () => {
    const img = createSyntheticTextPattern(64, 64);
    const flatBlack: LinearRgbImage = {
      width: 32,
      height: 32,
      r: new Float32Array(1024),
      g: new Float32Array(1024),
      b: new Float32Array(1024),
    };
    const flatWhite: LinearRgbImage = {
      width: 32,
      height: 32,
      r: new Float32Array(1024).fill(1),
      g: new Float32Array(1024).fill(1),
      b: new Float32Array(1024).fill(1),
    };

    const configs: OpticalConfig[] = [
      DEFAULT_OPTICAL_CONFIG,
      // Emmetrope edge case (0 D)
      { ...DEFAULT_OPTICAL_CONFIG, eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 } },
      // Extreme high myopia edge case (-8 D)
      { ...DEFAULT_OPTICAL_CONFIG, eye: { sphereD: -8.0, cylinderD: -2.0, axisDeg: 45, vertexDistanceMm: 12 } },
    ];

    const allIds = ALGORITHM_CATALOG.map((a) => a.id);

    for (const cfg of configs) {
      const psf = generatePsf(cfg, { maxKernelSize: 33 });
      for (const sample of [img, flatBlack, flatWhite]) {
        for (const id of allIds) {
          const res = runAlgorithm(id, sample, { psf, luminanceCdM2: cfg.displayLuminanceCdM2 });
          const planes = [res.displayed.r, res.displayed.g, res.displayed.b];
          let minV = Infinity;
          let maxV = -Infinity;
          let nonFiniteCount = 0;
          for (const p of planes) {
            for (let i = 0; i < p.length; i++) {
              const v = p[i];
              if (!Number.isFinite(v)) nonFiniteCount++;
              if (v < minV) minV = v;
              if (v > maxV) maxV = v;
            }
          }
          expect(nonFiniteCount).toBe(0);
          expect(minV).toBeGreaterThanOrEqual(0);
          expect(maxV).toBeLessThanOrEqual(1);
        }
      }
    }
  });
});

describe('Optical pre-compensation effectiveness & comparative validity', () => {
  it('improves simulated retinal SSIM, CSF fidelity, and edge sharpness over unmodified defocus across mild myopia & astigmatism', () => {
    const pattern = createSyntheticTextPattern(64, 64);
    const testPresets = ['mild-myopia', 'astigmatism-wtr', 'presbyopia-56'];

    for (const presetId of testPresets) {
      const preset = CLINICAL_PRESETS.find((p) => p.id === presetId)!;
      const cfg: OpticalConfig = {
        ...DEFAULT_OPTICAL_CONFIG,
        ...preset.configPatch,
        displayPpi: 110,
      };
      const psf = generatePsf(cfg, { maxKernelSize: 41 });

      const evalAlgo = (id: AlgorithmId) => {
        const res = runAlgorithm(id, pattern, { psf, luminanceCdM2: cfg.displayLuminanceCdM2 }, DEFAULT_ALGORITHM_PARAMS);
        const retinal = simulateRetinalImage(res.displayed, psf);
        return evaluateRetinalMetrics(
          pattern,
          retinal,
          psf,
          cfg.displayLuminanceCdM2,
          res.clippedFraction,
          res.computeTimeMs
        );
      };

      const mUnmod = evalAlgo('unmodified');
      const mCsf = evalAlgo('csf-perceptual-admm');
      const mTv = evalAlgo('bounded-tv-admm');
      const mFir = evalAlgo('realtime-fir');

      // Both bounded ADMM solvers MUST improve retinal edge sharpness and CSF fidelity vs unmodified!
      expect(mCsf.edgeSharpnessRatio).toBeGreaterThan(mUnmod.edgeSharpnessRatio);
      expect(mTv.edgeSharpnessRatio).toBeGreaterThan(mUnmod.edgeSharpnessRatio);
      expect(mCsf.csfFidelityScore).toBeGreaterThan(mUnmod.csfFidelityScore);
      expect(mTv.csfFidelityScore).toBeGreaterThan(mUnmod.csfFidelityScore);
      expect(mCsf.ssim).toBeGreaterThan(mUnmod.ssim);
      // Compact real-time FIR kernel should also recover edge sharpness cleanly
      expect(mFir.edgeSharpnessRatio).toBeGreaterThan(mUnmod.edgeSharpnessRatio);
    }
  });

  it('preserves DC gain = 1.0 in the compact real-time FIR GPU kernel', () => {
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG);
    const fir = designCompactInverseKernel(psf, DEFAULT_ALGORITHM_PARAMS, 180, 15);
    expect(fir.size).toBe(15);
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      for (let i = 0; i < fir.channels[c].length; i++) sum += fir.channels[c][i];
      expect(sum).toBeCloseTo(1.0, 5);
    }
  });

  it('demonstrates parameter mismatch sensitivity curve peaks near zero mismatch', () => {
    const pattern = createSyntheticTextPattern(64, 64);
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 33 });
    const comp = runAlgorithm('csf-perceptual-admm', pattern, {
      psf,
      luminanceCdM2: DEFAULT_OPTICAL_CONFIG.displayLuminanceCdM2,
    });
    const curve = runMismatchSensitivitySweep(
      pattern,
      comp.displayed,
      DEFAULT_OPTICAL_CONFIG,
      'defocusD'
    );
    expect(curve).toHaveLength(7);
    const zeroPoint = curve.find((p) => p.deltaValue === 0)!;
    expect(zeroPoint.compensatedSsim).toBeGreaterThan(zeroPoint.unmodifiedSsim);
  });
});

describe('MNREAD reading performance scoring & visual acuity conversions', () => {
  it('computes exact MNREAD Reading Acuity, MRS, CPS, and distance correction', () => {
    expect(logMarToSnellen(0.0)).toBe('20/20');
    expect(logMarToSnellen(0.3)).toBe('20/40');
    expect(logMarToSnellen(1.0)).toBe('20/200');
    // Standard MNREAD 20 cm test adds +0.301 logMAR relative to 40 cm
    expect(mnreadDistanceCorrectionLogMar(20)).toBeCloseTo(0.301, 3);
    expect(mnreadDistanceCorrectionLogMar(40)).toBeCloseTo(0.0, 6);

    const summary = computeMnreadMetrics([
      { nominalLogMar: 0.6, durationSec: 3.0, errorsWords: 0 }, // 200 wpm
      { nominalLogMar: 0.5, durationSec: 3.0, errorsWords: 0 }, // 200 wpm
      { nominalLogMar: 0.4, durationSec: 3.1, errorsWords: 0 }, // 193.5 wpm
      { nominalLogMar: 0.3, durationSec: 3.5, errorsWords: 0 }, // 171.4 wpm (>= 80% of 198 = 158)
      { nominalLogMar: 0.2, durationSec: 5.5, errorsWords: 1 }, // 98.2 wpm (< 80%)
      { nominalLogMar: 0.1, durationSec: 9.0, errorsWords: 3 }, // 46.7 wpm
    ]);

    // RA = smallest read (0.1) + 0.01 * totalErrors (4) = 0.14 logMAR
    expect(summary.readingAcuityLogMar).toBeCloseTo(0.14, 3);
    expect(summary.maxReadingSpeedWpm).toBeGreaterThanOrEqual(195);
    expect(summary.criticalPrintSizeLogMar).toBeCloseTo(0.3, 2);
    // Partial range (0.1..0.6) MUST NOT report published Calabrèse (2016) ACC
    expect(summary.coversCalabreseAccRange).toBe(false);
    expect(summary.calabreseAcc).toBeNull();
    expect(summary.experimentalSpeedIndex).toBeGreaterThan(0);

    // Published Calabrèse (2016, PMC5369600) ACC requires 0.4..1.3 logMAR in 0.1 steps at 40 cm
    const calabreseTrials = [1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4].map((lm) => ({
      nominalLogMar: lm,
      actualLogMar: lm,
      durationSec: 3.0, // 200 wpm
      errorsWords: 0,
    }));
    const acc40 = computeMnreadMetrics(calabreseTrials, 40);
    expect(acc40.coversCalabreseAccRange).toBe(true);
    expect(acc40.calabreseAcc).toBeCloseTo(1.0, 3);

    // Same sizes at 70 cm MUST NOT report clinical 40 cm Calabrèse ACC
    const acc70 = computeMnreadMetrics(calabreseTrials, 70);
    expect(acc70.coversCalabreseAccRange).toBe(false);
    expect(acc70.calabreseAcc).toBeNull();

    // Incorrect legacy range 0.0..0.9 at 40 cm MUST NOT qualify as Calabrèse ACC
    const wrongRangeTrials = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0].map((lm) => ({
      nominalLogMar: lm,
      actualLogMar: lm,
      durationSec: 3.0,
      errorsWords: 0,
    }));
    const wrongAcc = computeMnreadMetrics(wrongRangeTrials, 40);
    expect(wrongAcc.coversCalabreseAccRange).toBe(false);
    expect(wrongAcc.calabreseAcc).toBeNull();

    // Display-limited actualLogMar scoring MUST score RA & CPS on actual rendered size
    const dlSummary = computeMnreadMetrics([
      { nominalLogMar: 0.4, actualLogMar: 0.4, durationSec: 3.0, errorsWords: 0 },
      { nominalLogMar: 0.3, actualLogMar: 0.3, durationSec: 3.0, errorsWords: 0 },
      {
        nominalLogMar: 0.0,
        actualLogMar: 0.2,
        displayLimited: true,
        durationSec: 3.0,
        errorsWords: 0,
      },
    ]);
    expect(dlSummary.anyDisplayLimited).toBe(true);
    expect(dlSummary.readingAcuityLogMar).toBeCloseTo(0.2, 3);
    expect(dlSummary.criticalPrintSizeLogMar).toBeCloseTo(0.2, 2);
  });

  it('verifies all 40 unique standardized reading sentences have strictly 60 characters (= 10.0 standard words)', () => {
    expect(MNREAD_SENTENCES.length).toBeGreaterThanOrEqual(40);
    expect(new Set(MNREAD_SENTENCES).size).toBe(MNREAD_SENTENCES.length);
    for (const s of MNREAD_SENTENCES) {
      const normalized = s.replace(/\n/g, ' ');
      expect(normalized.length).toBe(60);
    }

    // Exact roundtrip of unclamped logMAR <-> CSS pixel angular conversion
    for (const lm of [-0.15, 0.0, 0.3, 0.7]) {
      const px = logMarToRawPixels(lm, 60);
      expect(pixelsToLogMar(px, 60)).toBeCloseTo(lm, 10);
    }
  });

  it('enforces 4AFC Landolt C censoring, display-limit scoring, non-uniform spacing, and i.i.d. draws', () => {
    // 5 i.i.d. trials, pass >= 4 at p=0.25 -> exact false positive rate 1.5625%
    expect(binomialTailProbability(5, 4, 0.25)).toBeCloseTo(0.015625, 8);
    expect(binomialTailProbability(3, 2, 0.25)).toBeCloseTo(0.15625, 8);

    const levels = [0.6, 0.45, 0.3, 0.15, 0.0, -0.15];
    // Observer passes 0.6 (5/5) & 0.45 (4/5), fails 0.3 (1/5) -> stops at 0.3
    const responses = [
      ...Array.from({ length: 5 }, () => ({ logMar: 0.6, correct: true })),
      ...Array.from({ length: 4 }, () => ({ logMar: 0.45, correct: true })),
      { logMar: 0.45, correct: false },
      { logMar: 0.3, correct: true },
      ...Array.from({ length: 4 }, () => ({ logMar: 0.3, correct: false })),
    ];
    const scored = scoreLandolt4Afc(responses, levels, 5, 4);
    expect(scored.censoring).toBe('none');
    expect(scored.strictPassedLogMar).toBeCloseTo(0.45, 3);
    expect(scored.spearmanKarberLogMar!).toBeGreaterThan(0.25);
    expect(scored.spearmanKarberLogMar!).toBeLessThan(0.5);
    expect(scored.standardErrorLogMar!).toBeGreaterThan(0);

    // All-pass run MUST flag ceiling-all-pass and return null SE (not phantom threshold!)
    const allPass = levels.flatMap((lm) =>
      Array.from({ length: 5 }, () => ({ logMar: lm, actualLogMar: lm, correct: true }))
    );
    const resPass = scoreLandolt4Afc(allPass, levels, 5, 4);
    expect(resPass.censoring).toBe('ceiling-all-pass');
    expect(resPass.standardErrorLogMar).toBeNull();
    expect(resPass.thresholdDisplayText).toContain('≤');

    // All-fail run MUST flag floor-all-fail and return null strictPassed & null SE
    const allFail = [
      { logMar: 0.6, correct: true },
      ...Array.from({ length: 4 }, () => ({ logMar: 0.6, correct: false })),
    ];
    const resFail = scoreLandolt4Afc(allFail, levels, 5, 4);
    expect(resFail.censoring).toBe('floor-all-fail');
    expect(resFail.strictPassedLogMar).toBeNull();
    expect(resFail.standardErrorLogMar).toBeNull();
    expect(resFail.thresholdDisplayText).toContain('>');

    // Incomplete run (0 trials or stopped after passing 1 level) MUST flag incomplete
    expect(scoreLandolt4Afc([], levels, 5, 4).censoring).toBe('incomplete');
    const partial = Array.from({ length: 5 }, () => ({ logMar: 0.6, correct: true }));
    const resInc = scoreLandolt4Afc(partial, levels, 5, 4);
    expect(resInc.censoring).toBe('incomplete');
    expect(resInc.spearmanKarberLogMar).toBeNull();
    expect(resInc.standardErrorLogMar).toBeNull();

    // Display-limited actualLogMar MUST prevent overstating acuity
    const dlResponses = [
      ...Array.from({ length: 5 }, () => ({ logMar: 0.6, actualLogMar: 0.6, correct: true })),
      ...Array.from({ length: 5 }, () => ({ logMar: 0.45, actualLogMar: 0.45, correct: true })),
      ...Array.from({ length: 5 }, () => ({
        logMar: 0.3,
        actualLogMar: 0.35,
        displayLimited: true,
        correct: true,
      })),
      ...Array.from({ length: 5 }, () => ({
        logMar: 0.15,
        actualLogMar: 0.25,
        displayLimited: true,
        correct: false,
      })),
    ];
    const resDl = scoreLandolt4Afc(dlResponses, levels, 5, 4);
    expect(resDl.displayLimited).toBe(true);
    expect(resDl.strictPassedLogMar).toBeCloseTo(0.35, 3);

    // Unbiased Fisher-Yates & i.i.d. uniform draws
    const arr = [1, 2, 3, 4, 5, 6, 7, 8];
    const shuf = fisherYatesShuffle(arr);
    expect([...shuf].sort((a, b) => a - b)).toEqual(arr);
    const dirs = ['up', 'right', 'down', 'left'] as const;
    const sample = drawIidUniform(dirs, 200);
    expect(sample).toHaveLength(200);
    for (const d of dirs) {
      const cnt = sample.filter((x) => x === d).length;
      expect(cnt).toBeGreaterThan(20); // ~50 expected
    }
  });
});

describe('PR #1 Scientific Remediation Regression Tests (Algorithms & Optimization)', () => {
  it('satisfies exact adjoint identity <A*x, y> == <x, A^T*y> on the PRODUCTION reflect-padded-and-cropped operator', () => {
    const W = 23;
    const H = 19;
    const n = W * H;
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = Math.sin(i * 0.37) + 0.4;
      y[i] = Math.cos(i * 0.23) + 0.6;
    }

    // Strongly asymmetric 7x7 kernel
    const kSize = 7;
    const k = new Float32Array(kSize * kSize);
    let kSum = 0;
    for (let ky = 0; ky < kSize; ky++) {
      for (let kx = 0; kx < kSize; kx++) {
        const v = (ky + 1) * (kx + 2) + (ky < 3 ? 5 : 0.5);
        k[ky * kSize + kx] = v;
        kSum += v;
      }
    }
    for (let i = 0; i < k.length; i++) k[i] /= kSum;

    const ax = convolvePlaneFft(x, W, H, k, kSize, { clamp01: false });
    const aty = convolvePlaneReflectAdjoint(y, W, H, k, kSize);

    let dot1 = 0;
    let dot2 = 0;
    for (let i = 0; i < n; i++) {
      dot1 += ax[i] * y[i];
      dot2 += x[i] * aty[i];
    }
    expect(dot1).toBeCloseTo(dot2, 4);

    // Also verify convolvePlaneFft matches direct O(N^2 K^2) spatial reflect convolution pixel-for-pixel
    const half = (kSize - 1) >> 1;
    let maxErr = 0;
    for (let row = 0; row < H; row++) {
      for (let col = 0; col < W; col++) {
        let sum = 0;
        for (let ky = 0; ky < kSize; ky++) {
          const dy = ky - half;
          const sy = reflectIndex(row - dy, H);
          for (let kx = 0; kx < kSize; kx++) {
            const dx = kx - half;
            const sx = reflectIndex(col - dx, W);
            sum += x[sy * W + sx] * k[ky * kSize + kx];
          }
        }
        const err = Math.abs(ax[row * W + col] - sum);
        if (err > maxErr) maxErr = err;
      }
    }
    expect(maxErr).toBeLessThan(1e-5);
  });

  it('applies true spatial CONVOLUTION (not cross-correlation) for asymmetric coma PSFs in RT-FIR', () => {
    const comaCfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 10000,
      displayPpi: 110,
      pupilDiameterMm: 5.5,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA, c3m1: 0.55 }, // Strong vertical coma -> asymmetric flare
    };
    const psf = generatePsf(comaCfg, { maxKernelSize: 31 });

    // Confirm PSF is genuinely vertically asymmetric (top != bottom)
    const p = psf.luminancePsf;
    let asymSum = 0;
    for (let y = 0; y < psf.size; y++) {
      for (let x = 0; x < psf.size; x++) {
        asymSum += Math.abs(p[y * psf.size + x] - p[(psf.size - 1 - y) * psf.size + x]);
      }
    }
    expect(asymSum).toBeGreaterThan(0.15);

    // Sharp centered horizontal bar stimulus (sensitive to vertical coma shift!)
    const W = 48;
    const H = 48;
    const bar = new Float32Array(W * H).fill(0.15);
    for (let y = 21; y <= 26; y++) {
      for (let x = 8; x < 40; x++) bar[y * W + x] = 0.85;
    }
    const src: LinearRgbImage = {
      width: W,
      height: H,
      r: new Float32Array(bar),
      g: new Float32Array(bar),
      b: new Float32Array(bar),
    };

    const firCorrect = runRealtimeFirPrecompensation(src, psf, {
      ...DEFAULT_ALGORITHM_PARAMS,
      strength: 0.85,
      contrastHeadroom: 0.08,
    });
    const retCorrect = simulateRetinalImage(firCorrect.displayed, psf);

    // Construct intentionally BUGGY cross-correlation output (equivalent to flipping kernel 180 deg)
    const compact = designCompactInverseKernel(
      psf,
      { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85, contrastHeadroom: 0.08 },
      180,
      15
    );
    const kSize = compact.size;
    const half = (kSize - 1) >> 1;
    const cLow = compact.headroom * 0.65;
    const cSpan = 1 - compact.headroom - cLow;
    const buggyPlane = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let sum = 0;
        for (let ky = 0; ky < kSize; ky++) {
          const sy = Math.max(0, Math.min(H - 1, y + ky - half));
          for (let kx = 0; kx < kSize; kx++) {
            const sx = Math.max(0, Math.min(W - 1, x + kx - half));
            sum += (cLow + cSpan * src.g[sy * W + sx]) * compact.channels[1][ky * kSize + kx];
          }
        }
        buggyPlane[y * W + x] = Math.max(0, Math.min(1, sum));
      }
    }
    const retBuggy = simulateRetinalImage(
      { width: W, height: H, r: buggyPlane, g: buggyPlane, b: buggyPlane },
      psf
    );

    // Measure vertical centroid of bright bar above background (0.15):
    // True convolution cancels vertical coma centroid shift; cross-correlation DOUBLES the shift!
    const barCentroidY = (plane: Float32Array) => {
      let num = 0;
      let den = 0;
      for (let y = 10; y < 38; y++) {
        for (let x = 12; x < 36; x++) {
          const w = Math.max(0, plane[y * W + x] - 0.25);
          num += w * y;
          den += w;
        }
      }
      return den > 0 ? num / den : 23.5;
    };

    const yTrue = barCentroidY(src.g);
    const yCorrect = barCentroidY(retCorrect.g);
    const yBuggy = barCentroidY(retBuggy.g);

    const mCorrect = evaluateRetinalMetrics(src, retCorrect, psf, 180, 0, 0);
    const mBuggy = evaluateRetinalMetrics(src, retBuggy, psf, 180, 0, 0);

    // True convolution MUST reduce vertical coma centroid shift AND beat cross-correlation on PSNR!
    expect(Math.abs(yCorrect - yTrue)).toBeLessThan(Math.abs(yBuggy - yTrue));
    expect(mCorrect.psnrDb).toBeGreaterThan(mBuggy.psnrDb);
  });

  it('satisfies exact Euclidean projection variational optimality onto reflect-consistent box set C', () => {
    const ws = createPaddedWorkspace(12, 10, 7);
    const total = ws.fftW * ws.fftH;
    const v = new Float64Array(total);
    for (let i = 0; i < total; i++) {
      // Arbitrary point outside both [0,1] and reflect subspace
      v[i] = 0.5 + 0.9 * Math.sin(i * 0.41) + 0.3 * Math.cos(i * 0.17);
    }

    const zProj = new Float64Array(total);
    projectReflectBoxInPlace(v, zProj, ws);

    // 1. Idempotence: Pi_C(Pi_C(v)) == Pi_C(v)
    const zProj2 = new Float64Array(total);
    projectReflectBoxInPlace(zProj, zProj2, ws);
    let maxIdemErr = 0;
    for (let i = 0; i < total; i++) {
      expect(zProj[i]).toBeGreaterThanOrEqual(0);
      expect(zProj[i]).toBeLessThanOrEqual(1);
      maxIdemErr = Math.max(maxIdemErr, Math.abs(zProj2[i] - zProj[i]));
    }
    expect(maxIdemErr).toBeLessThan(1e-14);

    // 2. Variational inequality of exact Euclidean projection onto closed convex set C:
    //    <v - Pi_C(v), y - Pi_C(v)> <= 0 for ALL feasible y = R(x) with x in [0, 1]^(W*H)
    for (let trial = 0; trial < 10; trial++) {
      const xFeas = new Float32Array(ws.width * ws.height);
      for (let i = 0; i < xFeas.length; i++) {
        xFeas[i] = 0.5 + 0.5 * Math.sin((i + 1) * (trial + 1.37));
      }
      const yFeas = reflectPadPlane(xFeas, ws);
      let inner = 0;
      for (let i = 0; i < total; i++) {
        inner += (v[i] - zProj[i]) * (yFeas[i] - zProj[i]);
      }
      expect(inner).toBeLessThanOrEqual(1e-11);
    }

    // 3. Strictly smaller L2 distance to v than naive clip + syncReflectHaloInPlace
    const zNaive = new Float64Array(total);
    for (let i = 0; i < total; i++) zNaive[i] = Math.max(0, Math.min(1, v[i]));
    syncReflectHaloInPlace(zNaive, ws);
    let distProj2 = 0;
    let distNaive2 = 0;
    for (let i = 0; i < total; i++) {
      distProj2 += (v[i] - zProj[i]) ** 2;
      distNaive2 += (v[i] - zNaive[i]) ** 2;
    }
    expect(distProj2).toBeLessThan(distNaive2);
  });

  it('reduces complete 2-block ADMM primal/dual residuals with iterations and agrees with independent spatial PGD', () => {
    const W = 24;
    const H = 24;
    const n = W * H;
    const plane = new Float32Array(n).fill(0.85);
    for (let y = 7; y < 17; y++) {
      for (let x = 8; x < 16; x++) {
        if (x < 11 || y < 10 || y > 13) plane[y * W + x] = 0.15;
      }
    }
    const src: LinearRgbImage = {
      width: W,
      height: H,
      r: new Float32Array(plane),
      g: new Float32Array(plane),
      b: new Float32Array(plane),
    };

    const cfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      psfModel: 'wave-monochromatic',
      eye: { sphereD: -2.25, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      viewingDistanceCm: 70,
    };
    const psf = generatePsf(cfg, { maxKernelSize: 21 });
    const baseParams = {
      ...DEFAULT_ALGORITHM_PARAMS,
      strength: 0.85,
      contrastHeadroom: 0.1,
      tvWeight: 0.008,
    };

    const admm10 = runAlgorithm('bounded-tv-admm', src, { psf, luminanceCdM2: 180 }, { ...baseParams, admmIterations: 10 });
    const admm30 = runAlgorithm('bounded-tv-admm', src, { psf, luminanceCdM2: 180 }, { ...baseParams, admmIterations: 30 });
    const admm60 = runAlgorithm('bounded-tv-admm', src, { psf, luminanceCdM2: 180 }, { ...baseParams, admmIterations: 60 });

    // Complete 2-block primal and dual residuals must both decay with additional ADMM iterations
    expect(admm60.primalResidual!).toBeLessThan(admm30.primalResidual!);
    expect(admm30.primalResidual!).toBeLessThan(admm10.primalResidual!);
    expect(admm60.dualResidual!).toBeLessThan(admm30.dualResidual!);
    expect(admm30.dualResidual!).toBeLessThan(admm10.dualResidual!);
    expect(admm60.objectiveSolverFinal!).toBeLessThan(admm60.objectiveInitial!);
    expect(admm60.objectiveFinal!).toBeCloseTo(admm60.objectiveSolverFinal!, 10);
    expect(admm60.converged).toBe(true);

    // Also verify post-processed objective reporting on CSF-ADMM (achromatic chroma damping)
    const csfRes = runAlgorithm('csf-perceptual-admm', src, { psf, luminanceCdM2: 180 }, { ...baseParams, admmIterations: 24 });
    expect(csfRes.objectiveSolverFinal).toBeDefined();
    expect(csfRes.objectiveFinal).toBeDefined();
    expect(Number.isFinite(csfRes.objectiveFinal!)).toBe(true);

    const admmRes = admm60;
    const params = { ...baseParams, admmIterations: 60 };

    // Independent spatial Projected Gradient Descent (PGD) on the exact same reflect-padded target objective:
    // min_{0<=x<=1} 0.5 || A(x) - T ||_2^2 + lambdaTv * sum sqrt((Dx x)^2 + (Dy x)^2 + eps^2)
    const head = params.contrastHeadroom * params.strength;
    const cLow = head * 0.65;
    const cSpan = 1 - head - cLow;
    const target = new Float32Array(n);
    for (let i = 0; i < n; i++) target[i] = cLow + cSpan * plane[i];
    const lambdaTv = params.tvWeight * (1.5 - 0.8 * params.strength);
    const eps = 1e-4;

    const evalSpatialObj = (x: Float32Array) => {
      const ax = convolvePlaneFft(x, W, H, psf.channels[1], psf.size, { clamp01: false });
      let data = 0;
      for (let i = 0; i < n; i++) {
        const d = ax[i] - target[i];
        data += 0.5 * d * d;
      }
      let tv = 0;
      for (let y = 0; y < H; y++) {
        const yn = Math.min(H - 1, y + 1);
        for (let x0 = 0; x0 < W; x0++) {
          const xn = Math.min(W - 1, x0 + 1);
          const gx = x[y * W + xn] - x[y * W + x0];
          const gy = x[yn * W + x0] - x[y * W + x0];
          tv += Math.sqrt(gx * gx + gy * gy + eps * eps);
        }
      }
      return data + lambdaTv * tv;
    };

    const xPgd = new Float32Array(target);
    const step = 0.8;
    for (let it = 0; it < 120; it++) {
      const ax = convolvePlaneFft(xPgd, W, H, psf.channels[1], psf.size, { clamp01: false });
      const resid = new Float32Array(n);
      for (let i = 0; i < n; i++) resid[i] = ax[i] - target[i];
      const gradData = convolvePlaneReflectAdjoint(resid, W, H, psf.channels[1], psf.size);

      // Huber-TV subgradient
      const gradTv = new Float32Array(n);
      for (let y = 0; y < H; y++) {
        const yn = Math.min(H - 1, y + 1);
        for (let x0 = 0; x0 < W; x0++) {
          const xn = Math.min(W - 1, x0 + 1);
          const idx = y * W + x0;
          const gx = xPgd[y * W + xn] - xPgd[idx];
          const gy = xPgd[yn * W + x0] - xPgd[idx];
          const invNorm = 1 / Math.sqrt(gx * gx + gy * gy + eps * eps);
          gradTv[idx] -= (gx + gy) * invNorm;
          gradTv[y * W + xn] += gx * invNorm;
          gradTv[yn * W + x0] += gy * invNorm;
        }
      }

      for (let i = 0; i < n; i++) {
        const next = xPgd[i] - step * (gradData[i] + lambdaTv * gradTv[i]);
        xPgd[i] = next < 0 ? 0 : next > 1 ? 1 : next;
      }
    }

    const objInit = evalSpatialObj(target);
    const objPgd = evalSpatialObj(xPgd);
    const objAdmm = evalSpatialObj(admmRes.displayed.g);

    // ADMM must substantially lower the true spatial objective and match the independent PGD
    // global convex minimum to within 1%!
    expect(objAdmm).toBeLessThan(objInit * 0.85);
    expect(Math.abs(objAdmm - objPgd) / objInit).toBeLessThan(0.01);
  });

  it('approaches exact identity at strength = 0 across ALL 11 catalog algorithms (incl. both Legibility tiers)', () => {
    const img = createSyntheticTextPattern(48, 48);
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 27 });

    for (const meta of ALGORITHM_CATALOG) {
      const zeroRes = runAlgorithm(
        meta.id,
        img,
        { psf, luminanceCdM2: 180 },
        { ...DEFAULT_ALGORITHM_PARAMS, strength: 0 }
      );
      let maxDiffZero = 0;
      for (let i = 0; i < img.r.length; i++) {
        maxDiffZero = Math.max(
          maxDiffZero,
          Math.abs(zeroRes.displayed.r[i] - img.r[i]),
          Math.abs(zeroRes.displayed.g[i] - img.g[i]),
          Math.abs(zeroRes.displayed.b[i] - img.b[i])
        );
      }
      expect(maxDiffZero).toBe(0);

      if (meta.id !== 'unmodified') {
        const smallRes = runAlgorithm(
          meta.id,
          img,
          { psf, luminanceCdM2: 180 },
          { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.05 }
        );
        const fullRes = runAlgorithm(
          meta.id,
          img,
          { psf, luminanceCdM2: 180 },
          { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85 }
        );
        let rmsSmall = 0;
        let rmsFull = 0;
        for (let i = 0; i < img.g.length; i++) {
          rmsSmall += (smallRes.displayed.g[i] - img.g[i]) ** 2;
          rmsFull += (fullRes.displayed.g[i] - img.g[i]) ** 2;
        }
        expect(rmsSmall).toBeLessThan(rmsFull);
      }
    }
    // Compact FIR kernel must flag isIdentity strictly at strength = 0 so GPU bypasses soft-knee
    const kZero = designCompactInverseKernel(psf, { ...DEFAULT_ALGORITHM_PARAMS, strength: 0 }, 180, 15);
    const kActive = designCompactInverseKernel(psf, { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.7 }, 180, 15);
    expect(kZero.isIdentity).toBe(true);
    expect(kActive.isIdentity).toBe(false);
  });

  it('propagates PSF optical reliability diagnostics onto every sensitivity sweep perturbation point', () => {
    const severeCfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -6.5, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      viewingDistanceCm: 70,
      pupilDiameterMm: 5.5,
      autoPupilFromLuminance: false,
      psfModel: 'wave-monochromatic',
    };
    const img = createSyntheticTextPattern(32, 32);
    const curve = runMismatchSensitivitySweep(img, img, severeCfg, 'defocusD');
    expect(curve).toHaveLength(7);
    for (const pt of curve) {
      expect(['reliable', 'degraded', 'unreliable']).toContain(pt.psfReliability);
      expect(pt.capturedEnergyFraction).toBeGreaterThan(0);
      expect(pt.capturedEnergyFraction).toBeLessThanOrEqual(1.0001);
      expect(typeof pt.nyquistSafe).toBe('boolean');
    }
    expect(curve.some((p) => p.psfReliability !== 'reliable')).toBe(true);
  });

  it('supports physical [0, H] HDR headroom bounds, reduces clipping, and improves simulated retinal SSIM/edge sharpness over SDR', () => {
    // 1. Extended IEC 61966-2-1 OETF exact agreement on [0, 1] and exact EOTF round-trip above 1.0
    for (const l of [0, 0.001, 0.0031308, 0.18, 0.5, 1.0]) {
      expect(linearToExtendedSrgb(l)).toBeCloseTo(linearToSrgb(l), 10);
    }
    for (const hdrL of [1.5, 2.0, 4.0, 8.0]) {
      const enc = linearToExtendedSrgb(hdrL);
      expect(enc).toBeGreaterThan(1.0);
      const dec = Math.pow((enc + 0.055) / 1.055, 2.4);
      expect(dec).toBeCloseTo(hdrL, 10);
    }

    // 2. Generalized reflect-box Euclidean projection onto C_[0, H]
    const ws = createPaddedWorkspace(8, 8, 5);
    const total = ws.fftW * ws.fftH;
    const v = new Float64Array(total);
    for (let i = 0; i < total; i++) {
      v[i] = -1.2 + 7.5 * ((Math.sin(i * 1.37) + 1) * 0.5);
    }
    const zProj = new Float64Array(total);
    projectReflectBoxInPlace(v, zProj, ws, undefined, undefined, 4.0);
    for (let i = 0; i < total; i++) {
      expect(zProj[i]).toBeGreaterThanOrEqual(0);
      expect(zProj[i]).toBeLessThanOrEqual(4.0 + 1e-12);
    }
    expect(Math.max(...zProj)).toBeGreaterThan(1.5);

    // 3. All 9 algorithms strictly obey [0, H] bounds without NaN/Inf and HDR improves retinal fidelity
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 65 });
    const img = createSyntheticTextPattern(64, 64);

    for (const meta of ALGORITHM_CATALOG) {
      const outHdr = runAlgorithm(
        meta.id,
        img,
        { psf, luminanceCdM2: 180, maxDisplayRadiance: 4.0 },
        DEFAULT_ALGORITHM_PARAMS
      );
      for (let i = 0; i < img.r.length; i++) {
        for (const ch of [outHdr.displayed.r[i], outHdr.displayed.g[i], outHdr.displayed.b[i]]) {
          expect(Number.isFinite(ch)).toBe(true);
          expect(ch).toBeGreaterThanOrEqual(0);
          expect(ch).toBeLessThanOrEqual(4.0 + 1e-5);
        }
      }
    }

    for (const alg of ['csf-perceptual-admm', 'bounded-tv-admm', 'realtime-fir'] as const) {
      const sdr = runAlgorithm(
        alg,
        img,
        { psf, luminanceCdM2: 180, maxDisplayRadiance: 1.0 },
        DEFAULT_ALGORITHM_PARAMS
      );
      const hdr = runAlgorithm(
        alg,
        img,
        { psf, luminanceCdM2: 180, maxDisplayRadiance: 4.0 },
        DEFAULT_ALGORITHM_PARAMS
      );
      const sdrRet = simulateRetinalImage(sdr.displayed, psf, 1.0);
      const hdrRet = simulateRetinalImage(hdr.displayed, psf, 4.0);
      const sdrM = evaluateRetinalMetrics(img, sdrRet, psf, 180, sdr.clippedFraction, sdr.computeTimeMs);
      const hdrM = evaluateRetinalMetrics(img, hdrRet, psf, 180, hdr.clippedFraction, hdr.computeTimeMs);
      const hdrStats = computeLinearHdrStats(hdr.displayed);

      expect(hdrStats.peakRadiance).toBeGreaterThan(1.3);
      expect(hdrStats.hdrPixelFraction).toBeGreaterThan(0.05);
      expect(hdr.clippedFraction).toBeLessThan(sdr.clippedFraction * 0.5);
      expect(hdrM.ssim).toBeGreaterThan(sdrM.ssim);
      expect(hdrM.edgeSharpnessRatio).toBeGreaterThan(sdrM.edgeSharpnessRatio);

      // Float32 packing preserves HDR peak above 1.0 accurately
      const packed = linearRgbToFloat32Rgba(hdr.displayed, 4.0);
      expect(packed.length).toBe(img.width * img.height * 4);
      let maxPacked = 0;
      for (let i = 0; i < packed.length; i += 4) {
        maxPacked = Math.max(maxPacked, packed[i], packed[i + 1], packed[i + 2]);
      }
      expect(maxPacked).toBeCloseTo(hdrStats.peakRadiance, 5);
    }
  });
});

describe('HiDPI, HDR & WebGPU Audit Remediation Regression Tests', () => {
  it('distinguishes OS-reported, conservative estimated, user-requested, and simulated HDR provenance honestly', () => {
    // 1. Strict linear-only headroom parsing: reads highDynamicRangeHeadroom, ignores unit-ambiguous draft hdrHeadroom
    expect(readLinearScreenHeadroom({ highDynamicRangeHeadroom: 3.5 })).toBe(3.5);
    expect(readLinearScreenHeadroom({ hdrHeadroom: 1.5 })).toBeNull();
    expect(readLinearScreenHeadroom({ hdrHeadroom: 4.0 })).toBeNull();
    expect(readLinearScreenHeadroom({ highDynamicRangeHeadroom: 0.5 })).toBeNull();
    expect(readLinearScreenHeadroom({ highDynamicRangeHeadroom: Number.NaN })).toBeNull();

    // 2. Unknown OS headroom on an HDR display defaults conservatively to 2.0x (NEVER 8.0x)
    const unknownOs = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: null,
      hdrEnabled: true,
      userRequestedHeadroom: 8.0,
      userModifiedHeadroom: false,
      simulateOnSdr: false,
    });
    expect(unknownOs.effectiveMaxRadiance).toBe(DEFAULT_CONSERVATIVE_HDR_HEADROOM);
    expect(unknownOs.provenance).toBe('unverified-estimate');
    expect(unknownOs.usesHdrPresentation).toBe(true);
    expect(unknownOs.shortLabel).toContain('estimated');

    // 3. Explicit user raise is labeled user-requested (not OS-reported)
    const userRaised = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: null,
      hdrEnabled: true,
      userRequestedHeadroom: 4.0,
      userModifiedHeadroom: true,
      simulateOnSdr: false,
    });
    expect(userRaised.effectiveMaxRadiance).toBe(4.0);
    expect(userRaised.provenance).toBe('user-requested');
    expect(userRaised.usesHdrPresentation).toBe(true);

    // 4. OS-reported headroom takes precedence and caps higher requests
    const osReported = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: 3.2,
      hdrEnabled: true,
      userRequestedHeadroom: 6.0,
      userModifiedHeadroom: false,
      simulateOnSdr: false,
    });
    expect(osReported.effectiveMaxRadiance).toBe(3.2);
    expect(osReported.provenance).toBe('os-reported');
    expect(osReported.usesHdrPresentation).toBe(true);

    // 5. SDR simulation never claims physical HDR presentation
    const simulated = resolveEffectiveHdrState({
      canPresentHdr: false,
      detectedHeadroom: null,
      hdrEnabled: true,
      userRequestedHeadroom: 2.0,
      userModifiedHeadroom: false,
      simulateOnSdr: true,
    });
    expect(simulated.effectiveMaxRadiance).toBe(2.0);
    expect(simulated.provenance).toBe('simulated-on-sdr');
    expect(simulated.usesHdrPresentation).toBe(false);
    expect(simulated.shortLabel).toContain('simulated');

    // 6. Explicitly OS-reported 1.0x headroom MUST stay at 1.0x SDR (NEVER fall back to 2.0x estimate!)
    const osReportedOne = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: 1.0,
      hdrEnabled: true,
      userRequestedHeadroom: 2.0,
      userModifiedHeadroom: false,
      simulateOnSdr: false,
    });
    expect(osReportedOne.effectiveMaxRadiance).toBe(1.0);
    expect(osReportedOne.usesHdrPresentation).toBe(false);
    expect(osReportedOne.provenance).toBe('os-reported');
    expect(osReportedOne.shortLabel).toContain('1.0×');

    // Even if user previously moved slider to 4.0x, an OS-reported 1.0x ceiling caps strictly at 1.0x
    const osReportedOneUserHigh = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: 1.0,
      hdrEnabled: true,
      userRequestedHeadroom: 4.0,
      userModifiedHeadroom: true,
      simulateOnSdr: false,
    });
    expect(osReportedOneUserHigh.effectiveMaxRadiance).toBe(1.0);
    expect(osReportedOneUserHigh.usesHdrPresentation).toBe(false);
    expect(osReportedOneUserHigh.provenance).toBe('os-reported');

    // 7. OS-reported headroom floors conservatively (never rounds UP past reported ceiling!)
    expect(readLinearScreenHeadroom({ highDynamicRangeHeadroom: 1.03 })).toBe(1.0);
    expect(readLinearScreenHeadroom({ highDynamicRangeHeadroom: 2.48 })).toBe(2.45);
    expect(clampHdrHeadroom(2.48, 'floor')).toBe(2.45);
    const osFloored = resolveEffectiveHdrState({
      canPresentHdr: true,
      detectedHeadroom: 2.48,
      hdrEnabled: true,
      userRequestedHeadroom: 4.0,
      userModifiedHeadroom: true,
      simulateOnSdr: false,
    });
    expect(osFloored.effectiveMaxRadiance).toBeLessThanOrEqual(2.48);
    expect(osFloored.effectiveMaxRadiance).toBe(2.45);
  });

  it('strictly fails WebGPU parity evaluation if required HDR linear buffers, fellow-eye output, or solver objectives are missing', () => {
    const img = createSyntheticTextPattern(32, 32);
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 31 });
    const cpuOut = runAlgorithm(
      'csf-perceptual-admm',
      img,
      { psf, luminanceCdM2: 180, maxDisplayRadiance: 4.0 },
      DEFAULT_ALGORITHM_PARAMS
    );
    const cpuRet = simulateRetinalImage(cpuOut.displayed, psf, 4.0);
    const cpuMetrics = evaluateCanonicalRetinalMetrics(
      img,
      cpuRet,
      psf,
      psf,
      1,
      180,
      cpuOut.clippedFraction,
      0
    );

    const makeValidResponse = () => ({
      type: 'single-result' as const,
      requestId: 0,
      width: 32,
      height: 32,
      renderScale: 1,
      maxDisplayRadiance: 4.0,
      peakRadiance: 2.0,
      hdrPixelFraction: 0.2,
      psf,
      previewPsf: psf,
      displayedRgba: linearRgbToRgba(cpuOut.displayed),
      displayedLinearRgba: linearRgbToFloat32Rgba(cpuOut.displayed, 4.0),
      unmodifiedRetinalRgba: linearRgbToRgba(cpuRet),
      compensatedRetinalRgba: linearRgbToRgba(cpuRet),
      compensatedRetinalLinearRgba: linearRgbToFloat32Rgba(cpuRet, 4.0),
      otherEyeRetinalRgba: linearRgbToRgba(cpuRet),
      unmodifiedMetrics: cpuMetrics,
      compensatedMetrics: cpuMetrics,
      preClipMin: cpuOut.preClipMin,
      preClipMax: cpuOut.preClipMax,
      iterationsUsed: cpuOut.iterationsUsed,
      objectiveInitial: cpuOut.objectiveInitial,
      objectiveSolverFinal: cpuOut.objectiveSolverFinal,
      objectiveFinal: cpuOut.objectiveFinal,
      primalResidual: cpuOut.primalResidual,
      dualResidual: cpuOut.dualResidual,
      converged: cpuOut.converged,
      computeBackend: 'webgpu' as const,
    });

    const baseArgs = {
      label: 'Strict Check',
      algorithmId: 'csf-perceptual-admm' as const,
      renderScale: 1,
      hdrMaxRadiance: 4.0,
      strength: DEFAULT_ALGORITHM_PARAMS.strength,
      simulateOtherEye: true,
      cpuDisplayed: cpuOut.displayed,
      cpuRetinal: cpuRet,
      cpuOtherEyeRetinal: cpuRet,
      cpuMetrics,
      cpuOut,
      cpuMs: 1,
    };

    // Valid complete response passes
    expect(evaluateWebGpuParityResult({ ...baseArgs, gpuRes: makeValidResponse() }).passed).toBe(true);

    // Missing displayedLinearRgba in HDR mode MUST FAIL (never silently skipped!)
    const missingDispLin = evaluateWebGpuParityResult({
      ...baseArgs,
      gpuRes: { ...makeValidResponse(), displayedLinearRgba: null },
    });
    expect(missingDispLin.passed).toBe(false);
    expect(missingDispLin.maxLinearHdrErr).toBe(Infinity);

    // Missing compensatedRetinalLinearRgba in HDR mode MUST FAIL
    const missingRetLin = evaluateWebGpuParityResult({
      ...baseArgs,
      gpuRes: { ...makeValidResponse(), compensatedRetinalLinearRgba: null },
    });
    expect(missingRetLin.passed).toBe(false);

    // Missing otherEyeRetinalRgba when simulateOtherEye is true MUST FAIL
    const missingOther = evaluateWebGpuParityResult({
      ...baseArgs,
      gpuRes: { ...makeValidResponse(), otherEyeRetinalRgba: null },
    });
    expect(missingOther.passed).toBe(false);

    // Mismatched objectiveSolverFinal MUST FAIL
    const badObjSolver = evaluateWebGpuParityResult({
      ...baseArgs,
      gpuRes: {
        ...makeValidResponse(),
        objectiveSolverFinal: (cpuOut.objectiveSolverFinal ?? 1) * 1.5,
      },
    });
    expect(badObjSolver.passed).toBe(false);
    expect(badObjSolver.diagnosticsMatch).toBe(false);
  });

  it('enforces bounded single-slot latest-wins scheduling in LatestWinsAsyncQueue', async () => {
    const queue = new LatestWinsAsyncQueue();
    const executed: number[] = [];
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((res) => {
      releaseFirst = res;
    });

    const promises: Array<Promise<number>> = [];
    for (let i = 0; i < 8; i++) {
      const id = i;
      promises.push(
        queue.enqueue(async () => {
          executed.push(id);
          if (id === 0) await firstGate;
          return id * 10;
        })
      );
    }

    // Jobs 1..6 MUST be immediately superseded while job 0 is in flight and job 7 holds the single waiting slot
    for (let i = 1; i <= 6; i++) {
      await expect(promises[i]).rejects.toBeInstanceOf(SupersededRequestError);
    }
    expect(queue.hasQueued).toBe(true);

    releaseFirst();
    await expect(promises[0]).resolves.toBe(0);
    await expect(promises[7]).resolves.toBe(70);
    expect(executed).toEqual([0, 7]);
  });

  it('penalizes extended-range HDR retinal overshoots in metrics instead of clamping them to SDR', () => {
    const ref = createSyntheticTextPattern(48, 48);
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 31 });

    // Create two test retinal images:
    //  A: identical to reference (perfect 60 dB PSNR, 0 ringing)
    //  B: identical except 15% of bright pixels overshoot to 1.65x SDR linear radiance
    const overshootImg: LinearRgbImage = {
      width: ref.width,
      height: ref.height,
      r: new Float32Array(ref.r),
      g: new Float32Array(ref.g),
      b: new Float32Array(ref.b),
    };
    for (let y = 10; y < 22; y++) {
      for (let x = 10; x < 34; x++) {
        const idx = y * ref.width + x;
        overshootImg.r[idx] = 1.65;
        overshootImg.g[idx] = 1.65;
        overshootImg.b[idx] = 1.65;
      }
    }

    const mPerfect = evaluateRetinalMetrics(ref, ref, psf, 180, 0, 0);
    const mOver = evaluateRetinalMetrics(ref, overshootImg, psf, 180, 0, 0);

    expect(mPerfect.psnrDb).toBeCloseTo(60, 4);
    expect(mPerfect.ringingOvershootIndex).toBe(0);
    // Extended-sRGB evaluation MUST catch and penalize >1.0 HDR overshoots (not clamp them to 1.0!)
    expect(mOver.psnrDb).toBeLessThan(35);
    expect(mOver.ringingOvershootIndex).toBeGreaterThan(0.01);
    expect(mOver.retinalPeakRadiance).toBeGreaterThan(1.6);
    expect(mOver.retinalHdrFraction).toBeGreaterThan(0.05);
  });

  it('preserves physical-scale consistency across 1× and 2× HiDPI and evaluates canonical-grid metrics identically', () => {
    expect(resolveScaledFirSize(15, 1)).toBe(15);
    expect(resolveScaledFirSize(15, 2)).toBe(29);

    const img1x = createSyntheticTextPattern(64, 64);
    // Exact 2x nearest-upsampled representation of the same physical 64x64 CSS pattern
    const w2 = 128;
    const h2 = 128;
    const r2 = new Float32Array(w2 * h2);
    const g2 = new Float32Array(w2 * h2);
    const b2 = new Float32Array(w2 * h2);
    for (let y = 0; y < h2; y++) {
      const sy = y >> 1;
      for (let x = 0; x < w2; x++) {
        const sx = x >> 1;
        const srcIdx = sy * 64 + sx;
        const dstIdx = y * w2 + x;
        r2[dstIdx] = img1x.r[srcIdx];
        g2[dstIdx] = img1x.g[srcIdx];
        b2[dstIdx] = img1x.b[srcIdx];
      }
    }
    const img2x: LinearRgbImage = { width: w2, height: h2, r: r2, g: g2, b: b2 };

    // Downsampling img2x back to canonical 64x64 recovers img1x exactly
    const down = resampleLinearToSize(img2x, 64, 64);
    let maxDownErr = 0;
    for (let i = 0; i < img1x.r.length; i++) {
      maxDownErr = Math.max(maxDownErr, Math.abs(down.r[i] - img1x.r[i]));
    }
    expect(maxDownErr).toBeLessThan(1e-6);

    const cfg1x = DEFAULT_OPTICAL_CONFIG;
    const cfg2x: OpticalConfig = { ...cfg1x, displayPpi: cfg1x.displayPpi * 2 };
    const psf1x = generatePsf(cfg1x, { maxKernelSize: 65 });
    const psf2x = generatePsf(cfg2x, { maxKernelSize: 129 });

    for (const alg of ['csf-perceptual-admm', 'bounded-tv-admm', 'realtime-fir', 'unsharp-mask'] as const) {
      const out1x = runAlgorithm(
        alg,
        img1x,
        { psf: psf1x, luminanceCdM2: cfg1x.displayLuminanceCdM2, maxDisplayRadiance: 1.0, pixelScale: 1 },
        DEFAULT_ALGORITHM_PARAMS
      );
      const out2x = runAlgorithm(
        alg,
        img2x,
        { psf: psf2x, luminanceCdM2: cfg2x.displayLuminanceCdM2, maxDisplayRadiance: 1.0, pixelScale: 2 },
        DEFAULT_ALGORITHM_PARAMS
      );
      const ret1x = simulateRetinalImage(out1x.displayed, psf1x, 1.0);
      const ret2x = simulateRetinalImage(out2x.displayed, psf2x, 1.0);
      const m1x = evaluateCanonicalRetinalMetrics(img1x, ret1x, psf1x, psf1x, 1, 180, out1x.clippedFraction, 0);
      const m2x = evaluateCanonicalRetinalMetrics(img2x, ret2x, psf2x, psf1x, 2, 180, out2x.clippedFraction, 0);

      // Physical-scale regularization keeps 1x and 2x canonical SSIM closely aligned
      expect(Math.abs(m2x.ssim - m1x.ssim)).toBeLessThan(0.06);
      expect(Number.isFinite(m2x.psnrDb)).toBe(true);
    }
  });

  it('preserves extended HDR radiance through mismatch sensitivity sweeps without clipping to [0, 1]', () => {
    const img = createSyntheticTextPattern(48, 48);
    const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 45 });
    const outHdr = runAlgorithm(
      'csf-perceptual-admm',
      img,
      { psf, luminanceCdM2: 180, maxDisplayRadiance: 3.0 },
      DEFAULT_ALGORITHM_PARAMS
    );
    const sweepHdr = runMismatchSensitivitySweep(img, outHdr.displayed, DEFAULT_OPTICAL_CONFIG, 'defocusD', 3.0);
    const sweepClipped = runMismatchSensitivitySweep(img, outHdr.displayed, DEFAULT_OPTICAL_CONFIG, 'defocusD', 1.0);

    const zeroHdr = sweepHdr.find((p) => p.deltaValue === 0)!;
    const zeroClip = sweepClipped.find((p) => p.deltaValue === 0)!;
    // Keeping HDR radiance unclipped at 3.0x preserves strictly higher retinal SSIM than clipping to 1.0x
    expect(zeroHdr.compensatedSsim).toBeGreaterThan(zeroClip.compensatedSsim);
  });

  it('classifies software fallback WebGPU adapters accurately so automatic preview stays on fast CPU workers', () => {
    expect(isSoftwareWebGpuAdapter({ isFallbackAdapter: true })).toBe(true);
    expect(isSoftwareWebGpuAdapter({ info: { isFallbackAdapter: true } })).toBe(true);
    expect(
      isSoftwareWebGpuAdapter({
        info: { vendor: 'google', description: 'SwiftShader Device (Subzero)' },
      })
    ).toBe(true);
    expect(
      isSoftwareWebGpuAdapter({ info: { vendor: 'mesa', description: 'llvmpipe (LLVM 17)' } })
    ).toBe(true);
    expect(
      isSoftwareWebGpuAdapter({
        info: { vendor: 'microsoft', description: 'Microsoft Basic Render Driver' },
      })
    ).toBe(true);
    expect(
      isSoftwareWebGpuAdapter({
        isFallbackAdapter: false,
        info: { vendor: 'apple', architecture: 'metal-3', description: 'Apple M1 Pro' },
      })
    ).toBe(false);
    expect(
      isSoftwareWebGpuAdapter({
        info: { vendor: 'nvidia', architecture: 'ampere', description: 'RTX 3080' },
      })
    ).toBe(false);
  });
});
