import { describe, expect, it } from 'vitest';
import {
  ALGORITHM_CATALOG,
  convolvePlaneCircular,
  convolvePlaneFft,
  convolvePlaneReflectAdjoint,
  DEFAULT_ALGORITHM_PARAMS,
  designCompactInverseKernel,
  reflectIndex,
  runAlgorithm,
  runRealtimeFirPrecompensation,
  simulateRetinalImage,
  type AlgorithmId,
} from '../src/algorithms';
import {
  computeMnreadMetrics,
  evaluateRetinalMetrics,
  logMarToSnellen,
  mnreadDistanceCorrectionLogMar,
  runMismatchSensitivitySweep,
} from '../src/metrics/metrics';
import {
  binomialTailProbability,
  fisherYatesShuffle,
  scoreLandolt4Afc,
} from '../src/metrics/psychophysics';
import {
  CLINICAL_PRESETS,
  DEFAULT_HOA,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  type LinearRgbImage,
  type OpticalConfig,
} from '../src/optics';
import { MNREAD_SENTENCES } from '../src/stimuli/generators';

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
    // Partial range (0.1..0.6) MUST NOT report clinical full-range RAI
    expect(summary.coversFullRaiRange).toBe(false);
    expect(summary.readingAccessibilityIndex).toBeNull();
  });

  it('verifies all 24 standardized reading sentences have strictly 60 characters (= 10.0 standard words)', () => {
    expect(MNREAD_SENTENCES.length).toBeGreaterThanOrEqual(24);
    for (const s of MNREAD_SENTENCES) {
      const normalized = s.replace(/\n/g, ' ');
      expect(normalized.length).toBe(60);
    }
  });

  it('enforces statistically defensible 4AFC Landolt C scoring and blocks post-failure lucky jumps', () => {
    // 5 trials, pass >= 4 at p=0.25 -> exact false positive rate 1.5625%
    expect(binomialTailProbability(5, 4, 0.25)).toBeCloseTo(0.015625, 8);
    expect(binomialTailProbability(3, 2, 0.25)).toBeCloseTo(0.15625, 8);

    const levels = [0.6, 0.45, 0.3, 0.15, 0.0, -0.1];
    // Observer passes 0.6 (5/5) & 0.45 (4/5), fails 0.3 (1/5), then gets lucky 4/5 at 0.15
    const responses = [
      ...Array.from({ length: 5 }, () => ({ logMar: 0.6, correct: true })),
      ...Array.from({ length: 4 }, () => ({ logMar: 0.45, correct: true })),
      { logMar: 0.45, correct: false },
      { logMar: 0.3, correct: true },
      ...Array.from({ length: 4 }, () => ({ logMar: 0.3, correct: false })),
      ...Array.from({ length: 4 }, () => ({ logMar: 0.15, correct: true })),
      { logMar: 0.15, correct: false },
    ];
    const scored = scoreLandolt4Afc(responses, levels, 5, 4);
    // Contiguous strict threshold MUST stop at 0.45 (never skip failed 0.30 to 0.15!)
    expect(scored.strictPassedLogMar).toBeCloseTo(0.45, 3);
    expect(scored.spearmanKarberLogMar).toBeGreaterThan(0.15);
    expect(scored.spearmanKarberLogMar).toBeLessThan(0.5);
    expect(scored.standardErrorLogMar).toBeGreaterThan(0);

    // Unbiased Fisher-Yates shuffle preserves exact element multiset
    const arr = [1, 2, 3, 4, 5, 6, 7, 8];
    const shuf = fisherYatesShuffle(arr);
    expect([...shuf].sort((a, b) => a - b)).toEqual(arr);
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

  it('converges ADMM objective monotonically and matches an independent spatial Projected Gradient Descent reference', () => {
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
    const params = {
      ...DEFAULT_ALGORITHM_PARAMS,
      strength: 0.85,
      contrastHeadroom: 0.1,
      tvWeight: 0.008,
      admmIterations: 28,
    };

    const admmRes = runAlgorithm('bounded-tv-admm', src, { psf, luminanceCdM2: 180 }, params);
    expect(admmRes.objectiveInitial).toBeDefined();
    expect(admmRes.objectiveFinal).toBeDefined();
    expect(admmRes.objectiveFinal!).toBeLessThan(admmRes.objectiveInitial!);
    expect(admmRes.primalResidual!).toBeLessThan(0.05);
    expect(admmRes.converged).toBe(true);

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

  it('approaches exact identity at strength = 0 across ALL 9 algorithms', () => {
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
  });
});
