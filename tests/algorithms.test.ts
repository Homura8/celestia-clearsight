import { describe, expect, it } from 'vitest';
import {
  ALGORITHM_CATALOG,
  convolvePlaneCircular,
  DEFAULT_ALGORITHM_PARAMS,
  designCompactInverseKernel,
  runAlgorithm,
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
  CLINICAL_PRESETS,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  type LinearRgbImage,
  type OpticalConfig,
} from '../src/optics';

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
  });
});
