import { describe, expect, it } from 'vitest';
import {
  applyCompactKernel,
  compactKernelAffine,
  buildLegibilityEnsemble,
  buildLegibilityRealtimeKernel,
  createPaddedWorkspace,
  legibilityBackgroundLift,
  legibilityContextEnsemble,
  legibilityDarkLiftAmplitude,
  DEFAULT_ALGORITHM_PARAMS,
  legibilityTargetContrast,
  runAlgorithm,
  runLegibilityAdmm,
  runLegibilityFilterFft,
  resolveLegibilityFirSize,
  simulateRetinalImage,
} from '../src/algorithms';
import {
  buildLetterChart,
  createGaussianRng,
  extractLetterWindows,
  letterHeightPxForLogMar,
  letterProportionCorrect,
  neuralContrastImage,
  oklabChromaStats,
  rasterizeSloanLetter,
  SLOAN_LETTERS,
  thresholdFromPsychometric,
} from '../src/metrics/letterAcuity';
import {
  LEGIBILITY_DARK_BACKGROUND_LIFT,
  LEGIBILITY_DARK_LIFT_FLARE,
  LEGIBILITY_DARK_LIFT_MIN_CONTRAST,
  LEGIBILITY_DARK_LIFT_REF_BACKGROUND_Y,
  LEGIBILITY_DARK_LIFT_REF_TEXT_Y,
  LEGIBILITY_LOWER_HEADROOM_FRACTION,
  legibilitySpreadD,
} from '../src/algorithms/legibility';
import {
  buildWebGpuStartupChecks,
  evaluateWebGpuParityResult,
  WEBGPU_SUPPORTED_ALGORITHMS,
} from '../src/gpu/webgpuOpticalEngine';
import { evaluateCanonicalRetinalMetrics, evaluateReadingRetinalMetrics } from '../src/metrics/metrics';
import {
  linearRgbToRgba,
  buildCalibrationConfigForResidual,
  computeResidualRefraction,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  type OpticalConfig,
} from '../src/optics';

const BASE: OpticalConfig = {
  ...DEFAULT_OPTICAL_CONFIG,
  pupilDiameterMm: 3.5,
  autoPupilFromLuminance: false,
  displayPpi: 110,
  viewingDistanceCm: 60,
  psfModel: 'wave-polychromatic',
};

/** Noise model fitted by scripts/effectiveness/harness.ts calibrateNoise() (sharp-template observer). */
const SHARP_NOISE = { add: 1.21e-6, mult: 7.48e-5 };

function neuralWindows(chart: ReturnType<typeof buildLetterChart>, displayed: typeof chart.image, psf: ReturnType<typeof generatePsf>) {
  const retinal = simulateRetinalImage(displayed, psf, 1.0);
  return extractLetterWindows(
    neuralContrastImage(retinal, psf.residual.pixelsPerDegree, 180, psf.effectivePupilMm),
    chart
  );
}

function sharpObserverPc(
  observed: Float64Array[],
  templates: Float64Array[],
  heightPx: number,
  ppd: number
): number {
  let e = 0;
  for (const o of observed) for (let i = 0; i < o.length; i++) e += o[i] * o[i];
  const density = SHARP_NOISE.add + SHARP_NOISE.mult * (e / observed.length / (heightPx * heightPx));
  return letterProportionCorrect(observed, templates, 'sharp', density, ppd, 200, 7);
}

/** Aggregate range/finiteness over planes (one assertion instead of one per pixel: fast on CI runners). */
function planeStats(...planes: ArrayLike<number>[]): { nonFinite: number; min: number; max: number } {
  let nonFinite = 0;
  let min = Infinity;
  let max = -Infinity;
  for (const p of planes) {
    for (let i = 0; i < p.length; i++) {
      const v = p[i];
      if (!Number.isFinite(v)) nonFinite++;
      else {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
  }
  return { nonFinite, min, max };
}

/** Number of indices where two planes differ bit-for-bit. */
function countMismatches(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let c = a.length === b.length ? 0 : Math.max(a.length, b.length);
  for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) c++;
  return c;
}

describe('Computational letter-acuity observer (Watson & Ahumada-style)', () => {
  it('rasterises all 10 Sloan letters with plausible, distinct ink coverage', () => {
    const size = 50;
    const areas: number[] = [];
    const planes: Float32Array[] = [];
    for (let i = 0; i < SLOAN_LETTERS.length; i++) {
      const plane = new Float32Array(size * size);
      rasterizeSloanLetter(i, 40, 25, 25, plane, size, size);
      planes.push(plane);
      areas.push(plane.reduce((a, b) => a + b, 0) / (40 * 40));
    }
    for (const a of areas) {
      // Sloan letters cover roughly 35-60% of their 5x5 box
      expect(a).toBeGreaterThan(0.28);
      expect(a).toBeLessThan(0.65);
    }
    // Every pair of letters differs substantially (no duplicated glyph definitions)
    for (let i = 0; i < planes.length; i++) {
      for (let j = i + 1; j < planes.length; j++) {
        let diff = 0;
        for (let k = 0; k < planes[i].length; k++) diff += Math.abs(planes[i][k] - planes[j][k]);
        // C vs O differ only by the 1-stroke gap (~4% of the box): the classic confusable pair
        expect(diff / (40 * 40)).toBeGreaterThan(0.03);
      }
    }
  });

  it('interpolates psychometric thresholds and flags censoring honestly', () => {
    const t = thresholdFromPsychometric([0, 0.1, 0.2, 0.3], [0.1, 0.3, 0.7, 0.95], 0.5);
    expect(t.censored).toBe('none');
    expect(t.logMar).toBeCloseTo(0.15, 10);
    expect(thresholdFromPsychometric([0, 0.1], [0.9, 0.95]).censored).toBe('floor');
    expect(thresholdFromPsychometric([0, 0.1], [0.1, 0.2]).censored).toBe('ceiling');
    // Non-monotonic spurious-resolution bump at small sizes must not be reported as the threshold
    const nm = thresholdFromPsychometric([0, 0.1, 0.2, 0.3, 0.4], [0.6, 0.2, 0.3, 0.8, 0.99], 0.5);
    expect(nm.logMar).toBeGreaterThan(0.2);
  });

  it('Gaussian RNG is deterministic and approximately standard normal', () => {
    const a = createGaussianRng(42);
    const b = createGaussianRng(42);
    let sum = 0;
    let sum2 = 0;
    for (let i = 0; i < 20000; i++) {
      const v = a();
      expect(v).toBe(b());
      sum += v;
      sum2 += v * v;
    }
    expect(Math.abs(sum / 20000)).toBeLessThan(0.03);
    expect(Math.abs(sum2 / 20000 - 1)).toBeLessThan(0.04);
  });

  it('predicts worse letter identification under 1 D defocus than in focus, and decreasing accuracy with noise', () => {
    const focus = generatePsf(buildCalibrationConfigForResidual(BASE, 0), { maxKernelSize: 65 });
    const blurred = generatePsf(buildCalibrationConfigForResidual(BASE, 1.0), { maxKernelSize: 65 });
    const ppd = focus.residual.pixelsPerDegree;
    const h = letterHeightPxForLogMar(0.45, ppd);
    const chart = buildLetterChart(h, blurred.size);
    const sharp = neuralWindows(chart, chart.image, focus);
    const blur = neuralWindows(chart, chart.image, blurred);
    const pcFocus = sharpObserverPc(sharp, sharp, h, ppd);
    const pcBlur = sharpObserverPc(blur, sharp, h, ppd);
    expect(pcFocus).toBeGreaterThan(0.95);
    expect(pcBlur).toBeLessThan(pcFocus - 0.2);
    const lowNoise = letterProportionCorrect(blur, blur, 'ideal', 1e-7, ppd, 200, 3);
    const highNoise = letterProportionCorrect(blur, blur, 'ideal', 1e-4, ppd, 200, 3);
    expect(lowNoise).toBeGreaterThan(highNoise);
  });
});

describe('ClearSight Legibility pre-compensation (effectiveness study outcome)', () => {
  const myopic1D = buildCalibrationConfigForResidual(BASE, 1.0);
  const psf = generatePsf(myopic1D, { maxKernelSize: 65 });

  it('keeps achromatic text exactly achromatic under polychromatic LCA PSFs (no colour fringes)', () => {
    const chart = buildLetterChart(14, psf.size);
    const leg = runAlgorithm('clearsight-legibility', chart.image, { psf, luminanceCdM2: 180 });
    expect(countMismatches(leg.displayed.r, leg.displayed.g)).toBe(0);
    expect(countMismatches(leg.displayed.g, leg.displayed.b)).toBe(0);
    expect(oklabChromaStats(leg.displayed).p99Chroma).toBeLessThan(1e-6);
    // Documented diagnosis: independent per-channel solves under LCA create visible chroma on grey text
    const csf = runAlgorithm('csf-perceptual-admm', chart.image, { psf, luminanceCdM2: 180 });
    expect(oklabChromaStats(csf.displayed).p99Chroma).toBeGreaterThan(0.03);
  });

  it('maps strength monotonically to target contrast and stays inside the physical display range', () => {
    expect(legibilityTargetContrast(0)).toBe(1);
    expect(legibilityTargetContrast(1)).toBeCloseTo(0.4, 10);
    expect(legibilityTargetContrast(DEFAULT_ALGORITHM_PARAMS.strength)).toBeGreaterThan(0.45);
    expect(legibilityTargetContrast(DEFAULT_ALGORITHM_PARAMS.strength)).toBeLessThan(0.6);
    const chart = buildLetterChart(12, psf.size);
    for (const maxRad of [1, 2]) {
      const res = runAlgorithm('clearsight-legibility', chart.image, { psf, luminanceCdM2: 180, maxDisplayRadiance: maxRad });
      const st = planeStats(res.displayed.r, res.displayed.g, res.displayed.b);
      expect(st.nonFinite).toBe(0);
      expect(st.min).toBeGreaterThanOrEqual(0);
      expect(st.max).toBeLessThanOrEqual(maxRad);
    }
  });

  it('builds a ±0.25 D defocus ensemble whose residuals shift exactly and whose degenerate case equals the single-PSF solve', () => {
    const ens = buildLegibilityEnsemble(myopic1D, 65, psf);
    expect(ens).toHaveLength(3);
    const base = computeResidualRefraction(myopic1D).residualVectors.mD;
    expect(ens[0].psf.residual.residualVectors.mD).toBeCloseTo(base - 0.25, 10);
    expect(ens[2].psf.residual.residualVectors.mD).toBeCloseTo(base + 0.25, 10);
    // The offset PSF must equal a PSF generated from an explicit config at that residual
    const explicit = generatePsf(buildCalibrationConfigForResidual(BASE, 1.25), { maxKernelSize: 65 });
    let maxDiff = 0;
    for (let i = 0; i < explicit.luminancePsf.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(explicit.luminancePsf[i] - ens[2].psf.luminancePsf[i]));
    }
    expect(explicit.size).toBe(ens[2].psf.size);
    expect(maxDiff).toBeLessThan(1e-6);

    const chart = buildLetterChart(12, psf.size);
    const single = runLegibilityAdmm(chart.image, psf, { targetContrast: 0.5, luminanceCdM2: 180, iterations: 8 });
    const tripled = runLegibilityAdmm(chart.image, psf, {
      targetContrast: 0.5,
      luminanceCdM2: 180,
      iterations: 8,
      ensemble: [
        { psf, weight: 2 },
        { psf, weight: 1 },
      ],
    });
    let d = 0;
    for (let i = 0; i < single.luminancePlane.length; i++) {
      d = Math.max(d, Math.abs(single.luminancePlane[i] - tripled.luminancePlane[i]));
    }
    expect(d).toBeLessThan(1e-5);
  });

  it('improves predicted letter identification of supra-threshold text over the original and over CSF-ADMM under matched 1 D myopic blur', () => {
    const focus = generatePsf(buildCalibrationConfigForResidual(BASE, 0), { maxKernelSize: 65 });
    const ppd = psf.residual.pixelsPerDegree;
    // ~0.05 logMAR above the unmodified sharp-observer threshold (0.45 logMAR): small but readable text
    const h = letterHeightPxForLogMar(0.5, ppd);
    const chart = buildLetterChart(h, psf.size);
    const templates = neuralWindows(chart, chart.image, focus);
    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf);
    const pc = (id: 'unmodified' | 'clearsight-legibility' | 'csf-perceptual-admm') => {
      const out = runAlgorithm(id, chart.image, { psf, luminanceCdM2: 180, psfEnsemble: ensemble });
      return sharpObserverPc(neuralWindows(chart, out.displayed, psf), templates, h, ppd);
    };
    const pcOrig = pc('unmodified');
    const pcLeg = pc('clearsight-legibility');
    const pcCsf = pc('csf-perceptual-admm');
    expect(pcLeg).toBeGreaterThan(pcOrig + 0.1);
    expect(pcLeg).toBeGreaterThan(pcCsf);
  });

  it('closed-form legibility filter is achromatic, bounded and single-pass', () => {
    const chart = buildLetterChart(14, psf.size);
    const fft = runLegibilityFilterFft(chart.image, psf, { targetContrast: 0.5, luminanceCdM2: 180 });
    expect(countMismatches(fft.displayed.r, fft.displayed.b)).toBe(0);
    const st = planeStats(fft.displayed.r, fft.displayed.g, fft.displayed.b);
    expect(st.nonFinite).toBe(0);
    expect(st.min).toBeGreaterThanOrEqual(0);
    expect(st.max).toBeLessThanOrEqual(1);
    expect(fft.iterationsUsed).toBe(1);
  });

  it('sizes the real-time FIR from the blur footprint (15 → 29 taps) and scales it with HiDPI PSFs', () => {
    const fir = (mD: number, ppi = 110) =>
      resolveLegibilityFirSize(
        generatePsf(buildCalibrationConfigForResidual({ ...BASE, displayPpi: ppi }, mD), { maxKernelSize: ppi > 150 ? 129 : 65 })
      );
    expect(fir(0.25)).toBe(15);
    expect(fir(1.0)).toBe(21);
    expect(fir(1.5)).toBe(29);
    expect(fir(1.0, 220)).toBe(29); // same angular blur on a 2x backing grid → larger (capped) support
    for (const m of [0.25, 0.5, 1, 1.5, 3]) {
      const n = fir(m);
      expect(n % 2).toBe(1);
      expect(n).toBeGreaterThanOrEqual(15);
      expect(n).toBeLessThanOrEqual(29);
    }
  });

  it('real-time Legibility tier is achromatic, exact identity at strength 0, and equals the shared compact-kernel path', () => {
    const chart = buildLetterChart(14, psf.size);
    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf);
    const ctx = { psf, luminanceCdM2: 180, psfEnsemble: ensemble };
    const zero = runAlgorithm('legibility-realtime', chart.image, ctx, { ...DEFAULT_ALGORITHM_PARAMS, strength: 0 });
    expect(countMismatches(zero.displayed.r, chart.image.r)).toBe(0);
    expect(countMismatches(zero.displayed.g, chart.image.g)).toBe(0);
    expect(countMismatches(zero.displayed.b, chart.image.b)).toBe(0);

    const strength = DEFAULT_ALGORITHM_PARAMS.strength;
    const out = runAlgorithm('legibility-realtime', chart.image, ctx, { ...DEFAULT_ALGORITHM_PARAMS, strength });
    const kernel = buildLegibilityRealtimeKernel(psf, strength, 180, ensemble, 1, 1, resolveLegibilityFirSize(psf));
    expect(kernel.channels[0]).toBe(kernel.channels[2]); // one luminance kernel shared by R, G, B
    const ref = applyCompactKernel(chart.image, kernel, performance.now(), 'legibility-realtime');
    expect(countMismatches(out.displayed.r, out.displayed.b)).toBe(0);
    const st = planeStats(out.displayed.r, out.displayed.g, out.displayed.b);
    expect(st.nonFinite).toBe(0);
    expect(st.min).toBeGreaterThanOrEqual(0);
    expect(st.max).toBeLessThanOrEqual(1);
    expect(countMismatches(out.displayed.g, ref.displayed.g)).toBe(0);

    // Continuous low-strength ramp: 5% strength stays close to identity
    const low = runAlgorithm('legibility-realtime', chart.image, ctx, { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.05 });
    let lowDiff = 0;
    for (let i = 0; i < chart.image.g.length; i++) lowDiff = Math.max(lowDiff, Math.abs(low.displayed.g[i] - chart.image.g[i]));
    expect(lowDiff).toBeGreaterThan(0);
    expect(lowDiff).toBeLessThan(0.5);
  });

  it('routes both Legibility tiers to WebGPU and strictly checks the GPU Legibility ADMM primal residual', () => {
    expect(WEBGPU_SUPPORTED_ALGORITHMS.has('clearsight-legibility')).toBe(true);
    expect(WEBGPU_SUPPORTED_ALGORITHMS.has('legibility-realtime')).toBe(true);

    const chart = buildLetterChart(10, psf.size);
    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf);
    const cpuOut = runAlgorithm('clearsight-legibility', chart.image, { psf, luminanceCdM2: 180, psfEnsemble: ensemble });
    expect(cpuOut.iterationsUsed).toBe(8);
    expect(Number.isFinite(cpuOut.primalResidual)).toBe(true);
    const cpuRet = simulateRetinalImage(cpuOut.displayed, psf, 1);
    const cpuMetrics = evaluateCanonicalRetinalMetrics(chart.image, cpuRet, psf, psf, 1, 180, cpuOut.clippedFraction, 0);
    const gpuRes = (primalResidual: number | undefined) => ({
      type: 'single-result' as const,
      requestId: 0,
      width: chart.image.width,
      height: chart.image.height,
      renderScale: 1,
      maxDisplayRadiance: 1,
      peakRadiance: 1,
      hdrPixelFraction: 0,
      psf,
      previewPsf: psf,
      displayedRgba: linearRgbToRgba(cpuOut.displayed),
      unmodifiedRetinalRgba: linearRgbToRgba(cpuRet),
      compensatedRetinalRgba: linearRgbToRgba(cpuRet),
      unmodifiedMetrics: cpuMetrics,
      compensatedMetrics: cpuMetrics,
      preClipMin: cpuOut.preClipMin,
      preClipMax: cpuOut.preClipMax,
      iterationsUsed: cpuOut.iterationsUsed,
      primalResidual,
      computeBackend: 'webgpu' as const,
    });
    const args = {
      label: 'Legibility ADMM',
      algorithmId: 'clearsight-legibility' as const,
      renderScale: 1,
      hdrMaxRadiance: 1,
      strength: DEFAULT_ALGORITHM_PARAMS.strength,
      simulateOtherEye: false,
      cpuDisplayed: cpuOut.displayed,
      cpuRetinal: cpuRet,
      cpuOtherEyeRetinal: null,
      cpuMetrics,
      cpuOut,
      cpuMs: 1,
    };
    expect(evaluateWebGpuParityResult({ ...args, gpuRes: gpuRes(cpuOut.primalResidual) } as never).passed).toBe(true);
    // Near-black displayed tolerance: 4/255 passes for true-black Legibility, 6/255 fails, retinal bound unchanged
    const shifted = (codes: number) => {
      const res = gpuRes(cpuOut.primalResidual);
      const rgba = new Uint8ClampedArray(res.displayedRgba);
      const i = rgba.findIndex((v, k) => k % 4 === 0 && v <= 200);
      rgba[i] = Math.min(255, rgba[i] + codes);
      return { ...res, displayedRgba: rgba };
    };
    const near = evaluateWebGpuParityResult({ ...args, gpuRes: shifted(4) } as never);
    expect(near.maxDisplayedByteErr).toBe(4);
    expect(near.passed).toBe(true);
    expect(evaluateWebGpuParityResult({ ...args, gpuRes: shifted(6) } as never).passed).toBe(false);
    expect(evaluateWebGpuParityResult({ ...args, algorithmId: 'legibility-realtime', gpuRes: shifted(4) } as never).passed).toBe(false);
    expect(evaluateWebGpuParityResult({ ...args, gpuRes: gpuRes(undefined) } as never).diagnosticsMatch).toBe(false);
    expect(evaluateWebGpuParityResult({ ...args, gpuRes: gpuRes((cpuOut.primalResidual ?? 0) + 0.05) } as never).passed).toBe(false);
  });

  it('keeps default Legibility text at true display black with a ±0.125 D ADMM ensemble', () => {
    expect(LEGIBILITY_LOWER_HEADROOM_FRACTION).toBe(0);
    expect(legibilitySpreadD('clearsight-legibility')).toBe(0.125);
    expect(legibilitySpreadD('legibility-realtime')).toBe(0.25);
    const chart = buildLetterChart(14, psf.size);
    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf, legibilitySpreadD('clearsight-legibility'));
    const out = runAlgorithm('clearsight-legibility', chart.image, { psf, luminanceCdM2: 180, psfEnsemble: ensemble });
    // Letter interiors (source ink = 0) must stay at (or within 2/255 of) true black: no lifted grey floor.
    let inkN = 0;
    let inkNearBlack = 0;
    for (let i = 0; i < chart.image.r.length; i++) {
      if (chart.image.r[i] === 0) {
        inkN++;
        if (out.displayed.r[i] <= 2 / 255) inkNearBlack++;
      }
    }
    expect(inkN).toBeGreaterThan(100);
    expect(inkNearBlack / inkN).toBeGreaterThan(0.5);
    expect(planeStats(out.displayed.r).min).toBe(0);
  });

  it('lifts only dark local backgrounds (polarity-aware target) and improves dark-mode letter identification', () => {
    expect(LEGIBILITY_DARK_BACKGROUND_LIFT).toBe(0.2);
    const ppd = psf.residual.pixelsPerDegree;
    const h = letterHeightPxForLogMar(0.5, ppd);
    const light = buildLetterChart(h, psf.size, 'positive');
    const dark = buildLetterChart(h, psf.size, 'negative');
    const alpha = legibilityTargetContrast(DEFAULT_ALGORITHM_PARAMS.strength);
    const ws = createPaddedWorkspace(light.image.width, light.image.height, psf.size);
    const lum = (img: typeof light.image) => {
      const y = new Float32Array(img.r.length);
      for (let i = 0; i < y.length; i++) y[i] = 0.2126 * img.r[i] + 0.7152 * img.g[i] + 0.0722 * img.b[i];
      return y;
    };
    // Light page: exactly zero lift everywhere, so light-mode output and true-black text are unchanged.
    expect(planeStats(legibilityBackgroundLift(lum(light.image), ws, alpha, 1, 0.4)!).max).toBe(0);
    expect(legibilityBackgroundLift(lum(light.image), ws, alpha, 1, 0)).toBeNull();
    // Dark page: the background far from the letters gets the full (contrast-capped) lift.
    const darkLift = legibilityBackgroundLift(lum(dark.image), ws, alpha, 1, 0.4)!;
    expect(darkLift[0]).toBeCloseTo(legibilityDarkLiftAmplitude(alpha, 0.4), 3);

    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf, legibilitySpreadD('clearsight-legibility'));
    const v3 = runAlgorithm('clearsight-legibility', dark.image, { psf, luminanceCdM2: 180, psfEnsemble: ensemble }).displayed;
    expect(countMismatches(v3.r, v3.g) + countMismatches(v3.r, v3.b)).toBe(0); // still exactly achromatic
    const v2 = runLegibilityAdmm(dark.image, psf, {
      targetContrast: alpha, ensemble, luminanceCdM2: 180, iterations: 8, tvWeight: 0.001, lowerHeadroomFraction: 0, darkBackgroundLift: 0,
    }).displayed;
    // The dark background (source 0) is lifted on average by at least half the capped amplitude over v2.
    let bgV2 = 0;
    let bgV3 = 0;
    let bgN = 0;
    for (let i = 0; i < dark.image.g.length; i++) {
      if (dark.image.g[i] === 0) {
        bgV2 += v2.g[i];
        bgV3 += v3.g[i];
        bgN++;
      }
    }
    expect((bgV3 - bgV2) / bgN).toBeGreaterThan(0.5 * legibilityDarkLiftAmplitude(alpha, LEGIBILITY_DARK_BACKGROUND_LIFT));
    const focus = generatePsf(buildCalibrationConfigForResidual(BASE, 0), { maxKernelSize: 65 });
    const templates = neuralWindows(dark, dark.image, focus);
    const pcV2 = sharpObserverPc(neuralWindows(dark, v2, psf), templates, h, ppd);
    const pcV3 = sharpObserverPc(neuralWindows(dark, v3, psf), templates, h, ppd);
    expect(pcV3).toBeGreaterThan(pcV2);
  });

  it('caps the dark-page lift so reference grey text keeps 4.5:1 in the target', () => {
    const yt = LEGIBILITY_DARK_LIFT_REF_TEXT_Y;
    const yb = LEGIBILITY_DARK_LIFT_REF_BACKGROUND_Y;
    const f = LEGIBILITY_DARK_LIFT_FLARE;
    const ratio = (a: number, l: number) => (l + a * yt + f) / (l + a * yb + f);
    for (const strength of [0.3, 0.5, 0.6, 0.78, 1]) {
      const a = legibilityTargetContrast(strength);
      const amp = legibilityDarkLiftAmplitude(a, LEGIBILITY_DARK_BACKGROUND_LIFT);
      expect(amp).toBeGreaterThanOrEqual(0);
      expect(amp).toBeLessThanOrEqual(LEGIBILITY_DARK_BACKGROUND_LIFT * (1 - a) + 1e-15);
      if (amp < LEGIBILITY_DARK_BACKGROUND_LIFT * (1 - a)) expect(ratio(a, amp)).toBeCloseTo(LEGIBILITY_DARK_LIFT_MIN_CONTRAST, 10);
      else expect(ratio(a, amp)).toBeGreaterThanOrEqual(LEGIBILITY_DARK_LIFT_MIN_CONTRAST);
    }
    // Weak strengths are untouched; the default 60% is capped (0.072 -> about 0.041).
    expect(legibilityDarkLiftAmplitude(legibilityTargetContrast(0.3), 0.2)).toBeCloseTo(0.2 * 0.18, 12);
    expect(legibilityDarkLiftAmplitude(legibilityTargetContrast(0.6), 0.2)).toBeCloseTo(0.041, 3);
    expect(legibilityDarkLiftAmplitude(legibilityTargetContrast(0.6), 0.2, 0)).toBeCloseTo(0.072, 12);
  });

  it('runs Legibility-RT v2 at true black through one explicit display affine shared by every backend', () => {
    const ensemble = buildLegibilityEnsemble(myopic1D, 65, psf, legibilitySpreadD('legibility-realtime'));
    const firSize = resolveLegibilityFirSize(psf);
    const alpha = legibilityTargetContrast(0.78);
    for (const maxRadiance of [1, 2]) {
      const k = buildLegibilityRealtimeKernel(psf, 0.78, 180, ensemble, maxRadiance, 1, firSize);
      // out = 0 + alpha * (K * src): same target mapping as the ADMM tier, independent of HDR headroom
      expect(k.affine?.cLow).toBe(0);
      expect(k.affine?.cSpan).toBeCloseTo(alpha, 12);
      expect(compactKernelAffine(k, maxRadiance)).toEqual(k.affine);
    }
    // Legacy contract (RT-FIR and kernels without an affine) is unchanged: cLow = 0.65 h, cSpan = 1 - h - cLow in SDR
    expect(compactKernelAffine({ headroom: 0.1 }, 1)).toEqual({ cLow: 0.065, cSpan: 1 - 0.1 - 0.065 });
    expect(compactKernelAffine({ headroom: 0.1 }, 2).cSpan).toBeCloseTo(1 - 0.065, 12);
    // Identity at strength 0 stays bit-exact
    const id = buildLegibilityRealtimeKernel(psf, 0, 180, ensemble, 1, 1, firSize);
    expect(compactKernelAffine(id, 1)).toEqual({ cLow: 0, cSpan: 1 });

    // Letter interiors stay at true black on the CPU reference (no lifted grey floor)
    const chart = buildLetterChart(14, psf.size);
    const out = runAlgorithm('legibility-realtime', chart.image, { psf, luminanceCdM2: 180, psfEnsemble: ensemble });
    let inkN = 0;
    let inkNearBlack = 0;
    for (let i = 0; i < chart.image.r.length; i++) {
      if (chart.image.r[i] === 0) {
        inkN++;
        if (out.displayed.r[i] <= 2 / 255) inkNearBlack++;
      }
    }
    expect(inkN).toBeGreaterThan(100);
    expect(inkNearBlack / inkN).toBeGreaterThan(0.5);
    expect(planeStats(out.displayed.r, out.displayed.g, out.displayed.b).min).toBe(0);
    expect(countMismatches(out.displayed.r, out.displayed.g)).toBe(0);
  });

  it('builds the same Legibility design ensemble on every execution path (worker, GPU, UI fallbacks, study)', () => {
    for (const id of ['clearsight-legibility', 'legibility-realtime'] as const) {
      const viaHelper = legibilityContextEnsemble(id, myopic1D, 65, psf)!;
      const reference = buildLegibilityEnsemble(myopic1D, 65, psf, legibilitySpreadD(id));
      expect(viaHelper.length).toBe(3);
      expect(viaHelper[1].psf).toBe(psf);
      for (let m = 0; m < 3; m++) {
        expect(viaHelper[m].weight).toBe(reference[m].weight);
        expect(countMismatches(viaHelper[m].psf.luminancePsf, reference[m].psf.luminancePsf)).toBe(0);
      }
    }
    // Every other algorithm runs without an ensemble
    expect(legibilityContextEnsemble('csf-perceptual-admm', myopic1D, 65, psf)).toBeUndefined();
    expect(legibilityContextEnsemble('realtime-fir', myopic1D, 65, psf)).toBeUndefined();
  });

  it('verifies both default Legibility paths in the WebGPU startup self-check', () => {
    const ids = buildWebGpuStartupChecks().map((c) => c.algorithmId);
    expect(ids).toContain('clearsight-legibility');
    expect(ids).toContain('legibility-realtime');
    for (const id of ids) expect(WEBGPU_SUPPORTED_ALGORITHMS.has(id)).toBe(true);
  });

  it('reading-detail previews skip fidelity metrics but report the same canonical retinal HDR peak', () => {
    const w = 64;
    const h = 48;
    for (const scale of [1, 2]) {
      const W = w * scale;
      const H = h * scale;
      const mk = (f: (i: number) => number) => {
        const p = new Float32Array(W * H);
        for (let i = 0; i < p.length; i++) p[i] = f(i);
        return p;
      };
      const ref = { width: W, height: H, r: mk((i) => (i % 7 < 3 ? 0 : 1)), g: mk((i) => (i % 7 < 3 ? 0 : 1)), b: mk((i) => (i % 7 < 3 ? 0 : 1)) };
      const ret = { width: W, height: H, r: mk((i) => 0.2 + 1.4 * ((i * 37) % 101) / 101), g: mk(() => 0.5), b: mk(() => 0.5) };
      const full = evaluateCanonicalRetinalMetrics(ref, ret, psf, psf, scale, 180, 0.1, 5);
      const reading = evaluateReadingRetinalMetrics(ret, scale, 0.1, 5);
      expect(reading.retinalPeakRadiance).toBe(full.retinalPeakRadiance);
      expect(reading.retinalHdrFraction).toBe(full.retinalHdrFraction);
      expect(reading.clippedDisplayedFraction).toBe(0.1);
      expect(reading.computeTimeMs).toBe(5);
      expect(Number.isNaN(reading.ssim) && Number.isNaN(reading.psnrDb) && Number.isNaN(reading.csfFidelityScore)).toBe(true);
    }
  });
});
