/**
 * Shared harness for the ClearSight compensation-effectiveness study.
 * Evaluates any display-signal transform ("method") by predicted letter acuity under
 * matched, mismatched and in-focus (corrected / "with glasses") viewing.
 *
 * Two phases keep the study tractable:
 *   1. computeSignals(): for each letter size, render the chart, run the method ONCE, simulate every
 *      viewing PSF, and store the noise-free neural letter windows (expensive, noise independent).
 *   2. thresholdsFromSignals(): Monte-Carlo 10-AFC proportion correct for a given internal noise
 *      (cheap; lets the noise calibration bisect without re-running optics).
 */
import { simulateRetinalImage } from '../../src/algorithms';
import {
  buildCalibrationConfigForResidual,
  generatePsf,
  type LinearRgbImage,
  type OpticalConfig,
  type PsfResult,
} from '../../src/optics';
import {
  buildLetterChart,
  extractLetterWindows,
  letterHeightPxForLogMar,
  letterProportionCorrect,
  neuralContrastImage,
  thresholdFromPsychometric,
  type ObserverKind,
} from '../../src/metrics/letterAcuity';

export type MethodFn = (src: LinearRgbImage, designPsf: PsfResult) => LinearRgbImage;

export interface ViewCondition {
  label: string;
  psf: PsfResult;
}

/**
 * Observer internal noise (contrast^2·deg^2): additive density plus a contrast-gain-control term
 * proportional to the mean squared neural contrast over the letter box (Foley/Legge-style
 * multiplicative noise), fitted by calibrateNoise() to two anchors (100% and 10% contrast acuity).
 */
export interface NoiseModel {
  add: number;
  mult: number;
}
/** Observer noise RNG seed. Held-out validation uses a different seed (an independent observer instance). */
export const OBSERVER_RUN = { seed: 9001 };

export const OBSERVER_NOISE: Record<ObserverKind, NoiseModel> = {
  ideal: { add: 1e-5, mult: 0 },
  sharp: { add: 1e-5, mult: 0 },
};

export function effectiveNoiseDensity(observed: Float64Array[], heightPx: number, model: NoiseModel): number {
  let e = 0;
  for (const o of observed) for (let i = 0; i < o.length; i++) e += o[i] * o[i];
  const c2box = e / observed.length / (heightPx * heightPx);
  return model.add + model.mult * c2box;
}

export function configForResidual(base: OpticalConfig, mD: number, cylD = 0, axisDeg = 0): OpticalConfig {
  return buildCalibrationConfigForResidual(base, mD, cylD, axisDeg);
}

export function psfFor(cfg: OpticalConfig, maxKernel = 65): PsfResult {
  return generatePsf(cfg, { maxKernelSize: maxKernel });
}

/** In-focus (fully corrected) viewing PSF for the same pupil/display geometry — "with glasses". */
export function inFocusPsf(base: OpticalConfig, maxKernel = 65): PsfResult {
  return psfFor(configForResidual(base, 0, 0, 0), maxKernel);
}

export interface SizeSignals {
  logMar: number;
  heightPx: number;
  sharp: Float64Array[]; // in-focus original letter templates
  views: Record<string, Float64Array[]>; // view label -> observed neural windows
  displayed?: LinearRgbImage;
}

export function computeSignals(args: {
  method: MethodFn;
  designPsf: PsfResult;
  views: ViewCondition[];
  focusPsf: PsfResult;
  ppd: number;
  luminance: number;
  logMars: number[];
  keepDisplayed?: boolean;
  /** Display peak (HDR headroom) the method may use; the eye sees displayed light clamped to [0, H]. */
  maxDisplayRadiance?: number;
}): SizeSignals[] {
  const kernel = Math.max(args.designPsf.size, args.focusPsf.size, ...args.views.map((v) => v.psf.size));
  const out: SizeSignals[] = [];
  for (const lm of args.logMars) {
    const h = letterHeightPxForLogMar(lm, args.ppd);
    if (h < 2.5) continue;
    const chart = buildLetterChart(h, kernel);
    const displayed = args.method(chart.image, args.designPsf);
    const sharpRetinal = simulateRetinalImage(chart.image, args.focusPsf, 1.0);
    const sharp = extractLetterWindows(
      neuralContrastImage(sharpRetinal, args.ppd, args.luminance, args.focusPsf.effectivePupilMm),
      chart
    );
    const views: Record<string, Float64Array[]> = {};
    for (const v of args.views) {
      const retinal = simulateRetinalImage(displayed, v.psf, args.maxDisplayRadiance ?? 1.0);
      views[v.label] = extractLetterWindows(
        neuralContrastImage(retinal, args.ppd, args.luminance, v.psf.effectivePupilMm),
        chart
      );
    }
    out.push({ logMar: lm, heightPx: h, sharp, views, displayed: args.keepDisplayed ? displayed : undefined });
  }
  return out.sort((a, b) => a.logMar - b.logMar);
}

export function pcFromSignals(
  sig: SizeSignals,
  view: string,
  obs: ObserverKind,
  ppd: number,
  trials = 300,
  noise: NoiseModel = OBSERVER_NOISE[obs]
): number {
  const observed = sig.views[view];
  const templates = obs === 'ideal' ? observed : sig.sharp;
  const density = effectiveNoiseDensity(observed, sig.heightPx, noise);
  return letterProportionCorrect(observed, templates, obs, density, ppd, trials, OBSERVER_RUN.seed);
}

export function thresholdFromSignals(
  sigs: SizeSignals[],
  view: string,
  obs: ObserverKind,
  ppd: number,
  trials = 300,
  noise: NoiseModel = OBSERVER_NOISE[obs]
): { logMar: number; censored: string; pcs: number[] } {
  const pcs = sigs.map((s) => pcFromSignals(s, view, obs, ppd, trials, noise));
  const t = thresholdFromPsychometric(
    sigs.map((s) => s.logMar),
    pcs,
    0.5
  );
  return { ...t, pcs };
}

export function logMarGrid(lo: number, hi: number, step = 0.05): number[] {
  const out: number[] = [];
  for (let v = lo; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1000) / 1000);
  return out;
}

function contrastMethod(c: number): MethodFn {
  return (s) => ({
    ...s,
    r: s.r.map((v) => 1 - c * (1 - v)),
    g: s.g.map((v) => 1 - c * (1 - v)),
    b: s.b.map((v) => 1 - c * (1 - v)),
  });
}

/**
 * Calibrate each observer's two-parameter internal noise so that an in-focus eye (with ocular LCA,
 * given pupil) at fine angular sampling (~124 px/deg, display not limiting) reaches
 *   - `target100` logMAR for 100% contrast letters (default -0.10, typical young-adult acuity), and
 *   - `target10` logMAR for 10% Weber-contrast letters (default +0.15, i.e. the ~0.25 logMAR loss
 *     typically reported for 10% low-contrast letter charts in young normal observers).
 * Without the multiplicative term the pure additive-noise observer loses ~0.5 logMAR at 10% contrast,
 * i.e. it would over-penalise any method that trades contrast for sharpness.
 */
export function calibrateNoise(
  base: OpticalConfig,
  target100 = -0.1,
  target10 = 0.15
): Record<ObserverKind, NoiseModel> {
  const cfg: OpticalConfig = { ...base, displayPpi: 300, viewingDistanceCm: 60 };
  const focus = inFocusPsf(cfg);
  const ppd = focus.residual.pixelsPerDegree;
  const mk = (c: number, grid: number[]) =>
    computeSignals({
      method: contrastMethod(c),
      designPsf: focus,
      views: [{ label: 'focus', psf: focus }],
      focusPsf: focus,
      ppd,
      luminance: base.displayLuminanceCdM2,
      logMars: grid,
    });
  const s100 = mk(1.0, logMarGrid(-0.35, 0.3, 0.025));
  const s10 = mk(0.1, logMarGrid(-0.2, 0.9, 0.025));
  for (const obs of ['ideal', 'sharp'] as ObserverKind[]) {
    const fitAdd = (mult: number): number => {
      let lo = -14;
      let hi = 2;
      for (let it = 0; it < 26; it++) {
        const mid = 0.5 * (lo + hi);
        const t = thresholdFromSignals(s100, 'focus', obs, ppd, 300, { add: Math.pow(10, mid), mult }).logMar;
        if (t > target100) hi = mid;
        else lo = mid;
      }
      return Math.pow(10, 0.5 * (lo + hi));
    };
    let lo = -8;
    let hi = 0; // log10 mult
    for (let it = 0; it < 18; it++) {
      const mid = 0.5 * (lo + hi);
      const mult = Math.pow(10, mid);
      const add = fitAdd(mult);
      const t = thresholdFromSignals(s10, 'focus', obs, ppd, 300, { add, mult }).logMar;
      // More multiplicative noise -> contrast matters less -> lower 10% threshold
      if (t > target10) lo = mid;
      else hi = mid;
    }
    const mult = Math.pow(10, 0.5 * (lo + hi));
    OBSERVER_NOISE[obs] = { add: fitAdd(mult), mult };
  }
  return { ...OBSERVER_NOISE };
}

/**
 * Legibility reserve (log10) at one text size: the factor by which the observer's internal noise
 * standard deviation could grow before identification falls to 50% correct. For a purely additive
 * noise observer this equals the letter *contrast reserve* (Whittaker & Lovie-Kitchin 1993), the
 * quantity that governs reading fluency and comfort for text above the acuity limit.
 */
export function legibilityReserveLog10(sig: SizeSignals, view: string, obs: ObserverKind, ppd: number, trials = 300): number {
  const base = OBSERVER_NOISE[obs];
  const pcAt = (logK: number) => {
    const k2 = Math.pow(10, 2 * logK);
    return pcFromSignals(sig, view, obs, ppd, trials, { add: base.add * k2, mult: base.mult * k2 });
  };
  if (pcAt(0) < 0.5) {
    let lo = -3;
    let hi = 0;
    for (let i = 0; i < 18; i++) {
      const mid = 0.5 * (lo + hi);
      if (pcAt(mid) >= 0.5) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }
  let lo = 0;
  let hi = 3;
  for (let i = 0; i < 18; i++) {
    const mid = 0.5 * (lo + hi);
    if (pcAt(mid) >= 0.5) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}
