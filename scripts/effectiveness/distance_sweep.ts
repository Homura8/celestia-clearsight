/**
 * "Move closer until it is readable" simulation (the test people naturally do with glasses off).
 *
 * A real uncorrected myopic eye (spectacle Rx, vertex distance, accommodation model from the app) views
 * text of a FIXED pixel size. As viewing distance d decreases, both the residual defocus and the angular
 * letter size change. For each method we find the largest distance at which the sharp-template observer
 * identifies >= 50% of letters (10-AFC), i.e. the "readable distance".
 *
 * Two designs are compared for each compensation method:
 *   - fixed:   the filter is designed once for the configured distance (what the app does unless the
 *              user updates the distance setting) and then viewed from every distance;
 *   - tracked: the filter is redesigned for the actual distance (ideal distance tracking).
 *
 *   npx tsx scripts/effectiveness/distance_sweep.ts [sphereD=-2] [ppi=110] [designCm=70] [letterPx=9]
 */
import {
  buildLegibilityEnsemble,
  DEFAULT_ALGORITHM_PARAMS,
  legibilitySpreadD,
  runAlgorithm,
  runLegibilityAdmm,
  simulateRetinalImage,
  type AlgorithmId,
  type PsfEnsembleMember,
} from '../../src/algorithms';
import { DEFAULT_OPTICAL_CONFIG, generatePsf, type LinearRgbImage, type OpticalConfig, type PsfResult } from '../../src/optics';
import {
  buildLetterChart,
  extractLetterWindows,
  letterProportionCorrect,
  neuralContrastImage,
} from '../../src/metrics/letterAcuity';
import { calibrateNoise, configForResidual, effectiveNoiseDensity, OBSERVER_NOISE } from './harness';

export interface SweepEye {
  sphereD: number;
  ppi: number;
  designCm: number;
  letterPx: number;
  pupilMm?: number;
}

export type DesignFn = (src: LinearRgbImage, psf: PsfResult, cfg: OpticalConfig) => LinearRgbImage;

export function eyeConfig(e: SweepEye, distanceCm: number): OpticalConfig {
  return {
    ...DEFAULT_OPTICAL_CONFIG,
    eye: { ...DEFAULT_OPTICAL_CONFIG.eye, sphereD: e.sphereD, cylinderD: 0 },
    otherEye: undefined,
    displayPpi: e.ppi,
    viewingDistanceCm: distanceCm,
    pupilDiameterMm: e.pupilMm ?? 3.5,
    autoPupilFromLuminance: false,
  };
}

const psfCache = new Map<string, PsfResult>();
export function psfAt(e: SweepEye, d: number, focus = false): PsfResult {
  const k = `${e.sphereD}|${e.ppi}|${e.pupilMm ?? 3.5}|${d}|${focus}`;
  if (!psfCache.has(k)) {
    const cfg = eyeConfig(e, d);
    psfCache.set(k, generatePsf(focus ? configForResidual(cfg, 0) : cfg, { maxKernelSize: 65 }));
  }
  return psfCache.get(k)!;
}

/** Proportion correct (sharp-template observer) for a displayed chart viewed from distance d. */
export function pcAt(
  e: SweepEye,
  d: number,
  chart: ReturnType<typeof buildLetterChart>,
  displayed: LinearRgbImage,
  trials = 200
): number {
  const psf = psfAt(e, d);
  const focus = psfAt(e, d, true);
  const ppd = psf.residual.pixelsPerDegree;
  const lum = DEFAULT_OPTICAL_CONFIG.displayLuminanceCdM2;
  const tmpl = extractLetterWindows(
    neuralContrastImage(simulateRetinalImage(chart.image, focus, 1), ppd, lum, focus.effectivePupilMm),
    chart
  );
  const obs = extractLetterWindows(
    neuralContrastImage(simulateRetinalImage(displayed, psf, 1), ppd, lum, psf.effectivePupilMm),
    chart
  );
  const density = effectiveNoiseDensity(obs, chart.letterHeightPx, OBSERVER_NOISE.sharp);
  return letterProportionCorrect(obs, tmpl, 'sharp', density, ppd, trials, 4242);
}

/** Largest distance (cm, interpolated) with pc >= 0.5, scanning from far to near. */
export function readableDistance(ds: number[], pcs: number[]): number {
  // ds sorted descending (far -> near)
  for (let i = 0; i < ds.length; i++) {
    if (pcs[i] >= 0.5) {
      if (i === 0) return ds[0];
      const t = (0.5 - pcs[i - 1]) / Math.max(1e-9, pcs[i] - pcs[i - 1]);
      return ds[i - 1] + t * (ds[i] - ds[i - 1]);
    }
  }
  return NaN;
}

export function legibilityDesign(opts: {
  alpha: number;
  lowFrac: number;
  spread: number;
  /** Design-blur error (D): the filter is designed for residual M + biasD (prescription/distance error). */
  biasD?: number;
  iterations?: number;
  tv?: number;
  csfFloor?: number;
}): DesignFn {
  return (src, psf, cfg) => {
    let center = psf;
    let designCfg = cfg;
    if (opts.biasD) {
      const m = Math.max(0, psf.residual.residualVectors.mD + opts.biasD);
      designCfg = configForResidual(cfg, m);
      center = generatePsf(designCfg, { maxKernelSize: 65 });
    }
    const ens: PsfEnsembleMember[] | undefined =
      opts.spread > 0 ? buildLegibilityEnsemble(designCfg, 65, center, opts.spread) : undefined;
    return runLegibilityAdmm(src, center, {
      targetContrast: opts.alpha,
      lowerHeadroomFraction: opts.lowFrac,
      ensemble: ens,
      luminanceCdM2: cfg.displayLuminanceCdM2,
      iterations: opts.iterations ?? 8,
      tvWeight: opts.tv,
      csfFloor: opts.csfFloor,
    }).displayed;
  };
}

export function dispatcherDesign(id: AlgorithmId): DesignFn {
  return (src, psf, cfg) =>
    runAlgorithm(
      id,
      src,
      {
        psf,
        luminanceCdM2: cfg.displayLuminanceCdM2,
        psfEnsemble:
          id === 'clearsight-legibility' || id === 'legibility-realtime'
            ? buildLegibilityEnsemble(cfg, 65, psf, legibilitySpreadD(id))
            : undefined,
      },
      DEFAULT_ALGORITHM_PARAMS
    ).displayed;
}

export function sweepMethod(
  e: SweepEye,
  design: DesignFn | null,
  distances: number[],
  mode: 'fixed' | 'tracked',
  trials = 200
): { pcs: number[]; readableCm: number } {
  const chart = buildLetterChart(e.letterPx, 65);
  const pcs: number[] = [];
  let fixedDisplayed: LinearRgbImage | null = null;
  if (design && mode === 'fixed') {
    fixedDisplayed = design(chart.image, psfAt(e, e.designCm), eyeConfig(e, e.designCm));
  }
  for (const d of distances) {
    const displayed = !design
      ? chart.image
      : mode === 'fixed'
        ? fixedDisplayed!
        : design(chart.image, psfAt(e, d), eyeConfig(e, d));
    pcs.push(pcAt(e, d, chart, displayed, trials));
  }
  return { pcs, readableCm: readableDistance(distances, pcs) };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const e: SweepEye = {
    sphereD: Number(process.argv[2] ?? -2),
    ppi: Number(process.argv[3] ?? 110),
    designCm: Number(process.argv[4] ?? 70),
    letterPx: Number(process.argv[5] ?? 9),
  };
  calibrateNoise({ ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false });
  const distances: number[] = [];
  for (let d = 120; d >= 30; d -= 5) distances.push(d);
  console.log(
    `eye ${e.sphereD} D, ${e.ppi} ppi, letters ${e.letterPx} px, design at ${e.designCm} cm; residual M at design ${psfAt(e, e.designCm).residual.residualVectors.mD.toFixed(2)} D`
  );
  console.log(`d(cm): ${distances.map((d) => String(d).padStart(4)).join('')}`);
  console.log(`M(D):  ${distances.map((d) => psfAt(e, d).residual.residualVectors.mD.toFixed(1).padStart(4)).join('')}`);
  const rows: Array<[string, DesignFn | null, 'fixed' | 'tracked']> = [
    ['Original', null, 'fixed'],
    ['Legibility shipped (fixed)', dispatcherDesign('clearsight-legibility'), 'fixed'],
    ['Legibility shipped (tracked)', dispatcherDesign('clearsight-legibility'), 'tracked'],
    ['Legibility-RT (fixed)', dispatcherDesign('legibility-realtime'), 'fixed'],
    ['CSF-ADMM (fixed)', dispatcherDesign('csf-perceptual-admm'), 'fixed'],
  ];
  for (const [name, fn, mode] of rows) {
    const r = sweepMethod(e, fn, distances, mode);
    console.log(`${name.padEnd(30)} readable at ${r.readableCm.toFixed(1)} cm | pc ${r.pcs.map((p) => p.toFixed(2)).join(' ')}`);
  }
}
