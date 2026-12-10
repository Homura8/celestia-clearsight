/**
 * ClearSight Compensation-Effectiveness Study (reproducible; see docs/COMPENSATION_EFFECTIVENESS.md).
 *
 *   npx tsx scripts/effectiveness/run_study.ts <conditionId> [--quick] [--production]
 *
 * --production evaluates only the shipped configurations (the dispatcher's 'clearsight-legibility',
 * 'legibility-realtime', the closed-form FFT tier and the CSF-ADMM/Original references) and merges
 * them into an existing results file (same reserve sizes), replacing rows with the same method name.
 *
 * For one optical/display condition, evaluates every method under matched, mismatched (±0.25/±0.5 D)
 * and in-focus ("with glasses") viewing, reporting:
 *   - predicted letter acuity threshold (logMAR, 10-AFC Sloan, ideal & sharp-template observers)
 *   - legibility (contrast) reserve at two supra-threshold text sizes (log10)
 *   - displayed Oklab chroma p99 (colour fringes on achromatic text)
 *   - CPU time per 256x256 frame
 * Writes JSON to scripts/effectiveness/results/<conditionId>.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm, type AlgorithmId } from '../../src/algorithms';
import { runLegibilityAdmm, runLegibilityFilterFft, type PsfEnsembleMember } from '../../src/algorithms/legibilityAdmm';
import { LEGIBILITY_ADMM_SPREAD_D, legibilityTargetContrast } from '../../src/algorithms/legibility';
import { oklabChromaStats } from '../../src/metrics/letterAcuity';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import {
  calibrateNoise,
  computeSignals,
  configForResidual,
  legibilityReserveLog10,
  logMarGrid,
  OBSERVER_NOISE,
  psfFor,
  thresholdFromSignals,
  type MethodFn,
} from './harness';

export interface StudyCondition {
  id: string;
  label: string;
  displayPpi: number;
  viewingDistanceCm: number;
  pupilMm: number;
  residualMD: number;
  cylD: number;
  axisDeg: number;
  maxKernel: number;
}

export const CONDITIONS: StudyCondition[] = [
  { id: 'desk-myopia-0.5', label: 'Desktop 110 ppi @60 cm, +0.50 D myopic', displayPpi: 110, viewingDistanceCm: 60, pupilMm: 3.5, residualMD: 0.5, cylD: 0, axisDeg: 0, maxKernel: 65 },
  { id: 'desk-myopia-1.0', label: 'Desktop 110 ppi @60 cm, +1.00 D myopic', displayPpi: 110, viewingDistanceCm: 60, pupilMm: 3.5, residualMD: 1.0, cylD: 0, axisDeg: 0, maxKernel: 65 },
  { id: 'desk-myopia-1.5', label: 'Desktop 110 ppi @60 cm, +1.50 D myopic', displayPpi: 110, viewingDistanceCm: 60, pupilMm: 3.5, residualMD: 1.5, cylD: 0, axisDeg: 0, maxKernel: 65 },
  { id: 'desk-presby-1.0', label: 'Desktop 110 ppi @50 cm, −1.00 D hyperopic/presbyopic', displayPpi: 110, viewingDistanceCm: 50, pupilMm: 3.5, residualMD: -1.0, cylD: 0, axisDeg: 0, maxKernel: 65 },
  { id: 'desk-astig-1.25', label: 'Desktop 110 ppi @60 cm, −1.25 D × 180 astigmatism (M = 0)', displayPpi: 110, viewingDistanceCm: 60, pupilMm: 3.5, residualMD: 0, cylD: -1.25, axisDeg: 180, maxKernel: 65 },
  { id: 'hidpi-myopia-1.0', label: 'HiDPI laptop 2× (254 ppi) @55 cm, +1.00 D myopic', displayPpi: 254, viewingDistanceCm: 55, pupilMm: 3.5, residualMD: 1.0, cylD: 0, axisDeg: 0, maxKernel: 129 },
];

const ENSEMBLE_25: Array<[number, number]> = [[-0.25, 1], [0, 1], [0.25, 1]];

function main() {
  const id = process.argv[2];
  const quick = process.argv.includes('--quick');
  const productionOnly = process.argv.includes('--production');
  const cond = CONDITIONS.find((c) => c.id === id);
  if (!cond) {
    console.error(`Unknown condition ${id}. Options: ${CONDITIONS.map((c) => c.id).join(', ')}`);
    process.exit(1);
  }
  const t0 = performance.now();
  const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: cond.pupilMm, autoPupilFromLuminance: false };
  const noise = calibrateNoise(base);
  const disp: OpticalConfig = { ...base, displayPpi: cond.displayPpi, viewingDistanceCm: cond.viewingDistanceCm };
  const cache = new Map<string, PsfResult>();
  const P = (dM: number, inFocus = false) => {
    const k = inFocus ? 'focus' : dM.toFixed(3);
    if (!cache.has(k)) {
      cache.set(
        k,
        inFocus
          ? psfFor(configForResidual(disp, 0, 0, 0), cond.maxKernel)
          : psfFor(configForResidual(disp, cond.residualMD + dM, cond.cylD, cond.axisDeg), cond.maxKernel)
      );
    }
    return cache.get(k)!;
  };
  const design = P(0);
  const focus = P(0, true);
  const ppd = design.residual.pixelsPerDegree;
  const views = [
    { label: 'matched', psf: design },
    { label: '+0.25', psf: P(0.25) },
    { label: '-0.25', psf: P(-0.25) },
    { label: '+0.5', psf: P(0.5) },
    { label: '-0.5', psf: P(-0.5) },
    { label: 'focus', psf: focus },
  ];
  const alg = (aid: AlgorithmId): MethodFn => (src, psf) =>
    runAlgorithm(aid, src, { psf, luminanceCdM2: 180 }, DEFAULT_ALGORITHM_PARAMS).displayed;
  const leg = (alpha: number, ens?: Array<[number, number]>): MethodFn => (src, psf) =>
    runLegibilityAdmm(src, psf, {
      targetContrast: alpha,
      luminanceCdM2: 180,
      ensemble: ens ? ens.map(([d, w]): PsfEnsembleMember => ({ psf: P(d), weight: w })) : undefined,
    }).displayed;
  // Shipped configurations, exactly as the worker dispatches them (default strength → α = 1 − 0.6·s, ±0.25 D ensemble)
  const prodEnsemble = (spread = 0.25): PsfEnsembleMember[] => [-spread, 0, spread].map((d) => ({ psf: P(d), weight: 1 }));
  const prod = (aid: AlgorithmId): MethodFn => (src, psf) =>
    runAlgorithm(
      aid,
      src,
      { psf, luminanceCdM2: 180, psfEnsemble: prodEnsemble(aid === 'clearsight-legibility' ? LEGIBILITY_ADMM_SPREAD_D : 0.25) },
      DEFAULT_ALGORITHM_PARAMS
    ).displayed;
  const prodAlpha = legibilityTargetContrast(DEFAULT_ALGORITHM_PARAMS.strength);
  const productionMethods: Array<[string, MethodFn]> = [
    ['ClearSight Legibility (shipped, 8 it)', prod('clearsight-legibility')],
    ['Legibility v1 (black-lift, ±0.25 D, tv 0.004)', leg(prodAlpha, ENSEMBLE_25)],
    ['Legibility FFT filter (α0.53 ±0.25D)', (src, psf) =>
      runLegibilityFilterFft(src, psf, { targetContrast: prodAlpha, luminanceCdM2: 180, ensemble: prodEnsemble(), identityPrior: 0.08, smoothness: 0.01 }).displayed],
    ['Legibility-RT FIR (shipped)', prod('legibility-realtime')],
  ];
  const methods: Array<[string, MethodFn]> = productionOnly ? [['Original', (s) => s], ...productionMethods] : [
    ['Original', (s) => s],
    ['Unsharp (generic)', alg('unsharp-mask')],
    ['CSF-ADMM (current default)', alg('csf-perceptual-admm')],
    ['TV-ADMM', alg('bounded-tv-admm')],
    ['RT-FIR', alg('realtime-fir')],
    ['Wiener-Clip', alg('wiener-clipped')],
    ['Legibility α0.70', leg(0.7)],
    ['Legibility α0.50', leg(0.5)],
    ['Legibility α0.35', leg(0.35)],
    ['Legibility α0.70 ±0.25D', leg(0.7, ENSEMBLE_25)],
    ['Legibility α0.50 ±0.25D', leg(0.5, ENSEMBLE_25)],
    ['Legibility α0.35 ±0.25D', leg(0.35, ENSEMBLE_25)],
    ...productionMethods,
  ];
  const grid = logMarGrid(-0.1, 1.3, quick ? 0.1 : 0.05);
  const results: Record<string, unknown>[] = [];
  let reserveSizes: number[] = [];
  for (const [name, fn] of methods) {
    const t1 = performance.now();
    const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: grid, keepDisplayed: true });
    const acuity: Record<string, { ideal: number; sharp: number; censoredIdeal: string; censoredSharp: string }> = {};
    for (const v of views) {
      const a = thresholdFromSignals(sigs, v.label, 'ideal', ppd);
      const b = thresholdFromSignals(sigs, v.label, 'sharp', ppd);
      acuity[v.label] = { ideal: a.logMar, sharp: b.logMar, censoredIdeal: a.censored, censoredSharp: b.censored };
    }
    if (name === 'Original') {
      const t = acuity.matched.sharp;
      reserveSizes = [Math.round((t + 0.1) * 100) / 100, Math.round((t + 0.25) * 100) / 100];
    }
    const reserve: Record<string, Record<string, { ideal: number; sharp: number }>> = {};
    for (const lm of reserveSizes) {
      const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [lm] });
      reserve[lm.toFixed(2)] = {};
      for (const v of views) {
        reserve[lm.toFixed(2)][v.label] = {
          ideal: legibilityReserveLog10(sig, v.label, 'ideal', ppd),
          sharp: legibilityReserveLog10(sig, v.label, 'sharp', ppd),
        };
      }
    }
    const mid = sigs.find((s) => s.logMar >= acuity.matched.sharp) ?? sigs[Math.floor(sigs.length / 2)];
    const chroma = oklabChromaStats(mid.displayed!);
    // Timing on a representative 256x256 frame
    const frame = { width: 256, height: 256, r: new Float32Array(65536).fill(1), g: new Float32Array(65536).fill(1), b: new Float32Array(65536).fill(1) };
    for (let i = 0; i < 65536; i += 7) { frame.r[i] = 0; frame.g[i] = 0; frame.b[i] = 0; }
    const tt = performance.now();
    fn(frame, design);
    const timeMs = performance.now() - tt;
    results.push({ method: name, acuity, reserve, chromaP99: chroma.p99Chroma, chromaMeanSignedB: chroma.meanSignedB, timeMs256: timeMs });
    console.log(
      `${name.padEnd(26)} matched ${acuity.matched.ideal.toFixed(2)}/${acuity.matched.sharp.toFixed(2)}  focus ${acuity.focus.sharp.toFixed(2)}  ` +
        `res@${reserveSizes[0]} ${reserve[reserveSizes[0].toFixed(2)].matched.sharp.toFixed(2)}  chroma ${chroma.p99Chroma.toFixed(3)}  ${timeMs.toFixed(0)}ms  (${((performance.now() - t1) / 1000).toFixed(0)}s)`
    );
  }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results');
  const file = path.join(dir, `${cond.id}.json`);
  if (productionOnly && fs.existsSync(file)) {
    // Merge: keep exploratory rows, replace/append shipped rows. Reserve sizes derive from 'Original' and are identical.
    const prev = JSON.parse(fs.readFileSync(file, 'utf8')) as { reserveSizes: number[]; results: Array<{ method: string }> };
    if (JSON.stringify(prev.reserveSizes) !== JSON.stringify(reserveSizes)) {
      console.warn(`reserve sizes differ (${prev.reserveSizes} vs ${reserveSizes}); writing ${cond.id}.production.json instead`);
    } else {
      const names = new Set(results.map((r) => r.method as string));
      const merged = [...prev.results.filter((r) => !names.has(r.method)), ...results.filter((r) => r.method !== 'Original')];
      const original = results.find((r) => r.method === 'Original');
      const idx = merged.findIndex((r) => r.method === 'Original');
      if (original && idx < 0) merged.unshift(original as { method: string });
      fs.writeFileSync(file, JSON.stringify({ ...prev, results: merged }, null, 1));
      console.log(`merged ${results.length - 1} shipped rows into ${cond.id}.json`);
      return;
    }
  }
  const out = {
    condition: cond,
    pixelsPerDegree: ppd,
    designPsf: { size: design.size, required: design.requiredKernelSize, reliability: design.modelReliability, firstNullCpd: design.mtf.firstNearNullCpd },
    observerNoise: noise,
    reserveSizes,
    generatedWith: { grid: quick ? 0.1 : 0.05, trialsPerLetter: 300 },
    results,
  };
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(productionOnly && fs.existsSync(file) ? file.replace(/\.json$/, '.production.json') : file, JSON.stringify(out, null, 1));
  console.log(`done ${cond.id} in ${((performance.now() - t0) / 1000).toFixed(0)}s; noise=${JSON.stringify(OBSERVER_NOISE)}`);
}

if (import.meta.url === `file://${process.argv[1]}`) main();
