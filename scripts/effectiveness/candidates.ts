/**
 * Compare Legibility ADMM design candidates under the full study views (matched, ±0.25/±0.5 D mismatch,
 * in-focus "with glasses") for one condition. Used to choose the deep-black / distance-matched redesign.
 *
 *   npx tsx scripts/effectiveness/candidates.ts <conditionId> [--rt]
 *
 * --rt compares Legibility-RT FIR (single-pass tier) variants instead of ADMM variants.
 */
import { runLegibilityAdmm, type PsfEnsembleMember } from '../../src/algorithms/legibilityAdmm';
import { legibilityTargetContrast } from '../../src/algorithms/legibility';
import { applyCompactKernel, DEFAULT_ALGORITHM_PARAMS } from '../../src/algorithms';
import { designLegibilityCompactKernel, resolveLegibilityFirSize } from '../../src/algorithms/legibilityRealtime';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, legibilityReserveLog10, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';
import { CONDITIONS } from './run_study';

const cond = CONDITIONS.find((c) => c.id === process.argv[2])!;
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: cond.pupilMm, autoPupilFromLuminance: false };
calibrateNoise(base);
const disp: OpticalConfig = { ...base, displayPpi: cond.displayPpi, viewingDistanceCm: cond.viewingDistanceCm };
const cache = new Map<string, PsfResult>();
const P = (dM: number, inFocus = false) => {
  const k = inFocus ? 'focus' : dM.toFixed(3);
  if (!cache.has(k))
    cache.set(k, inFocus ? psfFor(configForResidual(disp, 0, 0, 0), cond.maxKernel) : psfFor(configForResidual(disp, cond.residualMD + dM, cond.cylD, cond.axisDeg), cond.maxKernel));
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
const alpha = legibilityTargetContrast(DEFAULT_ALGORITHM_PARAMS.strength);
const cand = (lowFrac: number, spread: number, tv: number): MethodFn => (src, psf) =>
  runLegibilityAdmm(src, psf, {
    targetContrast: alpha,
    lowerHeadroomFraction: lowFrac,
    tvWeight: tv,
    luminanceCdM2: 180,
    iterations: 8,
    ensemble: spread > 0 ? ([-spread, 0, spread].map((d) => ({ psf: P(d), weight: 1 })) as PsfEnsembleMember[]) : undefined,
  }).displayed;
const rt = (opts: { spread: number; legacy?: boolean; mu?: number; smooth?: number }): MethodFn => (src, psf) =>
  applyCompactKernel(
    src,
    designLegibilityCompactKernel(
      psf,
      {
        targetContrast: alpha,
        luminanceCdM2: 180,
        legacyHeadroom: opts.legacy,
        identityPrior: opts.mu,
        smoothness: opts.smooth,
        ensemble: opts.spread > 0 ? ([-opts.spread, 0, opts.spread].map((d) => ({ psf: P(d), weight: 1 })) as PsfEnsembleMember[]) : undefined,
      },
      resolveLegibilityFirSize(psf)
    ),
    performance.now(),
    'legibility-realtime'
  ).displayed;
const rtMethods: Array<[string, MethodFn]> = [
  ['Original', (s) => s],
  ['RT v1 legacy spr.25', rt({ spread: 0.25, legacy: true })],
  ['RT lo0 spr.25', rt({ spread: 0.25 })],
  ['RT lo0 spr.125', rt({ spread: 0.125 })],
  ['RT lo0 spr.125 mu.04', rt({ spread: 0.125, mu: 0.04 })],
  ['RT lo0 spr.125 mu.04 sm.005', rt({ spread: 0.125, mu: 0.04, smooth: 0.005 })],
];
const admmMethods: Array<[string, MethodFn]> = [
  ['Original', (s) => s],
  ['A shipped low.4 spr.25 tv.004', cand(0.4, 0.25, 0.004)],
  ['B low0 spr.125 tv.001', cand(0, 0.125, 0.001)],
  ['C low0 spr0 tv.001', cand(0, 0, 0.001)],
  ['D low.2 spr.125 tv.001', cand(0.2, 0.125, 0.001)],
  ['E low0 spr.25 tv.001', cand(0, 0.25, 0.001)],
  ['F low0 spr.25 tv.004', cand(0, 0.25, 0.004)],
];
const methods = process.argv.includes('--rt') ? rtMethods : admmMethods;
const grid = logMarGrid(-0.1, 1.3, 0.05);
let reserveLm = 0;
const rows: Record<string, unknown>[] = [];
for (const [name, fn] of methods) {
  const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: grid });
  const th: Record<string, number> = {};
  for (const v of views) th[v.label] = thresholdFromSignals(sigs, v.label, 'sharp', ppd).logMar;
  if (name === 'Original') reserveLm = Math.round((th.matched + 0.1) * 100) / 100;
  const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [reserveLm] });
  const res = legibilityReserveLog10(sig, 'matched', 'sharp', ppd);
  const resFocus = legibilityReserveLog10(sig, 'focus', 'sharp', ppd);
  rows.push({ cond: cond.id, name, th, res, resFocus });
  console.log(
    `${cond.id.padEnd(17)} ${name.padEnd(30)} sharp: matched ${th.matched.toFixed(2)} +.25 ${th['+0.25'].toFixed(2)} -.25 ${th['-0.25'].toFixed(2)} +.5 ${th['+0.5'].toFixed(2)} -.5 ${th['-0.5'].toFixed(2)} focus ${th.focus.toFixed(2)} | reserve@${reserveLm} ${res.toFixed(2)} focus-res ${resFocus.toFixed(2)}`
  );
}
console.log('JSON ' + JSON.stringify(rows));
