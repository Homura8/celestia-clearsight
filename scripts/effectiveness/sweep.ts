import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import { oklabChromaStats } from '../../src/metrics/letterAcuity';
import { runLegibilityAdmm, type PsfEnsembleMember } from '../../src/algorithms/legibilityAdmm';
import { calibrateNoise, computeSignals, configForResidual, inFocusPsf, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';

const t0 = performance.now();
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
calibrateNoise(base);
const M = Number(process.argv[2] ?? 1.0);
const ppi = Number(process.argv[3] ?? 110);
const which = process.argv[4] ?? 'alpha';
const disp: OpticalConfig = { ...base, displayPpi: ppi, viewingDistanceCm: 60 };
const maxK = ppi > 150 ? 129 : 65;
const cache = new Map<number, PsfResult>();
const P = (m: number) => {
  const k = Math.round(m * 1000);
  if (!cache.has(k)) cache.set(k, m === 0 ? inFocusPsf(disp, maxK) : psfFor(configForResidual(disp, m), maxK));
  return cache.get(k)!;
};
const design = P(M);
const focus = P(0);
const ppd = design.residual.pixelsPerDegree;
const views = [
  { label: 'matched', psf: design },
  { label: '+0.25', psf: P(M + 0.25) },
  { label: '-0.25', psf: P(M - 0.25) },
  { label: '+0.5', psf: P(M + 0.5) },
  { label: '-0.5', psf: P(M - 0.5) },
  { label: 'focus', psf: focus },
];
const leg = (alpha: number, ens?: Array<[number, number]>, extra: Record<string, number> = {}): MethodFn => (src, psf) =>
  runLegibilityAdmm(src, psf, {
    targetContrast: alpha,
    luminanceCdM2: 180,
    ensemble: ens ? ens.map(([d, w]): PsfEnsembleMember => ({ psf: P(M + d), weight: w })) : undefined,
    ...extra,
  }).displayed;
let methods: Array<[string, MethodFn]> = [];
if (which === 'alpha') {
  methods = [['unmodified', (s) => s], ...[1.0, 0.7, 0.5, 0.35, 0.25, 0.15].map((a): [string, MethodFn] => [`lum a=${a}`, leg(a)])];
} else if (which === 'robust') {
  const a = Number(process.argv[5] ?? 0.35);
  methods = [
    [`a=${a} single`, leg(a)],
    [`a=${a} ±.25`, leg(a, [[-0.25, 1], [0, 1], [0.25, 1]])],
    [`a=${a} ±.5`, leg(a, [[-0.5, 1], [-0.25, 1], [0, 1], [0.25, 1], [0.5, 1]])],
    [`a=${a} -.5..0`, leg(a, [[-0.5, 1], [-0.25, 1], [0, 1]])],
    [`a=${a} +focus.2`, leg(a, [[-M, 0.2], [-0.25, 1], [0, 1], [0.25, 1]])],
    [`a=${a} it80`, leg(a, undefined, { iterations: 80 })],
  ];
}
console.log(`M=${M} ppi=${ppi} ppd=${ppd.toFixed(1)}`);
console.log('method          | ' + views.map((v) => v.label.padStart(12)).join(' | ') + ' | chroma');
for (const [name, fn] of methods) {
  const t1 = performance.now();
  const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.1, 1.2, 0.1), keepDisplayed: true });
  const cells = views.map((v) => `${thresholdFromSignals(sigs, v.label, 'ideal', ppd).logMar.toFixed(2)}/${thresholdFromSignals(sigs, v.label, 'sharp', ppd).logMar.toFixed(2)}`.padStart(12));
  const ch = oklabChromaStats(sigs[Math.floor(sigs.length / 2)].displayed!);
  console.log(`${name.padEnd(15)} | ${cells.join(' | ')} | ${ch.p99Chroma.toFixed(3)} (${((performance.now() - t1) / 1000).toFixed(0)}s)`);
}
console.log(`total ${((performance.now() - t0) / 1000).toFixed(0)}s`);
