import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm, type AlgorithmId } from '../../src/algorithms';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import { runLegibilityAdmm, type PsfEnsembleMember } from '../../src/algorithms/legibilityAdmm';
import { calibrateNoise, computeSignals, configForResidual, inFocusPsf, legibilityReserveLog10, psfFor, type MethodFn } from './harness';

const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
calibrateNoise(base);
const M = Number(process.argv[2] ?? 1.0);
const ppi = Number(process.argv[3] ?? 110);
const sizes = (process.argv[4] ?? '0.55,0.7,0.9').split(',').map(Number);
const disp: OpticalConfig = { ...base, displayPpi: ppi, viewingDistanceCm: 60 };
const maxK = ppi > 150 ? 129 : 65;
const cache = new Map<number, PsfResult>();
const P = (m: number) => { const k = Math.round(m * 1000); if (!cache.has(k)) cache.set(k, Math.abs(m) < 1e-9 ? inFocusPsf(disp, maxK) : psfFor(configForResidual(disp, m), maxK)); return cache.get(k)!; };
const design = P(M); const focus = P(0); const ppd = design.residual.pixelsPerDegree;
const views = [{ label: 'matched', psf: design }, { label: '+0.25', psf: P(M + 0.25) }, { label: '-0.25', psf: P(M - 0.25) }, { label: '-0.5', psf: P(M - 0.5) }, { label: 'focus', psf: focus }];
const alg = (id: AlgorithmId): MethodFn => (src, psf) => runAlgorithm(id, src, { psf, luminanceCdM2: 180 }, DEFAULT_ALGORITHM_PARAMS).displayed;
const leg = (alpha: number, ens?: Array<[number, number]>): MethodFn => (src, psf) => runLegibilityAdmm(src, psf, { targetContrast: alpha, luminanceCdM2: 180, ensemble: ens ? ens.map(([d, w]): PsfEnsembleMember => ({ psf: P(M + d), weight: w })) : undefined }).displayed;
const methods: Array<[string, MethodFn]> = [
  ['unmodified', (s) => s], ['unsharp', alg('unsharp-mask')], ['csf-admm', alg('csf-perceptual-admm')], ['wiener-clip', alg('wiener-clipped')],
  ['leg a.5', leg(0.5)], ['leg a.7', leg(0.7)], ['leg a.5 ±.25', leg(0.5, [[-0.25, 1], [0, 1], [0.25, 1]])], ['leg a.7 ±.25', leg(0.7, [[-0.25, 1], [0, 1], [0.25, 1]])], ['leg a.5 ±.5', leg(0.5, [[-0.5, 1], [-0.25, 1], [0, 1], [0.25, 1], [0.5, 1]])],
];
console.log(`M=${M} ppi=${ppi} ppd=${ppd.toFixed(1)}  reserve log10 (sharp observer; ideal in brackets) — higher is better`);
for (const lm of sizes) {
  console.log(`-- text size ${lm.toFixed(2)} logMAR --`);
  console.log('method          | ' + views.map((v) => v.label.padStart(13)).join(' | '));
  for (const [name, fn] of methods) {
    const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [lm] });
    console.log(`${name.padEnd(15)} | ` + views.map((v) => `${legibilityReserveLog10(sig, v.label, 'sharp', ppd).toFixed(2)} [${legibilityReserveLog10(sig, v.label, 'ideal', ppd).toFixed(2)}]`.padStart(13)).join(' | '));
  }
}
