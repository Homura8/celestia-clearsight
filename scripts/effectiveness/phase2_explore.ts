/** Phase 2: quality vs. cost of cheaper Legibility variants (desk-myopia-1.0 unless argv[2]). */
import { runLegibilityAdmm, runLegibilityFilterFft, type PsfEnsembleMember } from '../../src/algorithms/legibilityAdmm';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, legibilityReserveLog10, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';

const M = Number(process.argv[2] ?? 1.0);
const which = process.argv[3] ?? 'all';
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
calibrateNoise(base);
const disp: OpticalConfig = { ...base, displayPpi: 110, viewingDistanceCm: 60 };
const cache = new Map<string, PsfResult>();
const P = (d: number, f = false) => { const k = f ? 'f' : d.toFixed(3); if (!cache.has(k)) cache.set(k, f ? psfFor(configForResidual(disp, 0), 65) : psfFor(configForResidual(disp, M + d), 65)); return cache.get(k)!; };
const design = P(0); const focus = P(0, true); const ppd = design.residual.pixelsPerDegree;
const ens: PsfEnsembleMember[] = [-0.25, 0, 0.25].map((d) => ({ psf: P(d), weight: 1 }));
const views = [{ label: 'matched', psf: design }, { label: '-0.5', psf: P(-0.5) }, { label: '+0.25', psf: P(0.25) }, { label: 'focus', psf: focus }];
const admm = (it: number, a = 0.5): MethodFn => (s, p) => runLegibilityAdmm(s, p, { targetContrast: a, luminanceCdM2: 180, ensemble: ens, iterations: it }).displayed;
const filt = (mu: number, gamma: number, a = 0.5, knee = 0.04): MethodFn => (s, p) => runLegibilityFilterFft(s, p, { targetContrast: a, luminanceCdM2: 180, ensemble: ens, identityPrior: mu, smoothness: gamma, knee }).displayed;
let methods: Array<[string, MethodFn]> = [['Original', (s) => s]];
if (which === 'all' || which === 'iters') methods.push(...[4, 8, 12, 24].map((it): [string, MethodFn] => [`ADMM it=${it}`, admm(it)]));
if (which === 'all' || which === 'filter') methods.push(
  ['FFT mu.08 g.05', filt(0.08, 0.05)], ['FFT mu.02 g.05', filt(0.02, 0.05)], ['FFT mu.2 g.05', filt(0.2, 0.05)],
  ['FFT mu.08 g.2', filt(0.08, 0.2)], ['FFT mu.08 g.01', filt(0.08, 0.01)], ['FFT mu.05 g.05 a.4', filt(0.05, 0.05, 0.4)],
);
const sizeRes = 0.55;
console.log(`M=${M}  cols: matched ideal/sharp acuity | reserve@${sizeRes} matched -0.5 +0.25 focus (sharp) | ms/256²`);
for (const [name, fn] of methods) {
  const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.1, 1.2, 0.1) });
  const a = thresholdFromSignals(sigs, 'matched', 'ideal', ppd).logMar, b = thresholdFromSignals(sigs, 'matched', 'sharp', ppd).logMar;
  const fa = thresholdFromSignals(sigs, 'focus', 'sharp', ppd).logMar;
  const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [sizeRes] });
  const r = views.map((v) => legibilityReserveLog10(sig, v.label, 'sharp', ppd).toFixed(2));
  const frame = { width: 256, height: 256, r: new Float32Array(65536).fill(1), g: new Float32Array(65536).fill(1), b: new Float32Array(65536).fill(1) };
  for (let i = 0; i < 65536; i += 7) { frame.r[i] = 0; frame.g[i] = 0; frame.b[i] = 0; }
  fn(frame, design); const t = performance.now(); for (let k = 0; k < 3; k++) fn(frame, design); const ms = (performance.now() - t) / 3;
  console.log(`${name.padEnd(20)} ${a.toFixed(2)}/${b.toFixed(2)}  focus ${fa.toFixed(2)} | ${r.join(' ')} | ${ms.toFixed(1)}`);
}
