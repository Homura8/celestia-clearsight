/** Phase 2: Legibility delivery tiers (ADMM / closed-form FFT / compact FIR) vs. quality. argv: M ppi dist */
import { applyCompactKernel, designLegibilityCompactKernel, runLegibilityAdmm, runLegibilityFilterFft, type PsfEnsembleMember } from '../../src/algorithms';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig, type PsfResult } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, legibilityReserveLog10, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';

const M = Number(process.argv[2] ?? 1.0);
const ppi = Number(process.argv[3] ?? 110);
const dist = Number(process.argv[4] ?? 60);
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
calibrateNoise(base);
const disp: OpticalConfig = { ...base, displayPpi: ppi, viewingDistanceCm: dist };
const maxK = ppi > 150 ? 129 : 65;
const cache = new Map<string, PsfResult>();
const P = (d: number, f = false) => { const k = f ? 'f' : d.toFixed(3); if (!cache.has(k)) cache.set(k, f ? psfFor(configForResidual(disp, 0), maxK) : psfFor(configForResidual(disp, M + d), maxK)); return cache.get(k)!; };
const design = P(0); const focus = P(0, true); const ppd = design.residual.pixelsPerDegree;
const ens: PsfEnsembleMember[] = [-0.25, 0, 0.25].map((d) => ({ psf: P(d), weight: 1 }));
const views = [{ label: 'matched', psf: design }, { label: '-0.5', psf: P(-0.5) }, { label: '+0.25', psf: P(0.25) }, { label: 'focus', psf: focus }];
const a = 0.53;
const fir = (taps: number): MethodFn => (s, p) => applyCompactKernel(s, designLegibilityCompactKernel(p, { targetContrast: a, luminanceCdM2: 180, ensemble: ens }, taps)).displayed;
const methods: Array<[string, MethodFn]> = [
  ['Original', (s) => s],
  ['Legibility ADMM 8it', (s, p) => runLegibilityAdmm(s, p, { targetContrast: a, luminanceCdM2: 180, ensemble: ens, iterations: 8 }).displayed],
  ['Legibility FFT', (s, p) => runLegibilityFilterFft(s, p, { targetContrast: a, luminanceCdM2: 180, ensemble: ens, identityPrior: 0.08, smoothness: 0.01 }).displayed],
  ['Legibility FIR 15', fir(15)], ['Legibility FIR 21', fir(21)], ['Legibility FIR 29', fir(29)],
];
const unmodSig = computeSignals({ method: (s) => s, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.1, 1.3, 0.1) });
const t0 = thresholdFromSignals(unmodSig, 'matched', 'sharp', ppd).logMar;
const sizeRes = Math.round((t0 + 0.1) * 100) / 100;
console.log(`M=${M} ppi=${ppi} dist=${dist} ppd=${ppd.toFixed(1)} blur=${design.residual.geometricBlurDiameterPx.toFixed(1)}px | acuity matched sharp/ideal, focus | reserve@${sizeRes}: matched -0.5 +0.25 focus`);
for (const [name, fn] of methods) {
  const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.1, 1.3, 0.1) });
  const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [sizeRes] });
  console.log(`${name.padEnd(22)} ${thresholdFromSignals(sigs, 'matched', 'sharp', ppd).logMar.toFixed(2)}/${thresholdFromSignals(sigs, 'matched', 'ideal', ppd).logMar.toFixed(2)}  focus ${thresholdFromSignals(sigs, 'focus', 'sharp', ppd).logMar.toFixed(2)} | ${views.map((v) => legibilityReserveLog10(sig, v.label, 'sharp', ppd).toFixed(2)).join(' ')}`);
}
