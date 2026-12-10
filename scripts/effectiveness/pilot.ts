import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm, type AlgorithmId } from '../../src/algorithms';
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig } from '../../src/optics';
import { oklabChromaStats } from '../../src/metrics/letterAcuity';
import { calibrateNoise, computeSignals, configForResidual, inFocusPsf, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';

const t0 = performance.now();
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
console.log(JSON.stringify(calibrateNoise(base)));
const M = Number(process.argv[2] ?? 1.0);
const ppi = Number(process.argv[3] ?? 110);
const disp: OpticalConfig = { ...base, displayPpi: ppi, viewingDistanceCm: 60 };
const maxK = ppi > 150 ? 129 : 65;
const design = psfFor(configForResidual(disp, M), maxK);
const focus = inFocusPsf(disp, maxK);
const ppd = design.residual.pixelsPerDegree;
const views = [
  { label: 'matched', psf: design },
  { label: '+0.25', psf: psfFor(configForResidual(disp, M + 0.25), maxK) },
  { label: '-0.25', psf: psfFor(configForResidual(disp, M - 0.25), maxK) },
  { label: '+0.5', psf: psfFor(configForResidual(disp, M + 0.5), maxK) },
  { label: '-0.5', psf: psfFor(configForResidual(disp, M - 0.5), maxK) },
  { label: 'focus', psf: focus },
];
console.log(`M=${M} D ppi=${ppi} ppd=${ppd.toFixed(1)} psf=${design.size}/${design.requiredKernelSize} ${design.modelReliability}`);
const alg = (id: AlgorithmId, strength = DEFAULT_ALGORITHM_PARAMS.strength): MethodFn => (src, psf) =>
  runAlgorithm(id, src, { psf, luminanceCdM2: 180 }, { ...DEFAULT_ALGORITHM_PARAMS, strength }).displayed;
const methods: Array<[string, MethodFn]> = [
  ['unmodified', (s) => s],
  ['unsharp', alg('unsharp-mask')],
  ['csf-admm', alg('csf-perceptual-admm')],
  ['csf-admm s=1', alg('csf-perceptual-admm', 1.0)],
  ['tv-admm', alg('bounded-tv-admm')],
  ['rt-fir', alg('realtime-fir')],
  ['wiener-clip', alg('wiener-clipped')],
];
console.log('method        | ' + views.map((v) => v.label.padStart(12)).join(' | ') + ' | chroma p99  b');
for (const [name, fn] of methods) {
  const t1 = performance.now();
  const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.1, 1.2, 0.1), keepDisplayed: true });
  const cells = views.map((v) => {
    const a = thresholdFromSignals(sigs, v.label, 'ideal', ppd);
    const b = thresholdFromSignals(sigs, v.label, 'sharp', ppd);
    return `${a.logMar.toFixed(2)}/${b.logMar.toFixed(2)}`.padStart(12);
  });
  const mid = sigs[Math.floor(sigs.length / 2)].displayed!;
  const ch = oklabChromaStats(mid);
  console.log(`${name.padEnd(13)} | ${cells.join(' | ')} | ${ch.p99Chroma.toFixed(3)} ${ch.meanSignedB.toFixed(3)}  (${((performance.now() - t1) / 1000).toFixed(0)}s)`);
}
console.log(`total ${((performance.now() - t0) / 1000).toFixed(0)}s  [cells: ideal/sharp logMAR threshold; lower is better]`);
