/**
 * Phase 2 end-to-end timing of the CPU preview path at the real preview size (448x336 CSS px at
 * renderScale 1 and 2), split into PSF generation, compensation and retinal simulation.
 * Run on an otherwise idle machine:  npx tsx scripts/effectiveness/phase2_pipeline.ts
 */
import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm, runLegibilityFilterFft, simulateRetinalImage, buildLegibilityEnsemble, type AlgorithmId } from '../../src/algorithms';
import { applyClinicalPreset, DEFAULT_OPTICAL_CONFIG, generatePsf } from '../../src/optics';
import { buildLetterChart } from '../../src/metrics/letterAcuity';

function textFrame(w: number, h: number) {
  // Dense text-like page: rows of Sloan letters at ~0.3-0.6 logMAR sizes
  const r = new Float32Array(w * h).fill(1);
  const chart = buildLetterChart(14, 15);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) r[y * w + x] = chart.image.r[(y % chart.image.height) * chart.image.width + (x % chart.image.width)];
  return { width: w, height: h, r, g: new Float32Array(r), b: new Float32Array(r) };
}

function time(fn: () => void, reps = 3): number {
  fn();
  const t = performance.now();
  for (let i = 0; i < reps; i++) fn();
  return (performance.now() - t) / reps;
}

for (const scale of [1, 2]) {
  const cfg = { ...applyClinicalPreset(DEFAULT_OPTICAL_CONFIG, 'moderate-myopia'), displayPpi: 110 * scale };
  const maxK = scale > 1 ? 129 : 65;
  const w = 448 * scale;
  const h = 336 * scale;
  const src = textFrame(w, h);
  const psf = generatePsf(cfg, { maxKernelSize: maxK });
  const tPsf = time(() => generatePsf(cfg, { maxKernelSize: maxK }), 2);
  const ens = buildLegibilityEnsemble(cfg, maxK, psf);
  const tEns = time(() => buildLegibilityEnsemble(cfg, maxK, psf), 2);
  const tRetina = time(() => simulateRetinalImage(src, psf), 2);
  console.log(`\n=== ${w}x${h} (renderScale ${scale}), PSF ${psf.size}px ===`);
  console.log(`PSF generation (polychromatic, 1 PSF): ${tPsf.toFixed(0)} ms   ±0.25 D ensemble (2 extra PSFs, once per config): ${tEns.toFixed(0)} ms   retinal simulation (3 planes): ${tRetina.toFixed(0)} ms`);
  const rows: Array<[string, () => void]> = [
    ['CSF-ADMM (3 planes, 12 it)', () => runAlgorithm('csf-perceptual-admm', src, { psf, luminanceCdM2: 180, pixelScale: scale }, DEFAULT_ALGORITHM_PARAMS)],
    ['RT-FIR CPU ref (3 planes)', () => runAlgorithm('realtime-fir', src, { psf, luminanceCdM2: 180, pixelScale: scale }, DEFAULT_ALGORITHM_PARAMS)],
    ['Legibility ADMM (1 plane, 8 it, ensemble)', () => runAlgorithm('clearsight-legibility' as AlgorithmId, src, { psf, psfEnsemble: ens, luminanceCdM2: 180, pixelScale: scale }, DEFAULT_ALGORITHM_PARAMS)],
    ['Legibility FFT filter (1 plane, closed form)', () => runLegibilityFilterFft(src, psf, { targetContrast: 0.53, luminanceCdM2: 180, ensemble: ens, pixelScale: scale, identityPrior: 0.08, smoothness: 0.01 })],
    ['Legibility-RT FIR CPU ref (incl. kernel design)', () => runAlgorithm('legibility-realtime' as AlgorithmId, src, { psf, psfEnsemble: ens, luminanceCdM2: 180, pixelScale: scale }, DEFAULT_ALGORITHM_PARAMS)],
  ];
  for (const [name, fn] of rows) console.log(`${name.padEnd(46)} ${time(fn, 2).toFixed(0).padStart(6)} ms`);
}
