/**
 * Exports letter-acuity observer parity fixtures for the Android engine port
 * (android/engine/src/main/kotlin/.../metrics/LetterAcuity.kt and Readability.kt).
 *
 *   npx tsx scripts/android/export_observer_fixture.ts
 *
 * Writes android/engine/src/test/resources/parity/observer.json: RNG samples, a rasterised chart
 * checksum, and per-size sharp-observer signals for a phone profile (original and Legibility v2 seen
 * with the design blur, Legibility v2 seen in focus), built exactly as scripts/effectiveness/harness.ts does.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generatePsf } from '../../src/optics/psf';
import { DEFAULT_OPTICAL_CONFIG } from '../../src/optics/prescription';
import { OpticalConfig } from '../../src/optics/types';
import { buildCalibrationConfigForResidual } from '../../src/optics';
import { simulateRetinalImage } from '../../src/algorithms/linearConvolve';
import { legibilityContextEnsemble, runClearSightLegibility } from '../../src/algorithms/legibility';
import { DEFAULT_ALGORITHM_PARAMS } from '../../src/algorithms/types';
import {
  buildLetterChart,
  createGaussianRng,
  extractLetterWindows,
  letterHeightPxForLogMar,
  letterProportionCorrect,
  neuralContrastImage,
} from '../../src/metrics/letterAcuity';
import { effectiveNoiseDensity, type NoiseModel } from '../effectiveness/harness';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '../../android/engine/src/test/resources/parity');
const PHONE_DP_PPI = 521.7689 / 3.75;
const NOISE: NoiseModel = { add: 1.2117160083587913e-6, mult: 7.482887463989677e-5 };
const TRIALS = 200;
const SEED = 9001;

const rng = createGaussianRng(SEED);
const rngSamples = Array.from({ length: 8 }, () => rng());

const chart = buildLetterChart(7.3, 21);
let chartSum = 0;
for (const v of chart.image.r) chartSum += v;

const base: OpticalConfig = {
  ...DEFAULT_OPTICAL_CONFIG,
  eye: { ...DEFAULT_OPTICAL_CONFIG.eye, sphereD: 0, cylinderD: 0, axisDeg: 0 },
  ageYears: 40,
  viewingDistanceCm: 35,
  displayPpi: PHONE_DP_PPI,
  displayLuminanceCdM2: 250,
  autoPupilFromLuminance: false,
  pupilDiameterMm: 3.0,
};

const cases = [
  { id: 'phone-myopia-1.0', residualD: 1.0, strength: 0.6, pixelScale: 1.0, logMars: [0.3, 0.5, 0.7] },
  { id: 'phone-presby-1.5-hidpi', residualD: -1.5, strength: 0.6, pixelScale: 1.5, logMars: [0.6, 0.8] },
];

const out: unknown[] = [];
for (const c of cases) {
  const cfg = buildCalibrationConfigForResidual(base, c.residualD, 0, 0);
  const preview = { ...cfg, displayPpi: cfg.displayPpi * c.pixelScale };
  const maxKernel = c.pixelScale > 1 ? Math.min(129, Math.round(65 * c.pixelScale) | 1) : 65;
  const design = generatePsf(preview, { maxKernelSize: maxKernel });
  const focus = generatePsf(buildCalibrationConfigForResidual(preview, 0, 0, 0), { maxKernelSize: maxKernel });
  const ppd = design.residual.pixelsPerDegree;
  const lum = cfg.displayLuminanceCdM2;
  const ctx = {
    psf: design,
    luminanceCdM2: lum,
    pixelScale: c.pixelScale,
    maxDisplayRadiance: 1,
    psfEnsemble: legibilityContextEnsemble('clearsight-legibility', preview, maxKernel, design),
  };
  const kernel = Math.max(design.size, focus.size);
  const sizes: unknown[] = [];
  for (const lm of c.logMars) {
    const h = letterHeightPxForLogMar(lm, ppd);
    const ch = buildLetterChart(h, kernel);
    const displayed = runClearSightLegibility(ch.image, ctx as never, { ...DEFAULT_ALGORITHM_PARAMS, strength: c.strength }).displayed;
    const neural = (img: typeof ch.image, psf: typeof design) =>
      extractLetterWindows(neuralContrastImage(simulateRetinalImage(img, psf, 1), ppd, lum, psf.effectivePupilMm), ch);
    const templates = neural(ch.image, focus);
    const views = [neural(ch.image, design), neural(displayed, design), neural(displayed, focus)];
    const energy = (ws: Float64Array[]) => ws.reduce((s, w) => s + w.reduce((a, v) => a + v * v, 0), 0);
    sizes.push({
      logMar: lm,
      heightPx: h,
      templateEnergy: energy(templates),
      viewEnergy: views.map(energy),
      pc: views.map((v) => letterProportionCorrect(v, templates, 'sharp', effectiveNoiseDensity(v, h, NOISE), ppd, TRIALS, SEED)),
    });
  }
  out.push({ id: c.id, config: cfg, strength: c.strength, pixelScale: c.pixelScale, ppd, sizes });
  console.log(c.id, JSON.stringify(sizes.map((s) => (s as { pc: number[] }).pc)));
}

mkdirSync(OUT, { recursive: true });
writeFileSync(
  join(OUT, 'observer.json'),
  JSON.stringify({ noise: NOISE, trials: TRIALS, seed: SEED, rngSamples, chart: { width: chart.image.width, height: chart.image.height, cellSize: chart.cellSize, sum: chartSum }, cases: out }, null, 1)
);
