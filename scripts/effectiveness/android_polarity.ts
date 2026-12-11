/**
 * Android headroom study: dark mode (light text on black) and the display-range choices of the
 * Legibility ADMM design, at the phone geometry.
 *
 *   npx tsx scripts/effectiveness/android_polarity.ts [residualD=1.0] [strength=0.6]
 *
 * Phone: 522 ppi, 3.75 px/dp, 35 cm, 3 mm pupil, 250 cd/m^2, solved at half the native density
 * (pixelScale 1.875; within 0.02 logMAR of native per android_scale.ts). For each polarity it
 * compares the original with the shipped design (true black, SDR) and variants that give the solver
 * room below black (raised black level, `lowerHeadroomFraction`) or above SDR white (HDR headroom H).
 * Views: matched blur, ±0.25 D (≈ ±2–3 cm of hand-held distance at 35 cm) and in focus (a
 * sharp-sighted viewer). Sharp observer; acuity in logMAR (lower is better) and legibility reserve
 * at 0.1 logMAR above the original's matched threshold (higher is better). Simulated predictions only.
 * "v3 polarity-aware" is the shipped design (LEGIBILITY_DARK_BACKGROUND_LIFT): it lifts only dark local
 * backgrounds, so it must equal v2 in light mode (see android_darkmode.ts for realistic colours).
 * Writes scripts/effectiveness/results/android/polarity-<residual>-<strength>.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { simulateRetinalImage } from '../../src/algorithms';
import { LEGIBILITY_DARK_BACKGROUND_LIFT, legibilityContextEnsemble, legibilityTargetContrast, LEGIBILITY_ADMM_ITERATIONS, LEGIBILITY_TV_WEIGHT } from '../../src/algorithms/legibility';
import { runLegibilityAdmm } from '../../src/algorithms/legibilityAdmm';
import { DEFAULT_OPTICAL_CONFIG, type LinearRgbImage, type OpticalConfig, type PsfResult } from '../../src/optics';
import { buildLetterChart, extractLetterWindows, letterHeightPxForLogMar, neuralContrastImage } from '../../src/metrics/letterAcuity';
import { configForResidual, legibilityReserveLog10, logMarGrid, OBSERVER_NOISE, psfFor, thresholdFromSignals, type SizeSignals } from './harness';

const NATIVE_PPI = 521.7689;
const DENSITY = 3.75;
const SCALE = DENSITY / 2;
const K = Math.min(129, Math.round(65 * SCALE) | 1);
const LUM = 250;
// Calibrated sharp/ideal observer noise (identical in every committed study result).
OBSERVER_NOISE.sharp = { add: 1.2117160083587913e-6, mult: 7.482887463989677e-5 };
OBSERVER_NOISE.ideal = { add: 1.2875948729290746e-6, mult: 9.695205232085063e-5 };

type Polarity = 'positive' | 'negative';
type Method = { name: string; maxRadiance: number; fn: (src: LinearRgbImage) => LinearRgbImage };

function signals(method: Method, polarity: Polarity, views: { label: string; psf: PsfResult }[], focus: PsfResult, ppd: number, logMars: number[]): SizeSignals[] {
  const kernel = Math.max(focus.size, ...views.map((v) => v.psf.size));
  const out: SizeSignals[] = [];
  for (const lm of logMars) {
    const h = letterHeightPxForLogMar(lm, ppd);
    if (h < 2.5) continue;
    const chart = buildLetterChart(h, kernel, polarity);
    const displayed = method.fn(chart.image);
    const neural = (img: LinearRgbImage, psf: PsfResult, H: number) =>
      extractLetterWindows(neuralContrastImage(simulateRetinalImage(img, psf, H), ppd, LUM, psf.effectivePupilMm), chart);
    const sharp = neural(chart.image, focus, 1);
    const vs: Record<string, Float64Array[]> = {};
    for (const v of views) vs[v.label] = neural(displayed, v.psf, method.maxRadiance);
    out.push({ logMar: lm, heightPx: h, sharp, views: vs });
  }
  return out.sort((a, b) => a.logMar - b.logMar);
}

function main() {
  const residual = Number(process.argv[2] ?? 1.0);
  const strength = Number(process.argv[3] ?? 0.6);
  const base: OpticalConfig = {
    ...DEFAULT_OPTICAL_CONFIG,
    ageYears: 40,
    pupilDiameterMm: 3.0,
    autoPupilFromLuminance: false,
    displayLuminanceCdM2: LUM,
    displayPpi: (NATIVE_PPI / DENSITY) * SCALE,
    viewingDistanceCm: 35,
  };
  const cfg = configForResidual(base, residual);
  const design = psfFor(cfg, K);
  const focus = psfFor(configForResidual(base, 0), K);
  const ppd = design.residual.pixelsPerDegree;
  const ensemble = legibilityContextEnsemble('clearsight-legibility', cfg, K, design);
  const views = [
    { label: 'matched', psf: design },
    { label: '+0.25', psf: psfFor(configForResidual(base, residual + 0.25), K) },
    { label: '-0.25', psf: psfFor(configForResidual(base, residual - 0.25), K) },
    { label: 'focus', psf: focus },
  ];
  const alpha = legibilityTargetContrast(strength);
  const leg = (name: string, lowFrac: number, H: number, darkLift = 0): Method => ({
    name,
    maxRadiance: H,
    fn: (src) =>
      runLegibilityAdmm(src, design, {
        targetContrast: alpha, ensemble, luminanceCdM2: LUM, maxDisplayRadiance: H, pixelScale: SCALE,
        iterations: LEGIBILITY_ADMM_ITERATIONS, tvWeight: LEGIBILITY_TV_WEIGHT, lowerHeadroomFraction: lowFrac, darkBackgroundLift: darkLift, strength: 1,
      }).displayed,
  });
  const methods: Method[] = [
    { name: 'Original', maxRadiance: 1, fn: (s) => s },
    leg('v2 (true black, SDR)', 0, 1),
    leg('v3 polarity-aware (shipped dark lift)', 0, 1, LEGIBILITY_DARK_BACKGROUND_LIFT),
    leg('Raised black 40% (uniform)', 0.4, 1),
    leg('Raised black 100%', 1, 1),
    leg('HDR 2x (true black)', 0, 2),
    leg('HDR 4x (true black)', 0, 4),
  ];
  const grid = logMarGrid(-0.2, 1.1, 0.1);
  const results: Record<string, unknown>[] = [];
  console.log(`Phone +${residual} D, strength ${strength} (alpha ${alpha.toFixed(2)}), ppd ${ppd.toFixed(1)}, blur ${design.residual.geometricBlurDiameterPx.toFixed(1)} px`);
  for (const polarity of ['positive', 'negative'] as Polarity[]) {
    let reserveAt = 0;
    console.log(`\n${polarity === 'positive' ? 'Dark text on light (light mode)' : 'Light text on dark (dark mode)'}`);
    for (const m of methods) {
      const t0 = performance.now();
      const sigs = signals(m, polarity, views, focus, ppd, grid);
      const acuity: Record<string, number> = {};
      for (const v of views) acuity[v.label] = thresholdFromSignals(sigs, v.label, 'sharp', ppd).logMar;
      if (m.name === 'Original') reserveAt = Math.round((acuity.matched + 0.1) * 10) / 10;
      const [sig] = signals(m, polarity, views, focus, ppd, [reserveAt]);
      const reserve: Record<string, number> = {};
      for (const v of views) reserve[v.label] = legibilityReserveLog10(sig, v.label, 'sharp', ppd);
      results.push({ polarity, method: m.name, acuity, reserveAt, reserve });
      console.log(`${m.name.padEnd(34)} acuity matched ${acuity.matched.toFixed(2)} ±0.25 ${acuity['+0.25'].toFixed(2)}/${acuity['-0.25'].toFixed(2)} focus ${acuity.focus.toFixed(2)} | ` +
        `reserve@${reserveAt.toFixed(1)} matched ${reserve.matched.toFixed(2)} focus ${reserve.focus.toFixed(2)} (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
    }
  }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results/android');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `polarity-${residual}-${strength}.json`),
    JSON.stringify({ nativePpi: NATIVE_PPI, density: DENSITY, pixelScale: SCALE, viewingDistanceCm: 35, pupilMm: 3, luminance: LUM, residualD: residual, strength, alpha, observerNoise: OBSERVER_NOISE, results }, null, 1));
}
main();
