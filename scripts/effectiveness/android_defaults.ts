/**
 * Android default-profile study (docs/ANDROID.md, "Conservative defaults").
 *
 *   npx tsx scripts/effectiveness/android_defaults.ts
 *
 * Live compensation is visible to whoever looks at the phone, including people whose focus is
 * already sharp, and to users who have not yet entered their vision. This evaluates candidate
 * default (design residual, strength) pairs on the phone grid (522 ppi, 3.75 px/dp, 35 cm, 3 mm
 * pupil) with the letter-acuity observer under: the matched blur, ±0.25 D mismatch, and in-focus
 * viewing (a clear-sighted reader). The default must cost a clear-sighted reader little while still
 * helping the matched reader. Nothing is tuned on held-out conditions. Writes
 * scripts/effectiveness/results/android/defaults.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm } from '../../src/algorithms';
import { legibilityContextEnsemble } from '../../src/algorithms/legibility';
import { DEFAULT_OPTICAL_CONFIG, generatePsf, type OpticalConfig, type PsfResult } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, legibilityReserveLog10, logMarGrid, psfFor, thresholdFromSignals, type MethodFn } from './harness';
import { REFERENCE_PUPIL_MM } from './run_study';

const NATIVE_PPI = 521.7689;
const DENSITY = 3.75;
const K = Math.min(129, Math.round(65 * DENSITY) | 1);

function main() {
  const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.0, autoPupilFromLuminance: false, displayPpi: NATIVE_PPI, viewingDistanceCm: 35 };
  const noise = calibrateNoise({ ...base, pupilDiameterMm: REFERENCE_PUPIL_MM });
  const cache = new Map<string, PsfResult>();
  const psfAt = (cfg: OpticalConfig, k: number, d: number): PsfResult => {
    const key = `${cfg.eye.sphereD}|${cfg.manualAccommodationD}|${cfg.accommodationMode}|${k}|${d}`;
    if (!cache.has(key)) cache.set(key, generatePsf(cfg, { maxKernelSize: k, defocusOffsetD: d }));
    return cache.get(key)!;
  };
  const out: Record<string, unknown>[] = [];
  for (const designD of [0.5, 0.75]) {
    const design = psfFor(configForResidual(base, designD), K);
    const focus = psfFor(configForResidual(base, 0), K);
    const ppd = design.residual.pixelsPerDegree;
    const views = [
      { label: 'matched', psf: design },
      { label: '+0.25', psf: psfFor(configForResidual(base, designD + 0.25), K) },
      { label: '-0.25', psf: psfFor(configForResidual(base, designD - 0.25), K) },
      { label: 'focus', psf: focus },
    ];
    const cfg = configForResidual(base, designD);
    const leg = (strength: number): MethodFn => (src) =>
      runAlgorithm('clearsight-legibility', src, { psf: design, luminanceCdM2: 180, pixelScale: DENSITY, psfEnsemble: legibilityContextEnsemble('clearsight-legibility', cfg, K, design, psfAt) }, { ...DEFAULT_ALGORITHM_PARAMS, strength }).displayed;
    const methods: Array<[string, number, MethodFn]> = [['Original', 0, (s) => s], ...[0.3, 0.5, 0.78].map((s): [string, number, MethodFn] => [`Legibility s=${s}`, s, leg(s)])];
    const grid = logMarGrid(-0.2, 1.0, 0.1);
    let reserveSize = 0;
    console.log(`\nDesign residual +${designD} D (blur ${design.residual.geometricBlurDiameterPx.toFixed(1)} px native, ppd ${ppd.toFixed(1)})`);
    for (const [name, strength, fn] of methods) {
      const t1 = performance.now();
      const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: grid });
      const acuity: Record<string, number> = {};
      for (const v of views) acuity[v.label] = thresholdFromSignals(sigs, v.label, 'sharp', ppd).logMar;
      if (name === 'Original') reserveSize = Math.round((acuity.matched + 0.1) * 100) / 100;
      const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [reserveSize] });
      const reserve: Record<string, number> = {};
      for (const v of views) reserve[v.label] = legibilityReserveLog10(sig, v.label, 'sharp', ppd);
      out.push({ designResidualD: designD, method: name, strength, acuity, reserveAt: reserveSize, reserve });
      console.log(`${name.padEnd(18)} matched ${acuity.matched.toFixed(2)}  +0.25 ${acuity['+0.25'].toFixed(2)}  -0.25 ${acuity['-0.25'].toFixed(2)}  clear-sighted ${acuity.focus.toFixed(2)}  ` +
        `reserve@${reserveSize} matched ${reserve.matched.toFixed(2)} clear ${reserve.focus.toFixed(2)}  (${((performance.now() - t1) / 1000).toFixed(0)}s)`);
    }
  }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results/android');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, 'defaults.json'), JSON.stringify({ nativePpi: NATIVE_PPI, density: DENSITY, viewingDistanceCm: 35, pupilMm: 3, observerNoise: noise, grid: 0.1, results: out }, null, 1));
}
main();
