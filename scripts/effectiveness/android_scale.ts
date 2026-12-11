/**
 * Android processing-resolution study (docs/ANDROID.md, "Processing resolution").
 *
 *   npx tsx scripts/effectiveness/android_scale.ts [conditionId] [--quick]
 *
 * The phone (Xiaomi 15 Pro: 521.77 ppi, density 3.75) shows content at 3.75 device pixels per dp.
 * Running Legibility at native resolution matches the web preview contract (pixelScale = renderScale)
 * but costs ~4x more GPU time than a half-resolution solve. This study evaluates, with the same
 * letter-acuity observer at the NATIVE pixel grid, whether processing at half resolution
 * (2x2 box decode -> solve at pixelScale 1.875 -> bilinear upsample, exactly the GPU path) loses
 * predicted legibility, for both tiers. It never tunes parameters; results go to
 * scripts/effectiveness/results/android/<id>.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_ALGORITHM_PARAMS, runAlgorithm, type AlgorithmId } from '../../src/algorithms';
import { legibilityContextEnsemble } from '../../src/algorithms/legibility';
import { oklabChromaStats } from '../../src/metrics/letterAcuity';
import { DEFAULT_OPTICAL_CONFIG, generatePsf, type OpticalConfig, type PsfResult } from '../../src/optics';
import type { LinearRgbImage } from '../../src/optics/chromatic';
import {
  calibrateNoise,
  computeSignals,
  configForResidual,
  legibilityReserveLog10,
  logMarGrid,
  psfFor,
  thresholdFromSignals,
  type MethodFn,
} from './harness';
import { REFERENCE_PUPIL_MM } from './run_study';

const NATIVE_PPI = 521.7689;
const DENSITY = 3.75;

interface PhoneCondition { id: string; label: string; viewingDistanceCm: number; pupilMm: number; residualMD: number; cylD: number; axisDeg: number }
const CONDITIONS: PhoneCondition[] = [
  { id: 'phone-myopia-1.0', label: 'Phone 522 ppi @35 cm, +1.00 D myopic, 3 mm pupil', viewingDistanceCm: 35, pupilMm: 3.0, residualMD: 1.0, cylD: 0, axisDeg: 0 },
  { id: 'phone-presby-1.5', label: 'Phone 522 ppi @35 cm, −1.50 D presbyopic, 3 mm pupil', viewingDistanceCm: 35, pupilMm: 3.0, residualMD: -1.5, cylD: 0, axisDeg: 0 },
  { id: 'phone-astig-1.0', label: 'Phone 522 ppi @35 cm, +0.25 D with −1.00 D × 20, 3 mm pupil', viewingDistanceCm: 35, pupilMm: 3.0, residualMD: 0.25, cylD: -1.0, axisDeg: 20 },
];

/** 2x2 box average (the GPU decode at factor 2); odd edges replicate the last row/column. */
function downsample2(src: LinearRgbImage): LinearRgbImage {
  const w = Math.ceil(src.width / 2), h = Math.ceil(src.height / 2);
  const mk = () => new Float32Array(w * h);
  const out = { width: w, height: h, r: mk(), g: mk(), b: mk() };
  for (const c of ['r', 'g', 'b'] as const) {
    const s = src[c], d = out[c];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
        const sx = Math.min(src.width - 1, 2 * x + i), sy = Math.min(src.height - 1, 2 * y + j);
        acc += s[sy * src.width + sx];
      }
      d[y * w + x] = acc / 4;
    }
  }
  return out;
}

/** Bilinear upsample by 2 with pixel-centre alignment and clamped edges (GL_LINEAR + CLAMP_TO_EDGE). */
function upsample2(src: LinearRgbImage, w: number, h: number): LinearRgbImage {
  const mk = () => new Float32Array(w * h);
  const out = { width: w, height: h, r: mk(), g: mk(), b: mk() };
  for (const c of ['r', 'g', 'b'] as const) {
    const s = src[c], d = out[c];
    for (let y = 0; y < h; y++) {
      const fy = Math.min(src.height - 1, Math.max(0, (y + 0.5) / 2 - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(src.height - 1, y0 + 1), ty = fy - y0;
      for (let x = 0; x < w; x++) {
        const fx = Math.min(src.width - 1, Math.max(0, (x + 0.5) / 2 - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(src.width - 1, x0 + 1), tx = fx - x0;
        const a = s[y0 * src.width + x0] * (1 - tx) + s[y0 * src.width + x1] * tx;
        const b = s[y1 * src.width + x0] * (1 - tx) + s[y1 * src.width + x1] * tx;
        d[y * w + x] = a * (1 - ty) + b * ty;
      }
    }
  }
  return out;
}

function main() {
  const quick = process.argv.includes('--quick');
  const only = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : undefined;
  const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.0, autoPupilFromLuminance: false };
  const noise = calibrateNoise({ ...base, pupilDiameterMm: REFERENCE_PUPIL_MM });
  for (const cond of CONDITIONS.filter((c) => !only || c.id === only)) {
    const t0 = performance.now();
    const baseC: OpticalConfig = { ...base, pupilDiameterMm: cond.pupilMm };
    const native: OpticalConfig = { ...baseC, displayPpi: NATIVE_PPI, viewingDistanceCm: cond.viewingDistanceCm };
    const half: OpticalConfig = { ...native, displayPpi: NATIVE_PPI / 2 };
    const kNative = Math.min(129, Math.round(65 * DENSITY) | 1);
    const kHalf = Math.min(129, Math.round(65 * DENSITY / 2) | 1);
    const view = (dM: number, inFocus = false) =>
      psfFor(inFocus ? configForResidual(native, 0, 0, 0) : configForResidual(native, cond.residualMD + dM, cond.cylD, cond.axisDeg), kNative);
    const design = view(0);
    const focus = view(0, true);
    const ppd = design.residual.pixelsPerDegree;
    const views = [
      { label: 'matched', psf: design }, { label: '+0.25', psf: view(0.25) }, { label: '-0.25', psf: view(-0.25) },
      { label: '+0.5', psf: view(0.5) }, { label: '-0.5', psf: view(-0.5) }, { label: 'focus', psf: focus },
    ];
    const designCfgN = configForResidual(native, cond.residualMD, cond.cylD, cond.axisDeg);
    const designCfgH = configForResidual(half, cond.residualMD, cond.cylD, cond.axisDeg);
    const psfHalf = generatePsf(designCfgH, { maxKernelSize: kHalf });
    const cache = new Map<string, PsfResult>();
    const psfAt = (cfg: OpticalConfig, k: number, d: number): PsfResult => {
      const key = `${cfg.displayPpi}|${k}|${d}`;
      if (!cache.has(key)) cache.set(key, generatePsf(cfg, { maxKernelSize: k, defocusOffsetD: d }));
      return cache.get(key)!;
    };
    const run = (aid: AlgorithmId, src: LinearRgbImage, cfg: OpticalConfig, psf: PsfResult, k: number, ps: number) =>
      runAlgorithm(aid, src, { psf, luminanceCdM2: 180, pixelScale: ps, psfEnsemble: legibilityContextEnsemble(aid, cfg, k, psf, psfAt) }, DEFAULT_ALGORITHM_PARAMS).displayed;
    const atNative = (aid: AlgorithmId): MethodFn => (src) => run(aid, src, designCfgN, design, kNative, DENSITY);
    const atHalf = (aid: AlgorithmId): MethodFn => (src) =>
      upsample2(run(aid, downsample2(src), designCfgH, psfHalf, kHalf, DENSITY / 2), src.width, src.height);
    const methods: Array<[string, MethodFn]> = [
      ['Original', (s) => s],
      ['Original via half-res round trip (decode/encode only)', (s) => upsample2(downsample2(s), s.width, s.height)],
      ['Legibility ADMM @ native (3.75 px/dp)', atNative('clearsight-legibility')],
      ['Legibility ADMM @ half (1.875 px/dp)', atHalf('clearsight-legibility')],
      ['Legibility-RT FIR @ native (29 taps)', atNative('legibility-realtime')],
      ['Legibility-RT FIR @ half (29 taps)', atHalf('legibility-realtime')],
    ];
    const grid = logMarGrid(-0.1, 1.3, quick ? 0.1 : 0.05);
    const results: Record<string, unknown>[] = [];
    let reserveSizes: number[] = [];
    console.log(`\n${cond.label}  (ppd ${ppd.toFixed(1)}, blur ${design.residual.geometricBlurDiameterPx.toFixed(1)} px native, PSF ${design.size}/${psfHalf.size})`);
    for (const [name, fn] of methods) {
      const t1 = performance.now();
      const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: grid, keepDisplayed: true });
      const acuity: Record<string, { ideal: number; sharp: number; censoredSharp: string }> = {};
      for (const v of views) {
        const a = thresholdFromSignals(sigs, v.label, 'ideal', ppd);
        const b = thresholdFromSignals(sigs, v.label, 'sharp', ppd);
        acuity[v.label] = { ideal: a.logMar, sharp: b.logMar, censoredSharp: b.censored };
      }
      if (name === 'Original') {
        const t = acuity.matched.sharp;
        reserveSizes = [Math.round((t + 0.1) * 100) / 100, Math.round((t + 0.25) * 100) / 100];
      }
      const reserve: Record<string, Record<string, number>> = {};
      for (const lm of reserveSizes) {
        const [sig] = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: [lm] });
        reserve[lm.toFixed(2)] = {};
        for (const v of views) reserve[lm.toFixed(2)][v.label] = legibilityReserveLog10(sig, v.label, 'sharp', ppd);
      }
      const mid = sigs.find((s) => s.logMar >= acuity.matched.sharp) ?? sigs[Math.floor(sigs.length / 2)];
      const chroma = oklabChromaStats(mid.displayed!);
      results.push({ method: name, acuity, reserve, chromaP99: chroma.p99Chroma });
      const r0 = reserve[reserveSizes[0].toFixed(2)];
      console.log(
        `${name.padEnd(54)} matched ${acuity.matched.sharp.toFixed(2)}  ±0.25 ${acuity['+0.25'].sharp.toFixed(2)}/${acuity['-0.25'].sharp.toFixed(2)}  ` +
          `±0.5 ${acuity['+0.5'].sharp.toFixed(2)}/${acuity['-0.5'].sharp.toFixed(2)}  focus ${acuity.focus.sharp.toFixed(2)}  ` +
          `reserve ${r0.matched.toFixed(2)}  chroma ${chroma.p99Chroma.toFixed(4)}  (${((performance.now() - t1) / 1000).toFixed(0)}s)`
      );
    }
    const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results/android');
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(dir, `${cond.id}.json`), JSON.stringify({
      condition: cond, nativePpi: NATIVE_PPI, density: DENSITY, pixelsPerDegree: ppd, observerNoise: noise, reserveSizes,
      designPsf: { native: design.size, half: psfHalf.size, reliability: design.modelReliability },
      generatedWith: { grid: quick ? 0.1 : 0.05, observer: 'sharp-template (and ideal)', note: 'evaluated at the native pixel grid' },
      results,
    }, null, 1));
    console.log(`(${((performance.now() - t0) / 1000).toFixed(0)} s)`);
  }
}
main();
