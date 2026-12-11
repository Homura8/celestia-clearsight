/**
 * Android dark-mode study with realistic colours: how much should the Legibility ADMM lift a dark page?
 *
 *   npx tsx scripts/effectiveness/android_darkmode.ts [residualD=1.0] [strength=0.6]
 *
 * Same phone geometry and observer as android_polarity.ts, but the letters use real dark-theme colours
 * (Google/Material dark: primary text #E8EAED and secondary text #9AA0A6 on #202124) instead of pure white
 * on pure black, plus the light-mode control (#202124 on white). For each design it reports the sharp-
 * observer acuity (matched, ±0.25 D, in focus) and what the page looks like on screen: the mean displayed
 * background and text levels (sRGB) and their contrast ratio (with 1% ambient flare). Simulated only.
 * The 40% flat lift washed pages out on the device (grey text 3.4:1), so v3 ships 20%; "content-scaled"
 * (lift x min(1, B / ref), a research-only option) keeps contrast but loses nearly all of the gain.
 * Writes scripts/effectiveness/results/android/darkmode-<residual>-<strength>.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { simulateRetinalImage } from '../../src/algorithms';
import { LEGIBILITY_DARK_BACKGROUND_LIFT, LEGIBILITY_DARK_LIFT_MIN_CONTRAST, legibilityContextEnsemble, legibilityTargetContrast, LEGIBILITY_ADMM_ITERATIONS, LEGIBILITY_TV_WEIGHT } from '../../src/algorithms/legibility';
import { runLegibilityAdmm } from '../../src/algorithms/legibilityAdmm';
import { DEFAULT_OPTICAL_CONFIG, type LinearRgbImage, type OpticalConfig, type PsfResult } from '../../src/optics';
import { buildLetterChart, extractLetterWindows, letterHeightPxForLogMar, neuralContrastImage } from '../../src/metrics/letterAcuity';
import { configForResidual, logMarGrid, OBSERVER_NOISE, psfFor, thresholdFromSignals, type SizeSignals } from './harness';

const NATIVE_PPI = 521.7689;
const DENSITY = 3.75;
const SCALE = DENSITY / 2;
const K = Math.min(129, Math.round(65 * SCALE) | 1);
const LUM = 250;
OBSERVER_NOISE.sharp = { add: 1.2117160083587913e-6, mult: 7.482887463989677e-5 };
OBSERVER_NOISE.ideal = { add: 1.2875948729290746e-6, mult: 9.695205232085063e-5 };

const lin = (srgb8: number) => {
  const c = srgb8 / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};
const srgb8 = (l: number) => {
  const c = Math.max(0, Math.min(1, l));
  return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055));
};

interface Scheme { name: string; polarity: 'positive' | 'negative'; fg: number; bg: number }
const SCHEMES: Scheme[] = [
  { name: 'light mode: #202124 on #FFFFFF', polarity: 'positive', fg: lin(0x20), bg: 1 },
  { name: 'dark mode primary: #E8EAED on #202124', polarity: 'negative', fg: lin(0xe9), bg: lin(0x20) },
  { name: 'dark mode secondary: #9AA0A6 on #202124', polarity: 'negative', fg: lin(0x9e), bg: lin(0x20) },
];

type Method = { name: string; fn: (src: LinearRgbImage) => LinearRgbImage };

/** Letter chart recoloured to the scheme (charts are 0/1 in linear light). */
function chartFor(scheme: Scheme, h: number, kernel: number) {
  const chart = buildLetterChart(h, kernel, scheme.polarity);
  // Ink weight w (anti-aliased edges are fractional): v -> bg + (fg - bg) w.
  const w = Float32Array.from(chart.image.g, (v) => (scheme.polarity === 'positive' ? 1 - v : v));
  for (const p of [chart.image.r, chart.image.g, chart.image.b]) {
    for (let i = 0; i < p.length; i++) p[i] = scheme.bg + (scheme.fg - scheme.bg) * w[i];
  }
  return { chart, ink: w };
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
  const leg = (name: string, lift: number, contentRef = 0, minContrast = 0): Method => ({
    name,
    fn: (src) =>
      runLegibilityAdmm(src, design, {
        targetContrast: alpha, ensemble, luminanceCdM2: LUM, pixelScale: SCALE, iterations: LEGIBILITY_ADMM_ITERATIONS,
        tvWeight: LEGIBILITY_TV_WEIGHT, lowerHeadroomFraction: 0, darkBackgroundLift: lift, darkLiftContentRef: contentRef, darkLiftMinContrast: minContrast, strength: 1,
      }).displayed,
  });
  const methods: Method[] = [
    { name: 'Original', fn: (s) => s },
    leg('v2 (true black)', 0),
    leg('flat lift 40% (first v3 draft)', 0.4),
    leg('flat lift 20%, no cap', 0.2),
    leg('v3: 20% lift, 4.5:1 cap (shipped)', LEGIBILITY_DARK_BACKGROUND_LIFT, 0, LEGIBILITY_DARK_LIFT_MIN_CONTRAST),
    leg('20% lift, 3.5:1 cap', 0.2, 0, 3.5),
    leg('content-scaled 40%, ref 0.15', 0.4, 0.15),
  ];
  const grid = logMarGrid(-0.2, 1.1, 0.1);
  const results: Record<string, unknown>[] = [];
  console.log(`Phone +${residual} D, strength ${strength} (alpha ${alpha.toFixed(2)}), blur ${design.residual.geometricBlurDiameterPx.toFixed(1)} px`);
  for (const scheme of SCHEMES) {
    console.log(`\n${scheme.name}`);
    let lookAt = 0.5;
    for (const m of methods) {
      const t0 = performance.now();
      const kernel = Math.max(focus.size, ...views.map((v) => v.psf.size));
      const sigs: SizeSignals[] = [];
      for (const lm of grid) {
        const h = letterHeightPxForLogMar(lm, ppd);
        if (h < 2.5) continue;
        const { chart } = chartFor(scheme, h, kernel);
        const displayed = m.fn(chart.image);
        const neural = (img: LinearRgbImage, psf: PsfResult) =>
          extractLetterWindows(neuralContrastImage(simulateRetinalImage(img, psf, 1), ppd, LUM, psf.effectivePupilMm), chart);
        const vs: Record<string, Float64Array[]> = {};
        for (const v of views) vs[v.label] = neural(displayed, v.psf);
        sigs.push({ logMar: lm, heightPx: h, sharp: neural(chart.image, focus), views: vs });
      }
      sigs.sort((a, b) => a.logMar - b.logMar);
      const acuity: Record<string, number> = {};
      for (const v of views) acuity[v.label] = thresholdFromSignals(sigs, v.label, 'sharp', ppd).logMar;
      if (m.name === 'Original') lookAt = Math.round((acuity.matched + 0.2) * 10) / 10;
      // Appearance at a comfortably readable size: mean displayed background / text and contrast ratio.
      const { chart, ink } = chartFor(scheme, letterHeightPxForLogMar(lookAt, ppd), kernel);
      const shown = m.fn(chart.image);
      let bgS = 0, bgN = 0, fgS = 0, fgN = 0;
      for (let i = 0; i < ink.length; i++) {
        if (ink[i] < 0.5) { bgS += shown.g[i]; bgN++; } else { fgS += shown.g[i]; fgN++; }
      }
      const bgL = bgS / bgN, fgL = fgS / fgN;
      const ratio = (Math.max(bgL, fgL) + 0.01) / (Math.min(bgL, fgL) + 0.01);
      results.push({ scheme: scheme.name, method: m.name, acuity, appearanceAtLogMar: lookAt, backgroundLinear: bgL, textLinear: fgL, contrastRatio: ratio });
      console.log(`${m.name.padEnd(34)} acuity matched ${acuity.matched.toFixed(2)} ±0.25 ${acuity['+0.25'].toFixed(2)}/${acuity['-0.25'].toFixed(2)} focus ${acuity.focus.toFixed(2)} | ` +
        `screen bg ${srgb8(bgL)} text ${srgb8(fgL)} ratio ${ratio.toFixed(1)}:1 (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
    }
  }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results/android');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(path.join(dir, `darkmode-${residual}-${strength}.json`),
    JSON.stringify({ nativePpi: NATIVE_PPI, density: DENSITY, pixelScale: SCALE, viewingDistanceCm: 35, pupilMm: 3, luminance: LUM, residualD: residual, strength, alpha, observerNoise: OBSERVER_NOISE, results }, null, 1));
}
main();
