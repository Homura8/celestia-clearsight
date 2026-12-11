/**
 * Export golden numerical fixtures from the TypeScript reference engine for the native Android
 * engine's parity tests (android/engine/src/test/kotlin/.../ParityTest.kt).
 *
 *   npx tsx scripts/android/export_parity_fixtures.ts
 *
 * Writes android/engine/src/test/resources/parity/*.json. Fixtures are deterministic; re-export and
 * commit whenever the reference optics or Legibility algorithms change.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generatePsf } from '../../src/optics/psf';
import { CLINICAL_PRESETS, DEFAULT_OPTICAL_CONFIG, applyClinicalPreset } from '../../src/optics/prescription';
import { OpticalConfig, PsfResult, DEFAULT_HOA } from '../../src/optics/types';
import { LinearRgbImage } from '../../src/optics/chromatic';
import {
  buildLegibilityRealtimeKernel,
  resolveLegibilityFirSize,
} from '../../src/algorithms/legibilityRealtime';
import { legibilityContextEnsemble, runClearSightLegibility, runLegibilityRealtime } from '../../src/algorithms/legibility';
import { applyCompactKernel, compactKernelAffine } from '../../src/algorithms/realtimeKernel';
import { simulateRetinalImage } from '../../src/algorithms/linearConvolve';
import { DEFAULT_ALGORITHM_PARAMS } from '../../src/algorithms/types';

const OUT = join(dirname(fileURLToPath(import.meta.url)), '../../android/engine/src/test/resources/parity');
mkdirSync(OUT, { recursive: true });

const arr = (a: ArrayLike<number>) => Array.from(a);

/** Android phone geometry used by the fixtures: Xiaomi 15 Pro (521.77 ppi, density 3.75 => 139.14 ppi per dp). */
const PHONE_DP_PPI = 521.7689 / 3.75;

const phonePresby: OpticalConfig = {
  ...DEFAULT_OPTICAL_CONFIG,
  eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
  otherEye: undefined,
  ageYears: 55,
  accommodationMode: 'comfortable',
  viewingDistanceCm: 35,
  displayPpi: PHONE_DP_PPI,
  displayLuminanceCdM2: 250,
  pupilDiameterMm: 3.2,
};

const configs: Record<string, OpticalConfig> = {};
for (const p of CLINICAL_PRESETS) configs[`preset-${p.id}`] = applyClinicalPreset(DEFAULT_OPTICAL_CONFIG, p.id);
configs['phone-presbyopia-35cm'] = phonePresby;
configs['phone-myopia-astig-hoa'] = {
  ...phonePresby,
  eye: { sphereD: -3.5, cylinderD: -0.75, axisDeg: 20, vertexDistanceMm: 12 },
  ageYears: 34,
  accommodationMode: 'relaxed',
  viewingDistanceCm: 40,
  hoa: { ...DEFAULT_HOA, c40: 0.06, c3m1: 0.03, c3p3: -0.02 },
  enableStilesCrawford: true,
};
configs['mono-auto-pupil-negative'] = {
  ...configs['preset-moderate-myopia'],
  psfModel: 'wave-monochromatic',
  autoPupilFromLuminance: true,
  polarity: 'negative',
};
configs['pillbox-astig'] = { ...configs['preset-astigmatism-wtr'], psfModel: 'geometric-pillbox' };
configs['gaussian-presby'] = { ...configs['preset-presbyopia-56'], psfModel: 'gaussian-approx' };

function psfSummary(psf: PsfResult, includeKernel: boolean) {
  const r = psf.residual;
  return {
    size: psf.size,
    requiredKernelSize: psf.requiredKernelSize,
    strehlRatio: psf.strehlRatio,
    pupilGridSize: psf.pupilGridSize,
    oversampleFactor: psf.oversampleFactor,
    maxPhaseStepRad: psf.maxPhaseStepRad,
    nyquistSafe: psf.nyquistSafe,
    capturedEnergyFraction: psf.capturedEnergyFraction,
    channelCapturedEnergy: psf.channelCapturedEnergy,
    modelReliability: psf.modelReliability,
    effectivePupilMm: psf.effectivePupilMm,
    lcaOffsetsD: psf.lcaOffsetsD,
    zernike: psf.zernikeSecondOrder,
    mtf: {
      firstNearNullCpd: psf.mtf.firstNearNullCpd,
      firstPhaseReversalCpd: psf.mtf.firstPhaseReversalCpd,
      cutoff50Cpd: psf.mtf.cutoff50Cpd,
      cutoff10Cpd: psf.mtf.cutoff10Cpd,
    },
    feasibility: { regime: psf.feasibility.regime, score: psf.feasibility.score },
    residual: {
      residualMeridian1D: r.residualMeridian1D,
      residualMeridian2D: r.residualMeridian2D,
      appliedAccommodationD: r.appliedAccommodationD,
      maxAccommodationD: r.maxAccommodationD,
      M: r.residualVectors.mD,
      J0: r.residualVectors.j0D,
      J45: r.residualVectors.j45D,
      geometricBlurDiameterPx: r.geometricBlurDiameterPx,
      pixelsPerDegree: r.pixelsPerDegree,
    },
    luminancePsf: includeKernel ? arr(psf.luminancePsf) : undefined,
    channelSums: psf.channels.map((c) => c.reduce((a, b) => a + b, 0)),
    centerTaps: psf.channels.map((c) => c[((psf.size - 1) >> 1) * psf.size + ((psf.size - 1) >> 1)]),
  };
}

// --- 1. Optics: residual refraction + PSF bundles --------------------------------------------------
const optics: Record<string, unknown> = {};
for (const [id, cfg] of Object.entries(configs)) {
  optics[id] = { config: cfg, maxKernelSize: 65, psf: psfSummary(generatePsf(cfg, { maxKernelSize: 65 }), true) };
}
// HiDPI processing grid exactly like the web preview worker (pixelScale 3.75 => maxKernel 129)
const scale = 3.75;
const phonePreview: OpticalConfig = { ...phonePresby, displayPpi: phonePresby.displayPpi * scale };
optics['phone-presbyopia-35cm@3.75x'] = {
  config: phonePreview,
  maxKernelSize: 129,
  psf: psfSummary(generatePsf(phonePreview, { maxKernelSize: 129 }), true),
};
optics['phone-presbyopia-35cm@3.75x-ens+0.125'] = {
  config: phonePreview,
  maxKernelSize: 129,
  defocusOffsetD: 0.125,
  psf: psfSummary(generatePsf(phonePreview, { maxKernelSize: 129, defocusOffsetD: 0.125 }), true),
};
writeFileSync(join(OUT, 'optics.json'), JSON.stringify(optics));

// --- 2. Deterministic test image (dark glyph-like strokes + a chromatic patch) ----------------------
function makeImage(w: number, h: number): LinearRgbImage {
  const r = new Float32Array(w * h).fill(0.92);
  const g = new Float32Array(w * h).fill(0.92);
  const b = new Float32Array(w * h).fill(0.92);
  const set = (x: number, y: number, v: [number, number, number]) => {
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    const i = y * w + x;
    r[i] = v[0]; g[i] = v[1]; b[i] = v[2];
  };
  const black: [number, number, number] = [0.0, 0.0, 0.0];
  // "E"-like and "C"-like strokes of 2-3 px width
  for (let y = 6; y < 26; y++) for (let x = 6; x < 9; x++) set(x, y, black);
  for (const yy of [6, 15, 23]) for (let y = yy; y < yy + 3; y++) for (let x = 6; x < 20; x++) set(x, y, black);
  for (let a = 0; a < 360; a += 2) {
    const rad = (a * Math.PI) / 180;
    if (a > 30 && a < 330) for (let t = 0; t < 3; t++) set(Math.round(34 + (9 - t) * Math.cos(rad)), Math.round(16 + (9 - t) * Math.sin(rad)), black);
  }
  for (let y = 30; y < 42; y++) for (let x = 40; x < 58; x++) set(x, y, [0.75, 0.12, 0.05]);
  for (let x = 4; x < 60; x += 4) for (let y = 34; y < 44; y++) set(x, y, [0.02, 0.02, 0.02]);
  return { width: w, height: h, r, g, b };
}
const img = makeImage(64, 48);
// Dark-mode version (light strokes on a dark background) for the polarity-aware target.
const imgInv: LinearRgbImage = {
  width: img.width, height: img.height,
  r: img.r.map((v) => 1 - v), g: img.g.map((v) => 1 - v), b: img.b.map((v) => 1 - v),
};
const imgJson = { width: img.width, height: img.height, r: arr(img.r), g: arr(img.g), b: arr(img.b) };

// --- 3. Legibility tiers on the test image -------------------------------------------------------
interface Case { id: string; config: OpticalConfig; pixelScale: number; strength: number; maxDisplayRadiance: number; inverted?: boolean }
const cases: Case[] = [
  { id: 'desk-moderate-myopia', config: configs['preset-moderate-myopia'], pixelScale: 1, strength: 0.78, maxDisplayRadiance: 1 },
  { id: 'astig-hidpi2', config: configs['preset-astigmatism-wtr'], pixelScale: 2, strength: 1.0, maxDisplayRadiance: 1 },
  { id: 'presby-low-strength', config: configs['preset-presbyopia-56'], pixelScale: 1, strength: 0.1, maxDisplayRadiance: 1 },
  { id: 'phone-presby-1.5x', config: phonePresby, pixelScale: 1.5, strength: 0.78, maxDisplayRadiance: 1 },
  { id: 'combined-hdr2', config: configs['preset-combined-complex'], pixelScale: 1, strength: 0.6, maxDisplayRadiance: 2 },
  // Light strokes on a dark background: exercises the polarity-aware (dark-background lift) target.
  { id: 'phone-dark-mode-1.5x', config: phonePresby, pixelScale: 1.5, strength: 0.6, maxDisplayRadiance: 1, inverted: true },
];

const legibility: unknown[] = [];
for (const c of cases) {
  const previewConfig = c.pixelScale > 1 ? { ...c.config, displayPpi: c.config.displayPpi * c.pixelScale } : c.config;
  const maxKernel = c.pixelScale > 1 ? Math.min(129, Math.round(65 * c.pixelScale) | 1) : 65;
  const psf = generatePsf(previewConfig, { maxKernelSize: maxKernel });
  const params = { ...DEFAULT_ALGORITHM_PARAMS, strength: c.strength };
  const ctxBase = {
    psf,
    luminanceCdM2: previewConfig.displayLuminanceCdM2,
    pixelScale: c.pixelScale,
    maxDisplayRadiance: c.maxDisplayRadiance,
  };
  const admmCtx = { ...ctxBase, psfEnsemble: legibilityContextEnsemble('clearsight-legibility', previewConfig, maxKernel, psf) };
  const rtCtx = { ...ctxBase, psfEnsemble: legibilityContextEnsemble('legibility-realtime', previewConfig, maxKernel, psf) };
  const src = c.inverted ? imgInv : img;
  const admm = runClearSightLegibility(src, admmCtx as never, params);
  const rt = runLegibilityRealtime(src, rtCtx as never, params);
  const firSize = resolveLegibilityFirSize(psf);
  const kernel = buildLegibilityRealtimeKernel(psf, c.strength, previewConfig.displayLuminanceCdM2, rtCtx.psfEnsemble, c.maxDisplayRadiance, c.pixelScale, firSize);
  const retinalUnmod = simulateRetinalImage(src, psf, c.maxDisplayRadiance);
  const retinalComp = simulateRetinalImage(admm.displayed, psf, c.maxDisplayRadiance);
  legibility.push({
    ...c,
    maxKernel,
    admm: {
      r: arr(admm.displayed.r), g: arr(admm.displayed.g), b: arr(admm.displayed.b),
      preClipMin: admm.preClipMin, preClipMax: admm.preClipMax, clippedFraction: admm.clippedFraction,
      iterationsUsed: admm.iterationsUsed, primalResidual: admm.primalResidual,
    },
    realtime: {
      firSize,
      kernel: arr(kernel.channels[0]),
      affine: compactKernelAffine(kernel, c.maxDisplayRadiance),
      isIdentity: kernel.isIdentity,
      r: arr(rt.displayed.r), g: arr(rt.displayed.g), b: arr(rt.displayed.b),
      preClipMin: rt.preClipMin, preClipMax: rt.preClipMax, clippedFraction: rt.clippedFraction,
    },
    retinalUnmodified: { r: arr(retinalUnmod.r), g: arr(retinalUnmod.g), b: arr(retinalUnmod.b) },
    retinalCompensated: { r: arr(retinalComp.r), g: arr(retinalComp.g), b: arr(retinalComp.b) },
  });
}
// Exact identity at strength 0 on the FIR path
const zeroK = buildLegibilityRealtimeKernel(generatePsf(phonePresby, { maxKernelSize: 65 }), 0, 250, undefined, 1, 1, 15);
const zeroOut = applyCompactKernel(img, zeroK);
writeFileSync(
  join(OUT, 'legibility.json'),
  JSON.stringify({ image: imgJson, cases: legibility, identity: { isIdentity: zeroK.isIdentity, r: arr(zeroOut.displayed.r) } })
);
console.log(`Wrote parity fixtures for ${Object.keys(optics).length} optics configs and ${cases.length} Legibility cases to ${OUT}`);
