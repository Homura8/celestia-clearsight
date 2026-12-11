import { LinearRgbImage } from '../optics/chromatic';
import { generatePsf } from '../optics/psf';
import { OpticalConfig, PsfResult } from '../optics/types';
import { PsfEnsembleMember, runLegibilityAdmm } from './legibilityAdmm';
import { buildLegibilityRealtimeKernel, resolveLegibilityFirSize } from './legibilityRealtime';
import { LEGIBILITY_DARK_BACKGROUND_LIFT, LEGIBILITY_LOWER_HEADROOM_FRACTION } from './legibilityConstants';
import { applyCompactKernel } from './realtimeKernel';
import { AlgorithmParams, AlgorithmResult, PrecompensationContext } from './types';

/**
 * Defocus-uncertainty half-width (D) of the robust design ensemble for the real-time FIR tier.
 * ±0.25 D covers typical accommodation microfluctuation (~0.1–0.3 D), ~±10 cm distance drift at
 * 50–70 cm, and a quarter-diopter prescription rounding step (see docs/COMPENSATION_EFFECTIVENESS.md).
 */
export const LEGIBILITY_ENSEMBLE_SPREAD_D = 0.25;

/**
 * Ensemble half-width (D) for the default Legibility ADMM. The readable-distance study
 * (docs/COMPENSATION_EFFECTIVENESS.md §9) found ±0.125 D keeps the same robustness to ±0.25 D
 * prescription/distance error as ±0.25 D while giving 0.02–0.06 logMAR more glasses-off acuity.
 */
export const LEGIBILITY_ADMM_SPREAD_D = 0.125;

/** Total-variation weight of the default Legibility ADMM (lower = crisper strokes; §9). */
export const LEGIBILITY_TV_WEIGHT = 0.001;

export { LEGIBILITY_DARK_BACKGROUND_LIFT, LEGIBILITY_LOWER_HEADROOM_FRACTION } from './legibilityConstants';

/**
 * The design ensemble a Legibility tier must run with, or `undefined` for every other algorithm.
 * Every execution path (preview/analysis/trial worker, WebGPU engine, synchronous UI fallbacks,
 * the effectiveness study) builds its ensemble through this one function so experimental
 * conditions cannot silently differ between paths. `psfAt` lets callers reuse a PSF cache; members
 * must share the pixel scale of `psf` (pass the preview config / kernel size used to build it).
 */
export function legibilityContextEnsemble(
  algorithmId: string,
  config: OpticalConfig,
  maxKernelSize: number,
  psf: PsfResult,
  psfAt: (cfg: OpticalConfig, maxKernel: number, defocusOffsetD: number) => PsfResult = (cfg, k, d) =>
    generatePsf(cfg, { maxKernelSize: k, defocusOffsetD: d })
): PsfEnsembleMember[] | undefined {
  if (algorithmId !== 'clearsight-legibility' && algorithmId !== 'legibility-realtime') return undefined;
  const spread = legibilitySpreadD(algorithmId);
  return [
    { psf: psfAt(config, maxKernelSize, -spread), weight: 1 },
    { psf, weight: 1 },
    { psf: psfAt(config, maxKernelSize, spread), weight: 1 },
  ];
}

/** Design-ensemble half-width used by each Legibility tier. */
export function legibilitySpreadD(algorithmId: 'clearsight-legibility' | 'legibility-realtime'): number {
  return algorithmId === 'clearsight-legibility' ? LEGIBILITY_ADMM_SPREAD_D : LEGIBILITY_ENSEMBLE_SPREAD_D;
}

/**
 * Production ADMM iteration count. The effectiveness study (Phase 2) found 8 iterations retain
 * ~97% of the 24-iteration legibility gain (sharp-observer acuity 0.41 vs 0.40 logMAR, reserve
 * 0.84 vs 0.85 log10 at +1.00 D) at one third of the cost; further iterations mostly sharpen
 * near-null structure that is fragile under defocus mismatch.
 */
export const LEGIBILITY_ADMM_ITERATIONS = 8;

/**
 * Map the user-facing "filter strength" (0..1) to the retinal target contrast alpha.
 * strength = 0 -> exact identity; strength = 1 -> alpha = 0.40. The default strength (0.78) yields
 * alpha ≈ 0.53, close to the legibility optimum found in the effectiveness study (alpha 0.35–0.7).
 */
export function legibilityTargetContrast(strength: number): number {
  const s = Math.max(0, Math.min(1, strength));
  return 1 - 0.6 * s;
}

/**
 * Build the robust design ensemble {M - d, M, M + d} (equal weights) for a configuration.
 * `pixelScale` > 1 renders the PSFs at HiDPI backing density exactly like the preview worker.
 */
export function buildLegibilityEnsemble(
  config: OpticalConfig,
  maxKernelSize: number,
  centerPsf?: PsfResult,
  spreadD: number = LEGIBILITY_ENSEMBLE_SPREAD_D
): PsfEnsembleMember[] {
  const center = centerPsf ?? generatePsf(config, { maxKernelSize });
  if (spreadD <= 0) return [{ psf: center, weight: 1 }];
  return [
    { psf: generatePsf(config, { maxKernelSize, defocusOffsetD: -spreadD }), weight: 1 },
    { psf: center, weight: 1 },
    { psf: generatePsf(config, { maxKernelSize, defocusOffsetD: spreadD }), weight: 1 },
  ];
}

/** Dispatcher entry for 'clearsight-legibility'. */
export function runClearSightLegibility(
  src: LinearRgbImage,
  ctx: PrecompensationContext,
  params: AlgorithmParams
): AlgorithmResult {
  const strength = Math.max(0, Math.min(1, params.strength));
  if (strength <= 1e-4) {
    return {
      algorithmId: 'clearsight-legibility',
      displayed: {
        width: src.width,
        height: src.height,
        r: new Float32Array(src.r),
        g: new Float32Array(src.g),
        b: new Float32Array(src.b),
      },
      computeTimeMs: 0,
      preClipMin: 0,
      preClipMax: 1,
      clippedFraction: 0,
      iterationsUsed: 0,
      converged: true,
      notes: 'Strength = 0% (exact identity pass-through)',
    };
  }
  const res = runLegibilityAdmm(src, ctx.psf, {
    targetContrast: legibilityTargetContrast(strength),
    ensemble: ctx.psfEnsemble,
    luminanceCdM2: ctx.luminanceCdM2,
    maxDisplayRadiance: ctx.maxDisplayRadiance,
    pixelScale: ctx.pixelScale,
    iterations: LEGIBILITY_ADMM_ITERATIONS,
    tvWeight: LEGIBILITY_TV_WEIGHT,
    lowerHeadroomFraction: LEGIBILITY_LOWER_HEADROOM_FRACTION,
    darkBackgroundLift: LEGIBILITY_DARK_BACKGROUND_LIFT,
    // Below 20% strength blend smoothly toward the exact identity (continuous slider behaviour)
    strength: strength < 0.2 ? strength / 0.2 : 1,
  });
  const ensembleSize = ctx.psfEnsemble?.length ?? 1;
  const { luminancePlane: _lum, ...rest } = res;
  void _lum;
  return {
    ...rest,
    notes: `Achromatic luminance solve, target contrast α=${legibilityTargetContrast(strength).toFixed(2)}, ${
      ensembleSize > 1 ? `${ensembleSize}-PSF defocus ensemble` : 'single PSF (no ensemble supplied)'
    }`,
  };
}

/** Dispatcher entry for 'legibility-realtime' (single-pass compact FIR tier of the Legibility design). */
export function runLegibilityRealtime(
  src: LinearRgbImage,
  ctx: PrecompensationContext,
  params: AlgorithmParams
): AlgorithmResult {
  const t0 = performance.now();
  const scale = Math.max(1, ctx.pixelScale ?? 1);
  const maxRad = Math.max(1, ctx.maxDisplayRadiance ?? 1);
  const firSize = resolveLegibilityFirSize(ctx.psf);
  if (params.strength <= 1e-4) {
    return {
      algorithmId: 'legibility-realtime',
      displayed: { width: src.width, height: src.height, r: new Float32Array(src.r), g: new Float32Array(src.g), b: new Float32Array(src.b) },
      computeTimeMs: 0,
      preClipMin: 0,
      preClipMax: 1,
      clippedFraction: 0,
      iterationsUsed: 0,
      notes: 'Strength = 0% (exact identity pass-through)',
    };
  }
  const kernel = buildLegibilityRealtimeKernel(
    ctx.psf,
    params.strength,
    ctx.luminanceCdM2,
    ctx.psfEnsemble,
    maxRad,
    scale,
    firSize
  );
  const res = applyCompactKernel(src, kernel, t0, 'legibility-realtime');
  return {
    ...res,
    notes: `${kernel.size}×${kernel.size} achromatic Legibility FIR (${
      (ctx.psfEnsemble?.length ?? 1) > 1 ? `${ctx.psfEnsemble?.length}-PSF ensemble` : 'single PSF'
    }), single shader pass`,
  };
}
