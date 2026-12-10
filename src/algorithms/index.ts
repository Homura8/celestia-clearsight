import { LinearRgbImage } from '../optics/chromatic';
import { runBoundedAdmmPrecompensation } from './boundedAdmm';
import {
  runHighContrastBaseline,
  runUnmodifiedBaseline,
  runUnsharpMaskBaseline,
} from './baselines';
import { runJiToneMapPrecompensation } from './jiToneMap';
import { runClearSightLegibility, runLegibilityRealtime } from './legibility';
import { runRealtimeFirPrecompensation } from './realtimeKernel';
import {
  AlgorithmId,
  AlgorithmParams,
  AlgorithmResult,
  DEFAULT_ALGORITHM_PARAMS,
  PrecompensationContext,
} from './types';
import { runWienerPrecompensation } from './wiener';

export * from './types';
export * from './linearConvolve';
export * from './wiener';
export * from './jiToneMap';
export * from './boundedAdmm';
export * from './realtimeKernel';
export * from './baselines';
export * from './legibilityAdmm';
export * from './legibility';
export * from './legibilityRealtime';

/**
 * Unified dispatcher running any pre-compensation algorithm or conventional baseline
 * in strict linear display light [0, 1].
 */
export function runAlgorithm(
  algorithmId: AlgorithmId,
  src: LinearRgbImage,
  ctx: PrecompensationContext,
  params: AlgorithmParams = DEFAULT_ALGORITHM_PARAMS
): AlgorithmResult {
  const maxRad = Math.max(1.0, ctx.maxDisplayRadiance ?? 1.0);
  const pixelScale = Math.max(1.0, ctx.pixelScale ?? 1.0);
  switch (algorithmId) {
    case 'unmodified':
      return runUnmodifiedBaseline(src);
    case 'clearsight-legibility':
      return runClearSightLegibility(src, ctx, params);
    case 'legibility-realtime':
      return runLegibilityRealtime(src, ctx, params);
    case 'wiener-affine':
      return runWienerPrecompensation(src, ctx.psf, params, 'affine', maxRad, pixelScale);
    case 'wiener-clipped':
      return runWienerPrecompensation(src, ctx.psf, params, 'clipped', maxRad, pixelScale);
    case 'ji-tonemap':
      return runJiToneMapPrecompensation(src, ctx.psf, params, maxRad, pixelScale);
    case 'bounded-tv-admm':
      return runBoundedAdmmPrecompensation(src, ctx.psf, params, {
        useCsfWeighting: false,
        luminanceCdM2: ctx.luminanceCdM2,
        maxDisplayRadiance: maxRad,
        pixelScale,
      });
    case 'csf-perceptual-admm':
      return runBoundedAdmmPrecompensation(src, ctx.psf, params, {
        useCsfWeighting: true,
        luminanceCdM2: ctx.luminanceCdM2,
        maxDisplayRadiance: maxRad,
        pixelScale,
      });
    case 'realtime-fir':
      return runRealtimeFirPrecompensation(
        src,
        ctx.psf,
        params,
        ctx.luminanceCdM2,
        maxRad,
        pixelScale
      );
    case 'unsharp-mask':
      return runUnsharpMaskBaseline(src, params, maxRad, pixelScale);
    case 'high-contrast':
      return runHighContrastBaseline(src, params, maxRad);
  }
}
