import { LinearRgbImage } from '../optics/chromatic';
import { runBoundedAdmmPrecompensation } from './boundedAdmm';
import {
  runHighContrastBaseline,
  runUnmodifiedBaseline,
  runUnsharpMaskBaseline,
} from './baselines';
import { runJiToneMapPrecompensation } from './jiToneMap';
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
  switch (algorithmId) {
    case 'unmodified':
      return runUnmodifiedBaseline(src);
    case 'wiener-affine':
      return runWienerPrecompensation(src, ctx.psf, params, 'affine');
    case 'wiener-clipped':
      return runWienerPrecompensation(src, ctx.psf, params, 'clipped');
    case 'ji-tonemap':
      return runJiToneMapPrecompensation(src, ctx.psf, params);
    case 'bounded-tv-admm':
      return runBoundedAdmmPrecompensation(src, ctx.psf, params, {
        useCsfWeighting: false,
        luminanceCdM2: ctx.luminanceCdM2,
      });
    case 'csf-perceptual-admm':
      return runBoundedAdmmPrecompensation(src, ctx.psf, params, {
        useCsfWeighting: true,
        luminanceCdM2: ctx.luminanceCdM2,
      });
    case 'realtime-fir':
      return runRealtimeFirPrecompensation(src, ctx.psf, params, ctx.luminanceCdM2);
    case 'unsharp-mask':
      return runUnsharpMaskBaseline(src, params);
    case 'high-contrast':
      return runHighContrastBaseline(src, params);
  }
}
