import { LinearRgbImage } from '../optics/chromatic';
import { AlgorithmParams, AlgorithmResult } from './types';

/**
 * Separable 1D Gaussian blur on a linear plane (used for conventional Unsharp Mask baseline).
 */
function gaussianBlurPlane(
  src: Float32Array,
  width: number,
  height: number,
  sigma: number
): Float32Array {
  const safeSigma = Math.max(0.4, sigma);
  const radius = Math.max(1, Math.min(48, Math.ceil(safeSigma * 3)));
  const kLen = 2 * radius + 1;
  const kernel = new Float32Array(kLen);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-0.5 * (i * i) / (safeSigma * safeSigma));
    kernel[i + radius] = w;
    sum += w;
  }
  for (let i = 0; i < kLen; i++) kernel[i] /= sum;

  const tmp = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.max(0, Math.min(width - 1, x + k));
        acc += src[row + sx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.max(0, Math.min(height - 1, y + k));
        acc += tmp[sy * width + x] * kernel[k + radius];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

/**
 * Unmodified control baseline (exact pass-through in [0, 1]).
 */
export function runUnmodifiedBaseline(src: LinearRgbImage): AlgorithmResult {
  const t0 = performance.now();
  return {
    algorithmId: 'unmodified',
    displayed: {
      width: src.width,
      height: src.height,
      r: new Float32Array(src.r),
      g: new Float32Array(src.g),
      b: new Float32Array(src.b),
    },
    computeTimeMs: performance.now() - t0,
    preClipMin: 0,
    preClipMax: 1,
    clippedFraction: 0,
    iterationsUsed: 0,
  };
}

/**
 * Conventional non-personalized Unsharp Mask baseline in linear light:
 *   X = clip(Y + amount * (Y - G_sigma * Y), 0, 1)
 */
export function runUnsharpMaskBaseline(
  src: LinearRgbImage,
  params: AlgorithmParams,
  maxDisplayRadiance: number = 1.0,
  pixelScale: number = 1.0
): AlgorithmResult {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const strength = Math.max(0, Math.min(1, params.strength));
  const maxVal = Math.max(1.0, maxDisplayRadiance);
  const scaledSigmaPx = params.unsharpSigmaPx * Math.max(1.0, pixelScale);

  if (strength <= 1e-4) {
    return {
      algorithmId: 'unsharp-mask',
      displayed: {
        width,
        height,
        r: new Float32Array(src.r),
        g: new Float32Array(src.g),
        b: new Float32Array(src.b),
      },
      computeTimeMs: performance.now() - t0,
      preClipMin: 0,
      preClipMax: 1,
      clippedFraction: 0,
      iterationsUsed: 0,
    };
  }

  const amount = Math.max(0, params.unsharpAmount * strength);

  const blurR = gaussianBlurPlane(src.r, width, height, scaledSigmaPx);
  const blurG = gaussianBlurPlane(src.g, width, height, scaledSigmaPx);
  const blurB = gaussianBlurPlane(src.b, width, height, scaledSigmaPx);

  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  let preClipMin = Infinity;
  let preClipMax = -Infinity;
  let clippedCount = 0;

  for (let i = 0; i < n; i++) {
    const r = src.r[i] + amount * (src.r[i] - blurR[i]);
    const g = src.g[i] + amount * (src.g[i] - blurG[i]);
    const b = src.b[i] + amount * (src.b[i] - blurB[i]);
    if (r < preClipMin) preClipMin = r;
    if (g < preClipMin) preClipMin = g;
    if (b < preClipMin) preClipMin = b;
    if (r > preClipMax) preClipMax = r;
    if (g > preClipMax) preClipMax = g;
    if (b > preClipMax) preClipMax = b;
    if (r <= 0 || r >= maxVal) clippedCount++;
    if (g <= 0 || g >= maxVal) clippedCount++;
    if (b <= 0 || b >= maxVal) clippedCount++;
    outR[i] = r < 0 ? 0 : r > maxVal ? maxVal : r;
    outG[i] = g < 0 ? 0 : g > maxVal ? maxVal : g;
    outB[i] = b < 0 ? 0 : b > maxVal ? maxVal : b;
  }

  return {
    algorithmId: 'unsharp-mask',
    displayed: { width, height, r: outR, g: outG, b: outB },
    computeTimeMs: performance.now() - t0,
    preClipMin,
    preClipMax,
    clippedFraction: clippedCount / (3 * n),
    iterationsUsed: 1,
  };
}

/**
 * Conventional High-Contrast accessibility baseline (S-curve contrast expansion in linear light).
 */
export function runHighContrastBaseline(
  src: LinearRgbImage,
  params: AlgorithmParams,
  maxDisplayRadiance: number = 1.0
): AlgorithmResult {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const strength = Math.max(0, Math.min(1, params.strength));
  const maxVal = Math.max(1.0, maxDisplayRadiance);

  if (strength <= 1e-4) {
    return {
      algorithmId: 'high-contrast',
      displayed: {
        width,
        height,
        r: new Float32Array(src.r),
        g: new Float32Array(src.g),
        b: new Float32Array(src.b),
      },
      computeTimeMs: performance.now() - t0,
      preClipMin: 0,
      preClipMax: 1,
      clippedFraction: 0,
      iterationsUsed: 0,
    };
  }

  const gain = 1 + Math.max(0, params.highContrastGain - 1) * strength;

  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  let preClipMin = Infinity;
  let preClipMax = -Infinity;
  let clippedCount = 0;

  const boost = (v: number): number => {
    const raw = 0.5 + gain * (v - 0.5);
    if (raw < preClipMin) preClipMin = raw;
    if (raw > preClipMax) preClipMax = raw;
    if (raw <= 0 || raw >= maxVal) clippedCount++;
    return raw < 0 ? 0 : raw > maxVal ? maxVal : raw;
  };

  for (let i = 0; i < n; i++) {
    outR[i] = boost(src.r[i]);
    outG[i] = boost(src.g[i]);
    outB[i] = boost(src.b[i]);
  }

  return {
    algorithmId: 'high-contrast',
    displayed: { width, height, r: outR, g: outG, b: outB },
    computeTimeMs: performance.now() - t0,
    preClipMin,
    preClipMax,
    clippedFraction: clippedCount / (3 * n),
    iterationsUsed: 1,
  };
}
