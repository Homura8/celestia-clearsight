import { LinearRgbImage } from '../optics/chromatic';
import { fft2d } from '../optics/fft';
import { PsfResult } from '../optics/types';
import {
  createPaddedWorkspace,
  cropPaddedPlane,
  kernelToOtf,
  reflectPadPlane,
} from './linearConvolve';
import { AlgorithmParams, AlgorithmResult } from './types';

/**
 * Shared Fourier-domain Wiener + Smoothness (Tikhonov / Feng-Xu) unconstrained inverse plane.
 */
export function computeUnconstrainedWienerPlane(
  src: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
  kernelSize: number,
  regK: number,
  smoothGamma: number
): Float32Array {
  const ws = createPaddedWorkspace(width, height, kernelSize);
  const { fftW, fftH } = ws;
  const total = fftW * fftH;

  const imgRe = reflectPadPlane(src, ws);
  const imgIm = new Float64Array(total);
  fft2d(imgRe, imgIm, fftW, fftH, false);

  const otf = kernelToOtf(kernel, kernelSize, fftW, fftH);
  const kRe = otf.re;
  const kIm = otf.im;

  const safeK = Math.max(1e-4, regK);
  const twoPi = 2 * Math.PI;

  for (let y = 0; y < fftH; y++) {
    const wy = (twoPi * y) / fftH;
    const dy2 = 2 - 2 * Math.cos(wy); // |1 - exp(-i*wy)|^2
    const rowOff = y * fftW;
    for (let x = 0; x < fftW; x++) {
      const wx = (twoPi * x) / fftW;
      const dx2 = 2 - 2 * Math.cos(wx);
      const idx = rowOff + x;

      const hr = kRe[idx];
      const hi = kIm[idx];
      const h2 = hr * hr + hi * hi;
      const denom = h2 + safeK + smoothGamma * (dx2 + dy2);
      const invDenom = 1 / denom;

      // X = (H* / denom) * Y
      const yr = imgRe[idx];
      const yi = imgIm[idx];
      imgRe[idx] = (yr * hr + yi * hi) * invDenom;
      imgIm[idx] = (yi * hr - yr * hi) * invDenom;
    }
  }

  fft2d(imgRe, imgIm, fftW, fftH, true);
  return cropPaddedPlane(imgRe, ws, false);
}

/**
 * Alonso (2005) / Huang (2012) Wiener-Tikhonov Pre-Compensation with either:
 * - 'affine' global dynamic-range compression (eliminates clipping, reveals contrast loss)
 * - 'clipped' hard [0, 1] display clipping (preserves contrast, reveals halo/clipping artifacts)
 */
export function runWienerPrecompensation(
  src: LinearRgbImage,
  psf: PsfResult,
  params: AlgorithmParams,
  mode: 'affine' | 'clipped',
  maxDisplayRadiance: number = 1.0,
  pixelScale: number = 1.0
): AlgorithmResult {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const strength = Math.max(0, Math.min(1, params.strength));
  const maxVal = Math.max(1.0, maxDisplayRadiance);
  const scale = Math.max(1.0, pixelScale);

  if (strength <= 1e-4) {
    return {
      algorithmId: mode === 'affine' ? 'wiener-affine' : 'wiener-clipped',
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

  const effectiveK = Math.max(0.002, params.wienerReg * Math.pow(1.4 - strength, 2.2));
  const smoothGamma = params.tvWeight * 2.5 * scale * scale;

  const rawR = computeUnconstrainedWienerPlane(
    src.r,
    width,
    height,
    psf.channels[0],
    psf.size,
    effectiveK,
    smoothGamma
  );
  const rawG = computeUnconstrainedWienerPlane(
    src.g,
    width,
    height,
    psf.channels[1],
    psf.size,
    effectiveK,
    smoothGamma
  );
  const rawB = computeUnconstrainedWienerPlane(
    src.b,
    width,
    height,
    psf.channels[2],
    psf.size,
    effectiveK,
    smoothGamma
  );

  let preClipMin = Infinity;
  let preClipMax = -Infinity;
  for (let i = 0; i < n; i++) {
    const r = rawR[i];
    const g = rawG[i];
    const b = rawB[i];
    if (r < preClipMin) preClipMin = r;
    if (g < preClipMin) preClipMin = g;
    if (b < preClipMin) preClipMin = b;
    if (r > preClipMax) preClipMax = r;
    if (g > preClipMax) preClipMax = g;
    if (b > preClipMax) preClipMax = b;
  }

  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  let clippedCount = 0;

  if (mode === 'affine') {
    const span = preClipMax - preClipMin;
    if (span > maxVal + 1e-6) {
      // Global linear rescaling into [0, maxVal] preserving exact chromatic ratios
      const invSpan = maxVal / span;
      for (let i = 0; i < n; i++) {
        outR[i] = Math.max(0, Math.min(maxVal, (rawR[i] - preClipMin) * invSpan));
        outG[i] = Math.max(0, Math.min(maxVal, (rawG[i] - preClipMin) * invSpan));
        outB[i] = Math.max(0, Math.min(maxVal, (rawB[i] - preClipMin) * invSpan));
      }
    } else if (preClipMin < 0 || preClipMax > maxVal) {
      // Shift if span <= maxVal so no contrast is lost unnecessarily
      const shift = preClipMin < 0 ? -preClipMin : maxVal - preClipMax;
      for (let i = 0; i < n; i++) {
        outR[i] = Math.max(0, Math.min(maxVal, rawR[i] + shift));
        outG[i] = Math.max(0, Math.min(maxVal, rawG[i] + shift));
        outB[i] = Math.max(0, Math.min(maxVal, rawB[i] + shift));
      }
    } else {
      outR.set(rawR);
      outG.set(rawG);
      outB.set(rawB);
    }
  } else {
    const head = params.contrastHeadroom * strength;
    const topReserve = Math.max(0, head - (maxVal - 1.0));
    const scale = 1 - head - topReserve;
    for (let i = 0; i < n; i++) {
      const r = head + scale * rawR[i];
      const g = head + scale * rawG[i];
      const b = head + scale * rawB[i];
      if (r <= 0 || r >= maxVal) clippedCount++;
      if (g <= 0 || g >= maxVal) clippedCount++;
      if (b <= 0 || b >= maxVal) clippedCount++;
      outR[i] = r < 0 ? 0 : r > maxVal ? maxVal : r;
      outG[i] = g < 0 ? 0 : g > maxVal ? maxVal : g;
      outB[i] = b < 0 ? 0 : b > maxVal ? maxVal : b;
    }
  }

  // Smooth continuous ramp to exact identity as strength -> 0
  if (strength < 0.25) {
    const blend = strength / 0.25;
    for (let i = 0; i < n; i++) {
      outR[i] = src.r[i] * (1 - blend) + outR[i] * blend;
      outG[i] = src.g[i] * (1 - blend) + outG[i] * blend;
      outB[i] = src.b[i] * (1 - blend) + outB[i] * blend;
    }
  }

  return {
    algorithmId: mode === 'affine' ? 'wiener-affine' : 'wiener-clipped',
    displayed: { width, height, r: outR, g: outG, b: outB },
    computeTimeMs: performance.now() - t0,
    preClipMin,
    preClipMax,
    clippedFraction: clippedCount / (3 * n),
    iterationsUsed: 1,
  };
}
