import { fft2d, nextPowerOfTwo } from '../optics/fft';
import { LinearRgbImage } from '../optics/chromatic';
import { PsfResult } from '../optics/types';

export interface PaddedWorkspace {
  width: number;
  height: number;
  pad: number;
  fftW: number;
  fftH: number;
}

export function createPaddedWorkspace(width: number, height: number, kernelSize: number): PaddedWorkspace {
  const pad = Math.floor(kernelSize / 2) + 4;
  const fftW = nextPowerOfTwo(width + 2 * pad);
  const fftH = nextPowerOfTwo(height + 2 * pad);
  return { width, height, pad, fftW, fftH };
}

/**
 * Reflect index into [0, len - 1] (mirror boundary condition, prevents circular wraparound halos).
 */
export function reflectIndex(i: number, len: number): number {
  if (len <= 1) return 0;
  let idx = i;
  while (idx < 0 || idx >= len) {
    if (idx < 0) idx = -idx;
    if (idx >= len) idx = 2 * len - 2 - idx;
  }
  return idx;
}

/**
 * Embed a real image plane into a reflect-padded Float64 FFT buffer.
 */
export function reflectPadPlane(
  src: Float32Array,
  ws: PaddedWorkspace,
  outRe?: Float64Array
): Float64Array {
  const { width, height, pad, fftW, fftH } = ws;
  const buf = outRe && outRe.length === fftW * fftH ? outRe : new Float64Array(fftW * fftH);

  for (let y = 0; y < fftH; y++) {
    const sy = reflectIndex(y - pad, height);
    const srcRow = sy * width;
    const dstRow = y * fftW;
    for (let x = 0; x < fftW; x++) {
      const sx = reflectIndex(x - pad, width);
      buf[dstRow + x] = src[srcRow + sx];
    }
  }
  return buf;
}

/**
 * Extract the central (width x height) region from a padded Float64 buffer into Float32Array.
 */
export function cropPaddedPlane(
  buf: Float64Array,
  ws: PaddedWorkspace,
  clamp01: boolean = false
): Float32Array {
  const { width, height, pad, fftW } = ws;
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const srcRow = (y + pad) * fftW + pad;
    const dstRow = y * width;
    if (clamp01) {
      for (let x = 0; x < width; x++) {
        const v = buf[srcRow + x];
        out[dstRow + x] = v < 0 ? 0 : v > 1 ? 1 : v;
      }
    } else {
      for (let x = 0; x < width; x++) {
        out[dstRow + x] = buf[srcRow + x];
      }
    }
  }
  return out;
}

/**
 * Compute zero-phase-centered 2D FFT of an odd-sized PSF kernel on an fftW x fftH grid.
 */
export function kernelToOtf(
  kernel: Float32Array,
  kernelSize: number,
  fftW: number,
  fftH: number
): { re: Float64Array; im: Float64Array } {
  const re = new Float64Array(fftW * fftH);
  const im = new Float64Array(fftW * fftH);
  const half = (kernelSize - 1) >> 1;

  for (let y = 0; y < kernelSize; y++) {
    const dy = y - half;
    const ty = ((dy % fftH) + fftH) % fftH;
    for (let x = 0; x < kernelSize; x++) {
      const dx = x - half;
      const tx = ((dx % fftW) + fftW) % fftW;
      re[ty * fftW + tx] = kernel[y * kernelSize + x];
    }
  }

  fft2d(re, im, fftW, fftH, false);
  return { re, im };
}

/**
 * Convolve a single linear-light plane with an odd-sized PSF using reflect-padded 2D FFT.
 * Set adjoint=true to compute correlation K^T * x (uses conj(OTF)).
 */
export function convolvePlaneFft(
  src: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
  kernelSize: number,
  options?: { clamp01?: boolean; adjoint?: boolean }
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
  const sign = options?.adjoint ? -1 : 1;

  for (let i = 0; i < total; i++) {
    const a = imgRe[i];
    const b = imgIm[i];
    const c = kRe[i];
    const d = sign * kIm[i];
    imgRe[i] = a * c - b * d;
    imgIm[i] = a * d + b * c;
  }

  fft2d(imgRe, imgIm, fftW, fftH, true);
  return cropPaddedPlane(imgRe, ws, options?.clamp01 ?? false);
}

/**
 * Exact periodic (circular) convolution on an N x M plane — used for adjoint verification
 * and Fourier-domain optimization consistency checks.
 */
export function convolvePlaneCircular(
  src: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
  kernelSize: number,
  adjoint: boolean = false
): Float32Array {
  const out = new Float32Array(width * height);
  const half = (kernelSize - 1) >> 1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let ky = 0; ky < kernelSize; ky++) {
        const dy = adjoint ? ky - half : half - ky;
        const sy = ((y + dy) % height + height) % height;
        const kRow = ky * kernelSize;
        const sRow = sy * width;
        for (let kx = 0; kx < kernelSize; kx++) {
          const dx = adjoint ? kx - half : half - kx;
          const sx = ((x + dx) % width + width) % width;
          sum += src[sRow + sx] * kernel[kRow + kx];
        }
      }
      out[y * width + x] = sum;
    }
  }
  return out;
}

/**
 * Simulate the linear-light retinal projection of a displayed RGB image [0, 1]
 * passing through the observer's optical PSF (monochromatic or polychromatic R/G/B).
 *
 * Strictly enforces physical display bounds [0, 1] on the input BEFORE optical convolution,
 * ensuring fair and physically consistent comparison across all algorithms.
 */
export function simulateRetinalImage(
  displayedLinear: LinearRgbImage,
  psf: PsfResult
): LinearRgbImage {
  const { width, height } = displayedLinear;
  const n = width * height;

  // Enforce physical display intensity bounds [0, 1]
  const clampedR = new Float32Array(n);
  const clampedG = new Float32Array(n);
  const clampedB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const rv = displayedLinear.r[i];
    const gv = displayedLinear.g[i];
    const bv = displayedLinear.b[i];
    clampedR[i] = rv < 0 ? 0 : rv > 1 ? 1 : rv;
    clampedG[i] = gv < 0 ? 0 : gv > 1 ? 1 : gv;
    clampedB[i] = bv < 0 ? 0 : bv > 1 ? 1 : bv;
  }

  // Optimization: if all 3 channels share identical PSF (monochromatic/pillbox/gaussian),
  // compute OTF once!
  const sameKernel = psf.channels[0] === psf.channels[1] && psf.channels[1] === psf.channels[2];
  const ws = createPaddedWorkspace(width, height, psf.size);
  const { fftW, fftH } = ws;
  const total = fftW * fftH;

  const convolveWithOtf = (plane: Float32Array, otf: { re: Float64Array; im: Float64Array }) => {
    const imgRe = reflectPadPlane(plane, ws);
    const imgIm = new Float64Array(total);
    fft2d(imgRe, imgIm, fftW, fftH, false);
    const kRe = otf.re;
    const kIm = otf.im;
    for (let i = 0; i < total; i++) {
      const a = imgRe[i];
      const b = imgIm[i];
      const c = kRe[i];
      const d = kIm[i];
      imgRe[i] = a * c - b * d;
      imgIm[i] = a * d + b * c;
    }
    fft2d(imgRe, imgIm, fftW, fftH, true);
    return cropPaddedPlane(imgRe, ws, true);
  };

  if (sameKernel) {
    const otf = kernelToOtf(psf.channels[0], psf.size, fftW, fftH);
    return {
      width,
      height,
      r: convolveWithOtf(clampedR, otf),
      g: convolveWithOtf(clampedG, otf),
      b: convolveWithOtf(clampedB, otf),
    };
  }

  const otfR = kernelToOtf(psf.channels[0], psf.size, fftW, fftH);
  const otfG = kernelToOtf(psf.channels[1], psf.size, fftW, fftH);
  const otfB = kernelToOtf(psf.channels[2], psf.size, fftW, fftH);
  return {
    width,
    height,
    r: convolveWithOtf(clampedR, otfR),
    g: convolveWithOtf(clampedG, otfG),
    b: convolveWithOtf(clampedB, otfB),
  };
}
