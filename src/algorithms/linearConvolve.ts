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
  clamp01: boolean = false,
  maxVal: number = 1.0
): Float32Array {
  const { width, height, pad, fftW } = ws;
  const out = new Float32Array(width * height);
  const hi = Math.max(1.0, maxVal);
  for (let y = 0; y < height; y++) {
    const srcRow = (y + pad) * fftW + pad;
    const dstRow = y * width;
    if (clamp01) {
      for (let x = 0; x < width; x++) {
        const v = buf[srcRow + x];
        out[dstRow + x] = v < 0 ? 0 : v > hi ? hi : v;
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
 * Synchronize the padded boundary halo of an in-place padded Float64 buffer so that
 * border pixels outside the central [pad, pad+width) x [pad, pad+height) region match
 * mirror/reflect extension of the interior.
 * Note: For convex ADMM projection onto C = { R*x : x in [0, 1]^(W*H) }, use
 * `projectReflectBoxInPlace` instead, which computes the exact Euclidean projection.
 */
export function syncReflectHaloInPlace(buf: Float64Array, ws: PaddedWorkspace): void {
  const { width, height, pad, fftW, fftH } = ws;
  for (let y = 0; y < fftH; y++) {
    const sy = reflectIndex(y - pad, height) + pad;
    const isInteriorY = y >= pad && y < pad + height;
    const dstRow = y * fftW;
    const srcRow = sy * fftW;
    for (let x = 0; x < fftW; x++) {
      if (isInteriorY && x >= pad && x < pad + width) continue;
      const sx = reflectIndex(x - pad, width) + pad;
      buf[dstRow + x] = buf[srcRow + sx];
    }
  }
}

/**
 * Exact Euclidean projection Pi_C(v) = argmin_{Z in C} 0.5 * ||Z - v||_2^2
 * onto the closed convex reflection-consistent box set:
 *   C = { Z = R(x) : x in [0, 1]^(width * height) }
 *
 * Because each interior pixel p = (sy, sx) maps orthogonally to a disjoint equivalence class
 * S_p of m_p reflected copies on the padded grid, the exact Euclidean minimizer is:
 *   x*_p = clip_{[0, 1]}((1 / m_p) * sum_{q in S_p} v_q),   Z* = R(x*).
 *
 * Unlike overwriting halo pixels from the interior, this is the exact non-expansive proximal
 * operator prox_{iota_C}, preserving standard 2-block convex ADMM convergence theory.
 */
export function projectReflectBoxInPlace(
  vBuf: Float64Array,
  outZ: Float64Array,
  ws: PaddedWorkspace,
  sumScratch?: Float64Array,
  countScratch?: Float64Array,
  maxVal: number = 1.0
): void {
  const { width, height, pad, fftW, fftH } = ws;
  const n = width * height;
  const hi = Math.max(1.0, maxVal);
  const sums = sumScratch && sumScratch.length === n ? sumScratch : new Float64Array(n);
  const counts = countScratch && countScratch.length === n ? countScratch : new Float64Array(n);
  sums.fill(0);
  counts.fill(0);

  for (let y = 0; y < fftH; y++) {
    const sy = reflectIndex(y - pad, height);
    const dstRow = sy * width;
    const srcRow = y * fftW;
    for (let x = 0; x < fftW; x++) {
      const sx = reflectIndex(x - pad, width);
      const p = dstRow + sx;
      sums[p] += vBuf[srcRow + x];
      counts[p] += 1;
    }
  }

  for (let p = 0; p < n; p++) {
    const avg = sums[p] / counts[p];
    sums[p] = avg < 0 ? 0 : avg > hi ? hi : avg;
  }

  for (let y = 0; y < fftH; y++) {
    const sy = reflectIndex(y - pad, height);
    const srcRow = sy * width;
    const dstRow = y * fftW;
    for (let x = 0; x < fftW; x++) {
      const sx = reflectIndex(x - pad, width);
      outZ[dstRow + x] = sums[srcRow + sx];
    }
  }
}

/**
 * Exact mathematical adjoint A^T(y) of the production reflect-padded-and-cropped forward operator
 *   A(x) = Crop ∘ CircularConv(K) ∘ ReflectPad(x)
 * Computed as:
 *   A^T(y) = ReflectPad^T ∘ CircularConv(K^T) ∘ ZeroPad(y)
 * Satisfies <A(x), y> == <x, A^T(y)> to floating-point precision for arbitrary asymmetric kernels.
 */
export function convolvePlaneReflectAdjoint(
  yPlane: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
  kernelSize: number
): Float32Array {
  const ws = createPaddedWorkspace(width, height, kernelSize);
  const { pad, fftW, fftH } = ws;
  const total = fftW * fftH;

  // 1. C^T(y): Zero-embed yPlane at (pad, pad)
  const bufRe = new Float64Array(total);
  const bufIm = new Float64Array(total);
  for (let y = 0; y < height; y++) {
    const dstOff = (y + pad) * fftW + pad;
    const srcOff = y * width;
    for (let x = 0; x < width; x++) {
      bufRe[dstOff + x] = yPlane[srcOff + x];
    }
  }

  // 2. F_{K^T}: Multiply by conj(OTF(K)) in Fourier domain
  fft2d(bufRe, bufIm, fftW, fftH, false);
  const otf = kernelToOtf(kernel, kernelSize, fftW, fftH);
  for (let i = 0; i < total; i++) {
    const a = bufRe[i];
    const b = bufIm[i];
    const c = otf.re[i];
    const d = -otf.im[i]; // conjugate for adjoint
    bufRe[i] = a * c - b * d;
    bufIm[i] = a * d + b * c;
  }
  fft2d(bufRe, bufIm, fftW, fftH, true);

  // 3. R^T: Scatter-accumulate every padded sample onto its reflected source pixel
  const out = new Float32Array(width * height);
  for (let y = 0; y < fftH; y++) {
    const sy = reflectIndex(y - pad, height);
    const dstRow = sy * width;
    const srcRow = y * fftW;
    for (let x = 0; x < fftW; x++) {
      const sx = reflectIndex(x - pad, width);
      out[dstRow + sx] += bufRe[srcRow + x];
    }
  }
  return out;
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
  psf: PsfResult,
  maxDisplayRadiance: number = 1.0
): LinearRgbImage {
  const { width, height } = displayedLinear;
  const n = width * height;
  const hi = Math.max(1.0, maxDisplayRadiance);

  // Enforce physical display intensity bounds [0, maxDisplayRadiance]
  const clampedR = new Float32Array(n);
  const clampedG = new Float32Array(n);
  const clampedB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const rv = displayedLinear.r[i];
    const gv = displayedLinear.g[i];
    const bv = displayedLinear.b[i];
    clampedR[i] = rv < 0 ? 0 : rv > hi ? hi : rv;
    clampedG[i] = gv < 0 ? 0 : gv > hi ? hi : gv;
    clampedB[i] = bv < 0 ? 0 : bv > hi ? hi : bv;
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
    return cropPaddedPlane(imgRe, ws, true, hi);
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
