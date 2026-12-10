import { LinearRgbImage } from '../optics/chromatic';
import { normalizedCsfWeight } from '../optics/csf';
import { fft2d, fftShift2d, nextPowerOfTwo } from '../optics/fft';
import { PsfResult } from '../optics/types';
import { kernelToOtf } from './linearConvolve';
import { AlgorithmParams, AlgorithmResult } from './types';

export interface CompactInverseKernel {
  size: number; // Odd spatial kernel size (e.g., 15)
  channels: [Float32Array, Float32Array, Float32Array]; // R, G, B FIR filter weights (each sums to 1.0)
  headroom: number;
  maxRadiance: number; // Upper linear radiance ceiling (>= 1.0; 1.0 = SDR, >1.0 = HDR headroom)
  isIdentity: boolean; // True when strength == 0 (bypass soft-knee on both CPU & GPU for exact identity)
  /**
   * Explicit display affine `out = cLow + cSpan · (K * src)` (Legibility-RT v2: cLow = lo, cSpan = α,
   * identical to the ADMM target). When absent, the legacy headroom contract applies.
   */
  affine?: { cLow: number; cSpan: number };
}

/**
 * Resolve the display affine `out = cLow + cSpan · (K * src)` of a compact kernel. Every backend
 * (CPU reference, WebGL2 shader uniforms, WebGPU realtime-FIR uniforms) uses this one function.
 * Legacy headroom contract: cLow = 0.65 h, cSpan = 1 − max(0, h − (H − 1)) − cLow.
 */
export function compactKernelAffine(
  compact: Pick<CompactInverseKernel, 'headroom' | 'affine'>,
  maxRadiance: number
): { cLow: number; cSpan: number } {
  if (compact.affine) return compact.affine;
  const maxVal = Math.max(1, maxRadiance);
  const cLow = compact.headroom * 0.65;
  const topReserve = Math.max(0, compact.headroom - (maxVal - 1.0));
  return { cLow, cSpan: 1 - topReserve - cLow };
}

/**
 * Compute odd spatial FIR support scaled to physical CSS pixels at HiDPI `pixelScale`
 * (15 taps at 1× CSS, 29 taps at 2× HiDPI, always odd and bounded to <= 29 for GPU shaders).
 */
export function resolveScaledFirSize(baseFirSize: number = 15, pixelScale: number = 1.0): number {
  const scale = Math.max(1.0, pixelScale);
  const scaled = Math.min(29, Math.max(baseFirSize, Math.round(baseFirSize * scale)));
  return scaled % 2 === 1 ? scaled : Math.min(29, scaled + 1);
}

/**
 * Design a compact spatial FIR pre-compensation kernel (e.g. 15x15 at 1×, scaled up to 29x29 at 2× HiDPI)
 * from the optical PSF using CSF-weighted Tikhonov inversion + radial Hann windowing + exact DC gain preservation.
 *
 * Designed specifically to run in a single GPU fragment shader pass (WebGL2 in browser,
 * OpenGL ES / Vulkan / AGSL RenderEffect on Android).
 */
export function designCompactInverseKernel(
  psf: PsfResult,
  params: AlgorithmParams,
  luminanceCdM2: number = 180,
  firSize: number = 15,
  maxDisplayRadiance: number = 1.0,
  pixelScale: number = 1.0
): CompactInverseKernel {
  const oddSize = firSize % 2 === 1 ? firSize : firSize + 1;
  const maxVal = Math.max(1.0, maxDisplayRadiance);
  const scale = Math.max(1.0, pixelScale);
  const n = nextPowerOfTwo(Math.max(64, psf.size * 2, oddSize * 2));
  const halfFir = (oddSize - 1) >> 1;
  const halfN = n >> 1;
  const dfCpd = psf.residual.pixelsPerDegree / n;

  const strength = Math.max(0, Math.min(1.0, params.strength));

  // Exact identity kernel at strength == 0
  if (strength <= 1e-4) {
    const delta = new Float32Array(oddSize * oddSize);
    delta[halfFir * oddSize + halfFir] = 1.0;
    return {
      size: oddSize,
      channels: [delta, delta, delta],
      headroom: 0,
      maxRadiance: maxVal,
      isIdentity: true,
    };
  }

  const baseReg = Math.max(0.008, params.wienerReg * Math.pow(1.45 - 0.9 * strength, 2.0));
  // Scale discrete Laplacian weight by pixelScale^2 so smoothness penalty is physically invariant across DPR
  const smoothGamma = Math.max(0.001, params.tvWeight * 1.2) * scale * scale;
  const hdrGainBonus = maxVal > 1.0 ? 0.5 * Math.min(4.0, maxVal - 1.0) * strength : 0;
  const maxGain = Math.min(6.5, 1.5 + 3.0 * strength + hdrGainBonus); // Cap spectral boost for FIR stability

  const buildChannelFir = (psfChannel: Float32Array): Float32Array => {
    const otf = kernelToOtf(psfChannel, psf.size, n, n);
    const invRe = new Float64Array(n * n);
    const invIm = new Float64Array(n * n);

    for (let y = 0; y < n; y++) {
      const sy = y <= halfN ? y : y - n;
      const wy = (2 * Math.PI * y) / n;
      const dy2 = 2 - 2 * Math.cos(wy);
      const rowOff = y * n;
      for (let x = 0; x < n; x++) {
        const sx = x <= halfN ? x : x - n;
        const wx = (2 * Math.PI * x) / n;
        const dx2 = 2 - 2 * Math.cos(wx);
        const idx = rowOff + x;

        const freqCpd = Math.hypot(sx * dfCpd, sy * dfCpd);
        const csfW = normalizedCsfWeight(freqCpd, luminanceCdM2, 0.15);
        const hr = otf.re[idx];
        const hi = otf.im[idx];
        const h2 = hr * hr + hi * hi;

        // CSF-adapted Wiener inverse: smaller regularization in peak reading band (high CSF),
        // stronger damping outside visual band, and bounded spectral gain to prevent ringing.
        const freqReg = baseReg / (0.25 + 0.75 * csfW * csfW) + smoothGamma * (dx2 + dy2);
        const denom = h2 + freqReg;
        let gr = hr / denom;
        let gi = -hi / denom;

        // Smoothly cap inverse magnitude at maxGain while preserving phase correction
        const gMag = Math.hypot(gr, gi);
        if (gMag > maxGain) {
          const cap = maxGain / gMag;
          gr *= cap;
          gi *= cap;
        }

        // Preserve identity where |H| is tiny (OTF zero crossings) instead of attenuating to 0
        // Blend smoothly between identity 1.0 and regularized inverse based on strength
        const boostRe = 1.0 + strength * (gr - 1.0);
        const boostIm = strength * gi;

        invRe[idx] = boostRe;
        invIm[idx] = boostIm;
      }
    }

    // Force exact DC gain = 1.0
    invRe[0] = 1.0;
    invIm[0] = 0.0;

    fft2d(invRe, invIm, n, n, true);
    const centered = fftShift2d(invRe, n, n);

    // Crop to oddSize x oddSize with smooth radial Tukey/Hann taper to prevent truncation ringing
    const fir = new Float32Array(oddSize * oddSize);
    let sum = 0;
    const maxR = halfFir + 0.5;
    for (let ky = 0; ky < oddSize; ky++) {
      const dy = ky - halfFir;
      const srcY = halfN + dy;
      for (let kx = 0; kx < oddSize; kx++) {
        const dx = kx - halfFir;
        const srcX = halfN + dx;
        const r = Math.hypot(dx, dy) / maxR;
        const win = r >= 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * Math.max(0, (r - 0.6) / 0.4)));
        const val = centered[srcY * n + srcX] * win;
        fir[ky * oddSize + kx] = val;
        sum += val;
      }
    }

    // Normalize DC gain to exactly 1.0 by adding (1 - sum) at center tap (preserves zero-mean detail filter!)
    fir[halfFir * oddSize + halfFir] += 1.0 - sum;
    return fir;
  };

  const sameKernel = psf.channels[0] === psf.channels[1] && psf.channels[1] === psf.channels[2];
  let channels: [Float32Array, Float32Array, Float32Array];
  if (sameKernel) {
    const f = buildChannelFir(psf.channels[0]);
    channels = [f, f, f];
  } else {
    channels = [
      buildChannelFir(psf.channels[0]),
      buildChannelFir(psf.channels[1]),
      buildChannelFir(psf.channels[2]),
    ];
  }

  return {
    size: oddSize,
    channels,
    headroom: Math.max(0, Math.min(0.14, params.contrastHeadroom * 0.65 * strength)),
    maxRadiance: maxVal,
    isIdentity: false,
  };
}

/**
 * Smooth soft-knee shoulder clamp into [0, maxVal] to suppress harsh binary clipping halos
 * inside a single-pass real-time shader (reduces bit-identically to [0, 1] when maxVal == 1).
 */
function softKneeRange(v: number, maxVal: number = 1.0, knee: number = 0.06): number {
  if (v <= 0) return 0;
  if (v >= maxVal) return maxVal;
  if (v < knee) {
    const t = v / knee;
    return knee * (t * t * (2 - t));
  }
  if (v > maxVal - knee) {
    const t = (maxVal - v) / knee;
    return maxVal - knee * (t * t * (2 - t));
  }
  return v;
}

/**
 * CPU reference execution of the real-time compact FIR spatial shader
 * (mathematically identical to the WebGL2 GLSL shader, usable in Node tests & Worker fallback).
 */
export function runRealtimeFirPrecompensation(
  src: LinearRgbImage,
  psf: PsfResult,
  params: AlgorithmParams,
  luminanceCdM2: number = 180,
  maxDisplayRadiance: number = 1.0,
  pixelScale: number = 1.0
): AlgorithmResult {
  const t0 = performance.now();
  const { width, height } = src;
  const maxVal = Math.max(1.0, maxDisplayRadiance);
  const scale = Math.max(1.0, pixelScale);

  if (params.strength <= 1e-4) {
    return {
      algorithmId: 'realtime-fir',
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
      notes: 'Strength = 0% (exact identity pass-through)',
    };
  }

  const firSize = resolveScaledFirSize(15, scale);
  const compact = designCompactInverseKernel(psf, params, luminanceCdM2, firSize, maxVal, scale);
  return applyCompactKernel(src, compact, t0, 'realtime-fir');
}

/**
 * CPU reference of the single-pass compact FIR shader for ANY CompactInverseKernel
 * (bit-for-bit the same arithmetic as the WebGL2 / WebGPU realtime-FIR pipelines).
 */
export function applyCompactKernel(
  src: LinearRgbImage,
  compact: CompactInverseKernel,
  t0: number = performance.now(),
  algorithmId: AlgorithmResult['algorithmId'] = 'realtime-fir'
): AlgorithmResult {
  const { width, height } = src;
  const n = width * height;
  const maxVal = compact.maxRadiance;
  const kSize = compact.size;
  const half = (kSize - 1) >> 1;
  const { cLow, cSpan } = compactKernelAffine(compact, maxVal);

  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  let preClipMin = Infinity;
  let preClipMax = -Infinity;
  let clippedCount = 0;

  // True 2D spatial CONVOLUTION: (I * g)[x, y] = sum_{dx, dy} I[x - dx, y - dy] * g[dx, dy]
  // Critical for asymmetric PSFs (e.g., coma/trefoil) where cross-correlation doubles phase error!
  // Precompute clamped row offsets and factor out cLow + cSpan * conv (since sum(kernel) === 1.0).
  const rowOffsets = new Int32Array(kSize);
  const filterPlane = (plane: Float32Array, kernel: Float32Array, dst: Float32Array) => {
    const interiorStart = Math.min(width, half);
    const interiorEnd = Math.max(interiorStart, width - half);

    for (let y = 0; y < height; y++) {
      const dstRow = y * width;
      for (let ky = 0; ky < kSize; ky++) {
        const sy = y - (ky - half);
        const clampedY = sy < 0 ? 0 : sy >= height ? height - 1 : sy;
        rowOffsets[ky] = clampedY * width;
      }

      // Left border (clamped x)
      for (let x = 0; x < interiorStart; x++) {
        let conv = 0;
        for (let ky = 0; ky < kSize; ky++) {
          const sRow = rowOffsets[ky];
          const kRow = ky * kSize;
          for (let kx = 0; kx < kSize; kx++) {
            const sx = x - (kx - half);
            const clampedX = sx < 0 ? 0 : sx >= width ? width - 1 : sx;
            conv += plane[sRow + clampedX] * kernel[kRow + kx];
          }
        }
        const sum = cLow + cSpan * conv;
        if (sum < preClipMin) preClipMin = sum;
        if (sum > preClipMax) preClipMax = sum;
        if (sum <= 0 || sum >= maxVal) clippedCount++;
        dst[dstRow + x] = softKneeRange(sum, maxVal, 0.04);
      }

      // Interior pixels (zero x-clamping needed)
      for (let x = interiorStart; x < interiorEnd; x++) {
        let conv = 0;
        const xBase = x + half;
        for (let ky = 0; ky < kSize; ky++) {
          const sBase = rowOffsets[ky] + xBase;
          const kRow = ky * kSize;
          for (let kx = 0; kx < kSize; kx++) {
            conv += plane[sBase - kx] * kernel[kRow + kx];
          }
        }
        const sum = cLow + cSpan * conv;
        if (sum < preClipMin) preClipMin = sum;
        if (sum > preClipMax) preClipMax = sum;
        if (sum <= 0 || sum >= maxVal) clippedCount++;
        dst[dstRow + x] = softKneeRange(sum, maxVal, 0.04);
      }

      // Right border (clamped x)
      for (let x = interiorEnd; x < width; x++) {
        let conv = 0;
        for (let ky = 0; ky < kSize; ky++) {
          const sRow = rowOffsets[ky];
          const kRow = ky * kSize;
          for (let kx = 0; kx < kSize; kx++) {
            const sx = x - (kx - half);
            const clampedX = sx < 0 ? 0 : sx >= width ? width - 1 : sx;
            conv += plane[sRow + clampedX] * kernel[kRow + kx];
          }
        }
        const sum = cLow + cSpan * conv;
        if (sum < preClipMin) preClipMin = sum;
        if (sum > preClipMax) preClipMax = sum;
        if (sum <= 0 || sum >= maxVal) clippedCount++;
        dst[dstRow + x] = softKneeRange(sum, maxVal, 0.04);
      }
    }
  };

  filterPlane(src.r, compact.channels[0], outR);
  filterPlane(src.g, compact.channels[1], outG);
  filterPlane(src.b, compact.channels[2], outB);

  return {
    algorithmId,
    displayed: { width, height, r: outR, g: outG, b: outB },
    computeTimeMs: performance.now() - t0,
    preClipMin,
    preClipMax,
    clippedFraction: clippedCount / (3 * n),
    iterationsUsed: 1,
    notes: `${kSize}×${kSize} compact CSF-FIR spatial convolution filter (matches WebGL2 shader)`,
  };
}
