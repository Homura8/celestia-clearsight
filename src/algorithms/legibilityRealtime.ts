import { normalizedCsfWeight } from '../optics/csf';
import { fft2d, fftShift2d, nextPowerOfTwo } from '../optics/fft';
import { PsfResult } from '../optics/types';
import { kernelToOtf } from './linearConvolve';
import { PsfEnsembleMember } from './legibilityAdmm';
import { LEGIBILITY_LOWER_HEADROOM_FRACTION } from './legibilityConstants';
import { CompactInverseKernel } from './realtimeKernel';

export interface LegibilityKernelOptions {
  /** Retinal target contrast alpha (see runLegibilityAdmm). */
  targetContrast: number;
  ensemble?: PsfEnsembleMember[];
  luminanceCdM2: number;
  maxDisplayRadiance?: number;
  pixelScale?: number;
  /** Tikhonov pull toward the target (robustness / in-focus safety). */
  identityPrior?: number;
  /** Discrete-Laplacian smoothness at 1x CSS scale. */
  smoothness?: number;
  csfFloor?: number;
  /**
   * Share of (1 − α) placed below black: lo = fraction · (1 − α). Defaults to the shared v2 value
   * (0, true black). `undefined` with `legacyHeadroom` reproduces the v1 headroom contract.
   */
  lowerHeadroomFraction?: number;
  /** v1 compatibility: express the target through the legacy headroom contract (lo ≈ 0.39 (1 − α)). */
  legacyHeadroom?: boolean;
}

/**
 * Design the real-time Legibility kernel: the closed-form, ensemble-robust, CSF-weighted luminance
 * inverse  G = (W^2 E[K]^* + mu) / (W^2 E[|K|^2] + mu + gamma |D|^2)  computed from the photopic
 * luminance PSFs, cropped to `firSize` taps with a radial Hann taper and exact unit DC gain.
 *
 * The SAME kernel is used for R, G and B, so achromatic text stays exactly achromatic, and the
 * kernel is returned as a CompactInverseKernel so the existing single-pass WebGL2 shader, WebGPU
 * realtime-FIR pipeline and CPU reference run it unchanged. The target-contrast mapping is the same
 * as the ADMM tier's, carried as an explicit display affine on every backend:
 *   out = lo + alpha * (G * src),  lo = LEGIBILITY_LOWER_HEADROOM_FRACTION · (1 - alpha)  (v2: 0, true black)
 */
export function designLegibilityCompactKernel(
  psf: PsfResult,
  opts: LegibilityKernelOptions,
  firSize: number
): CompactInverseKernel {
  const oddSize = firSize % 2 === 1 ? firSize : firSize + 1;
  const maxVal = Math.max(1.0, opts.maxDisplayRadiance ?? 1.0);
  const scale = Math.max(1.0, opts.pixelScale ?? 1.0);
  const alpha = Math.max(0.05, Math.min(1, opts.targetContrast));
  const ensemble = opts.ensemble && opts.ensemble.length > 0 ? opts.ensemble : [{ psf, weight: 1 }];
  const maxPsf = Math.max(...ensemble.map((m) => m.psf.size));
  const n = nextPowerOfTwo(Math.max(64, maxPsf * 2, oddSize * 2));
  const halfN = n >> 1;
  const halfFir = (oddSize - 1) >> 1;
  const dfCpd = psf.residual.pixelsPerDegree / n;
  const mu = opts.identityPrior ?? 0.08;
  const gamma = (opts.smoothness ?? 0.01) * scale * scale;
  const csfFloor = opts.csfFloor ?? 0.12;

  const h2 = new Float64Array(n * n);
  const kRe = new Float64Array(n * n);
  const kIm = new Float64Array(n * n);
  let wSum = 0;
  for (const m of ensemble) wSum += Math.max(0, m.weight);
  for (const m of ensemble) {
    const p = Math.max(0, m.weight) / Math.max(1e-12, wSum);
    if (p <= 0) continue;
    const otf = kernelToOtf(m.psf.luminancePsf, m.psf.size, n, n);
    for (let i = 0; i < n * n; i++) {
      h2[i] += p * (otf.re[i] * otf.re[i] + otf.im[i] * otf.im[i]);
      kRe[i] += p * otf.re[i];
      kIm[i] += p * otf.im[i];
    }
  }

  const gRe = new Float64Array(n * n);
  const gIm = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    const sy = y <= halfN ? y : y - n;
    const dy2 = 2 - 2 * Math.cos((2 * Math.PI * y) / n);
    for (let x = 0; x < n; x++) {
      const sx = x <= halfN ? x : x - n;
      const dx2 = 2 - 2 * Math.cos((2 * Math.PI * x) / n);
      const idx = y * n + x;
      const w = normalizedCsfWeight(Math.hypot(sx * dfCpd, sy * dfCpd), opts.luminanceCdM2, csfFloor);
      const w2 = w * w;
      const denom = w2 * h2[idx] + mu + gamma * (dx2 + dy2);
      gRe[idx] = (w2 * kRe[idx] + mu) / denom;
      gIm[idx] = (-w2 * kIm[idx]) / denom;
    }
  }
  // Exact unit DC gain (uniform areas keep their target luminance lo + alpha * src)
  gRe[0] = 1;
  gIm[0] = 0;
  fft2d(gRe, gIm, n, n, true);
  const centered = fftShift2d(gRe, n, n);

  const fir = new Float32Array(oddSize * oddSize);
  let sum = 0;
  const maxR = halfFir + 0.5;
  for (let ky = 0; ky < oddSize; ky++) {
    const dy = ky - halfFir;
    for (let kx = 0; kx < oddSize; kx++) {
      const dx = kx - halfFir;
      const r = Math.hypot(dx, dy) / maxR;
      const win = r >= 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * Math.max(0, (r - 0.6) / 0.4)));
      const v = centered[(halfN + dy) * n + (halfN + dx)] * win;
      fir[ky * oddSize + kx] = v;
      sum += v;
    }
  }
  fir[halfFir * oddSize + halfFir] += 1 - sum;

  if (opts.legacyHeadroom) {
    // v1: headroom h with cLow = 0.65 h and cSpan = 1 - topReserve - cLow; SDR: h = (1 - alpha) / 1.65.
    return { size: oddSize, channels: [fir, fir, fir], headroom: (1 - alpha) / 1.65, maxRadiance: maxVal, isIdentity: false };
  }
  const lowFrac = Math.max(0, Math.min(1, opts.lowerHeadroomFraction ?? LEGIBILITY_LOWER_HEADROOM_FRACTION));
  return {
    size: oddSize,
    channels: [fir, fir, fir],
    headroom: 1 - alpha,
    maxRadiance: maxVal,
    isIdentity: false,
    affine: { cLow: lowFrac * (1 - alpha), cSpan: alpha },
  };
}

/** Minimum / maximum FIR support for the Legibility real-time tier (29 = GPU shader cap). */
export const LEGIBILITY_RT_MIN_FIR = 15;
export const LEGIBILITY_RT_MAX_FIR = 29;

/**
 * FIR support sized from the blur footprint of the PSF it inverts (in that PSF's own pixel grid, so
 * HiDPI preview PSFs automatically get proportionally larger kernels): odd(ceil(2.3 x blur diameter))
 * clamped to [15, 29]. Phase 2 tier study: a fixed 15-tap kernel collapses at 1.5 D / 110 ppi
 * (13.6 px blur; sharp-observer acuity 0.65 vs 0.58 for the unconstrained FFT filter) while
 * 21 taps at 1.0 D (9.1 px) and 29 taps at 1.5 D match the FFT filter within one 0.02 logMAR step.
 */
export function resolveLegibilityFirSize(psf: PsfResult): number {
  const blurPx = Math.max(0, psf.residual?.geometricBlurDiameterPx ?? 0);
  let taps = Math.ceil(2.3 * blurPx);
  if (taps % 2 === 0) taps += 1;
  return Math.max(LEGIBILITY_RT_MIN_FIR, Math.min(LEGIBILITY_RT_MAX_FIR, taps));
}

/**
 * Build the strength-dependent real-time Legibility kernel exactly as every backend uses it
 * (CPU reference, WebGL2 live shader, WebGPU realtime-FIR pipeline). Below 20% strength the kernel
 * blends linearly toward the identity tap so the slider is continuous and exact at 0.
 */
export function buildLegibilityRealtimeKernel(
  psf: PsfResult,
  strength: number,
  luminanceCdM2: number,
  ensemble: PsfEnsembleMember[] | undefined,
  maxDisplayRadiance: number,
  pixelScale: number,
  firSize: number
): CompactInverseKernel {
  const s = Math.max(0, Math.min(1, strength));
  const oddSize = firSize % 2 === 1 ? firSize : firSize + 1;
  const half = (oddSize - 1) >> 1;
  if (s <= 1e-4) {
    const delta = new Float32Array(oddSize * oddSize);
    delta[half * oddSize + half] = 1;
    return { size: oddSize, channels: [delta, delta, delta], headroom: 0, maxRadiance: Math.max(1, maxDisplayRadiance), isIdentity: true };
  }
  const alpha = 1 - 0.6 * s; // identical mapping to legibilityTargetContrast()
  const k = designLegibilityCompactKernel(
    psf,
    { targetContrast: alpha, ensemble, luminanceCdM2, maxDisplayRadiance, pixelScale },
    oddSize
  );
  const b = s < 0.2 ? s / 0.2 : 1;
  if (b < 1) {
    const fir = k.channels[0];
    for (let i = 0; i < fir.length; i++) fir[i] *= b;
    fir[half * oddSize + half] += 1 - b;
  }
  return k;
}
