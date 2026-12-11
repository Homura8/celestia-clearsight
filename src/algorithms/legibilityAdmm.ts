import { LinearRgbImage } from '../optics/chromatic';
import { normalizedCsfWeight } from '../optics/csf';
import { fft2d } from '../optics/fft';
import { PsfResult } from '../optics/types';
import {
  createPaddedWorkspace,
  cropPaddedPlane,
  kernelToOtf,
  projectReflectBoxInPlace,
  reflectPadPlane,
  type PaddedWorkspace,
} from './linearConvolve';
import {
  LEGIBILITY_DARK_LIFT_FLARE,
  LEGIBILITY_DARK_LIFT_MIN_CONTRAST,
  LEGIBILITY_DARK_LIFT_REF_BACKGROUND_Y,
  LEGIBILITY_DARK_LIFT_REF_TEXT_Y,
  LEGIBILITY_BACKGROUND_EDGE_HI,
  LEGIBILITY_BACKGROUND_EDGE_LO,
  LEGIBILITY_BACKGROUND_SIGMA_PX,
} from './legibilityConstants';
import { AlgorithmResult } from './types';

/** One member of a defocus-uncertainty PSF ensemble with its prior probability weight. */
export interface PsfEnsembleMember {
  psf: PsfResult;
  weight: number;
}

export interface LegibilityAdmmOptions {
  /**
   * Retinal target contrast scale alpha in (0, 1]: the solver aims for a *sharp letter at reduced
   * contrast* T = lo + alpha * src (with lo placing the freed range around it) instead of the
   * unattainable full-contrast original. Lower alpha -> more achievable sharpness, less contrast.
   */
  targetContrast: number;
  /** Fraction of the freed range (1 - alpha) placed below the target (dark headroom). */
  lowerHeadroomFraction?: number;
  /**
   * Polarity-aware target: lift dark local backgrounds by up to this fraction of (1 - alpha)
   * (see legibilityBackgroundLift). 0 or undefined disables it.
   */
  darkBackgroundLift?: number;
  /**
   * Research option: scale the lift by min(1, B / ref), so it follows the local amount of light content
   * (empty dark areas stay dark; grey text gets proportionally less lift). 0 or undefined = flat lift.
   */
  darkLiftContentRef?: number;
  /** Contrast cap on the lift (see legibilityDarkLiftAmplitude); 0 disables it. Default LEGIBILITY_DARK_LIFT_MIN_CONTRAST. */
  darkLiftMinContrast?: number;
  /** Optional defocus-uncertainty ensemble (expected-loss / robust design). Defaults to [psf]. */
  ensemble?: PsfEnsembleMember[];
  luminanceCdM2: number;
  maxDisplayRadiance?: number;
  pixelScale?: number;
  iterations?: number;
  /** TV weight at 1x CSS pixel scale for alpha = 1 (scaled by alpha and pixelScale internally). */
  tvWeight?: number;
  /** Blend factor 0..1 to the identity (0 = original image, 1 = full solution). */
  strength?: number;
  /** Floor of the normalised Barten CSF data weight. */
  csfFloor?: number;
}

/**
 * Effective spectra of an expected quadratic data term over a PSF ensemble:
 *   E_m[ || W (K_m X - T) ||^2 ] = W^2 [ X^* (sum p_m |K_m|^2) X - 2 Re(X^* sum p_m K_m^* T) ] + const
 * so a robust design over any number of PSFs costs exactly the same per ADMM iteration as a single PSF.
 */
function buildEnsembleSpectra(
  members: PsfEnsembleMember[],
  fftW: number,
  fftH: number
): { h2: Float64Array; kConjRe: Float64Array; kConjIm: Float64Array } {
  const total = fftW * fftH;
  const h2 = new Float64Array(total);
  const kConjRe = new Float64Array(total); // sum p * Re(K)
  const kConjIm = new Float64Array(total); // sum p * Im(K)
  let wSum = 0;
  for (const m of members) wSum += Math.max(0, m.weight);
  for (const m of members) {
    const p = Math.max(0, m.weight) / Math.max(1e-12, wSum);
    if (p <= 0) continue;
    const otf = kernelToOtf(m.psf.luminancePsf, m.psf.size, fftW, fftH);
    for (let i = 0; i < total; i++) {
      const re = otf.re[i];
      const im = otf.im[i];
      h2[i] += p * (re * re + im * im);
      kConjRe[i] += p * re;
      kConjIm[i] += p * im;
    }
  }
  return { h2, kConjRe, kConjIm };
}

/**
 * ClearSight Legibility ADMM (achromatic, contrast-targeted, defocus-robust bounded pre-compensation).
 *
 * Solves a single luminance plane (the only signal the visual system resolves finely) against the
 * photopic luminance PSF  K_Y = 0.2126 K_R + 0.7152 K_G + 0.0722 K_B,  which is EXACT for achromatic
 * display output (r = g = b = x  =>  retinal Y = K_Y * x). Consequently achromatic content never
 * acquires colour fringes, and the solve costs one plane instead of three.
 *
 *   min_{Z in C}  E_m 0.5 || W_csf (K_m Z - T) ||^2 + lambda * alpha * TV(Z),
 *   T = R(lo + alpha * Y_src),  C = { R(x) : x in [0, H]^N }
 *
 * Chromatic content keeps its original chroma offsets (x_c - Y) scaled by alpha on top of the solved
 * luminance (then clipped to [0, H]).
 */
export function runLegibilityAdmm(
  src: LinearRgbImage,
  psf: PsfResult,
  opts: LegibilityAdmmOptions
): AlgorithmResult & { luminancePlane: Float32Array } {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const maxVal = Math.max(1.0, opts.maxDisplayRadiance ?? 1.0);
  const scale = Math.max(1.0, opts.pixelScale ?? 1.0);
  const strength = Math.max(0, Math.min(1, opts.strength ?? 1));
  const alpha = Math.max(0.05, Math.min(1, opts.targetContrast));
  const lowFrac = Math.max(0, Math.min(1, opts.lowerHeadroomFraction ?? 0.4));

  const srcY = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    srcY[i] = 0.2126 * src.r[i] + 0.7152 * src.g[i] + 0.0722 * src.b[i];
  }

  if (strength <= 1e-4) {
    return {
      algorithmId: 'clearsight-legibility',
      displayed: { width, height, r: new Float32Array(src.r), g: new Float32Array(src.g), b: new Float32Array(src.b) },
      luminancePlane: srcY,
      computeTimeMs: performance.now() - t0,
      preClipMin: 0,
      preClipMax: 1,
      clippedFraction: 0,
      iterationsUsed: 0,
      converged: true,
    } as AlgorithmResult & { luminancePlane: Float32Array };
  }

  // Effective target range: SDR keeps alpha * 1.0 of span; HDR headroom above 1.0 can host overshoot.
  const free = 1 - alpha;
  const lo = free * lowFrac;
  const ensemble: PsfEnsembleMember[] =
    opts.ensemble && opts.ensemble.length > 0 ? opts.ensemble : [{ psf, weight: 1 }];
  const kernelSize = Math.max(...ensemble.map((m) => m.psf.size));
  const ws = createPaddedWorkspace(width, height, kernelSize);

  const lift = legibilityBackgroundLift(
    srcY,
    ws,
    alpha,
    scale,
    opts.darkBackgroundLift ?? 0,
    opts.darkLiftContentRef ?? 0,
    opts.darkLiftMinContrast ?? LEGIBILITY_DARK_LIFT_MIN_CONTRAST
  );
  const targetSmall = new Float32Array(n);
  for (let i = 0; i < n; i++) targetSmall[i] = lo + (lift ? lift[i] : 0) + alpha * srcY[i];
  const { fftW, fftH } = ws;
  const total = fftW * fftH;

  const targetPad = reflectPadPlane(targetSmall, ws);
  const tRe = new Float64Array(targetPad);
  const tIm = new Float64Array(total);
  fft2d(tRe, tIm, fftW, fftH, false);

  const { h2, kConjRe, kConjIm } = buildEnsembleSpectra(ensemble, fftW, fftH);

  const tvBase = Math.max(1e-5, opts.tvWeight ?? 0.004);
  const lambdaTv = tvBase * alpha * scale;
  const rhoZ = 0.08;
  const rhoW = Math.max(0.02, tvBase * 14 * scale * scale);
  const ppd = psf.residual.pixelsPerDegree;
  const dfX = ppd / fftW;
  const dfY = ppd / fftH;
  const csfFloor = opts.csfFloor ?? 0.12;

  const rhsRe = new Float64Array(total);
  const rhsIm = new Float64Array(total);
  const invDenom = new Float64Array(total);
  for (let y = 0; y < fftH; y++) {
    const sy = y <= fftH >> 1 ? y : y - fftH;
    const wy = (2 * Math.PI * y) / fftH;
    const dy2 = 2 - 2 * Math.cos(wy);
    for (let x = 0; x < fftW; x++) {
      const sx = x <= fftW >> 1 ? x : x - fftW;
      const wx = (2 * Math.PI * x) / fftW;
      const dx2 = 2 - 2 * Math.cos(wx);
      const idx = y * fftW + x;
      const w = normalizedCsfWeight(Math.hypot(sx * dfX, sy * dfY), opts.luminanceCdM2, csfFloor);
      const w2 = w * w;
      // conj(K) * T summed over ensemble
      const kr = kConjRe[idx];
      const ki = kConjIm[idx];
      rhsRe[idx] = w2 * (kr * tRe[idx] + ki * tIm[idx]);
      rhsIm[idx] = w2 * (kr * tIm[idx] - ki * tRe[idx]);
      invDenom[idx] = 1 / (w2 * h2[idx] + rhoZ + rhoW * (dx2 + dy2));
    }
  }

  const xCur = new Float64Array(targetPad);
  const zCur = new Float64Array(targetPad);
  const uZ = new Float64Array(total);
  const wX = new Float64Array(total);
  const wY = new Float64Array(total);
  const uX = new Float64Array(total);
  const uY = new Float64Array(total);
  const vZ = new Float64Array(total);
  const bufRe = new Float64Array(total);
  const bufIm = new Float64Array(total);
  const sumScratch = new Float64Array(n);
  const countScratch = new Float64Array(n);
  const tvThresh = lambdaTv / rhoW;
  const iterations = Math.max(3, Math.min(200, Math.round(opts.iterations ?? 24)));
  let rawMin = Infinity;
  let rawMax = -Infinity;
  let primalResidual = 0;

  for (let iter = 0; iter < iterations; iter++) {
    for (let y = 0; y < fftH; y++) {
      const yPrev = y === 0 ? fftH - 1 : y - 1;
      for (let x = 0; x < fftW; x++) {
        const xPrev = x === 0 ? fftW - 1 : x - 1;
        const idx = y * fftW + x;
        const idxLeft = y * fftW + xPrev;
        const idxUp = yPrev * fftW + x;
        const divX = wX[idxLeft] - uX[idxLeft] - (wX[idx] - uX[idx]);
        const divY = wY[idxUp] - uY[idxUp] - (wY[idx] - uY[idx]);
        bufRe[idx] = rhoZ * (zCur[idx] - uZ[idx]) + rhoW * (divX + divY);
        bufIm[idx] = 0;
      }
    }
    fft2d(bufRe, bufIm, fftW, fftH, false);
    for (let i = 0; i < total; i++) {
      const d = invDenom[i];
      bufRe[i] = (rhsRe[i] + bufRe[i]) * d;
      bufIm[i] = (rhsIm[i] + bufIm[i]) * d;
    }
    fft2d(bufRe, bufIm, fftW, fftH, true);
    xCur.set(bufRe);
    if (iter === 0) {
      for (let y = 0; y < height; y++) {
        const off = (y + ws.pad) * fftW + ws.pad;
        for (let x = 0; x < width; x++) {
          const v = xCur[off + x];
          if (v < rawMin) rawMin = v;
          if (v > rawMax) rawMax = v;
        }
      }
    }
    for (let i = 0; i < total; i++) vZ[i] = xCur[i] + uZ[i];
    projectReflectBoxInPlace(vZ, zCur, ws, sumScratch, countScratch, maxVal);
    let p2 = 0;
    for (let i = 0; i < total; i++) {
      const d = xCur[i] - zCur[i];
      uZ[i] += d;
      p2 += d * d;
    }
    for (let y = 0; y < fftH; y++) {
      const yNext = y === fftH - 1 ? 0 : y + 1;
      for (let x = 0; x < fftW; x++) {
        const xNext = x === fftW - 1 ? 0 : x + 1;
        const idx = y * fftW + x;
        const gx = xCur[y * fftW + xNext] - xCur[idx];
        const gy = xCur[yNext * fftW + x] - xCur[idx];
        const vx = gx + uX[idx];
        const vy = gy + uY[idx];
        const mag = Math.hypot(vx, vy);
        let nx = 0;
        let ny = 0;
        if (mag > tvThresh) {
          const s = (mag - tvThresh) / mag;
          nx = vx * s;
          ny = vy * s;
        }
        wX[idx] = nx;
        wY[idx] = ny;
        uX[idx] += gx - nx;
        uY[idx] += gy - ny;
        p2 += (gx - nx) * (gx - nx) + (gy - ny) * (gy - ny);
      }
    }
    primalResidual = Math.sqrt(p2 / (3 * total));
  }

  const yOut = cropPaddedPlane(zCur, ws, true, maxVal);
  if (strength < 1) {
    for (let i = 0; i < n; i++) yOut[i] = srcY[i] * (1 - strength) + yOut[i] * strength;
  }

  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  let clipped = 0;
  const chromaScale = alpha * strength + (1 - strength);
  for (let i = 0; i < n; i++) {
    const yv = yOut[i];
    const dr = (src.r[i] - srcY[i]) * chromaScale;
    const dg = (src.g[i] - srcY[i]) * chromaScale;
    const db = (src.b[i] - srcY[i]) * chromaScale;
    const rv = Math.min(maxVal, Math.max(0, yv + dr));
    const gv = Math.min(maxVal, Math.max(0, yv + dg));
    const bv = Math.min(maxVal, Math.max(0, yv + db));
    r[i] = rv;
    g[i] = gv;
    b[i] = bv;
    if (yv <= 0.001 || yv >= maxVal - 0.001) clipped++;
  }

  return {
    algorithmId: 'clearsight-legibility',
    displayed: { width, height, r, g, b },
    luminancePlane: yOut,
    computeTimeMs: performance.now() - t0,
    preClipMin: rawMin,
    preClipMax: rawMax,
    clippedFraction: clipped / n,
    iterationsUsed: iterations,
    primalResidual,
  } as AlgorithmResult & { luminancePlane: Float32Array };
}

/**
 * Maximum dark-page lift: liftFraction * (1 - alpha), capped so the reference secondary-text pair keeps
 * minContrast in the target (L + a*Yt + F) / (L + a*Yb + F) >= minContrast. minContrast <= 1 disables the cap.
 * Shared by the CPU reference and WebGPU; ported to the Android engine (LegibilityAdmm.coefficients).
 */
export function legibilityDarkLiftAmplitude(
  alpha: number,
  liftFraction: number,
  minContrast: number = LEGIBILITY_DARK_LIFT_MIN_CONTRAST
): number {
  const amp = Math.max(0, Math.min(1, liftFraction)) * (1 - alpha);
  if (!(minContrast > 1)) return amp;
  const f = LEGIBILITY_DARK_LIFT_FLARE;
  const cap =
    (alpha * LEGIBILITY_DARK_LIFT_REF_TEXT_Y + f - minContrast * (alpha * LEGIBILITY_DARK_LIFT_REF_BACKGROUND_Y + f)) /
    (minContrast - 1);
  return Math.max(0, Math.min(amp, cap));
}

/**
 * Polarity-aware target lift (null when disabled): liftFraction * (1 - alpha) * (1 - smoothstep(EDGE_LO,
 * EDGE_HI, B)), where B is the local mean luminance, a Gaussian of sigma LEGIBILITY_BACKGROUND_SIGMA_PX x
 * pixelScale applied in the Fourier domain on the same reflect-padded workspace as the solve. Shared
 * by the CPU reference and the WebGPU path; ported exactly to the Android engine and GPU.
 */
export function legibilityBackgroundLift(
  srcY: Float32Array,
  ws: PaddedWorkspace,
  alpha: number,
  pixelScale: number,
  liftFraction: number,
  contentRef = 0,
  minContrast: number = LEGIBILITY_DARK_LIFT_MIN_CONTRAST
): Float32Array | null {
  const amp = legibilityDarkLiftAmplitude(alpha, liftFraction, minContrast);
  if (amp <= 0) return null;
  const { fftW, fftH } = ws;
  const re = reflectPadPlane(srcY, ws);
  const im = new Float64Array(fftW * fftH);
  fft2d(re, im, fftW, fftH, false);
  const sigma = LEGIBILITY_BACKGROUND_SIGMA_PX * Math.max(1, pixelScale);
  const c = -2 * Math.PI * Math.PI * sigma * sigma;
  for (let y = 0; y < fftH; y++) {
    const fy = (y <= fftH >> 1 ? y : y - fftH) / fftH;
    for (let x = 0; x < fftW; x++) {
      const fx = (x <= fftW >> 1 ? x : x - fftW) / fftW;
      const g = Math.exp(c * (fx * fx + fy * fy));
      re[y * fftW + x] *= g;
      im[y * fftW + x] *= g;
    }
  }
  fft2d(re, im, fftW, fftH, true);
  const b = cropPaddedPlane(re, ws);
  const lo = LEGIBILITY_BACKGROUND_EDGE_LO;
  const span = LEGIBILITY_BACKGROUND_EDGE_HI - lo;
  const out = new Float32Array(b.length);
  for (let i = 0; i < b.length; i++) {
    const t = Math.max(0, Math.min(1, (b[i] - lo) / span));
    const content = contentRef > 0 ? Math.max(0, Math.min(1, b[i] / contentRef)) : 1;
    out[i] = amp * content * (1 - t * t * (3 - 2 * t));
  }
  return out;
}

export interface LegibilityFilterOptions {
  targetContrast: number;
  lowerHeadroomFraction?: number;
  ensemble?: PsfEnsembleMember[];
  luminanceCdM2: number;
  maxDisplayRadiance?: number;
  pixelScale?: number;
  strength?: number;
  csfFloor?: number;
  /** Tikhonov pull toward the (contrast-scaled) target: robustness to over-compensation. */
  identityPrior?: number;
  /** Discrete-Laplacian smoothness weight at 1x CSS scale (scaled by pixelScale^2). */
  smoothness?: number;
  /** Soft-knee width for range enforcement (0 = hard clip). */
  knee?: number;
}

/**
 * Closed-form linear Legibility filter (single FFT multiply on the luminance plane):
 *   X = (W^2 E[K]^* T + mu T) / (W^2 E[|K|^2] + mu + gamma |D|^2),  then soft range enforcement.
 * This is the unconstrained, TV-free counterpart of runLegibilityAdmm (equal to its first X-update
 * with Z = T when mu = rho_Z, gamma = rho_W). Cost: 1 forward + 1 inverse FFT of one plane.
 */
export function runLegibilityFilterFft(
  src: LinearRgbImage,
  psf: PsfResult,
  opts: LegibilityFilterOptions
): AlgorithmResult & { luminancePlane: Float32Array } {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const maxVal = Math.max(1.0, opts.maxDisplayRadiance ?? 1.0);
  const scale = Math.max(1.0, opts.pixelScale ?? 1.0);
  const strength = Math.max(0, Math.min(1, opts.strength ?? 1));
  const alpha = Math.max(0.05, Math.min(1, opts.targetContrast));
  const lowFrac = Math.max(0, Math.min(1, opts.lowerHeadroomFraction ?? 0.4));
  const srcY = new Float32Array(n);
  for (let i = 0; i < n; i++) srcY[i] = 0.2126 * src.r[i] + 0.7152 * src.g[i] + 0.0722 * src.b[i];
  const lo = (1 - alpha) * lowFrac;
  const targetSmall = new Float32Array(n);
  for (let i = 0; i < n; i++) targetSmall[i] = lo + alpha * srcY[i];

  const ensemble = opts.ensemble && opts.ensemble.length > 0 ? opts.ensemble : [{ psf, weight: 1 }];
  const kernelSize = Math.max(...ensemble.map((m) => m.psf.size));
  const ws = createPaddedWorkspace(width, height, kernelSize);
  const { fftW, fftH } = ws;
  const total = fftW * fftH;
  const re = reflectPadPlane(targetSmall, ws);
  const im = new Float64Array(total);
  fft2d(re, im, fftW, fftH, false);
  const { h2, kConjRe, kConjIm } = buildEnsembleSpectra(ensemble, fftW, fftH);
  const mu = opts.identityPrior ?? 0.08;
  const gamma = (opts.smoothness ?? 0.05) * scale * scale;
  const ppd = psf.residual.pixelsPerDegree;
  const csfFloor = opts.csfFloor ?? 0.12;
  for (let y = 0; y < fftH; y++) {
    const sy = y <= fftH >> 1 ? y : y - fftH;
    const dy2 = 2 - 2 * Math.cos((2 * Math.PI * y) / fftH);
    for (let x = 0; x < fftW; x++) {
      const sx = x <= fftW >> 1 ? x : x - fftW;
      const dx2 = 2 - 2 * Math.cos((2 * Math.PI * x) / fftW);
      const idx = y * fftW + x;
      const w = normalizedCsfWeight(Math.hypot((sx * ppd) / fftW, (sy * ppd) / fftH), opts.luminanceCdM2, csfFloor);
      const w2 = w * w;
      const denom = w2 * h2[idx] + mu + gamma * (dx2 + dy2);
      // G = (w2 * conj(Kbar) + mu) / denom
      const gRe = (w2 * kConjRe[idx] + mu) / denom;
      const gIm = (-w2 * kConjIm[idx]) / denom;
      const a = re[idx];
      const b = im[idx];
      re[idx] = a * gRe - b * gIm;
      im[idx] = a * gIm + b * gRe;
    }
  }
  fft2d(re, im, fftW, fftH, true);
  const raw = cropPaddedPlane(re, ws, false);
  const knee = opts.knee ?? 0.04;
  let rawMin = Infinity;
  let rawMax = -Infinity;
  let clipped = 0;
  const yOut = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = raw[i];
    if (v < rawMin) rawMin = v;
    if (v > rawMax) rawMax = v;
    if (v <= 0 || v >= maxVal) clipped++;
    yOut[i] = softKnee(v, maxVal, knee) * strength + srcY[i] * (1 - strength);
  }
  const chromaScale = alpha * strength + (1 - strength);
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    r[i] = Math.min(maxVal, Math.max(0, yOut[i] + (src.r[i] - srcY[i]) * chromaScale));
    g[i] = Math.min(maxVal, Math.max(0, yOut[i] + (src.g[i] - srcY[i]) * chromaScale));
    b[i] = Math.min(maxVal, Math.max(0, yOut[i] + (src.b[i] - srcY[i]) * chromaScale));
  }
  return {
    algorithmId: 'clearsight-legibility',
    displayed: { width, height, r, g, b },
    luminancePlane: yOut,
    computeTimeMs: performance.now() - t0,
    preClipMin: rawMin,
    preClipMax: rawMax,
    clippedFraction: clipped / n,
    iterationsUsed: 1,
  } as AlgorithmResult & { luminancePlane: Float32Array };
}

function softKnee(v: number, maxVal: number, knee: number): number {
  if (v <= 0) return 0;
  if (v >= maxVal) return maxVal;
  if (knee <= 0) return v;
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
