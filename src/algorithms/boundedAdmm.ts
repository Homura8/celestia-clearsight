import { LinearRgbImage } from '../optics/chromatic';
import { normalizedCsfWeight } from '../optics/csf';
import { fft2d } from '../optics/fft';
import { PsfResult } from '../optics/types';
import {
  createPaddedWorkspace,
  cropPaddedPlane,
  kernelToOtf,
  reflectPadPlane,
  syncReflectHaloInPlace,
} from './linearConvolve';
import { AlgorithmParams, AlgorithmResult } from './types';

interface AdmmOptions {
  useCsfWeighting: boolean;
  luminanceCdM2: number;
  pixelsPerDegree: number;
}

/**
 * Evaluate exact convex objective on padded grid:
 *   F(Z) = 0.5 * || F^{-1}(W * (K_hat * Z_hat - T_hat)) ||_2^2 + lambdaTv * sum_i sqrt((Dx Z)_i^2 + (Dy Z)_i^2)
 * Uses Parseval's theorem for the spectral data term (1/(N) * sum |W*(K_hat*Z_hat - T_hat)|^2).
 */
function evaluateAdmmObjective(
  zBuf: Float64Array,
  fftW: number,
  fftH: number,
  kRe: Float64Array,
  kIm: Float64Array,
  tRe: Float64Array,
  tIm: Float64Array,
  w2Buf: Float64Array,
  lambdaTv: number
): number {
  const total = fftW * fftH;
  const zRe = new Float64Array(zBuf);
  const zIm = new Float64Array(total);
  fft2d(zRe, zIm, fftW, fftH, false);

  let dataTermFreq = 0;
  for (let i = 0; i < total; i++) {
    const kzRe = kRe[i] * zRe[i] - kIm[i] * zIm[i];
    const kzIm = kRe[i] * zIm[i] + kIm[i] * zRe[i];
    const er = kzRe - tRe[i];
    const ei = kzIm - tIm[i];
    dataTermFreq += w2Buf[i] * (er * er + ei * ei);
  }
  const dataTerm = 0.5 * (dataTermFreq / total);

  let tvSum = 0;
  for (let y = 0; y < fftH; y++) {
    const yNext = y === fftH - 1 ? 0 : y + 1;
    const rowOff = y * fftW;
    const nextRowOff = yNext * fftW;
    for (let x = 0; x < fftW; x++) {
      const xNext = x === fftW - 1 ? 0 : x + 1;
      const idx = rowOff + x;
      const gx = zBuf[rowOff + xNext] - zBuf[idx];
      const gy = zBuf[nextRowOff + x] - zBuf[idx];
      tvSum += Math.hypot(gx, gy);
    }
  }
  return dataTerm + lambdaTv * tvSum;
}

/**
 * Solve the physically box-constrained convex pre-compensation problem for a single linear plane:
 *
 *   min_{0 <= X <= 1}  0.5 * || F^{-1}( W(w) * (K(w)*X(w) - T(w)) ) ||_2^2 + lambda_TV * ||nabla X||_1
 *
 * Solved via Alternating Direction Method of Multipliers (ADMM / Half-Quadratic Splitting):
 *   Variables:
 *     X: primal image updated analytically in Fourier domain (1 FFT + 1 IFFT per iteration)
 *     Z: box-constrained projection onto [0, 1] (enforces physical display bounds inside optimization!)
 *     Wx, Wy: gradient auxiliary variables updated via L1 soft thresholding (controls Gibbs ringing!)
 *
 * When `useCsfWeighting = false`: implements Montalto et al. (2015) / PyOLimp HQS-PC bounded TV solver.
 * When `useCsfWeighting = true`: implements ClearSight Perceptual CSF-Weighted Bounded ADMM,
 * weighting spatial frequencies by Barten's human Contrast Sensitivity Function W_CSF(u) so display
 * dynamic range is focused on human-visible reading frequencies rather than wasted on OTF nulls
 * or frequencies above visual resolution.
 */
function solveBoundedAdmmPlane(
  src: Float32Array,
  width: number,
  height: number,
  kernel: Float32Array,
  kernelSize: number,
  params: AlgorithmParams,
  opts: AdmmOptions,
  extraTvScale: number = 1.0
): {
  plane: Float32Array;
  rawMin: number;
  rawMax: number;
  clippedCount: number;
  objectiveInitial: number;
  objectiveFinal: number;
  primalResidual: number;
  dualResidual: number;
} {
  const ws = createPaddedWorkspace(width, height, kernelSize);
  const { fftW, fftH } = ws;
  const total = fftW * fftH;

  const strength = Math.max(0, Math.min(1.0, params.strength));
  const head = Math.max(0, Math.min(0.28, params.contrastHeadroom * strength));
  const cLow = head * 0.65;
  const cHigh = 1 - head;
  const cSpan = cHigh - cLow;

  const targetSmall = new Float32Array(width * height);
  for (let i = 0; i < targetSmall.length; i++) {
    targetSmall[i] = cLow + cSpan * src[i];
  }

  const targetPad = reflectPadPlane(targetSmall, ws);

  const tRe = new Float64Array(targetPad);
  const tIm = new Float64Array(total);
  fft2d(tRe, tIm, fftW, fftH, false);

  const otf = kernelToOtf(kernel, kernelSize, fftW, fftH);
  const kRe = otf.re;
  const kIm = otf.im;

  const effStrength = Math.max(0.05, strength);
  const lambdaTv = Math.max(1e-4, params.tvWeight * extraTvScale * (1.5 - 0.8 * effStrength));
  const rhoZ = 0.08 + 0.35 * (1 - effStrength);
  const rhoW = Math.max(0.04, lambdaTv * 14);

  const rhsDataRe = new Float64Array(total);
  const rhsDataIm = new Float64Array(total);
  const invDenom = new Float64Array(total);
  const w2Buf = new Float64Array(total);
  const dxReTable = new Float64Array(fftW);
  const dxImTable = new Float64Array(fftW);
  const dyReTable = new Float64Array(fftH);
  const dyImTable = new Float64Array(fftH);

  for (let x = 0; x < fftW; x++) {
    const wx = (2 * Math.PI * x) / fftW;
    dxReTable[x] = Math.cos(wx) - 1;
    dxImTable[x] = Math.sin(wx);
  }
  for (let y = 0; y < fftH; y++) {
    const wy = (2 * Math.PI * y) / fftH;
    dyReTable[y] = Math.cos(wy) - 1;
    dyImTable[y] = Math.sin(wy);
  }

  const dfX = opts.pixelsPerDegree / fftW;
  const dfY = opts.pixelsPerDegree / fftH;
  const halfW = fftW >> 1;
  const halfH = fftH >> 1;

  for (let y = 0; y < fftH; y++) {
    const sy = y <= halfH ? y : y - fftH;
    const fy = sy * dfY;
    const dyr = dyReTable[y];
    const dyi = dyImTable[y];
    const dy2 = dyr * dyr + dyi * dyi;
    const rowOff = y * fftW;

    for (let x = 0; x < fftW; x++) {
      const sx = x <= halfW ? x : x - fftW;
      const fx = sx * dfX;
      const dxr = dxReTable[x];
      const dxi = dxImTable[x];
      const dx2 = dxr * dxr + dxi * dxi;
      const idx = rowOff + x;

      let w2 = 1.0;
      if (opts.useCsfWeighting) {
        const freqCpd = Math.hypot(fx, fy);
        const w = normalizedCsfWeight(freqCpd, opts.luminanceCdM2, 0.12);
        w2 = w * w;
      }
      w2Buf[idx] = w2;

      const hr = kRe[idx];
      const hi = kIm[idx];
      const h2 = hr * hr + hi * hi;

      const tr = tRe[idx];
      const ti = tIm[idx];
      rhsDataRe[idx] = w2 * (hr * tr + hi * ti);
      rhsDataIm[idx] = w2 * (hr * ti - hi * tr);

      invDenom[idx] = 1.0 / (w2 * h2 + rhoZ + rhoW * (dx2 + dy2));
    }
  }

  const xCur = new Float64Array(targetPad);
  const zCur = new Float64Array(targetPad);
  const zPrev = new Float64Array(targetPad);
  const uZ = new Float64Array(total);
  const wX = new Float64Array(total);
  const wY = new Float64Array(total);
  const uX = new Float64Array(total);
  const uY = new Float64Array(total);

  const objectiveInitial = evaluateAdmmObjective(
    zCur,
    fftW,
    fftH,
    kRe,
    kIm,
    tRe,
    tIm,
    w2Buf,
    lambdaTv
  );

  const bufRe = new Float64Array(total);
  const bufIm = new Float64Array(total);
  const tvThresh = lambdaTv / rhoW;
  const iterations = Math.max(3, Math.min(40, Math.round(params.admmIterations)));

  let rawMin = Infinity;
  let rawMax = -Infinity;
  let primalResidual = 0;
  let dualResidual = 0;

  for (let iter = 0; iter < iterations; iter++) {
    // --- Step 1: X-update (exact closed-form Fourier solve) ---
    for (let y = 0; y < fftH; y++) {
      const yPrev = y === 0 ? fftH - 1 : y - 1;
      const rowOff = y * fftW;
      const prevRowOff = yPrev * fftW;
      for (let x = 0; x < fftW; x++) {
        const xPrev = x === 0 ? fftW - 1 : x - 1;
        const idx = rowOff + x;
        const idxLeft = rowOff + xPrev;
        const idxUp = prevRowOff + x;

        const divX = (wX[idxLeft] - uX[idxLeft]) - (wX[idx] - uX[idx]);
        const divY = (wY[idxUp] - uY[idxUp]) - (wY[idx] - uY[idx]);
        bufRe[idx] = rhoZ * (zCur[idx] - uZ[idx]) + rhoW * (divX + divY);
        bufIm[idx] = 0;
      }
    }

    fft2d(bufRe, bufIm, fftW, fftH, false);

    for (let i = 0; i < total; i++) {
      const invD = invDenom[i];
      bufRe[i] = (rhsDataRe[i] + bufRe[i]) * invD;
      bufIm[i] = (rhsDataIm[i] + bufIm[i]) * invD;
    }

    fft2d(bufRe, bufIm, fftW, fftH, true);
    xCur.set(bufRe);

    if (iter === 0) {
      for (let y = 0; y < height; y++) {
        const rowOff = (y + ws.pad) * fftW + ws.pad;
        for (let x = 0; x < width; x++) {
          const v = xCur[rowOff + x];
          if (v < rawMin) rawMin = v;
          if (v > rawMax) rawMax = v;
        }
      }
    }

    // --- Step 2: Z-update (exact [0, 1] physical display projection) + reflect halo sync ---
    zPrev.set(zCur);
    for (let i = 0; i < total; i++) {
      const v = xCur[i] + uZ[i];
      const zNew = v < 0 ? 0 : v > 1 ? 1 : v;
      zCur[i] = zNew;
    }
    // Keep padded boundary halo mirror-consistent with cropped interior so K*Z matches
    // the production reflect-padded forward simulation operator at borders.
    syncReflectHaloInPlace(zCur, ws);

    let pNorm2 = 0;
    let dNorm2 = 0;
    for (let i = 0; i < total; i++) {
      const diffXZ = xCur[i] - zCur[i];
      uZ[i] += diffXZ;
      pNorm2 += diffXZ * diffXZ;
      const diffZ = zCur[i] - zPrev[i];
      dNorm2 += diffZ * diffZ;
    }
    primalResidual = Math.sqrt(pNorm2 / total);
    dualResidual = rhoZ * Math.sqrt(dNorm2 / total);

    // --- Step 3: W-update (isotropic TV shrinkage for directional ringing suppression) ---
    for (let y = 0; y < fftH; y++) {
      const yNext = y === fftH - 1 ? 0 : y + 1;
      const rowOff = y * fftW;
      const nextRowOff = yNext * fftW;
      for (let x = 0; x < fftW; x++) {
        const xNext = x === fftW - 1 ? 0 : x + 1;
        const idx = rowOff + x;

        const gx = xCur[rowOff + xNext] - xCur[idx];
        const gy = xCur[nextRowOff + x] - xCur[idx];
        const vx = gx + uX[idx];
        const vy = gy + uY[idx];
        const mag = Math.hypot(vx, vy);

        let wxNew = 0;
        let wyNew = 0;
        if (mag > tvThresh) {
          const scale = (mag - tvThresh) / mag;
          wxNew = vx * scale;
          wyNew = vy * scale;
        }
        wX[idx] = wxNew;
        wY[idx] = wyNew;
        uX[idx] = vx - wxNew;
        uY[idx] = vy - wyNew;
      }
    }
  }

  const objectiveFinal = evaluateAdmmObjective(
    zCur,
    fftW,
    fftH,
    kRe,
    kIm,
    tRe,
    tIm,
    w2Buf,
    lambdaTv
  );

  const plane = cropPaddedPlane(zCur, ws, true);

  // Smooth continuous ramp to exact identity as strength -> 0
  if (strength < 0.2) {
    const blend = strength / 0.2;
    for (let i = 0; i < plane.length; i++) {
      plane[i] = src[i] * (1 - blend) + plane[i] * blend;
    }
  }

  let clippedCount = 0;
  for (let i = 0; i < plane.length; i++) {
    if (plane[i] <= 0.001 || plane[i] >= 0.999) clippedCount++;
  }

  return {
    plane,
    rawMin,
    rawMax,
    clippedCount,
    objectiveInitial,
    objectiveFinal,
    primalResidual,
    dualResidual,
  };
}

/**
 * Run either:
 * - 'bounded-tv-admm' (Montalto 2015 / PyOLimp HQS-PC bounded TV solver), or
 * - 'csf-perceptual-admm' (ClearSight Barten CSF-weighted + chroma-stabilized bounded ADMM).
 */
export function runBoundedAdmmPrecompensation(
  src: LinearRgbImage,
  psf: PsfResult,
  params: AlgorithmParams,
  options: { useCsfWeighting: boolean; luminanceCdM2: number }
): AlgorithmResult {
  const t0 = performance.now();
  const { width, height } = src;
  const n = width * height;
  const algId = options.useCsfWeighting ? 'csf-perceptual-admm' : 'bounded-tv-admm';

  if (params.strength <= 1e-4) {
    return {
      algorithmId: algId,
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
      objectiveInitial: 0,
      objectiveFinal: 0,
      primalResidual: 0,
      dualResidual: 0,
      converged: true,
    };
  }

  const admmOpts: AdmmOptions = {
    useCsfWeighting: options.useCsfWeighting,
    luminanceCdM2: options.luminanceCdM2,
    pixelsPerDegree: psf.residual.pixelsPerDegree,
  };

  const rTvScale = options.useCsfWeighting ? 1.05 : 1.0;
  const gTvScale = 1.0;
  const bTvScale = options.useCsfWeighting ? 1.35 : 1.0;

  const resR = solveBoundedAdmmPlane(
    src.r,
    width,
    height,
    psf.channels[0],
    psf.size,
    params,
    admmOpts,
    rTvScale
  );
  const resG = solveBoundedAdmmPlane(
    src.g,
    width,
    height,
    psf.channels[1],
    psf.size,
    params,
    admmOpts,
    gTvScale
  );
  const resB = solveBoundedAdmmPlane(
    src.b,
    width,
    height,
    psf.channels[2],
    psf.size,
    params,
    admmOpts,
    bTvScale
  );

  if (options.useCsfWeighting) {
    for (let i = 0; i < n; i++) {
      const origChroma =
        Math.abs(src.r[i] - src.g[i]) + Math.abs(src.b[i] - src.g[i]);
      if (origChroma < 0.03) {
        const lum = 0.2126 * resR.plane[i] + 0.7152 * resG.plane[i] + 0.0722 * resB.plane[i];
        const damp = 0.65;
        resR.plane[i] = resR.plane[i] * (1 - damp) + lum * damp;
        resG.plane[i] = resG.plane[i] * (1 - damp) + lum * damp;
        resB.plane[i] = resB.plane[i] * (1 - damp) + lum * damp;
      }
    }
  }

  const objectiveInitial = (resR.objectiveInitial + resG.objectiveInitial + resB.objectiveInitial) / 3;
  const objectiveFinal = (resR.objectiveFinal + resG.objectiveFinal + resB.objectiveFinal) / 3;
  const primalResidual = Math.max(resR.primalResidual, resG.primalResidual, resB.primalResidual);
  const dualResidual = Math.max(resR.dualResidual, resG.dualResidual, resB.dualResidual);

  return {
    algorithmId: algId,
    displayed: {
      width,
      height,
      r: resR.plane,
      g: resG.plane,
      b: resB.plane,
    },
    computeTimeMs: performance.now() - t0,
    preClipMin: Math.min(resR.rawMin, resG.rawMin, resB.rawMin),
    preClipMax: Math.max(resR.rawMax, resG.rawMax, resB.rawMax),
    clippedFraction: (resR.clippedCount + resG.clippedCount + resB.clippedCount) / (3 * n),
    iterationsUsed: Math.max(3, Math.min(40, Math.round(params.admmIterations))),
    objectiveInitial,
    objectiveFinal,
    primalResidual,
    dualResidual,
    converged: objectiveFinal <= objectiveInitial * 1.001 && primalResidual < 0.08,
  };
}
