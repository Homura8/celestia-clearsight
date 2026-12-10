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
} from './linearConvolve';
import { AlgorithmParams, AlgorithmResult } from './types';

interface AdmmOptions {
  useCsfWeighting: boolean;
  luminanceCdM2: number;
  pixelsPerDegree: number;
  maxDisplayRadiance: number;
  pixelScale: number;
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
 * Solve the convex reflection-consistent box-constrained pre-compensation problem for a single plane:
 *
 *   min_{Z in C}  0.5 * || F^{-1}( W(w) * (K(w)*Z(w) - T(w)) ) ||_2^2 + lambda_TV * ||nabla_circ Z||_{2,1}
 *   where C = { Z = R(x) : x in [0, 1]^(W*H) } is the closed convex set of reflect-padded
 *   physically realizable display signals, and T = R(target).
 *
 * Relationship to the production forward operator:
 *   For every Z = R(x) in C, the interior crop of (K * Z) equals the exact production
 *   reflect-padded forward simulation operator A(x) = Crop(CircularConv(K, ReflectPad(x))).
 *   Because the padded Fourier data term also weights the reflected halo residual and periodic
 *   TV across the padded grid, the minimizer is a well-posed convex approximation close to (not
 *   algebraically identical to) the interior-only reflect-Neumann problem.
 *
 * Solved via standard 2-block convex ADMM (X vs. (Z, Wx, Wy)):
 *   - X-update: exact closed-form Fourier solve (1 FFT + 1 IFFT per iteration)
 *   - Z-update: exact Euclidean projection Pi_C(X + U_Z) onto the closed convex set C
 *               via `projectReflectBoxInPlace` (restoring standard ADMM convergence guarantees)
 *   - W-update: exact isotropic L2,1 proximal soft-thresholding for total variation
 *   - Residuals: complete 2-block primal residual (X - Z and nabla X - W) and
 *                complete dual residual (rho_Z * dZ + rho_W * nabla^T dW).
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
  objectiveSolverFinal: number;
  primalResidual: number;
  dualResidual: number;
  evalFinalPlaneObjective: (finalPlane: Float32Array) => number;
} {
  const ws = createPaddedWorkspace(width, height, kernelSize);
  const { fftW, fftH } = ws;
  const total = fftW * fftH;

  const strength = Math.max(0, Math.min(1.0, params.strength));
  const maxVal = Math.max(1.0, opts.maxDisplayRadiance);
  const head = Math.max(0, Math.min(0.28, params.contrastHeadroom * strength));
  const cLow = head * 0.65;
  // On HDR displays (maxVal > 1.0), physical headroom above 1.0 removes the need to dim SDR white.
  const topReserve = Math.max(0, head - (maxVal - 1.0));
  const cHigh = 1 - topReserve;
  const cSpan = Math.max(0.05, cHigh - cLow);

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
  // Physical-scale invariance: when the backing grid is refined by s = pixelScale,
  // the discrete L2 data sum grows as s^2 while the discrete TV gradient sum grows as s,
  // so lambdaTv scales by s and rhoW scales by s^2 (reducing identically at s = 1).
  const scale = Math.max(1.0, opts.pixelScale);
  const baseLambda1x = Math.max(1e-4, params.tvWeight * extraTvScale * (1.5 - 0.8 * effStrength));
  const lambdaTv = baseLambda1x * scale;
  const rhoZ = 0.08 + 0.35 * (1 - effStrength);
  const rhoW = Math.max(0.04, baseLambda1x * 14 * scale * scale);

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
  const vZ = new Float64Array(total);
  const uZ = new Float64Array(total);
  const wX = new Float64Array(total);
  const wY = new Float64Array(total);
  const wXPrev = new Float64Array(total);
  const wYPrev = new Float64Array(total);
  const uX = new Float64Array(total);
  const uY = new Float64Array(total);
  const sumScratch = new Float64Array(width * height);
  const countScratch = new Float64Array(width * height);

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
  const iterations = Math.max(3, Math.min(80, Math.round(params.admmIterations)));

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

    // --- Step 2: Z-update (exact Euclidean projection onto C = { R(x) : x in [0, H]^(W*H) }) ---
    zPrev.set(zCur);
    for (let i = 0; i < total; i++) {
      vZ[i] = xCur[i] + uZ[i];
    }
    projectReflectBoxInPlace(vZ, zCur, ws, sumScratch, countScratch, maxVal);

    let pNorm2 = 0;
    for (let i = 0; i < total; i++) {
      const diffXZ = xCur[i] - zCur[i];
      uZ[i] += diffXZ;
      pNorm2 += diffXZ * diffXZ;
    }

    // --- Step 3: W-update (exact isotropic TV L2,1 proximal operator) ---
    wXPrev.set(wX);
    wYPrev.set(wY);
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
        const rx = gx - wxNew;
        const ry = gy - wyNew;
        uX[idx] += rx;
        uY[idx] += ry;
        pNorm2 += rx * rx + ry * ry;
      }
    }

    // Complete 2-block ADMM primal & dual residuals (Boyd et al., 2011 Eq. 3.12):
    //   r^k = [X^k - Z^k; Dx X^k - Wx^k; Dy X^k - Wy^k]
    //   s^k = rho_Z * (Z^k - Z^{k-1}) + rho_W * (Dx^T (Wx^k - Wx^{k-1}) + Dy^T (Wy^k - Wy^{k-1}))
    let dNorm2 = 0;
    for (let y = 0; y < fftH; y++) {
      const yPrev = y === 0 ? fftH - 1 : y - 1;
      const rowOff = y * fftW;
      const prevRowOff = yPrev * fftW;
      for (let x = 0; x < fftW; x++) {
        const xPrev = x === 0 ? fftW - 1 : x - 1;
        const idx = rowOff + x;
        const idxLeft = rowOff + xPrev;
        const idxUp = prevRowOff + x;

        const dDivX = (wX[idxLeft] - wXPrev[idxLeft]) - (wX[idx] - wXPrev[idx]);
        const dDivY = (wY[idxUp] - wYPrev[idxUp]) - (wY[idx] - wYPrev[idx]);
        const sVal = rhoZ * (zCur[idx] - zPrev[idx]) + rhoW * (dDivX + dDivY);
        dNorm2 += sVal * sVal;
      }
    }
    primalResidual = Math.sqrt(pNorm2 / (3 * total));
    dualResidual = Math.sqrt(dNorm2 / total);
  }

  const objectiveSolverFinal = evaluateAdmmObjective(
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

  const plane = cropPaddedPlane(zCur, ws, true, maxVal);

  // Smooth continuous ramp to exact identity as strength -> 0
  if (strength < 0.2) {
    const blend = strength / 0.2;
    for (let i = 0; i < plane.length; i++) {
      plane[i] = src[i] * (1 - blend) + plane[i] * blend;
    }
  }

  let clippedCount = 0;
  const upperClipThresh = maxVal - 0.001;
  for (let i = 0; i < plane.length; i++) {
    if (plane[i] <= 0.001 || plane[i] >= upperClipThresh) clippedCount++;
  }

  const evalFinalPlaneObjective = (finalPlane: Float32Array): number => {
    const finalPad = reflectPadPlane(finalPlane, ws);
    return evaluateAdmmObjective(
      finalPad,
      fftW,
      fftH,
      kRe,
      kIm,
      tRe,
      tIm,
      w2Buf,
      lambdaTv
    );
  };

  return {
    plane,
    rawMin,
    rawMax,
    clippedCount,
    objectiveInitial,
    objectiveSolverFinal,
    primalResidual,
    dualResidual,
    evalFinalPlaneObjective,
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
  options: {
    useCsfWeighting: boolean;
    luminanceCdM2: number;
    maxDisplayRadiance?: number;
    pixelScale?: number;
  }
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
      objectiveSolverFinal: 0,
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
    maxDisplayRadiance: Math.max(1.0, options.maxDisplayRadiance ?? 1.0),
    pixelScale: Math.max(1.0, options.pixelScale ?? 1.0),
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

  const hasPostProcessing = options.useCsfWeighting || params.strength < 0.2;
  const objectiveInitial = (resR.objectiveInitial + resG.objectiveInitial + resB.objectiveInitial) / 3;
  const objectiveSolverFinal =
    (resR.objectiveSolverFinal + resG.objectiveSolverFinal + resB.objectiveSolverFinal) / 3;
  const objectiveFinal = hasPostProcessing
    ? (resR.evalFinalPlaneObjective(resR.plane) +
        resG.evalFinalPlaneObjective(resG.plane) +
        resB.evalFinalPlaneObjective(resB.plane)) /
      3
    : objectiveSolverFinal;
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
    iterationsUsed: Math.max(3, Math.min(80, Math.round(params.admmIterations))),
    objectiveInitial,
    objectiveSolverFinal,
    objectiveFinal,
    primalResidual,
    dualResidual,
    converged:
      objectiveSolverFinal <= objectiveInitial * 1.0001 &&
      primalResidual < 0.03 &&
      dualResidual < 0.03,
  };
}
