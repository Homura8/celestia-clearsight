import { LinearRgbImage } from '../optics/chromatic';
import { PsfResult } from '../optics/types';
import { AlgorithmParams, AlgorithmResult } from './types';
import { computeUnconstrainedWienerPlane } from './wiener';

/**
 * Ji et al. (CVPR 2014) — Contrast-Ringing Balanced Pre-Compensation.
 *
 * Computes a regularized inverse filtered image whose dynamic range exceeds [0, 1],
 * detects the dominant histogram peak (background mode), and applies a monotonic
 * mode-anchored tone-mapping curve controlled by `jiBalance` (0 = ringing-free linear
 * rescaling; 1 = high-contrast soft-shoulder compression around the mode).
 */
export function runJiToneMapPrecompensation(
  src: LinearRgbImage,
  psf: PsfResult,
  params: AlgorithmParams,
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
      algorithmId: 'ji-tonemap',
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

  const effectiveK = Math.max(0.003, params.wienerReg * Math.pow(1.35 - strength, 2.0));
  const smoothGamma = params.tvWeight * scale * scale;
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

  // Measure raw dynamic range & luminance histogram mode
  let preClipMin = Infinity;
  let preClipMax = -Infinity;
  const rawLum = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const r = rawR[i];
    const g = rawG[i];
    const b = rawB[i];
    rawLum[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if (r < preClipMin) preClipMin = r;
    if (g < preClipMin) preClipMin = g;
    if (b < preClipMin) preClipMin = b;
    if (r > preClipMax) preClipMax = r;
    if (g > preClipMax) preClipMax = g;
    if (b > preClipMax) preClipMax = b;
  }

  const span = Math.max(1e-6, preClipMax - preClipMin);
  // Find dominant normalized histogram peak (mode) in [0, 1]
  const bins = 256;
  const hist = new Uint32Array(bins);
  for (let i = 0; i < n; i++) {
    const u = Math.max(0, Math.min(1, (rawLum[i] - preClipMin) / span));
    hist[Math.min(bins - 1, Math.floor(u * bins))]++;
  }
  let peakBin = 128;
  let peakCount = 0;
  for (let b = 0; b < bins; b++) {
    if (hist[b] > peakCount) {
      peakCount = hist[b];
      peakBin = b;
    }
  }
  const modeNorm = (peakBin + 0.5) / bins;
  const modeRaw = preClipMin + modeNorm * span;

  // Tone-map parameter:
  // beta = 0 -> linear tone mapping (minimum ringing, lowest contrast)
  // beta = 1 -> steep mode-anchored sigmoid/tanh tone curve (maximum contrast, higher ringing)
  const beta = Math.max(0, Math.min(1, params.jiBalance));
  const outR = new Float32Array(n);
  const outG = new Float32Array(n);
  const outB = new Float32Array(n);
  let clippedCount = 0;

  // Target anchor for mode in [0, 1] stays close to original clamped mode (preserves white/dark backgrounds!)
  const modeTarget = Math.max(0.08, Math.min(0.92, modeRaw));

  const mapChannel = (v: number): number => {
    const vLin =
      span > maxVal ? ((v - preClipMin) / span) * maxVal : Math.max(0, Math.min(maxVal, v));
    if (beta <= 1e-4) return vLin;

    // Smooth hyperbolic tangent shoulder compression centered at the histogram mode
    const steepness = 1.0 + 3.2 * beta;
    const delta = v - modeRaw;
    let vNonLin: number;
    if (delta >= 0) {
      const upperRoom = Math.max(0.05, maxVal - modeTarget);
      vNonLin = modeTarget + upperRoom * Math.tanh((steepness * delta) / upperRoom);
    } else {
      const lowerRoom = Math.max(0.05, modeTarget);
      vNonLin = modeTarget + lowerRoom * Math.tanh((steepness * delta) / lowerRoom);
    }

    const blended = (1 - beta) * vLin + beta * vNonLin;
    if (blended <= 0.001 || blended >= maxVal - 0.001) clippedCount++;
    return blended < 0 ? 0 : blended > maxVal ? maxVal : blended;
  };

  for (let i = 0; i < n; i++) {
    outR[i] = mapChannel(rawR[i]);
    outG[i] = mapChannel(rawG[i]);
    outB[i] = mapChannel(rawB[i]);
  }

  if (strength < 0.25) {
    const blend = strength / 0.25;
    for (let i = 0; i < n; i++) {
      outR[i] = src.r[i] * (1 - blend) + outR[i] * blend;
      outG[i] = src.g[i] * (1 - blend) + outG[i] * blend;
      outB[i] = src.b[i] * (1 - blend) + outB[i] * blend;
    }
  }

  return {
    algorithmId: 'ji-tonemap',
    displayed: { width, height, r: outR, g: outG, b: outB },
    computeTimeMs: performance.now() - t0,
    preClipMin,
    preClipMax,
    clippedFraction: clippedCount / (3 * n),
    iterationsUsed: 1,
    notes: `Mode-anchored tone curve (mode=${modeRaw.toFixed(2)}, beta=${beta.toFixed(2)})`,
  };
}
