/**
 * Computational Letter-Acuity Observer (Watson & Ahumada 2008-style template matcher).
 *
 * Purpose
 * -------
 * Pixel-fidelity metrics (PSNR/SSIM/CSF-RMSE against the sharp image) reward reproducing the
 * original pixels, which is not the same as making letters identifiable. This module predicts
 * *letter identification* performance for a 10-alternative Sloan-letter task through the full
 * chain   display signal -> ocular PSF -> retinal luminance contrast -> neural CSF filter
 *         -> additive internal noise -> template-matching decision,
 * following the structure of Watson & Ahumada (2008, "Predicting visual acuity from wavefront
 * aberrations", J. Vision 8(4):17) and the ideal-observer letter literature (Pelli et al. 2006).
 *
 * Two observers bracket plausible human behaviour (neither is a validated human model):
 *   - 'ideal'  : knows the exact retinal appearance of every letter *as processed by the method*
 *                (maximum-likelihood decision). Optimistic: credits any discriminable signal,
 *                even if the letters look strange.
 *   - 'sharp'  : correlates the noisy retinal image against templates of the *original letters
 *                seen in focus* (an observer expecting normal-looking letters). Pessimistic:
 *                penalises phase reversals, ringing and shape distortion.
 * Conclusions are only treated as robust when both observers agree.
 *
 * IMPORTANT: these are simulated predictions. They do not demonstrate human acuity or reading
 * improvements; they are a better-aligned *screening* metric than retinal SSIM for choosing which
 * methods deserve human testing (see docs/COMPENSATION_EFFECTIVENESS.md).
 */
import { LinearRgbImage } from '../optics/chromatic';
import { bartenCsf } from '../optics/csf';
import { fft2d, nextPowerOfTwo } from '../optics/fft';

export const SLOAN_LETTERS = ['C', 'D', 'H', 'K', 'N', 'O', 'R', 'S', 'V', 'Z'] as const;

type Shape = (u: number, v: number) => boolean;

function ring(cx: number, cy: number, rOut: number, rIn: number): Shape {
  const o2 = rOut * rOut;
  const i2 = rIn * rIn;
  return (u, v) => {
    const d2 = (u - cx) * (u - cx) + (v - cy) * (v - cy);
    return d2 <= o2 && d2 >= i2;
  };
}

function rect(x0: number, y0: number, x1: number, y1: number): Shape {
  return (u, v) => u >= x0 && u <= x1 && v >= y0 && v <= y1;
}

function stroke(ax: number, ay: number, bx: number, by: number, halfWidth: number = 0.5): Shape {
  const dx = bx - ax;
  const dy = by - ay;
  const len2 = dx * dx + dy * dy;
  const hw2 = halfWidth * halfWidth;
  return (u, v) => {
    const t = Math.max(0, Math.min(1, ((u - ax) * dx + (v - ay) * dy) / len2));
    const px = ax + t * dx - u;
    const py = ay + t * dy - v;
    return px * px + py * py <= hw2;
  };
}

function union(...shapes: Shape[]): Shape {
  return (u, v) => {
    for (const s of shapes) if (s(u, v)) return true;
    return false;
  };
}

function clip(shape: Shape, pred: (u: number, v: number) => boolean): Shape {
  return (u, v) => pred(u, v) && shape(u, v);
}

/**
 * Sloan-style letters on a 5x5 stroke grid (letter height = 5 strokes = 5 MAR).
 * Geometric approximations of the NAS-NRC Sloan set; adequate for a 10-AFC computational task.
 */
const LETTER_SHAPES: Record<(typeof SLOAN_LETTERS)[number], Shape> = {
  C: clip(ring(2.5, 2.5, 2.5, 1.5), (u, v) => !(u > 2.5 && Math.abs(v - 2.5) < 0.5)),
  D: union(
    rect(0, 0, 1, 5),
    rect(0, 0, 2.5, 1),
    rect(0, 4, 2.5, 5),
    clip(ring(2.5, 2.5, 2.5, 1.5), (u) => u >= 2.5)
  ),
  H: union(rect(0, 0, 1, 5), rect(4, 0, 5, 5), rect(0, 2, 5, 3)),
  K: union(rect(0, 0, 1, 5), stroke(1.0, 3.0, 4.55, 0.45), stroke(2.0, 2.2, 4.55, 4.55)),
  N: union(rect(0, 0, 1, 5), rect(4, 0, 5, 5), stroke(0.55, 0.3, 4.45, 4.7, 0.55)),
  O: ring(2.5, 2.5, 2.5, 1.5),
  R: union(
    rect(0, 0, 1, 5),
    rect(0, 0, 3.25, 1),
    rect(0, 2, 3.25, 3),
    clip(ring(3.25, 1.5, 1.5, 0.5), (u) => u >= 3.25),
    stroke(2.6, 2.9, 4.5, 4.55)
  ),
  S: union(
    rect(1.5, 0, 4.75, 1),
    rect(1.5, 2, 3.5, 3),
    rect(0.25, 4, 3.5, 5),
    clip(ring(1.5, 1.5, 1.5, 0.5), (u) => u <= 1.5),
    clip(ring(3.5, 3.5, 1.5, 0.5), (u) => u >= 3.5)
  ),
  V: clip(union(stroke(0.5, 0, 2.5, 4.6), stroke(4.5, 0, 2.5, 4.6)), (_u, v) => v >= 0 && v <= 5),
  Z: union(rect(0, 0, 5, 1), rect(0, 4, 5, 5), stroke(4.4, 0.8, 0.6, 4.2, 0.55)),
};

/**
 * Rasterise a letter's ink coverage (0..1, exact-ish area via supersampling) centred at (cx, cy)
 * with letter height `heightPx` (possibly fractional) into `out` (width x height plane).
 */
export function rasterizeSloanLetter(
  letterIndex: number,
  heightPx: number,
  cx: number,
  cy: number,
  out: Float32Array,
  width: number,
  height: number,
  supersample: number = 6
): void {
  const shape = LETTER_SHAPES[SLOAN_LETTERS[letterIndex]];
  const scale = heightPx / 5;
  const x0 = Math.max(0, Math.floor(cx - heightPx / 2) - 1);
  const x1 = Math.min(width - 1, Math.ceil(cx + heightPx / 2) + 1);
  const y0 = Math.max(0, Math.floor(cy - heightPx / 2) - 1);
  const y1 = Math.min(height - 1, Math.ceil(cy + heightPx / 2) + 1);
  const inv = 1 / (supersample * supersample);
  for (let py = y0; py <= y1; py++) {
    for (let px = x0; px <= x1; px++) {
      let hits = 0;
      for (let sy = 0; sy < supersample; sy++) {
        const yy = py + (sy + 0.5) / supersample;
        const v = (yy - (cy - heightPx / 2)) / scale;
        if (v < 0 || v > 5) continue;
        for (let sx = 0; sx < supersample; sx++) {
          const xx = px + (sx + 0.5) / supersample;
          const u = (xx - (cx - heightPx / 2)) / scale;
          if (u < 0 || u > 5) continue;
          if (shape(u, v)) hits++;
        }
      }
      if (hits > 0) out[py * width + px] = Math.max(out[py * width + px], hits * inv);
    }
  }
}

export interface LetterChart {
  image: LinearRgbImage;
  cellSize: number;
  centers: Array<{ x: number; y: number }>; // integer-aligned cell top-left corners of each letter window
  letterHeightPx: number;
}

/**
 * Build an uncrowded 5x2 Sloan chart (one cell per letter) in linear display light.
 * Cells are wide enough that a letter's blurred/pre-compensated footprint does not reach
 * neighbouring windows (cell >= letter + kernel support).
 */
export function buildLetterChart(
  letterHeightPx: number,
  kernelSize: number,
  polarity: 'positive' | 'negative' = 'positive',
  background: number = 1.0,
  ink: number = 0.0
): LetterChart {
  const cellSize = Math.max(16, Math.ceil(Math.max(letterHeightPx * 2.2, letterHeightPx + kernelSize + 6)));
  const cols = 5;
  const rows = 2;
  const width = cols * cellSize;
  const height = rows * cellSize;
  const coverage = new Float32Array(width * height);
  const centers: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < SLOAN_LETTERS.length; i++) {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const ox = col * cellSize;
    const oy = row * cellSize;
    centers.push({ x: ox, y: oy });
    rasterizeSloanLetter(i, letterHeightPx, ox + cellSize / 2, oy + cellSize / 2, coverage, width, height);
  }
  const bg = polarity === 'positive' ? background : ink;
  const fg = polarity === 'positive' ? ink : background;
  const plane = new Float32Array(width * height);
  for (let i = 0; i < plane.length; i++) plane[i] = bg + (fg - bg) * coverage[i];
  return {
    image: { width, height, r: plane, g: new Float32Array(plane), b: new Float32Array(plane) },
    cellSize,
    centers,
    letterHeightPx,
  };
}

/** Letter height (px) for a given logMAR at the display's angular sampling (5 MAR per letter). */
export function letterHeightPxForLogMar(logMar: number, pixelsPerDegree: number): number {
  return (5 * Math.pow(10, logMar) * pixelsPerDegree) / 60;
}

/**
 * Neural (post-optical) contrast sensitivity used by the observer: Barten (2003) simplified CSF
 * divided by Barten's own built-in optical MTF exp(-2 pi^2 sigma^2 u^2) (sigma0 = 0.5', C_ab = 0.08'/mm),
 * because the explicit ocular PSF already models the optics. Normalised to unit peak.
 */
export function neuralCsfWeight(freqCpd: number, luminanceCdM2: number, pupilMm: number): number {
  if (freqCpd <= 0) return 0;
  const f = Math.min(60, freqCpd);
  const sigmaArcmin = Math.sqrt(0.5 * 0.5 + (0.08 * pupilMm) * (0.08 * pupilMm));
  const sigmaDeg = sigmaArcmin / 60;
  const mOpt = Math.exp(-2 * Math.PI * Math.PI * sigmaDeg * sigmaDeg * f * f);
  return bartenCsf(f, luminanceCdM2) / Math.max(1e-3, mOpt);
}

let neuralPeakCache: { key: string; peak: number } | null = null;
function neuralPeak(luminanceCdM2: number, pupilMm: number): number {
  const key = `${luminanceCdM2}|${pupilMm}`;
  if (neuralPeakCache && neuralPeakCache.key === key) return neuralPeakCache.peak;
  let peak = 1e-9;
  for (let f = 0.25; f <= 40; f += 0.25) peak = Math.max(peak, neuralCsfWeight(f, luminanceCdM2, pupilMm));
  neuralPeakCache = { key, peak };
  return peak;
}

/**
 * Convert a retinal RGB image to Weber contrast (relative to its mean luminance, modelling light
 * adaptation) and apply the neural CSF filter in the frequency domain (zero-padded; the chart
 * background has zero contrast so zero padding is exact up to the chart border).
 */
export function neuralContrastImage(
  retinal: LinearRgbImage,
  pixelsPerDegree: number,
  luminanceCdM2: number,
  pupilMm: number,
  adaptLuminance?: number
): Float64Array {
  const { width, height } = retinal;
  const n = width * height;
  const lum = new Float64Array(n);
  let mean = 0;
  for (let i = 0; i < n; i++) {
    const y = 0.2126 * retinal.r[i] + 0.7152 * retinal.g[i] + 0.0722 * retinal.b[i];
    lum[i] = y;
    mean += y;
  }
  mean = adaptLuminance ?? mean / n;
  // Zero padding of ~1/2 degree suffices: the neural filter's low-frequency roll-off below ~1 cpd
  // only needs to avoid wrap-around between opposite chart borders, whose contrast is ~0.
  const padPx = Math.ceil(0.5 * pixelsPerDegree);
  const fftW = nextPowerOfTwo(width + padPx);
  const fftH = nextPowerOfTwo(height + padPx);
  const re = new Float64Array(fftW * fftH);
  const im = new Float64Array(fftW * fftH);
  const invMean = 1 / Math.max(1e-6, mean);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) re[y * fftW + x] = lum[y * width + x] * invMean - 1;
  }
  fft2d(re, im, fftW, fftH, false);
  const peak = neuralPeak(luminanceCdM2, pupilMm);
  const effLum = luminanceCdM2 * Math.max(0.05, mean);
  for (let y = 0; y < fftH; y++) {
    const sy = y <= fftH / 2 ? y : y - fftH;
    const fy = (sy * pixelsPerDegree) / fftH;
    for (let x = 0; x < fftW; x++) {
      const sx = x <= fftW / 2 ? x : x - fftW;
      const fx = (sx * pixelsPerDegree) / fftW;
      const w = neuralCsfWeight(Math.hypot(fx, fy), effLum, pupilMm) / peak;
      re[y * fftW + x] *= w;
      im[y * fftW + x] *= w;
    }
  }
  fft2d(re, im, fftW, fftH, true);
  const out = new Float64Array(n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) out[y * width + x] = re[y * fftW + x];
  }
  return out;
}

/** Extract the 10 letter windows (cellSize^2 each) of a chart-shaped plane. */
export function extractLetterWindows(plane: Float64Array, chart: LetterChart): Float64Array[] {
  const { cellSize, centers } = chart;
  const width = chart.image.width;
  return centers.map(({ x, y }) => {
    const win = new Float64Array(cellSize * cellSize);
    for (let yy = 0; yy < cellSize; yy++) {
      for (let xx = 0; xx < cellSize; xx++) win[yy * cellSize + xx] = plane[(y + yy) * width + (x + xx)];
    }
    return win;
  });
}

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Deterministic 32-bit PRNG (mulberry32) + Box-Muller normal sampler for reproducible Monte Carlo. */
export function createGaussianRng(seed: number): () => number {
  let a = seed >>> 0;
  let spare: number | null = null;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    if (spare !== null) {
      const s = spare;
      spare = null;
      return s;
    }
    let u = 0;
    while (u <= 1e-12) u = uniform();
    const v = uniform();
    const mag = Math.sqrt(-2 * Math.log(u));
    spare = mag * Math.sin(2 * Math.PI * v);
    return mag * Math.cos(2 * Math.PI * v);
  };
}

/** Cholesky factor (lower) of a symmetric PSD matrix with diagonal jitter for rank deficiency. */
function choleskyPsd(g: number[][]): number[][] {
  const m = g.length;
  let trace = 0;
  for (let i = 0; i < m; i++) trace += g[i][i];
  const jitter = Math.max(1e-15, 1e-10 * (trace / m));
  const l = Array.from({ length: m }, () => new Array<number>(m).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j <= i; j++) {
      let s = g[i][j] + (i === j ? jitter : 0);
      for (let k = 0; k < j; k++) s -= l[i][k] * l[j][k];
      if (i === j) l[i][j] = Math.sqrt(Math.max(s, jitter));
      else l[i][j] = s / l[j][j];
    }
  }
  return l;
}

export type ObserverKind = 'ideal' | 'sharp';

/**
 * Monte-Carlo proportion correct of a 10-AFC letter identification task.
 *
 * Signals `observed[i]` are the noise-free neural images of letter i as actually seen; `templates[j]`
 * are the observer's templates. Internal noise is white Gaussian with spectral density `noiseDensity`
 * (contrast^2 * deg^2), i.e. per-pixel variance noiseDensity * ppd^2, making d' independent of the
 * pixel grid. Template responses n.t_j are sampled exactly from their joint Gaussian law via Cholesky.
 *
 * 'ideal' decision: argmax_j <r, t_j> - |t_j|^2 / 2   (templates = observed; ML for white noise)
 * 'sharp' decision: argmax_j <r, t_j> / |t_j|         (templates = in-focus original letters)
 */
export function letterProportionCorrect(
  observed: Float64Array[],
  templates: Float64Array[],
  kind: ObserverKind,
  noiseDensity: number,
  pixelsPerDegree: number,
  trialsPerLetter: number = 400,
  seed: number = 12345
): number {
  const m = templates.length;
  const sigma = Math.sqrt(noiseDensity) * pixelsPerDegree;
  const gram: number[][] = Array.from({ length: m }, (_, i) =>
    Array.from({ length: m }, (_, j) => dot(templates[i], templates[j]))
  );
  const norms = gram.map((row, i) => Math.sqrt(Math.max(1e-30, row[i])));
  const chol = choleskyPsd(gram);
  // signal[i][j] = <observed_i, template_j>
  const signal = observed.map((o) => templates.map((t) => dot(o, t)));
  const rng = createGaussianRng(seed);
  const z = new Array<number>(m).fill(0);
  const eta = new Array<number>(m).fill(0);
  let correct = 0;
  for (let i = 0; i < observed.length; i++) {
    for (let trial = 0; trial < trialsPerLetter; trial++) {
      for (let k = 0; k < m; k++) z[k] = rng();
      for (let r = 0; r < m; r++) {
        let s = 0;
        const row = chol[r];
        for (let k = 0; k <= r; k++) s += row[k] * z[k];
        eta[r] = sigma * s;
      }
      let best = -Infinity;
      let bestJ = -1;
      for (let j = 0; j < m; j++) {
        const resp = signal[i][j] + eta[j];
        const score = kind === 'ideal' ? resp - 0.5 * gram[j][j] : resp / norms[j];
        if (score > best) {
          best = score;
          bestJ = j;
        }
      }
      if (bestJ === i) correct++;
    }
  }
  return correct / (observed.length * trialsPerLetter);
}

/**
 * Interpolate the acuity threshold (logMAR at criterion proportion correct) from a psychometric
 * function sampled on an ascending logMAR grid. Scans from the largest size downward and returns
 * the first criterion crossing (robust to non-monotonic spurious-resolution regions at small sizes).
 * Returns { logMar, censored } where censored = 'floor' if never failing, 'ceiling' if never passing.
 */
export function thresholdFromPsychometric(
  logMars: number[],
  pc: number[],
  criterion: number = 0.5
): { logMar: number; censored: 'none' | 'floor' | 'ceiling' } {
  const n = logMars.length;
  if (n === 0) return { logMar: NaN, censored: 'ceiling' };
  if (pc[n - 1] < criterion) return { logMar: logMars[n - 1], censored: 'ceiling' };
  for (let i = n - 1; i > 0; i--) {
    if (pc[i - 1] < criterion) {
      const t = (criterion - pc[i - 1]) / Math.max(1e-9, pc[i] - pc[i - 1]);
      return { logMar: logMars[i - 1] + t * (logMars[i] - logMars[i - 1]), censored: 'none' };
    }
  }
  return { logMar: logMars[0], censored: 'floor' };
}

/**
 * Oklab chroma statistics of a linear RGB image (Ottosson 2020). For achromatic source content any
 * chroma in the *displayed* image is a visible colour fringe introduced by the method.
 * Returns mean chroma, 99th-percentile chroma, and mean signed b (positive = yellowish, negative = bluish)
 * over pixels whose chroma exceeds `minChroma`.
 */
export function oklabChromaStats(
  img: LinearRgbImage,
  minChroma: number = 0.01
): { meanChroma: number; p99Chroma: number; fringeFraction: number; meanSignedB: number; meanSignedA: number } {
  const n = img.width * img.height;
  const chroma = new Float32Array(n);
  let sum = 0;
  let fringe = 0;
  let sumB = 0;
  let sumA = 0;
  for (let i = 0; i < n; i++) {
    const r = Math.max(0, img.r[i]);
    const g = Math.max(0, img.g[i]);
    const b = Math.max(0, img.b[i]);
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    const A = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
    const B = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
    const c = Math.hypot(A, B);
    chroma[i] = c;
    sum += c;
    if (c > minChroma) {
      fringe++;
      sumB += B;
      sumA += A;
    }
  }
  const sorted = Array.from(chroma).sort((a, b) => a - b);
  return {
    meanChroma: sum / n,
    p99Chroma: sorted[Math.min(n - 1, Math.floor(0.99 * n))],
    fringeFraction: fringe / n,
    meanSignedB: fringe > 0 ? sumB / fringe : 0,
    meanSignedA: fringe > 0 ? sumA / fringe : 0,
  };
}
