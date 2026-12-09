/**
 * Self-contained radix-2 Cooley-Tukey 1D & 2D FFT / IFFT in Float64 precision
 * (with convenience wrappers for Float32 image planes).
 *
 * Conventions (matching NumPy / PyTorch / standard engineering DFT):
 *   Forward: X[k] = sum_{n=0}^{N-1} x[n] * exp(-2*pi*i * k * n / N)
 *   Inverse: x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(+2*pi*i * k * n / N)
 */

interface Radix2Plan {
  n: number;
  bitRev: Uint32Array;
  cosFwd: Float64Array;
  sinFwd: Float64Array;
  cosInv: Float64Array;
  sinInv: Float64Array;
  scratchRe: Float64Array;
  scratchIm: Float64Array;
}

const PLAN_CACHE = new Map<number, Radix2Plan>();

export function isPowerOfTwo(n: number): boolean {
  return n > 0 && (n & (n - 1)) === 0;
}

export function nextPowerOfTwo(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

function getPlan(n: number): Radix2Plan {
  const existing = PLAN_CACHE.get(n);
  if (existing) return existing;
  if (!isPowerOfTwo(n)) {
    throw new Error(`FFT size must be a power of 2, got ${n}`);
  }

  const bits = Math.round(Math.log2(n));
  const bitRev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let r = 0;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }

  const half = n >> 1;
  const cosFwd = new Float64Array(half);
  const sinFwd = new Float64Array(half);
  const cosInv = new Float64Array(half);
  const sinInv = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    const angle = (2 * Math.PI * k) / n;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    cosFwd[k] = c;
    sinFwd[k] = -s;
    cosInv[k] = c;
    sinInv[k] = s;
  }

  const plan: Radix2Plan = {
    n,
    bitRev,
    cosFwd,
    sinFwd,
    cosInv,
    sinInv,
    scratchRe: new Float64Array(n),
    scratchIm: new Float64Array(n),
  };
  PLAN_CACHE.set(n, plan);
  return plan;
}

/**
 * In-place 1D radix-2 FFT (inverse = false) or IFFT (inverse = true).
 */
export function fft1d(re: Float64Array, im: Float64Array, inverse: boolean = false): void {
  const n = re.length;
  if (n <= 1) return;
  const plan = getPlan(n);
  const { bitRev } = plan;

  // Bit-reversal permutation
  for (let i = 0; i < n; i++) {
    const j = bitRev[i];
    if (j > i) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  const cosTable = inverse ? plan.cosInv : plan.cosFwd;
  const sinTable = inverse ? plan.sinInv : plan.sinFwd;

  for (let size = 2; size <= n; size <<= 1) {
    const halfSize = size >> 1;
    const tableStep = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0, k = 0; j < halfSize; j++, k += tableStep) {
        const idx1 = i + j;
        const idx2 = idx1 + halfSize;
        const wr = cosTable[k];
        const wi = sinTable[k];
        const vr = re[idx2] * wr - im[idx2] * wi;
        const vi = re[idx2] * wi + im[idx2] * wr;
        re[idx2] = re[idx1] - vr;
        im[idx2] = im[idx1] - vi;
        re[idx1] += vr;
        im[idx1] += vi;
      }
    }
  }

  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

/**
 * In-place 2D radix-2 FFT or IFFT on row-major arrays of size width x height.
 * Reuses cached per-dimension scratch buffers to avoid per-row/column heap allocations.
 */
export function fft2d(
  re: Float64Array,
  im: Float64Array,
  width: number,
  height: number,
  inverse: boolean = false
): void {
  if (!isPowerOfTwo(width) || !isPowerOfTwo(height)) {
    throw new Error(`2D FFT dimensions must be powers of 2, got ${width}x${height}`);
  }

  const rowPlan = getPlan(width);
  const rowRe = rowPlan.scratchRe;
  const rowIm = rowPlan.scratchIm;
  for (let y = 0; y < height; y++) {
    const offset = y * width;
    for (let x = 0; x < width; x++) {
      rowRe[x] = re[offset + x];
      rowIm[x] = im[offset + x];
    }
    fft1d(rowRe, rowIm, inverse);
    for (let x = 0; x < width; x++) {
      re[offset + x] = rowRe[x];
      im[offset + x] = rowIm[x];
    }
  }

  const colPlan = getPlan(height);
  const colRe = colPlan.scratchRe;
  const colIm = colPlan.scratchIm;
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      colRe[y] = re[idx];
      colIm[y] = im[idx];
    }
    fft1d(colRe, colIm, inverse);
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      re[idx] = colRe[y];
      im[idx] = colIm[y];
    }
  }
}

/**
 * 2D FFT shift: swaps quadrants so DC (0, 0) moves to center (width/2, height/2).
 */
export function fftShift2d(src: Float64Array, width: number, height: number): Float64Array {
  const dst = new Float64Array(width * height);
  const halfW = width >> 1;
  const halfH = height >> 1;
  for (let y = 0; y < height; y++) {
    const sy = (y + halfH) % height;
    const srcRow = y * width;
    const dstRow = sy * width;
    for (let x = 0; x < width; x++) {
      const sx = (x + halfW) % width;
      dst[dstRow + sx] = src[srcRow + x];
    }
  }
  return dst;
}

/**
 * 2D inverse FFT shift: moves center (floor(width/2), floor(height/2)) back to (0, 0).
 */
export function ifftShift2d(src: Float64Array, width: number, height: number): Float64Array {
  const dst = new Float64Array(width * height);
  const halfW = (width + 1) >> 1;
  const halfH = (height + 1) >> 1;
  for (let y = 0; y < height; y++) {
    const sy = (y + halfH) % height;
    const srcRow = y * width;
    const dstRow = sy * width;
    for (let x = 0; x < width; x++) {
      const sx = (x + halfW) % width;
      dst[dstRow + sx] = src[srcRow + x];
    }
  }
  return dst;
}
