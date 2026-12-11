/**
 * Real-Time WebGPU Compute Shader Optical Engine for Celestia ClearSight.
 *
 * Executes full-quality optical pre-compensation and retinal simulation directly on the GPU
 * with zero quality sacrifice relative to the TypeScript CPU reference:
 *   - Shared-memory radix-2 2D FFT (<= 1024x1024, all 3 RGB channels in parallel, 8 KB workgroup SRAM)
 *   - Exact GPU Bounded TV-ADMM and CSF-Weighted Bounded ADMM (exact Euclidean reflect-box projection
 *     onto [0, H] with zero atomics + exact isotropic TV L2,1 proximal step + exact Barten CSF weights
 *     + achromatic chroma damping)
 *   - Exact GPU 15x15 Compact FIR spatial convolution (with HDR [0, H] soft-knee & strength=0 identity)
 *   - Exact GPU Wiener Clipped deconvolution, Unsharp Mask, High-Contrast, and Unmodified baselines
 *   - Exact GPU reflect-padded retinal simulation (unmodified, compensated, and optional fellow eye)
 *
 * Designed strictly within WebGPU universal baseline limits:
 *   - workgroup_size(256, 1, 1) <= 256
 *   - workgroup shared memory <= 8192 bytes (limit 16384 bytes)
 *   - <= 6 storage buffers per shader stage (limit 8)
 *
 * Automatically falls back to the off-thread CPU Web Worker when WebGPU is unavailable or
 * padded FFT dimensions exceed 1024.
 */

import {
  AlgorithmId,
  AlgorithmParams,
  createPaddedWorkspace,
  buildLegibilityRealtimeKernel,
  compactKernelAffine,
  designCompactInverseKernel,
  LEGIBILITY_ADMM_ITERATIONS,
  LEGIBILITY_BACKGROUND_EDGE_HI,
  LEGIBILITY_BACKGROUND_EDGE_LO,
  LEGIBILITY_BACKGROUND_SIGMA_PX,
  LEGIBILITY_DARK_BACKGROUND_LIFT,
  LEGIBILITY_LOWER_HEADROOM_FRACTION,
  legibilityDarkLiftAmplitude,
  LEGIBILITY_TV_WEIGHT,
  legibilityContextEnsemble,
  legibilityTargetContrast,
  resolveLegibilityFirSize,
  resolveScaledFirSize,
  runAlgorithm,
  simulateRetinalImage,
} from '../algorithms';
import {
  evaluateCanonicalRetinalMetrics,
  evaluateReadingRetinalMetrics,
  type PreviewDetail,
} from '../metrics/metrics';
import {
  computeLinearHdrStats,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  LinearRgbImage,
  linearRgbToFloat32Rgba,
  linearRgbToRgba,
  OpticalConfig,
  PsfResult,
  rgbaToLinearRgb,
} from '../optics';
import { computeOpticalFingerprint } from '../optics/profileValidation';
import { SupersededRequestError } from '../worker/client';
import type { SingleProcessResponse } from '../worker/computeWorker';

/**
 * Bounded single-slot latest-wins async queue (at most 1 in-flight + 1 waiting job).
 * Any intermediate job displaced while a prior job is in flight is immediately rejected
 * with `SupersededRequestError`, preserving the same bounded scheduling invariant as
 * `ComputeWorkerClient`'s preview worker.
 */
export class LatestWinsAsyncQueue {
  private inFlight = false;
  private queued: {
    fn: () => Promise<unknown>;
    resolve: (v: unknown) => void;
    reject: (e: unknown) => void;
  } | null = null;

  public enqueue<T>(fn: () => Promise<T>): Promise<T> {
    if (this.queued) {
      this.queued.reject(new SupersededRequestError());
      this.queued = null;
    }
    return new Promise<T>((resolve, reject) => {
      this.queued = {
        fn,
        resolve: resolve as (v: unknown) => void,
        reject,
      };
      void this.drain();
    });
  }

  public get hasQueued(): boolean {
    return this.queued !== null;
  }

  public get isBusy(): boolean {
    return this.inFlight;
  }

  private async drain(): Promise<void> {
    if (this.inFlight) return;
    while (this.queued) {
      const next = this.queued;
      this.queued = null;
      this.inFlight = true;
      try {
        const res = await next.fn();
        next.resolve(res);
      } catch (err) {
        next.reject(err);
      } finally {
        this.inFlight = false;
      }
    }
  }
}

// Minimal WebGPU compute typings (no external @webgpu/types dependency needed)
interface WgpuBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface WgpuBindGroupLayout {}
interface WgpuBindGroup {}
interface WgpuComputePipeline {
  getBindGroupLayout(index: number): WgpuBindGroupLayout;
}
interface WgpuComputePass {
  setPipeline(p: WgpuComputePipeline): void;
  setBindGroup(index: number, bg: WgpuBindGroup): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface WgpuCommandEncoder {
  beginComputePass(): WgpuComputePass;
  clearBuffer(buffer: WgpuBuffer, offset?: number, size?: number): void;
  copyBufferToBuffer(
    src: WgpuBuffer,
    srcOffset: number,
    dst: WgpuBuffer,
    dstOffset: number,
    size: number
  ): void;
  finish(): unknown;
}
interface WgpuDevice {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): WgpuComputePipeline;
  createBuffer(desc: { size: number; usage: number }): WgpuBuffer;
  createBindGroup(desc: {
    layout: WgpuBindGroupLayout;
    entries: Array<{ binding: number; resource: { buffer: WgpuBuffer } }>;
  }): WgpuBindGroup;
  createCommandEncoder(): WgpuCommandEncoder;
  queue: {
    writeBuffer(buffer: WgpuBuffer, offset: number, data: ArrayBufferView): void;
    submit(commands: unknown[]): void;
  };
  limits?: {
    maxStorageBufferBindingSize?: number;
    maxBufferSize?: number;
  };
  pushErrorScope?: (filter: 'validation' | 'out-of-memory' | 'internal') => void;
  popErrorScope?: () => Promise<{ message?: string } | null>;
  addEventListener?: (type: string, listener: (ev: { error?: { message?: string } }) => void) => void;
  lost?: Promise<unknown>;
}

function pushAllGpuErrorScopes(device: WgpuDevice): boolean {
  if (
    typeof device.pushErrorScope !== 'function' ||
    typeof device.popErrorScope !== 'function'
  ) {
    return false;
  }
  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('internal');
  return true;
}

async function popAllGpuErrorScopes(device: WgpuDevice, active: boolean): Promise<string | null> {
  if (!active || typeof device.popErrorScope !== 'function') return null;
  const [intErr, oomErr, valErr] = await Promise.all([
    device.popErrorScope(),
    device.popErrorScope(),
    device.popErrorScope(),
  ]);
  const first = valErr ?? oomErr ?? intErr;
  return first ? first.message || 'WebGPU async device error' : null;
}

const GPUBufferUsage = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const GPUMapMode_READ = 0x0001;

const WGSL_HELPERS = /* wgsl */ `
fn reflectIndex(i_in: i32, n: i32) -> i32 {
  if (n <= 1) { return 0; }
  var i = i_in;
  loop {
    if (i >= 0 && i < n) { break; }
    if (i < 0) {
      i = -i;
    } else {
      i = 2 * n - 2 - i;
    }
  }
  return i;
}

// Exact Barten (2003) CSF formula matching src/optics/csf.ts bit-for-bit
fn bartenCsf(uCpd: f32, lum: f32) -> f32 {
  if (uCpd <= 0.0) { return 0.0; }
  let L = max(0.1, lum);
  let X0: f32 = 10.0;
  let u3 = 1.0 + uCpd / 3.0;
  let a = 540.0 * pow(1.0 + 0.7 / L, -0.2) / (1.0 + 12.0 / (X0 * u3 * u3));
  let b = 0.3 * pow(1.0 + 100.0 / L, 0.15);
  let bu = b * uCpd;
  if (bu > 80.0) { return 0.0; }
  let expBu = exp(bu);
  let s = a * uCpd * exp(-bu) * sqrt(1.0 + 0.06 * expBu);
  return max(0.0, s);
}

fn normalizedCsfWeight(uCpd: f32, lum: f32, floorWeight: f32) -> f32 {
  if (uCpd <= 0.0) { return 1.0; }
  let p2 = bartenCsf(2.0, lum);
  let p3 = bartenCsf(3.0, lum);
  let p4 = bartenCsf(4.0, lum);
  let peak = max(max(p2, p3), max(p4, 1e-6));
  let raw = bartenCsf(uCpd, lum) / peak;
  return clamp(raw, floorWeight, 1.0);
}

fn softKneeRange(v: f32, maxVal: f32, knee: f32) -> f32 {
  if (v <= 0.0) { return 0.0; }
  if (v >= maxVal) { return maxVal; }
  if (v < knee) {
    let t = v / knee;
    return knee * (t * t * (2.0 - t));
  }
  if (v > maxVal - knee) {
    let t = (maxVal - v) / knee;
    return maxVal - knee * (t * t * (2.0 - t));
  }
  return v;
}
`;

// 1. In-SRAM Shared-Memory 1D FFT (handles N = 64, 128, 256, 512, 1024; 3 channels in workgroup.y)
const WGSL_FFT_1D = /* wgsl */ `
struct FftParams {
  fftW: u32,
  fftH: u32,
  isCol: u32,
  inverse: u32,
  log2N: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<storage, read_write> dataBuf: array<vec2<f32>>;
@group(0) @binding(1) var<uniform> p: FftParams;

var<workgroup> smem: array<vec2<f32>, 1024>;

const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.x;
  let line = wid.x;
  let ch = wid.y;
  let N = select(p.fftW, p.fftH, p.isCol == 1u);
  let planeSize = p.fftW * p.fftH;
  let chOffset = ch * planeSize;
  let shift = 32u - p.log2N;

  // Bit-reversed load into workgroup shared memory
  var idx = tid;
  loop {
    if (idx >= N) { break; }
    let rev = reverseBits(idx) >> shift;
    let gIdx = select(
      chOffset + line * p.fftW + rev,
      chOffset + rev * p.fftW + line,
      p.isCol == 1u
    );
    smem[idx] = dataBuf[gIdx];
    idx += 256u;
  }
  workgroupBarrier();

  let signVal = select(-1.0, 1.0, p.inverse == 1u);
  let halfN = N >> 1u;

  for (var stage: u32 = 0u; stage < p.log2N; stage++) {
    let halfLen = 1u << stage;
    let stepLen = halfLen << 1u;
    let invStep = 1.0 / f32(stepLen);
    var b = tid;
    loop {
      if (b >= halfN) { break; }
      let block = b >> stage;
      let j = b & (halfLen - 1u);
      let i0 = block * stepLen + j;
      let i1 = i0 + halfLen;
      let angle = signVal * 2.0 * PI * f32(j) * invStep;
      let w = vec2<f32>(cos(angle), sin(angle));
      let a = smem[i0];
      let bv = smem[i1];
      let t = vec2<f32>(bv.x * w.x - bv.y * w.y, bv.x * w.y + bv.y * w.x);
      smem[i0] = a + t;
      smem[i1] = a - t;
      b += 256u;
    }
    workgroupBarrier();
  }

  let scale = select(1.0, 1.0 / f32(N), p.inverse == 1u);
  idx = tid;
  loop {
    if (idx >= N) { break; }
    let gIdx = select(
      chOffset + line * p.fftW + idx,
      chOffset + idx * p.fftW + line,
      p.isCol == 1u
    );
    dataBuf[gIdx] = smem[idx] * scale;
    idx += 256u;
  }
}
`;

// 2. Zero-phase-centered PSF scatter into padded FFT buffer
const WGSL_PSF_SCATTER = /* wgsl */ `
struct PsfParams {
  fftW: u32,
  fftH: u32,
  kSize: u32,
  _pad: u32,
};

@group(0) @binding(0) var<storage, read> psfBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> kHatBuf: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: PsfParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let kTotal = p.kSize * p.kSize;
  let i = gid.x;
  let ch = gid.y;
  if (i >= kTotal || ch >= 3u) { return; }
  let ky = i32(i / p.kSize);
  let kx = i32(i % p.kSize);
  let halfK = i32(p.kSize >> 1u);
  let dy = ky - halfK;
  let dx = kx - halfK;
  let fy = u32((dy + i32(p.fftH)) % i32(p.fftH));
  let fx = u32((dx + i32(p.fftW)) % i32(p.fftW));
  let val = psfBuf[ch * kTotal + i];
  kHatBuf[ch * (p.fftW * p.fftH) + fy * p.fftW + fx] = vec2<f32>(val, 0.0);
}
`;

// 3. Reflect-pad planar source (with optional cLow + cSpan * src scaling) into complex FFT buffer & optional real buffer
const WGSL_REFLECT_PAD = /* wgsl */ `
${WGSL_HELPERS}
struct PadParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  fftH: u32,
  copyToReal: u32,
  cLow: f32,
  cSpan: f32,
  clampMax: f32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> dstComplex: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> dstReal: array<f32>;
@group(0) @binding(3) var<uniform> p: PadParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }
  let y = i32(idx / p.fftW);
  let x = i32(idx % p.fftW);
  let sy = reflectIndex(y - i32(p.pad), i32(p.height));
  let sx = reflectIndex(x - i32(p.pad), i32(p.width));
  let srcIdx = ch * (p.width * p.height) + u32(sy) * p.width + u32(sx);
  let raw = clamp(srcBuf[srcIdx], 0.0, p.clampMax);
  let val = p.cLow + p.cSpan * raw;
  let gIdx = ch * planeSize + idx;
  dstComplex[gIdx] = vec2<f32>(val, 0.0);
  if (p.copyToReal == 1u) {
    dstReal[gIdx] = val;
  }
}
`;

// 4. ADMM Spectral precompute (Barten CSF w2, rhsData, invDenom per channel)
const WGSL_ADMM_PRECOMPUTE = /* wgsl */ `
${WGSL_HELPERS}
struct SpecParams {
  fftW: u32,
  fftH: u32,
  useCsf: u32,
  _pad: u32,
  pixelsPerDegree: f32,
  luminanceCdM2: f32,
  rhoZ: f32,
  rhoWR: f32,
  rhoWG: f32,
  rhoWB: f32,
  _p0: f32,
  _p1: f32,
};

@group(0) @binding(0) var<storage, read> kHatBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> tHatBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> rhsDataBuf: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> invDenomBuf: array<f32>;
@group(0) @binding(4) var<uniform> p: SpecParams;

const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }

  let y = idx / p.fftW;
  let x = idx % p.fftW;
  let halfW = p.fftW >> 1u;
  let halfH = p.fftH >> 1u;
  let sx = select(i32(x) - i32(p.fftW), i32(x), x <= halfW);
  let sy = select(i32(y) - i32(p.fftH), i32(y), y <= halfH);

  let wx = TWO_PI * f32(x) / f32(p.fftW);
  let wy = TWO_PI * f32(y) / f32(p.fftH);
  let dx2 = 2.0 - 2.0 * cos(wx);
  let dy2 = 2.0 - 2.0 * cos(wy);

  var w2: f32 = 1.0;
  if (p.useCsf == 1u) {
    let fx = f32(sx) * (p.pixelsPerDegree / f32(p.fftW));
    let fy = f32(sy) * (p.pixelsPerDegree / f32(p.fftH));
    let w = normalizedCsfWeight(length(vec2<f32>(fx, fy)), p.luminanceCdM2, 0.12);
    w2 = w * w;
  }

  let gIdx = ch * planeSize + idx;
  let k = kHatBuf[gIdx];
  let t = tHatBuf[gIdx];
  let h2 = k.x * k.x + k.y * k.y;
  rhsDataBuf[gIdx] = vec2<f32>(w2 * (k.x * t.x + k.y * t.y), w2 * (k.x * t.y - k.y * t.x));

  var rhoW = p.rhoWG;
  if (ch == 0u) { rhoW = p.rhoWR; }
  else if (ch == 2u) { rhoW = p.rhoWB; }
  invDenomBuf[gIdx] = 1.0 / (w2 * h2 + p.rhoZ + rhoW * (dx2 + dy2));
}
`;

// 5. ADMM Step 1a: build spatial RHS = rhoZ * (z - uZ) + rhoW * (Dx^T(wX - uX) + Dy^T(wY - uY))
const WGSL_ADMM_BUILD_RHS = /* wgsl */ `
struct RhsParams {
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  rhoZ: f32,
  rhoWR: f32,
  rhoWG: f32,
  rhoWB: f32,
};

@group(0) @binding(0) var<storage, read> zCurBuf: array<f32>;
@group(0) @binding(1) var<storage, read> uZBuf: array<f32>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> uWBuf: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> p: RhsParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }

  let y = idx / p.fftW;
  let x = idx % p.fftW;
  let xPrev = select(x - 1u, p.fftW - 1u, x == 0u);
  let yPrev = select(y - 1u, p.fftH - 1u, y == 0u);

  let chOff = ch * planeSize;
  let gIdx = chOff + idx;
  let gLeft = chOff + y * p.fftW + xPrev;
  let gUp = chOff + yPrev * p.fftW + x;

  let curW = wBuf[gIdx] - uWBuf[gIdx];
  let leftW = wBuf[gLeft] - uWBuf[gLeft];
  let upW = wBuf[gUp] - uWBuf[gUp];

  let divX = leftW.x - curW.x;
  let divY = upW.y - curW.y;

  var rhoW = p.rhoWG;
  if (ch == 0u) { rhoW = p.rhoWR; }
  else if (ch == 2u) { rhoW = p.rhoWB; }

  let rhs = p.rhoZ * (zCurBuf[gIdx] - uZBuf[gIdx]) + rhoW * (divX + divY);
  fftWorkBuf[gIdx] = vec2<f32>(rhs, 0.0);
}
`;

// 6. ADMM Step 1b: spectral solve X_hat = (rhsData + rhsSpatial_hat) * invDenom
const WGSL_ADMM_SPECTRAL_SOLVE = /* wgsl */ `
struct CountParams { total3: u32, _p0: u32, _p1: u32, _p2: u32 };

@group(0) @binding(0) var<storage, read_write> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> rhsDataBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> invDenomBuf: array<f32>;
@group(0) @binding(3) var<uniform> p: CountParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.total3) { return; }
  fftWorkBuf[i] = (rhsDataBuf[i] + fftWorkBuf[i]) * invDenomBuf[i];
}
`;

// 7. ADMM Step 2a: Exact Euclidean projection onto C = { R(x) : x in [0, H]^(W*H) } — ZERO atomics!
// Each interior pixel (sy, sx) enumerates all padded coordinates (y, x) reflecting to (sy, sx).
const WGSL_ADMM_PROJECT_INTERIOR = /* wgsl */ `
struct ProjParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  maxVal: f32,
};

@group(0) @binding(0) var<storage, read> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> uZBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> xStarBuf: array<f32>;
@group(0) @binding(3) var<uniform> p: ProjParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let pIdx = gid.x;
  let ch = gid.y;
  if (pIdx >= n || ch >= 3u) { return; }

  let sy = i32(pIdx / p.width);
  let sx = i32(pIdx % p.width);
  let W = i32(p.width);
  let H = i32(p.height);
  let pad = i32(p.pad);
  let fftW = i32(p.fftW);
  let fftH = i32(p.fftH);
  let chOff = ch * (p.fftW * p.fftH);

  // Enumerate exact preimage of whole-sample reflectIndex(y - pad, H) == sy inside [0, fftH)
  let perY = max(1, 2 * (H - 1));
  var ys: array<i32, 8>;
  var yCount: u32 = 0u;
  for (var m: i32 = -2; m <= 2; m++) {
    let k1 = sy + m * perY + pad;
    if (k1 >= 0 && k1 < fftH && yCount < 8u) {
      var dup = false;
      for (var d: u32 = 0u; d < yCount; d++) {
        if (ys[d] == k1) { dup = true; }
      }
      if (!dup) {
        ys[yCount] = k1;
        yCount++;
      }
    }
    let k2 = (perY - sy) + m * perY + pad;
    if (k2 >= 0 && k2 < fftH && yCount < 8u) {
      var dup = false;
      for (var d: u32 = 0u; d < yCount; d++) {
        if (ys[d] == k2) { dup = true; }
      }
      if (!dup) {
        ys[yCount] = k2;
        yCount++;
      }
    }
  }

  // Enumerate exact preimage of whole-sample reflectIndex(x - pad, W) == sx inside [0, fftW)
  let perX = max(1, 2 * (W - 1));
  var xs: array<i32, 8>;
  var xCount: u32 = 0u;
  for (var m: i32 = -2; m <= 2; m++) {
    let k1 = sx + m * perX + pad;
    if (k1 >= 0 && k1 < fftW && xCount < 8u) {
      var dup = false;
      for (var d: u32 = 0u; d < xCount; d++) {
        if (xs[d] == k1) { dup = true; }
      }
      if (!dup) {
        xs[xCount] = k1;
        xCount++;
      }
    }
    let k2 = (perX - sx) + m * perX + pad;
    if (k2 >= 0 && k2 < fftW && xCount < 8u) {
      var dup = false;
      for (var d: u32 = 0u; d < xCount; d++) {
        if (xs[d] == k2) { dup = true; }
      }
      if (!dup) {
        xs[xCount] = k2;
        xCount++;
      }
    }
  }

  var sumVal: f32 = 0.0;
  var cnt: f32 = 0.0;
  for (var yi: u32 = 0u; yi < yCount; yi++) {
    let rowOff = chOff + u32(ys[yi]) * p.fftW;
    for (var xi: u32 = 0u; xi < xCount; xi++) {
      let q = rowOff + u32(xs[xi]);
      sumVal += fftWorkBuf[q].x + uZBuf[q];
      cnt += 1.0;
    }
  }

  let avg = sumVal / max(1.0, cnt);
  xStarBuf[ch * n + pIdx] = clamp(avg, 0.0, p.maxVal);
}
`;

// 8. ADMM Step 2b: scatter R(x*) into zCur, copy xCur, update uZ += xCur - zCur
const WGSL_ADMM_SCATTER_Z = /* wgsl */ `
${WGSL_HELPERS}
struct ScatterParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  _p2: u32,
};

@group(0) @binding(0) var<storage, read> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> xStarBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> xCurBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> zCurBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> uZBuf: array<f32>;
@group(0) @binding(5) var<uniform> p: ScatterParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }

  let y = i32(idx / p.fftW);
  let x = i32(idx % p.fftW);
  let sy = reflectIndex(y - i32(p.pad), i32(p.height));
  let sx = reflectIndex(x - i32(p.pad), i32(p.width));

  let gIdx = ch * planeSize + idx;
  let xVal = fftWorkBuf[gIdx].x;
  let zVal = xStarBuf[ch * (p.width * p.height) + u32(sy) * p.width + u32(sx)];
  xCurBuf[gIdx] = xVal;
  zCurBuf[gIdx] = zVal;
  uZBuf[gIdx] += xVal - zVal;
}
`;

// 9. ADMM Step 3: Exact isotropic TV L2,1 proximal update on (wX, wY) & (uX, uY)
const WGSL_ADMM_UPDATE_W = /* wgsl */ `
struct WParams {
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  tvThreshR: f32,
  tvThreshG: f32,
  tvThreshB: f32,
  _p2: f32,
};

@group(0) @binding(0) var<storage, read> xCurBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> wBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> uWBuf: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> p: WParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }

  let y = idx / p.fftW;
  let x = idx % p.fftW;
  let xNext = select(x + 1u, 0u, x + 1u == p.fftW);
  let yNext = select(y + 1u, 0u, y + 1u == p.fftH);

  let chOff = ch * planeSize;
  let gIdx = chOff + idx;
  let xc = xCurBuf[gIdx];
  let gx = xCurBuf[chOff + y * p.fftW + xNext] - xc;
  let gy = xCurBuf[chOff + yNext * p.fftW + x] - xc;

  let uOld = uWBuf[gIdx];
  let v = vec2<f32>(gx + uOld.x, gy + uOld.y);
  let mag = length(v);

  var thresh = p.tvThreshG;
  if (ch == 0u) { thresh = p.tvThreshR; }
  else if (ch == 2u) { thresh = p.tvThreshB; }

  var wNew = vec2<f32>(0.0, 0.0);
  if (mag > thresh) {
    wNew = v * ((mag - thresh) / mag);
  }
  wBuf[gIdx] = wNew;
  uWBuf[gIdx] = uOld + vec2<f32>(gx - wNew.x, gy - wNew.y);
}
`;

// 10. ADMM Finalize: crop zCur, strength < 0.2 ramp, optional CSF achromatic chroma damping
const WGSL_ADMM_FINALIZE = /* wgsl */ `
struct FinParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  fftH: u32,
  useCsf: u32,
  strengthBlend: f32,
  maxVal: f32,
};

@group(0) @binding(0) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(1) var<storage, read> zCurBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> displayedPlanar: array<f32>;
@group(0) @binding(3) var<uniform> p: FinParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let i = gid.x;
  if (i >= n) { return; }

  let y = i / p.width;
  let x = i % p.width;
  let planeSize = p.fftW * p.fftH;
  let padIdx = (y + p.pad) * p.fftW + (x + p.pad);

  let sr = srcBuf[i];
  let sg = srcBuf[n + i];
  let sb = srcBuf[2u * n + i];

  var r = clamp(zCurBuf[padIdx], 0.0, p.maxVal);
  var g = clamp(zCurBuf[planeSize + padIdx], 0.0, p.maxVal);
  var b = clamp(zCurBuf[2u * planeSize + padIdx], 0.0, p.maxVal);

  if (p.strengthBlend < 0.9999) {
    let bl = p.strengthBlend;
    r = sr * (1.0 - bl) + r * bl;
    g = sg * (1.0 - bl) + g * bl;
    b = sb * (1.0 - bl) + b * bl;
  }

  if (p.useCsf == 1u) {
    let origChroma = abs(sr - sg) + abs(sb - sg);
    if (origChroma < 0.03) {
      let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      let damp: f32 = 0.65;
      r = r * (1.0 - damp) + lum * damp;
      g = g * (1.0 - damp) + lum * damp;
      b = b * (1.0 - damp) + lum * damp;
    }
  }

  displayedPlanar[i] = r;
  displayedPlanar[n + i] = g;
  displayedPlanar[2u * n + i] = b;
}
`;

// 11. Spectral complex multiply (mode 0 = forward conv A * K, mode 1 = exact Wiener-Tikhonov inverse matching wiener.ts)
const WGSL_COMPLEX_MUL = /* wgsl */ `
struct MulParams {
  fftW: u32,
  fftH: u32,
  mode: u32,
  _pad: u32,
  regK: f32,
  smoothGamma: f32,
  _p0: f32,
  _p1: f32,
};

@group(0) @binding(0) var<storage, read_write> bufA: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> kHatBuf: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: MulParams;

const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let total3 = 3u * planeSize;
  let i = gid.x;
  if (i >= total3) { return; }
  let a = bufA[i];
  let k = kHatBuf[i];
  if (p.mode == 0u) {
    bufA[i] = vec2<f32>(a.x * k.x - a.y * k.y, a.x * k.y + a.y * k.x);
  } else {
    let local = i % planeSize;
    let y = local / p.fftW;
    let x = local % p.fftW;
    let dx2 = 2.0 - 2.0 * cos(TWO_PI * f32(x) / f32(p.fftW));
    let dy2 = 2.0 - 2.0 * cos(TWO_PI * f32(y) / f32(p.fftH));
    let h2 = k.x * k.x + k.y * k.y;
    let invDenom = 1.0 / (h2 + p.regK + p.smoothGamma * (dx2 + dy2));
    bufA[i] = vec2<f32>((a.x * k.x + a.y * k.y) * invDenom, (a.y * k.x - a.x * k.y) * invDenom);
  }
}
`;

// 12. Crop padded complex buffer real part into planar [0, maxVal] (with optional headroom/blend & raw capture)
const WGSL_CROP_PLANAR = /* wgsl */ `
struct CropParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  fftH: u32,
  applyHeadroom: u32,
  head: f32,
  scale: f32,
  strengthBlend: f32,
  maxVal: f32,
  saveRaw: u32,
  _p1: u32,
};

@group(0) @binding(0) var<storage, read> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPlanar: array<f32>;
@group(0) @binding(3) var<uniform> p: CropParams;
@group(0) @binding(4) var<storage, read_write> rawOut: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let i = gid.x;
  let ch = gid.y;
  if (i >= n || ch >= 3u) { return; }
  let y = i / p.width;
  let x = i % p.width;
  let padIdx = ch * (p.fftW * p.fftH) + (y + p.pad) * p.fftW + (x + p.pad);
  var v = fftWorkBuf[padIdx].x;
  if (p.saveRaw == 1u) {
    rawOut[ch * n + i] = v;
  }
  if (p.applyHeadroom == 1u) {
    v = p.head + p.scale * v;
  }
  v = clamp(v, 0.0, p.maxVal);
  if (p.strengthBlend < 0.9999) {
    let s = srcBuf[ch * n + i];
    v = s * (1.0 - p.strengthBlend) + v * p.strengthBlend;
  }
  outPlanar[ch * n + i] = v;
}
`;

// 13. Exact 2D spatial FIR convolution shader (matches runRealtimeFirPrecompensation & WebGL2 shader)
const WGSL_REALTIME_FIR = /* wgsl */ `
${WGSL_HELPERS}
struct FirParams {
  width: u32,
  height: u32,
  kSize: u32,
  isIdentity: u32,
  cLow: f32,
  cSpan: f32,
  maxVal: f32,
  _p0: f32,
};

@group(0) @binding(0) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(1) var<storage, read> firKernelBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPlanar: array<f32>;
@group(0) @binding(3) var<uniform> p: FirParams;
@group(0) @binding(4) var<storage, read_write> preClipOut: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let i = gid.x;
  let ch = gid.y;
  if (i >= n || ch >= 3u) { return; }

  let chOff = ch * n;
  if (p.isIdentity == 1u) {
    let s = srcBuf[chOff + i];
    preClipOut[chOff + i] = s;
    outPlanar[chOff + i] = s;
    return;
  }

  let y = i32(i / p.width);
  let x = i32(i % p.width);
  let W = i32(p.width);
  let H = i32(p.height);
  let kSize = i32(p.kSize);
  let halfK = kSize >> 1;
  let kOff = ch * (p.kSize * p.kSize);

  var conv: f32 = 0.0;
  for (var ky: i32 = 0; ky < kSize; ky++) {
    let sy = clamp(y - (ky - halfK), 0, H - 1);
    let sRow = chOff + u32(sy) * p.width;
    let kRow = kOff + u32(ky) * p.kSize;
    for (var kx: i32 = 0; kx < kSize; kx++) {
      let sx = clamp(x - (kx - halfK), 0, W - 1);
      conv += srcBuf[sRow + u32(sx)] * firKernelBuf[kRow + u32(kx)];
    }
  }
  let sumVal = p.cLow + p.cSpan * conv;
  preClipOut[chOff + i] = sumVal;
  outPlanar[chOff + i] = softKneeRange(sumVal, p.maxVal, 0.04);
}
`;

// 14. Copy real f32 buffer into complex vec2<f32>(v, 0) buffer
const WGSL_REAL_TO_COMPLEX = /* wgsl */ `
struct CountParams { total3: u32, _p0: u32, _p1: u32, _p2: u32 };
@group(0) @binding(0) var<storage, read> inReal: array<f32>;
@group(0) @binding(1) var<storage, read_write> outComplex: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: CountParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.total3) { return; }
  outComplex[i] = vec2<f32>(inReal[i], 0.0);
}
`;

// 15. Workgroup min/max reduction over interior [0..width)x[0..height) region (uniform barriers)
const WGSL_MINMAX_INTERIOR = /* wgsl */ `
struct MinMaxParams {
  width: u32,
  height: u32,
  pad: u32,
  stride: u32,
  planeSize: u32,
  slotOffset: u32,
  wgPerCh: u32,
  _p0: u32,
};

@group(0) @binding(0) var<storage, read> inBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> statsBuf: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> p: MinMaxParams;

var<workgroup> smMin: array<f32, 256>;
var<workgroup> smMax: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.x;
  let ch = wid.y;
  let i = wid.x * 256u + tid;
  let n = p.width * p.height;

  var lo: f32 = 1e30;
  var hi: f32 = -1e30;
  if (i < n && ch < 3u) {
    let y = i / p.width;
    let x = i % p.width;
    let idx = ch * p.planeSize + (y + p.pad) * p.stride + (x + p.pad);
    let v = inBuf[idx];
    lo = v;
    hi = v;
  }
  smMin[tid] = lo;
  smMax[tid] = hi;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      smMin[tid] = min(smMin[tid], smMin[tid + s]);
      smMax[tid] = max(smMax[tid], smMax[tid + s]);
    }
    workgroupBarrier();
  }

  if (tid == 0u && ch < 3u) {
    statsBuf[p.slotOffset + ch * p.wgPerCh + wid.x] = vec2<f32>(smMin[0], smMax[0]);
  }
}
`;

// 16. Save previous dual-residual term sPrev = rhoZ * Z^{k-1} + rhoW * div(W^{k-1}) into dead invDenomBuf
const WGSL_ADMM_SAVE_SPREV = /* wgsl */ `
struct RhsParams {
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  rhoZ: f32,
  rhoWR: f32,
  rhoWG: f32,
  rhoWB: f32,
};

@group(0) @binding(0) var<storage, read> zCurBuf: array<f32>;
@group(0) @binding(1) var<storage, read> wBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> sPrevBuf: array<f32>;
@group(0) @binding(3) var<uniform> p: RhsParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  let ch = gid.y;
  if (idx >= planeSize || ch >= 3u) { return; }

  let y = idx / p.fftW;
  let x = idx % p.fftW;
  let xPrev = select(x - 1u, p.fftW - 1u, x == 0u);
  let yPrev = select(y - 1u, p.fftH - 1u, y == 0u);

  let chOff = ch * planeSize;
  let gIdx = chOff + idx;
  let curW = wBuf[gIdx];
  let leftW = wBuf[chOff + y * p.fftW + xPrev];
  let upW = wBuf[chOff + yPrev * p.fftW + x];

  var rhoW = p.rhoWG;
  if (ch == 0u) { rhoW = p.rhoWR; }
  else if (ch == 2u) { rhoW = p.rhoWB; }

  let divX = leftW.x - curW.x;
  let divY = upW.y - curW.y;
  sPrevBuf[gIdx] = p.rhoZ * zCurBuf[gIdx] + rhoW * (divX + divY);
}
`;

// 17. Workgroup reduction of complete 2-block ADMM primal & dual residual squared norms
const WGSL_ADMM_RESIDUAL_REDUCE = /* wgsl */ `
struct ResParams {
  fftW: u32,
  fftH: u32,
  slotOffset: u32,
  wgPerCh: u32,
  rhoZ: f32,
  rhoWR: f32,
  rhoWG: f32,
  rhoWB: f32,
};

@group(0) @binding(0) var<storage, read> xCurBuf: array<f32>;
@group(0) @binding(1) var<storage, read> zCurBuf: array<f32>;
@group(0) @binding(2) var<storage, read> wBuf: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> sPrevBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> statsBuf: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> p: ResParams;

var<workgroup> smP: array<f32, 256>;
var<workgroup> smD: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.x;
  let ch = wid.y;
  let idx = wid.x * 256u + tid;
  let planeSize = p.fftW * p.fftH;

  var p2: f32 = 0.0;
  var d2: f32 = 0.0;
  if (idx < planeSize && ch < 3u) {
    let y = idx / p.fftW;
    let x = idx % p.fftW;
    let xNext = select(x + 1u, 0u, x + 1u == p.fftW);
    let yNext = select(y + 1u, 0u, y + 1u == p.fftH);
    let xPrev = select(x - 1u, p.fftW - 1u, x == 0u);
    let yPrev = select(y - 1u, p.fftH - 1u, y == 0u);

    let chOff = ch * planeSize;
    let gIdx = chOff + idx;
    let xc = xCurBuf[gIdx];
    let zc = zCurBuf[gIdx];
    let wc = wBuf[gIdx];

    let diffXZ = xc - zc;
    let gx = xCurBuf[chOff + y * p.fftW + xNext] - xc;
    let gy = xCurBuf[chOff + yNext * p.fftW + x] - xc;
    let rx = gx - wc.x;
    let ry = gy - wc.y;
    p2 = diffXZ * diffXZ + rx * rx + ry * ry;

    let leftW = wBuf[chOff + y * p.fftW + xPrev];
    let upW = wBuf[chOff + yPrev * p.fftW + x];
    var rhoW = p.rhoWG;
    if (ch == 0u) { rhoW = p.rhoWR; }
    else if (ch == 2u) { rhoW = p.rhoWB; }
    let sCur = p.rhoZ * zc + rhoW * ((leftW.x - wc.x) + (upW.y - wc.y));
    let sDiff = sCur - sPrevBuf[gIdx];
    d2 = sDiff * sDiff;
  }

  smP[tid] = p2;
  smD[tid] = d2;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      smP[tid] += smP[tid + s];
      smD[tid] += smD[tid + s];
    }
    workgroupBarrier();
  }

  if (tid == 0u && ch < 3u) {
    statsBuf[p.slotOffset + ch * p.wgPerCh + wid.x] = vec2<f32>(smP[0], smD[0]);
  }
}
`;

// 18. Workgroup reduction of exact convex ADMM objective terms (dataTermFreq, tvSum) per channel
const WGSL_ADMM_OBJ_REDUCE = /* wgsl */ `
${WGSL_HELPERS}
struct ObjParams {
  fftW: u32,
  fftH: u32,
  useCsf: u32,
  slotOffset: u32,
  wgPerCh: u32,
  _p0: u32,
  pixelsPerDegree: f32,
  luminanceCdM2: f32,
};

@group(0) @binding(0) var<storage, read> kHatBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> tHatBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> zHatBuf: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> zSpatialBuf: array<f32>;
@group(0) @binding(4) var<storage, read_write> statsBuf: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> p: ObjParams;

var<workgroup> smData: array<f32, 256>;
var<workgroup> smTv: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>
) {
  let tid = lid.x;
  let ch = wid.y;
  let idx = wid.x * 256u + tid;
  let planeSize = p.fftW * p.fftH;

  var dVal: f32 = 0.0;
  var tvVal: f32 = 0.0;
  if (idx < planeSize && ch < 3u) {
    let y = idx / p.fftW;
    let x = idx % p.fftW;
    let halfW = p.fftW >> 1u;
    let halfH = p.fftH >> 1u;
    let sx = select(i32(x) - i32(p.fftW), i32(x), x <= halfW);
    let sy = select(i32(y) - i32(p.fftH), i32(y), y <= halfH);

    var w2: f32 = 1.0;
    if (p.useCsf == 1u) {
      let fx = f32(sx) * (p.pixelsPerDegree / f32(p.fftW));
      let fy = f32(sy) * (p.pixelsPerDegree / f32(p.fftH));
      let w = normalizedCsfWeight(length(vec2<f32>(fx, fy)), p.luminanceCdM2, 0.12);
      w2 = w * w;
    }

    let chOff = ch * planeSize;
    let gIdx = chOff + idx;
    let k = kHatBuf[gIdx];
    let z = zHatBuf[gIdx];
    let t = tHatBuf[gIdx];
    let kzRe = k.x * z.x - k.y * z.y;
    let kzIm = k.x * z.y + k.y * z.x;
    let er = kzRe - t.x;
    let ei = kzIm - t.y;
    dVal = w2 * (er * er + ei * ei);

    let xNext = select(x + 1u, 0u, x + 1u == p.fftW);
    let yNext = select(y + 1u, 0u, y + 1u == p.fftH);
    let zc = zSpatialBuf[gIdx];
    let gx = zSpatialBuf[chOff + y * p.fftW + xNext] - zc;
    let gy = zSpatialBuf[chOff + yNext * p.fftW + x] - zc;
    tvVal = length(vec2<f32>(gx, gy));
  }

  smData[tid] = dVal;
  smTv[tid] = tvVal;
  workgroupBarrier();

  for (var s: u32 = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      smData[tid] += smData[tid + s];
      smTv[tid] += smTv[tid + s];
    }
    workgroupBarrier();
  }

  if (tid == 0u && ch < 3u) {
    statsBuf[p.slotOffset + ch * p.wgPerCh + wid.x] = vec2<f32>(smData[0], smTv[0]);
  }
}
`;

// 19. Legibility ADMM spectral precompute on ONE luminance plane from a <=3-member defocus ensemble:
//     h2 = sum_m p_m |K_m|^2,  Kbar = sum_m p_m K_m,  rhsData = W^2 conj(Kbar) T,  invDenom = 1/(W^2 h2 + rhoZ + rhoW|D|^2)
//     (ensemble OTFs occupy the three channel slots of ensBuf; matches buildEnsembleSpectra in legibilityAdmm.ts)
const WGSL_LEG_PRECOMPUTE = /* wgsl */ `
${WGSL_HELPERS}
struct LegSpecParams {
  fftW: u32,
  fftH: u32,
  _p0: u32,
  _p1: u32,
  pixelsPerDegree: f32,
  luminanceCdM2: f32,
  rhoZ: f32,
  rhoW: f32,
  p0: f32,
  p1: f32,
  p2: f32,
  csfFloor: f32,
};

@group(0) @binding(0) var<storage, read> ensBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> tHatBuf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> rhsDataBuf: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> invDenomBuf: array<f32>;
@group(0) @binding(4) var<uniform> p: LegSpecParams;

const TWO_PI: f32 = 6.283185307179586;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let planeSize = p.fftW * p.fftH;
  let idx = gid.x;
  if (idx >= planeSize) { return; }

  let y = idx / p.fftW;
  let x = idx % p.fftW;
  let halfW = p.fftW >> 1u;
  let halfH = p.fftH >> 1u;
  let sx = select(i32(x) - i32(p.fftW), i32(x), x <= halfW);
  let sy = select(i32(y) - i32(p.fftH), i32(y), y <= halfH);
  let dx2 = 2.0 - 2.0 * cos(TWO_PI * f32(x) / f32(p.fftW));
  let dy2 = 2.0 - 2.0 * cos(TWO_PI * f32(y) / f32(p.fftH));

  let fx = f32(sx) * (p.pixelsPerDegree / f32(p.fftW));
  let fy = f32(sy) * (p.pixelsPerDegree / f32(p.fftH));
  let w = normalizedCsfWeight(length(vec2<f32>(fx, fy)), p.luminanceCdM2, p.csfFloor);
  let w2 = w * w;

  let k0 = ensBuf[idx];
  let k1 = ensBuf[planeSize + idx];
  let k2 = ensBuf[2u * planeSize + idx];
  let kbar = p.p0 * k0 + p.p1 * k1 + p.p2 * k2;
  let h2 = p.p0 * dot(k0, k0) + p.p1 * dot(k1, k1) + p.p2 * dot(k2, k2);

  let t = tHatBuf[idx];
  rhsDataBuf[idx] = vec2<f32>(w2 * (kbar.x * t.x + kbar.y * t.y), w2 * (kbar.x * t.y - kbar.y * t.x));
  invDenomBuf[idx] = 1.0 / (w2 * h2 + p.rhoZ + p.rhoW * (dx2 + dy2));
}
`;

// 20. Legibility finalize: crop solved luminance (channel 0), low-strength identity blend, re-add source
//     chroma offsets scaled by alpha (exactly achromatic for grey input), clamp to [0, H]
/**
 * Polarity-aware Legibility target on the GPU (port of legibilityBackgroundLift):
 * WGSL_LEG_BG_GAUSS low-passes the padded luminance spectrum (channel 0, row-major) with
 * exp(-2 pi^2 sigma^2 |f|^2); after the inverse FFT, WGSL_LEG_BG_LIFT writes the target source
 * Y' = Y + lift / alpha with lift = amp (1 - smoothstep(edgeLo, edgeHi, B)) from the interior of B.
 */
const WGSL_LEG_BG_GAUSS = /* wgsl */ `
struct GaussParams { fftW: u32, fftH: u32, sigma: f32, _p: f32 };
@group(0) @binding(0) var<storage, read_write> spec: array<vec2<f32>>;
@group(0) @binding(1) var<uniform> p: GaussParams;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.fftW * p.fftH) { return; }
  let y = i / p.fftW;
  let x = i % p.fftW;
  let fy = f32(select(i32(y) - i32(p.fftH), i32(y), y <= p.fftH / 2u)) / f32(p.fftH);
  let fx = f32(select(i32(x) - i32(p.fftW), i32(x), x <= p.fftW / 2u)) / f32(p.fftW);
  spec[i] = spec[i] * exp(-19.739208802178716 * p.sigma * p.sigma * (fx * fx + fy * fy));
}
`;

const WGSL_LEG_BG_LIFT = /* wgsl */ `
struct LiftParams { width: u32, height: u32, pad: u32, fftW: u32, amp: f32, alpha: f32, edgeLo: f32, edgeHi: f32 };
@group(0) @binding(0) var<storage, read> blurred: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> srcY: array<f32>;
@group(0) @binding(2) var<storage, read_write> outY: array<f32>;
@group(0) @binding(3) var<uniform> p: LiftParams;
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.width * p.height) { return; }
  let y = i / p.width;
  let x = i % p.width;
  let b = blurred[(y + p.pad) * p.fftW + x + p.pad].x;
  let t = clamp((b - p.edgeLo) / (p.edgeHi - p.edgeLo), 0.0, 1.0);
  outY[i] = srcY[i] + p.amp * (1.0 - t * t * (3.0 - 2.0 * t)) / p.alpha;
}
`;

const WGSL_LEG_FINALIZE = /* wgsl */ `
struct LegFinParams {
  width: u32,
  height: u32,
  pad: u32,
  fftW: u32,
  blend: f32,
  chromaScale: f32,
  maxVal: f32,
  _p0: f32,
};

@group(0) @binding(0) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(1) var<storage, read> srcYBuf: array<f32>;
@group(0) @binding(2) var<storage, read> zCurBuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> displayedPlanar: array<f32>;
@group(0) @binding(4) var<uniform> p: LegFinParams;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let i = gid.x;
  if (i >= n) { return; }
  let y = i / p.width;
  let x = i % p.width;
  let sy = srcYBuf[i];
  var yv = clamp(zCurBuf[(y + p.pad) * p.fftW + (x + p.pad)], 0.0, p.maxVal);
  if (p.blend < 1.0) {
    yv = sy * (1.0 - p.blend) + yv * p.blend;
  }
  displayedPlanar[i] = clamp(yv + (srcBuf[i] - sy) * p.chromaScale, 0.0, p.maxVal);
  displayedPlanar[n + i] = clamp(yv + (srcBuf[n + i] - sy) * p.chromaScale, 0.0, p.maxVal);
  displayedPlanar[2u * n + i] = clamp(yv + (srcBuf[2u * n + i] - sy) * p.chromaScale, 0.0, p.maxVal);
}
`;

export const WEBGPU_SUPPORTED_ALGORITHMS = new Set<AlgorithmId>([
  'unmodified',
  'clearsight-legibility',
  'legibility-realtime',
  'csf-perceptual-admm',
  'bounded-tv-admm',
  'realtime-fir',
  'wiener-clipped',
]);

interface Pipelines {
  fft1d: WgpuComputePipeline;
  psfScatter: WgpuComputePipeline;
  reflectPad: WgpuComputePipeline;
  admmPrecompute: WgpuComputePipeline;
  admmBuildRhs: WgpuComputePipeline;
  admmSpectralSolve: WgpuComputePipeline;
  admmProjectInterior: WgpuComputePipeline;
  admmScatterZ: WgpuComputePipeline;
  admmUpdateW: WgpuComputePipeline;
  admmFinalize: WgpuComputePipeline;
  complexMul: WgpuComputePipeline;
  cropPlanar: WgpuComputePipeline;
  realtimeFir: WgpuComputePipeline;
  realToComplex: WgpuComputePipeline;
  minMaxInterior: WgpuComputePipeline;
  admmSaveSPrev: WgpuComputePipeline;
  admmResidualReduce: WgpuComputePipeline;
  admmObjReduce: WgpuComputePipeline;
  legPrecompute: WgpuComputePipeline;
  legFinalize: WgpuComputePipeline;
  legBgGauss: WgpuComputePipeline;
  legBgLift: WgpuComputePipeline;
}

interface WorkspaceBuffers {
  width: number;
  height: number;
  fftW: number;
  fftH: number;
  wgPlane: number;
  slotStride: number;
  srcBuf: WgpuBuffer;
  displayedBuf: WgpuBuffer;
  unmodRetBuf: WgpuBuffer;
  compRetBuf: WgpuBuffer;
  kHatBuf: WgpuBuffer;
  tHatBuf: WgpuBuffer;
  rhsDataBuf: WgpuBuffer;
  invDenomBuf: WgpuBuffer;
  fftWorkBuf: WgpuBuffer;
  xCurBuf: WgpuBuffer;
  zCurBuf: WgpuBuffer;
  uZBuf: WgpuBuffer;
  wBuf: WgpuBuffer;
  uWBuf: WgpuBuffer;
  xStarBuf: WgpuBuffer;
  statsBuf: WgpuBuffer;
  stagingDisplayed: WgpuBuffer;
  stagingUnmodRet: WgpuBuffer;
  stagingCompRet: WgpuBuffer;
  stagingStats: WgpuBuffer;
  fftRowFwdU: WgpuBuffer;
  fftColFwdU: WgpuBuffer;
  fftRowInvU: WgpuBuffer;
  fftColInvU: WgpuBuffer;
}

function splitPlanar3(flat: Float32Array, width: number, height: number): LinearRgbImage {
  const n = width * height;
  return {
    width,
    height,
    r: flat.slice(0, n),
    g: flat.slice(n, 2 * n),
    b: flat.slice(2 * n, 3 * n),
  };
}

function isArrayAllFinite(arr: Float32Array): boolean {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

export interface WebGpuAdapterLike {
  isFallbackAdapter?: boolean;
  info?: {
    isFallbackAdapter?: boolean;
    vendor?: string;
    architecture?: string;
    description?: string;
    device?: string;
  };
}

/**
 * Returns true if the WebGPU adapter is a CPU-emulated software fallback (e.g. SwiftShader,
 * llvmpipe, lavapipe, or Microsoft Basic Render Driver). Automatic production selection rejects
 * software WebGPU adapters because 2D FFT ADMM shaders on CPU-emulated Vulkan are 10-30x slower
 * than ClearSight's native multi-worker CPU path, while explicit parity self-tests may still
 * opt in with `allowSoftwareAdapter: true` to verify WGSL compute shaders in headless CI.
 */
export function isSoftwareWebGpuAdapter(adapter: WebGpuAdapterLike | null | undefined): boolean {
  if (!adapter) return false;
  if (adapter.isFallbackAdapter === true || adapter.info?.isFallbackAdapter === true) {
    return true;
  }
  const text = [
    adapter.info?.vendor,
    adapter.info?.architecture,
    adapter.info?.description,
    adapter.info?.device,
  ]
    .filter(Boolean)
    .join(' ');
  return /swiftshader|llvmpipe|lavapipe|microsoft basic render|software/i.test(text);
}

export interface WebGpuCreateOptions {
  /** Allow CPU-emulated software fallback adapters (used only by explicit parity verification). */
  allowSoftwareAdapter?: boolean;
  /** Skip the startup micro-parity self-check (used when the caller itself runs full parity checks). */
  skipStartupSelfCheck?: boolean;
}

export class WebGpuOpticalEngine {
  private device: WgpuDevice;
  private pipes: Pipelines;
  private wsBuf: WorkspaceBuffers | null = null;
  private cachedPsfKey: string | null = null;
  private cachedPreviewPsf: PsfResult | null = null;
  private cachedEnsembleKey: string | null = null;
  private cachedEnsemble: Array<{ psf: PsfResult; weight: number }> | null = null;

  /** Cached Legibility design ensemble (per tier spread) for the current preview PSF (main-thread PSF gen once). */
  private legibilityEnsemble(
    psfKey: string,
    previewConfig: OpticalConfig,
    previewMaxKernel: number,
    previewPsf: PsfResult,
    algorithmId: 'clearsight-legibility' | 'legibility-realtime'
  ): Array<{ psf: PsfResult; weight: number }> {
    const key = `${psfKey}|${algorithmId}`;
    if (this.cachedEnsembleKey === key && this.cachedEnsemble && this.cachedEnsemble[1].psf === previewPsf) {
      return this.cachedEnsemble;
    }
    // Same construction as every other execution path (legibilityContextEnsemble)
    this.cachedEnsemble = legibilityContextEnsemble(algorithmId, previewConfig, previewMaxKernel, previewPsf)!;
    this.cachedEnsembleKey = key;
    return this.cachedEnsemble;
  }
  private cachedCssPsf: PsfResult | null = null;
  private workQueue = new LatestWinsAsyncQueue();
  private isLost = false;
  private maxStorageBufferBindingSize: number;
  private maxBufferSize: number;
  public lastFallbackReason: string | null = null;
  public readonly adapterLabel: string;

  private constructor(device: WgpuDevice, pipes: Pipelines, adapterLabel: string) {
    this.device = device;
    this.pipes = pipes;
    this.adapterLabel = adapterLabel;
    this.maxStorageBufferBindingSize =
      device.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    this.maxBufferSize = device.limits?.maxBufferSize ?? 256 * 1024 * 1024;

    if (device.lost && typeof device.lost.then === 'function') {
      void device.lost.then(() => {
        this.handleDeviceLost('WebGPU device lost');
      });
    }
  }

  private handleDeviceLost(reason: string): void {
    this.isLost = true;
    this.lastFallbackReason = reason;
    this.destroyWorkspace();
    if (sharedEnginePromise) {
      sharedEnginePromise = null;
    }
  }

  public destroyWorkspace(): void {
    if (!this.wsBuf) return;
    for (const b of Object.values(this.wsBuf)) {
      if (b && typeof b === 'object' && 'destroy' in b) {
        try {
          (b as WgpuBuffer).destroy();
        } catch {
          // ignore cleanup errors on lost device
        }
      }
    }
    this.wsBuf = null;
  }

  public static async create(
    options: WebGpuCreateOptions = {}
  ): Promise<WebGpuOpticalEngine | null> {
    const { allowSoftwareAdapter = false, skipStartupSelfCheck = false } = options;
    if (typeof navigator === 'undefined') return null;
    const navGpu = (
      navigator as unknown as {
        gpu?: {
          requestAdapter: (opts?: {
            powerPreference?: string;
            forceFallbackAdapter?: boolean;
          }) => Promise<
            | (WebGpuAdapterLike & {
                requestDevice: () => Promise<WgpuDevice>;
              })
            | null
          >;
        };
      }
    ).gpu;
    if (!navGpu || typeof navGpu.requestAdapter !== 'function') return null;

    try {
      let adapter = await navGpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter && allowSoftwareAdapter) {
        adapter = await navGpu.requestAdapter({ forceFallbackAdapter: true });
      }
      if (!adapter) return null;
      if (!allowSoftwareAdapter && isSoftwareWebGpuAdapter(adapter)) {
        return null;
      }
      const device = await adapter.requestDevice();
      const hasScopes = pushAllGpuErrorScopes(device);
      const mk = (code: string) =>
        device.createComputePipeline({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
      const pipes: Pipelines = {
        fft1d: mk(WGSL_FFT_1D),
        psfScatter: mk(WGSL_PSF_SCATTER),
        reflectPad: mk(WGSL_REFLECT_PAD),
        admmPrecompute: mk(WGSL_ADMM_PRECOMPUTE),
        admmBuildRhs: mk(WGSL_ADMM_BUILD_RHS),
        admmSpectralSolve: mk(WGSL_ADMM_SPECTRAL_SOLVE),
        admmProjectInterior: mk(WGSL_ADMM_PROJECT_INTERIOR),
        admmScatterZ: mk(WGSL_ADMM_SCATTER_Z),
        admmUpdateW: mk(WGSL_ADMM_UPDATE_W),
        admmFinalize: mk(WGSL_ADMM_FINALIZE),
        complexMul: mk(WGSL_COMPLEX_MUL),
        cropPlanar: mk(WGSL_CROP_PLANAR),
        realtimeFir: mk(WGSL_REALTIME_FIR),
        realToComplex: mk(WGSL_REAL_TO_COMPLEX),
        minMaxInterior: mk(WGSL_MINMAX_INTERIOR),
        admmSaveSPrev: mk(WGSL_ADMM_SAVE_SPREV),
        admmResidualReduce: mk(WGSL_ADMM_RESIDUAL_REDUCE),
        admmObjReduce: mk(WGSL_ADMM_OBJ_REDUCE),
        legPrecompute: mk(WGSL_LEG_PRECOMPUTE),
        legFinalize: mk(WGSL_LEG_FINALIZE),
        legBgGauss: mk(WGSL_LEG_BG_GAUSS),
        legBgLift: mk(WGSL_LEG_BG_LIFT),
      };
      const initErr = await popAllGpuErrorScopes(device, hasScopes);
      if (initErr) {
        console.warn('WebGPU pipeline creation error; falling back to CPU worker:', initErr);
        return null;
      }

      const info = adapter.info;
      const isSw = isSoftwareWebGpuAdapter(adapter);
      const label =
        [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ').trim() ||
        (isSw ? 'WebGPU Software Fallback' : 'WebGPU Compute');
      const engine = new WebGpuOpticalEngine(device, pipes, label);

      if (!skipStartupSelfCheck) {
        // Justify automatic WebGPU selection with a fast live micro-parity self-check against CPU reference
        const selfCheckOk = await verifyEngineOnStartup(engine);
        if (!selfCheckOk) {
          console.warn(
            'WebGPU startup numerical self-check failed on this host; disabling automatic WebGPU selection in favor of CPU worker.'
          );
          engine.destroyWorkspace();
          return null;
        }
      }
      return engine;
    } catch {
      return null;
    }
  }

  private ensureWorkspace(
    width: number,
    height: number,
    fftW: number,
    fftH: number
  ): WorkspaceBuffers | null {
    if (this.isLost) return null;
    if (
      this.wsBuf &&
      this.wsBuf.width === width &&
      this.wsBuf.height === height &&
      this.wsBuf.fftW === fftW &&
      this.wsBuf.fftH === fftH
    ) {
      return this.wsBuf;
    }

    const total3Vec2Bytes = 3 * fftW * fftH * 8;
    if (
      total3Vec2Bytes > this.maxStorageBufferBindingSize ||
      total3Vec2Bytes > this.maxBufferSize
    ) {
      this.lastFallbackReason = `FFT buffer ${(total3Vec2Bytes / (1024 * 1024)).toFixed(1)} MB exceeds GPU binding limit`;
      return null;
    }

    this.destroyWorkspace();

    const n3Bytes = 3 * width * height * 4;
    const total3F32Bytes = 3 * fftW * fftH * 4;
    const wgPlane = Math.ceil((fftW * fftH) / 256);
    const slotStride = 3 * wgPlane;
    const statsBytes = 5 * slotStride * 8; // 5 vec2<f32> diagnostic slots
    const storageRW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const readback = GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST;

    const mkBuf = (size: number, usage: number) =>
      this.device.createBuffer({ size: Math.max(16, size), usage });

    const log2W = Math.round(Math.log2(fftW));
    const log2H = Math.round(Math.log2(fftH));

    this.wsBuf = {
      width,
      height,
      fftW,
      fftH,
      wgPlane,
      slotStride,
      srcBuf: mkBuf(n3Bytes, storageRW),
      displayedBuf: mkBuf(n3Bytes, storageRW),
      unmodRetBuf: mkBuf(n3Bytes, storageRW),
      compRetBuf: mkBuf(n3Bytes, storageRW),
      kHatBuf: mkBuf(total3Vec2Bytes, storageRW),
      tHatBuf: mkBuf(total3Vec2Bytes, storageRW),
      rhsDataBuf: mkBuf(total3Vec2Bytes, storageRW),
      invDenomBuf: mkBuf(total3F32Bytes, storageRW),
      fftWorkBuf: mkBuf(total3Vec2Bytes, storageRW),
      xCurBuf: mkBuf(total3F32Bytes, storageRW),
      zCurBuf: mkBuf(total3F32Bytes, storageRW),
      uZBuf: mkBuf(total3F32Bytes, storageRW),
      wBuf: mkBuf(total3Vec2Bytes, storageRW),
      uWBuf: mkBuf(total3Vec2Bytes, storageRW),
      xStarBuf: mkBuf(n3Bytes, storageRW),
      statsBuf: mkBuf(statsBytes, storageRW),
      stagingDisplayed: mkBuf(n3Bytes, readback),
      stagingUnmodRet: mkBuf(n3Bytes, readback),
      stagingCompRet: mkBuf(n3Bytes, readback),
      stagingStats: mkBuf(statsBytes, readback),
      fftRowFwdU: this.makeUniform(new Uint32Array([fftW, fftH, 0, 0, log2W, 0, 0, 0])),
      fftColFwdU: this.makeUniform(new Uint32Array([fftW, fftH, 1, 0, log2H, 0, 0, 0])),
      fftRowInvU: this.makeUniform(new Uint32Array([fftW, fftH, 0, 1, log2W, 0, 0, 0])),
      fftColInvU: this.makeUniform(new Uint32Array([fftW, fftH, 1, 1, log2H, 0, 0, 0])),
    };
    return this.wsBuf;
  }

  private makeUniform(data: ArrayBufferView): WgpuBuffer {
    const size = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buf = this.device.createBuffer({
      size,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  private encodeFft2d(
    encoder: WgpuCommandEncoder,
    targetBuf: WgpuBuffer,
    wsBuf: WorkspaceBuffers,
    inverse: boolean,
    channels: 1 | 2 | 3 = 3
  ): void {
    const rowU = inverse ? wsBuf.fftRowInvU : wsBuf.fftRowFwdU;
    const colU = inverse ? wsBuf.fftColInvU : wsBuf.fftColFwdU;

    const bgRow = this.device.createBindGroup({
      layout: this.pipes.fft1d.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: targetBuf } },
        { binding: 1, resource: { buffer: rowU } },
      ],
    });
    const bgCol = this.device.createBindGroup({
      layout: this.pipes.fft1d.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: targetBuf } },
        { binding: 1, resource: { buffer: colU } },
      ],
    });

    const p1 = encoder.beginComputePass();
    p1.setPipeline(this.pipes.fft1d);
    p1.setBindGroup(0, bgRow);
    p1.dispatchWorkgroups(wsBuf.fftH, channels, 1);
    p1.end();

    const p2 = encoder.beginComputePass();
    p2.setPipeline(this.pipes.fft1d);
    p2.setBindGroup(0, bgCol);
    p2.dispatchWorkgroups(wsBuf.fftW, channels, 1);
    p2.end();
  }

  private encodeMinMaxInterior(
    encoder: WgpuCommandEncoder,
    inBuf: WgpuBuffer,
    wsBuf: WorkspaceBuffers,
    pad: number,
    stride: number,
    planeSize: number,
    slotOffset: number,
    temps: WgpuBuffer[],
    channels: 1 | 3 = 3
  ): void {
    const { width, height, wgPlane } = wsBuf;
    const wgInterior = Math.ceil((width * height) / 256);
    const uBuf = this.makeUniform(
      new Uint32Array([width, height, pad, stride, planeSize, slotOffset, wgPlane, 0])
    );
    temps.push(uBuf);
    const bg = this.device.createBindGroup({
      layout: this.pipes.minMaxInterior.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: wsBuf.statsBuf } },
        { binding: 2, resource: { buffer: uBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipes.minMaxInterior);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wgInterior, channels, 1);
    pass.end();
  }

  private encodeAdmmObjReduce(
    encoder: WgpuCommandEncoder,
    wsBuf: WorkspaceBuffers,
    zHatBuf: WgpuBuffer,
    zSpatialBuf: WgpuBuffer,
    useCsf: boolean,
    pixelsPerDegree: number,
    luminanceCdM2: number,
    slotOffset: number,
    temps: WgpuBuffer[]
  ): void {
    const data = new ArrayBuffer(32);
    const u32 = new Uint32Array(data);
    const f32 = new Float32Array(data);
    u32[0] = wsBuf.fftW;
    u32[1] = wsBuf.fftH;
    u32[2] = useCsf ? 1 : 0;
    u32[3] = slotOffset;
    u32[4] = wsBuf.wgPlane;
    u32[5] = 0;
    f32[6] = pixelsPerDegree;
    f32[7] = luminanceCdM2;
    const uBuf = this.makeUniform(new Uint8Array(data));
    temps.push(uBuf);

    const bg = this.device.createBindGroup({
      layout: this.pipes.admmObjReduce.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wsBuf.kHatBuf } },
        { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
        { binding: 2, resource: { buffer: zHatBuf } },
        { binding: 3, resource: { buffer: zSpatialBuf } },
        { binding: 4, resource: { buffer: wsBuf.statsBuf } },
        { binding: 5, resource: { buffer: uBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipes.admmObjReduce);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(wsBuf.wgPlane, 3, 1);
    pass.end();
  }

  private encodeConvolveToPlanar(
    encoder: WgpuCommandEncoder,
    srcPlanarBuf: WgpuBuffer,
    outPlanarBuf: WgpuBuffer,
    wsBuf: WorkspaceBuffers,
    pad: number,
    clampInMax: number,
    clampOutMax: number,
    temps: WgpuBuffer[]
  ): void {
    const { width, height, fftW, fftH } = wsBuf;
    const planeSize = fftW * fftH;
    const total3 = 3 * planeSize;
    const n = width * height;

    // 1. Reflect-pad input into fftWorkBuf
    const padData = new ArrayBuffer(48);
    const padU32 = new Uint32Array(padData);
    const padF32 = new Float32Array(padData);
    padU32[0] = width;
    padU32[1] = height;
    padU32[2] = pad;
    padU32[3] = fftW;
    padU32[4] = fftH;
    padU32[5] = 0;
    padF32[6] = 0.0;
    padF32[7] = 1.0;
    padF32[8] = clampInMax;
    const padU = this.makeUniform(new Uint8Array(padData));
    temps.push(padU);

    const bgPad = this.device.createBindGroup({
      layout: this.pipes.reflectPad.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: srcPlanarBuf } },
        { binding: 1, resource: { buffer: wsBuf.fftWorkBuf } },
        { binding: 2, resource: { buffer: wsBuf.xCurBuf } },
        { binding: 3, resource: { buffer: padU } },
      ],
    });
    const pPad = encoder.beginComputePass();
    pPad.setPipeline(this.pipes.reflectPad);
    pPad.setBindGroup(0, bgPad);
    pPad.dispatchWorkgroups(Math.ceil(planeSize / 256), 3, 1);
    pPad.end();

    // 2. Forward 2D FFT
    this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false);

    // 3. Multiply by K_hat
    const mulData = new ArrayBuffer(32);
    new Uint32Array(mulData).set([fftW, fftH, 0, 0]);
    const mulU = this.makeUniform(new Uint8Array(mulData));
    temps.push(mulU);
    const bgMul = this.device.createBindGroup({
      layout: this.pipes.complexMul.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
        { binding: 1, resource: { buffer: wsBuf.kHatBuf } },
        { binding: 2, resource: { buffer: mulU } },
      ],
    });
    const pMul = encoder.beginComputePass();
    pMul.setPipeline(this.pipes.complexMul);
    pMul.setBindGroup(0, bgMul);
    pMul.dispatchWorkgroups(Math.ceil(total3 / 256), 1, 1);
    pMul.end();

    // 4. Inverse 2D FFT
    this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, true);

    // 5. Crop to planar [0, clampOutMax]
    const cropData = new ArrayBuffer(48);
    const cU32 = new Uint32Array(cropData);
    const cF32 = new Float32Array(cropData);
    cU32[0] = width;
    cU32[1] = height;
    cU32[2] = pad;
    cU32[3] = fftW;
    cU32[4] = fftH;
    cU32[5] = 0;
    cF32[6] = 0;
    cF32[7] = 1;
    cF32[8] = 1;
    cF32[9] = clampOutMax;
    cU32[10] = 0; // saveRaw = 0
    cU32[11] = 0;
    const cropU = this.makeUniform(new Uint8Array(cropData));
    temps.push(cropU);

    const bgCrop = this.device.createBindGroup({
      layout: this.pipes.cropPlanar.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
        { binding: 1, resource: { buffer: srcPlanarBuf } },
        { binding: 2, resource: { buffer: outPlanarBuf } },
        { binding: 3, resource: { buffer: cropU } },
        { binding: 4, resource: { buffer: wsBuf.xStarBuf } },
      ],
    });
    const pCrop = encoder.beginComputePass();
    pCrop.setPipeline(this.pipes.cropPlanar);
    pCrop.setBindGroup(0, bgCrop);
    pCrop.dispatchWorkgroups(Math.ceil(n / 256), 3, 1);
    pCrop.end();
  }

  /**
   * Run full optical pre-compensation + identical-PSF retinal simulation on WebGPU
   * using strict bounded latest-wins scheduling.
   * Returns null if this algorithm/size/device should fall back to the CPU worker.
   * Rejects with `SupersededRequestError` if displaced by a newer preview request while queued.
   */
  public processSingle(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    renderScale: number;
    maxDisplayRadiance: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
    /** 'reading' skips the Lab-only fidelity metrics (default 'full'). */
    detail?: PreviewDetail;
  }): Promise<SingleProcessResponse | null> {
    if (!WEBGPU_SUPPORTED_ALGORITHMS.has(args.algorithmId)) {
      this.lastFallbackReason = `Algorithm "${args.algorithmId}" runs on CPU worker`;
      return Promise.resolve(null);
    }
    if (this.isLost) {
      this.lastFallbackReason = 'WebGPU device lost (fell back to CPU worker)';
      return Promise.resolve(null);
    }

    return this.workQueue.enqueue(() => this.executeSingle(args));
  }

  private async executeSingle(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    renderScale: number;
    maxDisplayRadiance: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
    /** 'reading' skips the Lab-only fidelity metrics (default 'full'). */
    detail?: PreviewDetail;
  }): Promise<SingleProcessResponse | null> {
    if (this.isLost) return null;

    const temps: WgpuBuffer[] = [];
    let mainScopeActive = false;
    let mainScopePopped = false;
    try {
      const t0 = performance.now();
      const { width, height, renderScale, config, algorithmId, params } = args;
      const scale = Math.max(1.0, renderScale);
      const maxVal = Math.max(1.0, args.maxDisplayRadiance);
      const previewConfig: OpticalConfig =
        scale > 1 ? { ...config, displayPpi: config.displayPpi * scale } : config;
      const previewMaxKernel = scale > 1 ? Math.min(129, Math.round(65 * scale) | 1) : 65;

      // Reuse cached PSFs across strength/algorithm/polarity/HDR drags
      const psfKey = `${computeOpticalFingerprint(config)}|${scale}`;
      let previewPsf: PsfResult;
      let cssPsf: PsfResult;
      if (this.cachedPsfKey === psfKey && this.cachedPreviewPsf && this.cachedCssPsf) {
        previewPsf = this.cachedPreviewPsf;
        cssPsf = this.cachedCssPsf;
      } else {
        previewPsf = generatePsf(previewConfig, { maxKernelSize: previewMaxKernel });
        cssPsf = scale > 1 ? generatePsf(config, { maxKernelSize: 65 }) : previewPsf;
        this.cachedPsfKey = psfKey;
        this.cachedPreviewPsf = previewPsf;
        this.cachedCssPsf = cssPsf;
      }

      // Legibility ADMM pads for the largest ensemble PSF exactly like legibilityAdmm.ts (reflect padding
      // is exact for any pad >= half-kernel, so retinal simulation is unaffected by the wider pad).
      const legEnsemble =
        algorithmId === 'clearsight-legibility' && params.strength > 1e-4
          ? this.legibilityEnsemble(psfKey, previewConfig, previewMaxKernel, previewPsf, 'clearsight-legibility')
          : null;
      const padKernel = legEnsemble
        ? Math.max(previewPsf.size, ...legEnsemble.map((m) => m.psf.size))
        : previewPsf.size;
      const ws = createPaddedWorkspace(width, height, padKernel);
      if (ws.fftW > 1024 || ws.fftH > 1024) {
        this.lastFallbackReason = `Padded FFT ${ws.fftW}×${ws.fftH} exceeds 1024 shared-memory FFT limit`;
        return null;
      }

      const wsBuf = this.ensureWorkspace(width, height, ws.fftW, ws.fftH);
      if (!wsBuf) return null;
      const tSetup = performance.now();

      mainScopeActive = pushAllGpuErrorScopes(this.device);
      const popMainScope = async (): Promise<string | null> => {
        if (mainScopePopped) return null;
        mainScopePopped = true;
        return popAllGpuErrorScopes(this.device, mainScopeActive);
      };

      const n = width * height;
      const planeSize = ws.fftW * ws.fftH;
      const total3 = 3 * planeSize;
      const wgPlane = wsBuf.wgPlane;
      const wgTotal3 = Math.ceil(total3 / 256);
      const wgInterior = Math.ceil(n / 256);
      const slotStride = wsBuf.slotStride;

      // Upload linear source RGB (3 contiguous planes)
      const linearSrc = rgbaToLinearRgb(args.rgba, width, height);
      const srcFlat = new Float32Array(3 * n);
      srcFlat.set(linearSrc.r, 0);
      srcFlat.set(linearSrc.g, n);
      srcFlat.set(linearSrc.b, 2 * n);
      this.device.queue.writeBuffer(wsBuf.srcBuf, 0, srcFlat);

      // Upload 3-channel PSF kernels
      const kSize = previewPsf.size;
      const kTotal = kSize * kSize;
      const psfFlat = new Float32Array(3 * kTotal);
      psfFlat.set(previewPsf.channels[0], 0);
      psfFlat.set(previewPsf.channels[1], kTotal);
      psfFlat.set(previewPsf.channels[2], 2 * kTotal);
      const psfGpuBuf = this.device.createBuffer({
        size: Math.max(16, psfFlat.byteLength),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(psfGpuBuf, 0, psfFlat);
      temps.push(psfGpuBuf);

      const encoder = this.device.createCommandEncoder();

      // 1. Build zero-phase-centered PSF OTF (kHatBuf) on GPU
      encoder.clearBuffer(wsBuf.kHatBuf);
      const psfU = this.makeUniform(new Uint32Array([ws.fftW, ws.fftH, kSize, 0]));
      temps.push(psfU);
      const bgPsf = this.device.createBindGroup({
        layout: this.pipes.psfScatter.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: psfGpuBuf } },
          { binding: 1, resource: { buffer: wsBuf.kHatBuf } },
          { binding: 2, resource: { buffer: psfU } },
        ],
      });
      const pPsf = encoder.beginComputePass();
      pPsf.setPipeline(this.pipes.psfScatter);
      pPsf.setBindGroup(0, bgPsf);
      pPsf.dispatchWorkgroups(Math.ceil(kTotal / 256), 3, 1);
      pPsf.end();
      this.encodeFft2d(encoder, wsBuf.kHatBuf, wsBuf, false);

      let iterationsUsed = 1;
      const strength = Math.max(0, Math.min(1.0, params.strength));
      let hasPreClipStats = false;
      let hasAdmmStats = false;
      let admmHasPostProc = false;
      let admmLambdas: [number, number, number] = [0, 0, 0];
      // Number of channel slots holding valid min/max stats (1 for single-plane Legibility solves)
      let statChannels = 3;
      let hasLegResidual = false;

      // 2. Run selected algorithm on GPU -> wsBuf.displayedBuf
      if (algorithmId === 'unmodified' || strength <= 1e-4) {
        encoder.copyBufferToBuffer(wsBuf.srcBuf, 0, wsBuf.displayedBuf, 0, 3 * n * 4);
        iterationsUsed = 0;
      } else if (algorithmId === 'csf-perceptual-admm' || algorithmId === 'bounded-tv-admm') {
        const useCsf = algorithmId === 'csf-perceptual-admm';
        const head = Math.max(0, Math.min(0.28, params.contrastHeadroom * strength));
        const cLow = head * 0.65;
        const topReserve = Math.max(0, head - (maxVal - 1.0));
        const cSpan = Math.max(0.05, 1.0 - topReserve - cLow);

        const effStrength = Math.max(0.05, strength);
        const baseLambdaR1x = Math.max(
          1e-4,
          params.tvWeight * (useCsf ? 1.05 : 1.0) * (1.5 - 0.8 * effStrength)
        );
        const baseLambdaG1x = Math.max(1e-4, params.tvWeight * (1.5 - 0.8 * effStrength));
        const baseLambdaB1x = Math.max(
          1e-4,
          params.tvWeight * (useCsf ? 1.35 : 1.0) * (1.5 - 0.8 * effStrength)
        );
        // Physical-scale invariance matching boundedAdmm.ts
        const lambdaR = baseLambdaR1x * scale;
        const lambdaG = baseLambdaG1x * scale;
        const lambdaB = baseLambdaB1x * scale;
        admmLambdas = [lambdaR, lambdaG, lambdaB];

        const rhoZ = 0.08 + 0.35 * (1 - effStrength);
        const rhoWR = Math.max(0.04, baseLambdaR1x * 14 * scale * scale);
        const rhoWG = Math.max(0.04, baseLambdaG1x * 14 * scale * scale);
        const rhoWB = Math.max(0.04, baseLambdaB1x * 14 * scale * scale);

        // Reflect-pad targetSmall into tHatBuf & zCurBuf
        const padData = new ArrayBuffer(48);
        const padU32 = new Uint32Array(padData);
        const padF32 = new Float32Array(padData);
        padU32[0] = width;
        padU32[1] = height;
        padU32[2] = ws.pad;
        padU32[3] = ws.fftW;
        padU32[4] = ws.fftH;
        padU32[5] = 1; // also initialize zCurBuf = targetPad
        padF32[6] = cLow;
        padF32[7] = cSpan;
        padF32[8] = 1.0;
        const padU = this.makeUniform(new Uint8Array(padData));
        temps.push(padU);

        const bgTarget = this.device.createBindGroup({
          layout: this.pipes.reflectPad.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.srcBuf } },
            { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
            { binding: 2, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 3, resource: { buffer: padU } },
          ],
        });
        const pTarget = encoder.beginComputePass();
        pTarget.setPipeline(this.pipes.reflectPad);
        pTarget.setBindGroup(0, bgTarget);
        pTarget.dispatchWorkgroups(wgPlane, 3, 1);
        pTarget.end();

        this.encodeFft2d(encoder, wsBuf.tHatBuf, wsBuf, false);

        // Slot 1: initial objective F(R * target) where zHat = tHatBuf, zSpatial = zCurBuf
        this.encodeAdmmObjReduce(
          encoder,
          wsBuf,
          wsBuf.tHatBuf,
          wsBuf.zCurBuf,
          useCsf,
          previewPsf.residual.pixelsPerDegree,
          previewConfig.displayLuminanceCdM2,
          1 * slotStride,
          temps
        );

        // Precompute spectral rhsData & invDenom
        const specData = new ArrayBuffer(48);
        const sU32 = new Uint32Array(specData);
        const sF32 = new Float32Array(specData);
        sU32[0] = ws.fftW;
        sU32[1] = ws.fftH;
        sU32[2] = useCsf ? 1 : 0;
        sF32[4] = previewPsf.residual.pixelsPerDegree;
        sF32[5] = previewConfig.displayLuminanceCdM2;
        sF32[6] = rhoZ;
        sF32[7] = rhoWR;
        sF32[8] = rhoWG;
        sF32[9] = rhoWB;
        const specU = this.makeUniform(new Uint8Array(specData));
        temps.push(specU);

        const bgSpec = this.device.createBindGroup({
          layout: this.pipes.admmPrecompute.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.kHatBuf } },
            { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
            { binding: 2, resource: { buffer: wsBuf.rhsDataBuf } },
            { binding: 3, resource: { buffer: wsBuf.invDenomBuf } },
            { binding: 4, resource: { buffer: specU } },
          ],
        });
        const pSpec = encoder.beginComputePass();
        pSpec.setPipeline(this.pipes.admmPrecompute);
        pSpec.setBindGroup(0, bgSpec);
        pSpec.dispatchWorkgroups(wgPlane, 3, 1);
        pSpec.end();

        // Zero dual & auxiliary variables
        encoder.clearBuffer(wsBuf.uZBuf);
        encoder.clearBuffer(wsBuf.wBuf);
        encoder.clearBuffer(wsBuf.uWBuf);

        // Prepare reusable uniforms & bind groups for ADMM loop
        const rhsData = new ArrayBuffer(32);
        new Uint32Array(rhsData).set([ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(rhsData, 16).set([rhoZ, rhoWR, rhoWG, rhoWB]);
        const rhsU = this.makeUniform(new Uint8Array(rhsData));
        const cntU = this.makeUniform(new Uint32Array([total3, 0, 0, 0]));
        const projData = new ArrayBuffer(32);
        new Uint32Array(projData).set([width, height, ws.pad, ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(projData)[7] = maxVal;
        const projU = this.makeUniform(new Uint8Array(projData));
        const scatU = this.makeUniform(
          new Uint32Array([width, height, ws.pad, ws.fftW, ws.fftH, 0, 0, 0])
        );
        const wData = new ArrayBuffer(32);
        new Uint32Array(wData).set([ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(wData, 16).set([lambdaR / rhoWR, lambdaG / rhoWG, lambdaB / rhoWB, 0]);
        const wU = this.makeUniform(new Uint8Array(wData));
        temps.push(rhsU, cntU, projU, scatU, wU);

        const bgBuildRhs = this.device.createBindGroup({
          layout: this.pipes.admmBuildRhs.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.uZBuf } },
            { binding: 2, resource: { buffer: wsBuf.wBuf } },
            { binding: 3, resource: { buffer: wsBuf.uWBuf } },
            { binding: 4, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 5, resource: { buffer: rhsU } },
          ],
        });
        const bgSolve = this.device.createBindGroup({
          layout: this.pipes.admmSpectralSolve.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.rhsDataBuf } },
            { binding: 2, resource: { buffer: wsBuf.invDenomBuf } },
            { binding: 3, resource: { buffer: cntU } },
          ],
        });
        const bgProj = this.device.createBindGroup({
          layout: this.pipes.admmProjectInterior.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.uZBuf } },
            { binding: 2, resource: { buffer: wsBuf.xStarBuf } },
            { binding: 3, resource: { buffer: projU } },
          ],
        });
        const bgScat = this.device.createBindGroup({
          layout: this.pipes.admmScatterZ.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.xStarBuf } },
            { binding: 2, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 3, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 4, resource: { buffer: wsBuf.uZBuf } },
            { binding: 5, resource: { buffer: scatU } },
          ],
        });
        const bgW = this.device.createBindGroup({
          layout: this.pipes.admmUpdateW.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.wBuf } },
            { binding: 2, resource: { buffer: wsBuf.uWBuf } },
            { binding: 3, resource: { buffer: wU } },
          ],
        });

        iterationsUsed = Math.max(3, Math.min(80, Math.round(params.admmIterations)));

        for (let iter = 0; iter < iterationsUsed; iter++) {
          const isLast = iter === iterationsUsed - 1;

          const pRhs = encoder.beginComputePass();
          pRhs.setPipeline(this.pipes.admmBuildRhs);
          pRhs.setBindGroup(0, bgBuildRhs);
          pRhs.dispatchWorkgroups(wgPlane, 3, 1);
          pRhs.end();

          this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false);

          const pSol = encoder.beginComputePass();
          pSol.setPipeline(this.pipes.admmSpectralSolve);
          pSol.setBindGroup(0, bgSolve);
          pSol.dispatchWorkgroups(wgTotal3, 1, 1);
          pSol.end();

          this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, true);

          // On the final iteration, invDenomBuf is no longer needed; repurpose it to save
          // sPrev = rhoZ * Z^{k-1} + rhoW * div(W^{k-1}) before Z and W are overwritten.
          if (isLast) {
            const bgSave = this.device.createBindGroup({
              layout: this.pipes.admmSaveSPrev.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: wsBuf.zCurBuf } },
                { binding: 1, resource: { buffer: wsBuf.wBuf } },
                { binding: 2, resource: { buffer: wsBuf.invDenomBuf } },
                { binding: 3, resource: { buffer: rhsU } },
              ],
            });
            const pSave = encoder.beginComputePass();
            pSave.setPipeline(this.pipes.admmSaveSPrev);
            pSave.setBindGroup(0, bgSave);
            pSave.dispatchWorkgroups(wgPlane, 3, 1);
            pSave.end();
          }

          const pPrj = encoder.beginComputePass();
          pPrj.setPipeline(this.pipes.admmProjectInterior);
          pPrj.setBindGroup(0, bgProj);
          pPrj.dispatchWorkgroups(wgInterior, 3, 1);
          pPrj.end();

          const pSct = encoder.beginComputePass();
          pSct.setPipeline(this.pipes.admmScatterZ);
          pSct.setBindGroup(0, bgScat);
          pSct.dispatchWorkgroups(wgPlane, 3, 1);
          pSct.end();

          // Slot 0: capture true unconstrained pre-clip min/max from iter 0 interior xCur
          if (iter === 0) {
            this.encodeMinMaxInterior(
              encoder,
              wsBuf.xCurBuf,
              wsBuf,
              ws.pad,
              ws.fftW,
              planeSize,
              0,
              temps
            );
            hasPreClipStats = true;
          }

          const pW = encoder.beginComputePass();
          pW.setPipeline(this.pipes.admmUpdateW);
          pW.setBindGroup(0, bgW);
          pW.dispatchWorkgroups(wgPlane, 3, 1);
          pW.end();

          // Slot 4: complete 2-block primal & dual residual squared norms on final iteration
          if (isLast) {
            const resData = new ArrayBuffer(32);
            new Uint32Array(resData).set([ws.fftW, ws.fftH, 4 * slotStride, wgPlane]);
            new Float32Array(resData, 16).set([rhoZ, rhoWR, rhoWG, rhoWB]);
            const resU = this.makeUniform(new Uint8Array(resData));
            temps.push(resU);
            const bgRes = this.device.createBindGroup({
              layout: this.pipes.admmResidualReduce.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: wsBuf.xCurBuf } },
                { binding: 1, resource: { buffer: wsBuf.zCurBuf } },
                { binding: 2, resource: { buffer: wsBuf.wBuf } },
                { binding: 3, resource: { buffer: wsBuf.invDenomBuf } },
                { binding: 4, resource: { buffer: wsBuf.statsBuf } },
                { binding: 5, resource: { buffer: resU } },
              ],
            });
            const pRes = encoder.beginComputePass();
            pRes.setPipeline(this.pipes.admmResidualReduce);
            pRes.setBindGroup(0, bgRes);
            pRes.dispatchWorkgroups(wgPlane, 3, 1);
            pRes.end();
          }
        }

        // Slot 2: solver-final objective F(Z^K)
        const bgR2C = this.device.createBindGroup({
          layout: this.pipes.realToComplex.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 2, resource: { buffer: cntU } },
          ],
        });
        const pR2C = encoder.beginComputePass();
        pR2C.setPipeline(this.pipes.realToComplex);
        pR2C.setBindGroup(0, bgR2C);
        pR2C.dispatchWorkgroups(wgTotal3, 1, 1);
        pR2C.end();
        this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false);
        this.encodeAdmmObjReduce(
          encoder,
          wsBuf,
          wsBuf.fftWorkBuf,
          wsBuf.zCurBuf,
          useCsf,
          previewPsf.residual.pixelsPerDegree,
          previewConfig.displayLuminanceCdM2,
          2 * slotStride,
          temps
        );

        // Finalize (crop + strength<0.2 ramp + CSF achromatic chroma damping)
        const finData = new ArrayBuffer(32);
        const fU32 = new Uint32Array(finData);
        const fF32 = new Float32Array(finData);
        fU32[0] = width;
        fU32[1] = height;
        fU32[2] = ws.pad;
        fU32[3] = ws.fftW;
        fU32[4] = ws.fftH;
        fU32[5] = useCsf ? 1 : 0;
        fF32[6] = strength < 0.2 ? strength / 0.2 : 1.0;
        fF32[7] = maxVal;
        const finU = this.makeUniform(new Uint8Array(finData));
        temps.push(finU);

        const bgFin = this.device.createBindGroup({
          layout: this.pipes.admmFinalize.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.srcBuf } },
            { binding: 1, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 2, resource: { buffer: wsBuf.displayedBuf } },
            { binding: 3, resource: { buffer: finU } },
          ],
        });
        const pFin = encoder.beginComputePass();
        pFin.setPipeline(this.pipes.admmFinalize);
        pFin.setBindGroup(0, bgFin);
        pFin.dispatchWorkgroups(wgInterior, 1, 1);
        pFin.end();

        // Slot 3: post-processed final objective F(R * displayed) when chroma damping / low-strength blend ran
        admmHasPostProc = useCsf || strength < 0.2;
        if (admmHasPostProc) {
          const padFinData = new ArrayBuffer(48);
          const pfU32 = new Uint32Array(padFinData);
          const pfF32 = new Float32Array(padFinData);
          pfU32[0] = width;
          pfU32[1] = height;
          pfU32[2] = ws.pad;
          pfU32[3] = ws.fftW;
          pfU32[4] = ws.fftH;
          pfU32[5] = 1; // write real spatial copy to xCurBuf
          pfF32[6] = 0.0;
          pfF32[7] = 1.0;
          pfF32[8] = maxVal;
          const padFinU = this.makeUniform(new Uint8Array(padFinData));
          temps.push(padFinU);
          const bgPadFin = this.device.createBindGroup({
            layout: this.pipes.reflectPad.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: wsBuf.displayedBuf } },
              { binding: 1, resource: { buffer: wsBuf.fftWorkBuf } },
              { binding: 2, resource: { buffer: wsBuf.xCurBuf } },
              { binding: 3, resource: { buffer: padFinU } },
            ],
          });
          const pPadFin = encoder.beginComputePass();
          pPadFin.setPipeline(this.pipes.reflectPad);
          pPadFin.setBindGroup(0, bgPadFin);
          pPadFin.dispatchWorkgroups(wgPlane, 3, 1);
          pPadFin.end();
          this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false);
          this.encodeAdmmObjReduce(
            encoder,
            wsBuf,
            wsBuf.fftWorkBuf,
            wsBuf.xCurBuf,
            useCsf,
            previewPsf.residual.pixelsPerDegree,
            previewConfig.displayLuminanceCdM2,
            3 * slotStride,
            temps
          );
        }
        hasAdmmStats = true;
      } else if (algorithmId === 'clearsight-legibility' && legEnsemble) {
        // ClearSight Legibility: single luminance-plane bounded ADMM over the +/-0.125 D ensemble.
        // Exact GPU port of runLegibilityAdmm() as dispatched by runClearSightLegibility().
        const alpha = legibilityTargetContrast(strength);
        const lo = LEGIBILITY_LOWER_HEADROOM_FRACTION * (1 - alpha);
        const blend = strength < 0.2 ? strength / 0.2 : 1;
        const tvBase = LEGIBILITY_TV_WEIGHT;
        const lambdaTv = tvBase * alpha * scale;
        const rhoZ = 0.08;
        const rhoW = Math.max(0.02, tvBase * 14 * scale * scale);
        statChannels = 1;

        // Luminance source plane (same f64 -> f32 rounding as the CPU reference)
        const srcY = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          srcY[i] = 0.2126 * linearSrc.r[i] + 0.7152 * linearSrc.g[i] + 0.0722 * linearSrc.b[i];
        }
        const srcYBuf = this.device.createBuffer({
          size: Math.max(16, srcY.byteLength),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(srcYBuf, 0, srcY);
        temps.push(srcYBuf);

        // Polarity-aware target (GPU port of legibilityBackgroundLift): pad Y into tHatBuf, Gaussian
        // low-pass in the Fourier domain, then write Y' = Y + lift / alpha so the reflect-pad pass below
        // still computes T = lo + alpha * Y' = lo + lift + alpha * Y. srcYBuf stays the true luminance
        // for the strength blend and chroma in the finalise pass.
        const liftAmp = legibilityDarkLiftAmplitude(alpha, LEGIBILITY_DARK_BACKGROUND_LIFT);
        let targetSrcBuf = srcYBuf;
        if (liftAmp > 0) {
          const bgPadData = new ArrayBuffer(48);
          new Uint32Array(bgPadData).set([width, height, ws.pad, ws.fftW, ws.fftH, 0]);
          new Float32Array(bgPadData, 24).set([0, 1, 3.0e38]);
          const bgPadU = this.makeUniform(new Uint8Array(bgPadData));
          const gaussData = new ArrayBuffer(16);
          new Uint32Array(gaussData).set([ws.fftW, ws.fftH]);
          new Float32Array(gaussData, 8).set([LEGIBILITY_BACKGROUND_SIGMA_PX * Math.max(1, scale), 0]);
          const gaussU = this.makeUniform(new Uint8Array(gaussData));
          const liftData = new ArrayBuffer(32);
          new Uint32Array(liftData).set([width, height, ws.pad, ws.fftW]);
          new Float32Array(liftData, 16).set([liftAmp, alpha, LEGIBILITY_BACKGROUND_EDGE_LO, LEGIBILITY_BACKGROUND_EDGE_HI]);
          const liftU = this.makeUniform(new Uint8Array(liftData));
          targetSrcBuf = this.device.createBuffer({ size: Math.max(16, n * 4), usage: GPUBufferUsage.STORAGE });
          temps.push(bgPadU, gaussU, liftU, targetSrcBuf);

          const pBgPad = encoder.beginComputePass();
          pBgPad.setPipeline(this.pipes.reflectPad);
          pBgPad.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: this.pipes.reflectPad.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: srcYBuf } },
                { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
                { binding: 2, resource: { buffer: wsBuf.zCurBuf } },
                { binding: 3, resource: { buffer: bgPadU } },
              ],
            })
          );
          pBgPad.dispatchWorkgroups(wgPlane, 1, 1);
          pBgPad.end();
          this.encodeFft2d(encoder, wsBuf.tHatBuf, wsBuf, false, 1);
          const pGauss = encoder.beginComputePass();
          pGauss.setPipeline(this.pipes.legBgGauss);
          pGauss.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: this.pipes.legBgGauss.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: wsBuf.tHatBuf } },
                { binding: 1, resource: { buffer: gaussU } },
              ],
            })
          );
          pGauss.dispatchWorkgroups(wgPlane, 1, 1);
          pGauss.end();
          this.encodeFft2d(encoder, wsBuf.tHatBuf, wsBuf, true, 1);
          const pLift = encoder.beginComputePass();
          pLift.setPipeline(this.pipes.legBgLift);
          pLift.setBindGroup(
            0,
            this.device.createBindGroup({
              layout: this.pipes.legBgLift.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: wsBuf.tHatBuf } },
                { binding: 1, resource: { buffer: srcYBuf } },
                { binding: 2, resource: { buffer: targetSrcBuf } },
                { binding: 3, resource: { buffer: liftU } },
              ],
            })
          );
          pLift.dispatchWorkgroups(Math.ceil(n / 256), 1, 1);
          pLift.end();
        }

        // Target T = lo + alpha * Y', reflect-padded into tHatBuf (complex) and zCurBuf (real) channel 0.
        // Y' = Y + lift / alpha exceeds 1 on light text over a lifted dark background, so the pass must not
        // clamp it (the CPU reference never clamps the target); Y itself is already inside [0, maxVal].
        const padData = new ArrayBuffer(48);
        new Uint32Array(padData).set([width, height, ws.pad, ws.fftW, ws.fftH, 1]);
        new Float32Array(padData, 24).set([lo, alpha, liftAmp > 0 ? 3.0e38 : maxVal]);
        const padU = this.makeUniform(new Uint8Array(padData));
        temps.push(padU);
        const bgTarget = this.device.createBindGroup({
          layout: this.pipes.reflectPad.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: targetSrcBuf } },
            { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
            { binding: 2, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 3, resource: { buffer: padU } },
          ],
        });
        const pTarget = encoder.beginComputePass();
        pTarget.setPipeline(this.pipes.reflectPad);
        pTarget.setBindGroup(0, bgTarget);
        pTarget.dispatchWorkgroups(wgPlane, 1, 1);
        pTarget.end();
        this.encodeFft2d(encoder, wsBuf.tHatBuf, wsBuf, false, 1);

        // Ensemble luminance OTFs -> fftWorkBuf channel slots 0..2 (members centre-embedded at a common size)
        const members = legEnsemble.slice(0, 3);
        const ekSize = Math.max(...members.map((m) => m.psf.size));
        const ekTotal = ekSize * ekSize;
        const ensFlat = new Float32Array(3 * ekTotal);
        const weights = [0, 0, 0];
        let wSum = 0;
        for (const m of members) wSum += Math.max(0, m.weight);
        members.forEach((m, mi) => {
          weights[mi] = Math.max(0, m.weight) / Math.max(1e-12, wSum);
          const off = (ekSize - m.psf.size) >> 1;
          for (let ky = 0; ky < m.psf.size; ky++) {
            for (let kx = 0; kx < m.psf.size; kx++) {
              ensFlat[mi * ekTotal + (ky + off) * ekSize + (kx + off)] =
                m.psf.luminancePsf[ky * m.psf.size + kx];
            }
          }
        });
        const ensPsfBuf = this.device.createBuffer({
          size: Math.max(16, ensFlat.byteLength),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(ensPsfBuf, 0, ensFlat);
        temps.push(ensPsfBuf);
        encoder.clearBuffer(wsBuf.fftWorkBuf);
        const ensU = this.makeUniform(new Uint32Array([ws.fftW, ws.fftH, ekSize, 0]));
        temps.push(ensU);
        const bgEns = this.device.createBindGroup({
          layout: this.pipes.psfScatter.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: ensPsfBuf } },
            { binding: 1, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 2, resource: { buffer: ensU } },
          ],
        });
        const pEns = encoder.beginComputePass();
        pEns.setPipeline(this.pipes.psfScatter);
        pEns.setBindGroup(0, bgEns);
        pEns.dispatchWorkgroups(Math.ceil(ekTotal / 256), 3, 1);
        pEns.end();
        this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false, 3);

        // Ensemble spectral precompute -> rhsDataBuf / invDenomBuf channel 0
        const lsData = new ArrayBuffer(48);
        new Uint32Array(lsData).set([ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(lsData, 16).set([
          previewPsf.residual.pixelsPerDegree,
          previewConfig.displayLuminanceCdM2,
          rhoZ,
          rhoW,
          weights[0],
          weights[1],
          weights[2],
          0.12,
        ]);
        const lsU = this.makeUniform(new Uint8Array(lsData));
        temps.push(lsU);
        const bgLs = this.device.createBindGroup({
          layout: this.pipes.legPrecompute.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.tHatBuf } },
            { binding: 2, resource: { buffer: wsBuf.rhsDataBuf } },
            { binding: 3, resource: { buffer: wsBuf.invDenomBuf } },
            { binding: 4, resource: { buffer: lsU } },
          ],
        });
        const pLs = encoder.beginComputePass();
        pLs.setPipeline(this.pipes.legPrecompute);
        pLs.setBindGroup(0, bgLs);
        pLs.dispatchWorkgroups(wgPlane, 1, 1);
        pLs.end();

        encoder.clearBuffer(wsBuf.uZBuf);
        encoder.clearBuffer(wsBuf.wBuf);
        encoder.clearBuffer(wsBuf.uWBuf);

        // Reusable single-channel ADMM uniforms (all per-channel rho/threshold slots set equal)
        const rhsData = new ArrayBuffer(32);
        new Uint32Array(rhsData).set([ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(rhsData, 16).set([rhoZ, rhoW, rhoW, rhoW]);
        const rhsU = this.makeUniform(new Uint8Array(rhsData));
        const cntU = this.makeUniform(new Uint32Array([planeSize, 0, 0, 0]));
        const projData = new ArrayBuffer(32);
        new Uint32Array(projData).set([width, height, ws.pad, ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(projData)[7] = maxVal;
        const projU = this.makeUniform(new Uint8Array(projData));
        const scatU = this.makeUniform(
          new Uint32Array([width, height, ws.pad, ws.fftW, ws.fftH, 0, 0, 0])
        );
        const tvThresh = lambdaTv / rhoW;
        const wData = new ArrayBuffer(32);
        new Uint32Array(wData).set([ws.fftW, ws.fftH, 0, 0]);
        new Float32Array(wData, 16).set([tvThresh, tvThresh, tvThresh, 0]);
        const wU = this.makeUniform(new Uint8Array(wData));
        temps.push(rhsU, cntU, projU, scatU, wU);

        const bgBuildRhs = this.device.createBindGroup({
          layout: this.pipes.admmBuildRhs.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.uZBuf } },
            { binding: 2, resource: { buffer: wsBuf.wBuf } },
            { binding: 3, resource: { buffer: wsBuf.uWBuf } },
            { binding: 4, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 5, resource: { buffer: rhsU } },
          ],
        });
        const bgSolve = this.device.createBindGroup({
          layout: this.pipes.admmSpectralSolve.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.rhsDataBuf } },
            { binding: 2, resource: { buffer: wsBuf.invDenomBuf } },
            { binding: 3, resource: { buffer: cntU } },
          ],
        });
        const bgProj = this.device.createBindGroup({
          layout: this.pipes.admmProjectInterior.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.uZBuf } },
            { binding: 2, resource: { buffer: wsBuf.xStarBuf } },
            { binding: 3, resource: { buffer: projU } },
          ],
        });
        const bgScat = this.device.createBindGroup({
          layout: this.pipes.admmScatterZ.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.xStarBuf } },
            { binding: 2, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 3, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 4, resource: { buffer: wsBuf.uZBuf } },
            { binding: 5, resource: { buffer: scatU } },
          ],
        });
        const bgW = this.device.createBindGroup({
          layout: this.pipes.admmUpdateW.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.wBuf } },
            { binding: 2, resource: { buffer: wsBuf.uWBuf } },
            { binding: 3, resource: { buffer: wU } },
          ],
        });

        iterationsUsed = LEGIBILITY_ADMM_ITERATIONS;
        const wgPlane1 = Math.ceil(planeSize / 256);
        for (let iter = 0; iter < iterationsUsed; iter++) {
          const pRhs = encoder.beginComputePass();
          pRhs.setPipeline(this.pipes.admmBuildRhs);
          pRhs.setBindGroup(0, bgBuildRhs);
          pRhs.dispatchWorkgroups(wgPlane, 1, 1);
          pRhs.end();

          this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false, 1);

          const pSol = encoder.beginComputePass();
          pSol.setPipeline(this.pipes.admmSpectralSolve);
          pSol.setBindGroup(0, bgSolve);
          pSol.dispatchWorkgroups(wgPlane1, 1, 1);
          pSol.end();

          this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, true, 1);

          const pPrj = encoder.beginComputePass();
          pPrj.setPipeline(this.pipes.admmProjectInterior);
          pPrj.setBindGroup(0, bgProj);
          pPrj.dispatchWorkgroups(wgInterior, 1, 1);
          pPrj.end();

          const pSct = encoder.beginComputePass();
          pSct.setPipeline(this.pipes.admmScatterZ);
          pSct.setBindGroup(0, bgScat);
          pSct.dispatchWorkgroups(wgPlane, 1, 1);
          pSct.end();

          // Slot 0: unconstrained pre-clip range of the first X-update (interior), as the CPU reference
          if (iter === 0) {
            this.encodeMinMaxInterior(encoder, wsBuf.xCurBuf, wsBuf, ws.pad, ws.fftW, planeSize, 0, temps, 1);
            hasPreClipStats = true;
          }

          const pW = encoder.beginComputePass();
          pW.setPipeline(this.pipes.admmUpdateW);
          pW.setBindGroup(0, bgW);
          pW.dispatchWorkgroups(wgPlane, 1, 1);
          pW.end();
        }

        // Slot 4 (channel 0): final primal residual ||X - Z||^2 + ||DX - W||^2 (dual term unused here)
        const resData = new ArrayBuffer(32);
        new Uint32Array(resData).set([ws.fftW, ws.fftH, 4 * slotStride, wgPlane]);
        new Float32Array(resData, 16).set([rhoZ, rhoW, rhoW, rhoW]);
        const resU = this.makeUniform(new Uint8Array(resData));
        temps.push(resU);
        const bgRes = this.device.createBindGroup({
          layout: this.pipes.admmResidualReduce.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 1, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 2, resource: { buffer: wsBuf.wBuf } },
            { binding: 3, resource: { buffer: wsBuf.invDenomBuf } },
            { binding: 4, resource: { buffer: wsBuf.statsBuf } },
            { binding: 5, resource: { buffer: resU } },
          ],
        });
        const pRes = encoder.beginComputePass();
        pRes.setPipeline(this.pipes.admmResidualReduce);
        pRes.setBindGroup(0, bgRes);
        pRes.dispatchWorkgroups(wgPlane, 1, 1);
        pRes.end();
        hasLegResidual = true;

        const finData = new ArrayBuffer(32);
        new Uint32Array(finData).set([width, height, ws.pad, ws.fftW]);
        new Float32Array(finData, 16).set([blend, alpha * blend + (1 - blend), maxVal, 0]);
        const finU = this.makeUniform(new Uint8Array(finData));
        temps.push(finU);
        const bgFin = this.device.createBindGroup({
          layout: this.pipes.legFinalize.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.srcBuf } },
            { binding: 1, resource: { buffer: srcYBuf } },
            { binding: 2, resource: { buffer: wsBuf.zCurBuf } },
            { binding: 3, resource: { buffer: wsBuf.displayedBuf } },
            { binding: 4, resource: { buffer: finU } },
          ],
        });
        const pFin = encoder.beginComputePass();
        pFin.setPipeline(this.pipes.legFinalize);
        pFin.setBindGroup(0, bgFin);
        pFin.dispatchWorkgroups(wgInterior, 1, 1);
        pFin.end();
      } else if (algorithmId === 'realtime-fir' || algorithmId === 'legibility-realtime') {
        const firSize =
          algorithmId === 'legibility-realtime'
            ? resolveLegibilityFirSize(previewPsf)
            : resolveScaledFirSize(15, scale);
        const compact =
          algorithmId === 'legibility-realtime'
            ? buildLegibilityRealtimeKernel(
                previewPsf,
                strength,
                previewConfig.displayLuminanceCdM2,
                this.legibilityEnsemble(psfKey, previewConfig, previewMaxKernel, previewPsf, 'legibility-realtime'),
                maxVal,
                scale,
                firSize
              )
            : designCompactInverseKernel(
                previewPsf,
                params,
                previewConfig.displayLuminanceCdM2,
                firSize,
                maxVal,
                scale
              );
        const fkTotal = compact.size * compact.size;
        const fkFlat = new Float32Array(3 * fkTotal);
        fkFlat.set(compact.channels[0], 0);
        fkFlat.set(compact.channels[1], fkTotal);
        fkFlat.set(compact.channels[2], 2 * fkTotal);
        const fkBuf = this.device.createBuffer({
          size: Math.max(16, fkFlat.byteLength),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(fkBuf, 0, fkFlat);
        temps.push(fkBuf);

        const { cLow, cSpan } = compactKernelAffine(compact, maxVal);
        const firData = new ArrayBuffer(32);
        new Uint32Array(firData).set([width, height, compact.size, compact.isIdentity ? 1 : 0]);
        new Float32Array(firData, 16).set([cLow, cSpan, maxVal, 0]);
        const firU = this.makeUniform(new Uint8Array(firData));
        temps.push(firU);

        const bgFir = this.device.createBindGroup({
          layout: this.pipes.realtimeFir.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.srcBuf } },
            { binding: 1, resource: { buffer: fkBuf } },
            { binding: 2, resource: { buffer: wsBuf.displayedBuf } },
            { binding: 3, resource: { buffer: firU } },
            { binding: 4, resource: { buffer: wsBuf.xStarBuf } },
          ],
        });
        const pFir = encoder.beginComputePass();
        pFir.setPipeline(this.pipes.realtimeFir);
        pFir.setBindGroup(0, bgFir);
        pFir.dispatchWorkgroups(wgInterior, 3, 1);
        pFir.end();

        this.encodeMinMaxInterior(encoder, wsBuf.xStarBuf, wsBuf, 0, width, n, 0, temps);
        hasPreClipStats = true;
      } else if (algorithmId === 'wiener-clipped') {
        const effectiveK = Math.max(0.002, params.wienerReg * Math.pow(1.4 - strength, 2.2));
        const smoothGamma = params.tvWeight * 2.5 * scale * scale;
        const padData = new ArrayBuffer(48);
        new Uint32Array(padData).set([width, height, ws.pad, ws.fftW, ws.fftH, 0]);
        new Float32Array(padData, 24).set([0.0, 1.0, 1.0]);
        const padU = this.makeUniform(new Uint8Array(padData));
        temps.push(padU);
        const bgPad = this.device.createBindGroup({
          layout: this.pipes.reflectPad.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.srcBuf } },
            { binding: 1, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 2, resource: { buffer: wsBuf.xCurBuf } },
            { binding: 3, resource: { buffer: padU } },
          ],
        });
        const pPad = encoder.beginComputePass();
        pPad.setPipeline(this.pipes.reflectPad);
        pPad.setBindGroup(0, bgPad);
        pPad.dispatchWorkgroups(wgPlane, 3, 1);
        pPad.end();

        this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, false);

        const mulData = new ArrayBuffer(32);
        new Uint32Array(mulData).set([ws.fftW, ws.fftH, 1, 0]);
        new Float32Array(mulData, 16).set([effectiveK, smoothGamma, 0, 0]);
        const mulU = this.makeUniform(new Uint8Array(mulData));
        temps.push(mulU);
        const bgMul = this.device.createBindGroup({
          layout: this.pipes.complexMul.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.kHatBuf } },
            { binding: 2, resource: { buffer: mulU } },
          ],
        });
        const pMul = encoder.beginComputePass();
        pMul.setPipeline(this.pipes.complexMul);
        pMul.setBindGroup(0, bgMul);
        pMul.dispatchWorkgroups(wgTotal3, 1, 1);
        pMul.end();

        this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, true);

        const head = params.contrastHeadroom * strength;
        const topReserve = Math.max(0, head - (maxVal - 1.0));
        const headScale = 1 - head - topReserve;
        const cropData = new ArrayBuffer(48);
        const cU32 = new Uint32Array(cropData);
        const cF32 = new Float32Array(cropData);
        cU32[0] = width;
        cU32[1] = height;
        cU32[2] = ws.pad;
        cU32[3] = ws.fftW;
        cU32[4] = ws.fftH;
        cU32[5] = 1;
        cF32[6] = head;
        cF32[7] = headScale;
        cF32[8] = strength < 0.25 ? strength / 0.25 : 1.0;
        cF32[9] = maxVal;
        cU32[10] = 1; // saveRaw = 1 into xStarBuf
        cU32[11] = 0;
        const cropU = this.makeUniform(new Uint8Array(cropData));
        temps.push(cropU);
        const bgCrop = this.device.createBindGroup({
          layout: this.pipes.cropPlanar.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.srcBuf } },
            { binding: 2, resource: { buffer: wsBuf.displayedBuf } },
            { binding: 3, resource: { buffer: cropU } },
            { binding: 4, resource: { buffer: wsBuf.xStarBuf } },
          ],
        });
        const pCrop = encoder.beginComputePass();
        pCrop.setPipeline(this.pipes.cropPlanar);
        pCrop.setBindGroup(0, bgCrop);
        pCrop.dispatchWorkgroups(wgInterior, 3, 1);
        pCrop.end();

        this.encodeMinMaxInterior(encoder, wsBuf.xStarBuf, wsBuf, 0, width, n, 0, temps);
        hasPreClipStats = true;
      }

      // 3. Identical-PSF retinal simulation on GPU for BOTH unmodified & compensated
      this.encodeConvolveToPlanar(
        encoder,
        wsBuf.srcBuf,
        wsBuf.unmodRetBuf,
        wsBuf,
        ws.pad,
        1.0,
        1.0,
        temps
      );
      if (algorithmId === 'unmodified' || strength <= 1e-4) {
        encoder.copyBufferToBuffer(wsBuf.unmodRetBuf, 0, wsBuf.compRetBuf, 0, 3 * n * 4);
      } else {
        this.encodeConvolveToPlanar(
          encoder,
          wsBuf.displayedBuf,
          wsBuf.compRetBuf,
          wsBuf,
          ws.pad,
          maxVal,
          maxVal,
          temps
        );
      }

      // Copy GPU outputs + compact diagnostic reductions to staging buffers
      const n3Bytes = 3 * n * 4;
      const statsBytes = 5 * slotStride * 8;
      encoder.copyBufferToBuffer(wsBuf.displayedBuf, 0, wsBuf.stagingDisplayed, 0, n3Bytes);
      encoder.copyBufferToBuffer(wsBuf.unmodRetBuf, 0, wsBuf.stagingUnmodRet, 0, n3Bytes);
      encoder.copyBufferToBuffer(wsBuf.compRetBuf, 0, wsBuf.stagingCompRet, 0, n3Bytes);
      if (hasPreClipStats || hasAdmmStats || hasLegResidual) {
        encoder.copyBufferToBuffer(wsBuf.statsBuf, 0, wsBuf.stagingStats, 0, statsBytes);
      }

      this.device.queue.submit([encoder.finish()]);
      const tSubmit = performance.now();

      const mapPromises: Array<Promise<void>> = [
        wsBuf.stagingDisplayed.mapAsync(GPUMapMode_READ),
        wsBuf.stagingUnmodRet.mapAsync(GPUMapMode_READ),
        wsBuf.stagingCompRet.mapAsync(GPUMapMode_READ),
      ];
      if (hasPreClipStats || hasAdmmStats || hasLegResidual) {
        mapPromises.push(wsBuf.stagingStats.mapAsync(GPUMapMode_READ));
      }
      await Promise.all(mapPromises);

      const dispFlat = new Float32Array(wsBuf.stagingDisplayed.getMappedRange()).slice();
      const unmodRetFlat = new Float32Array(wsBuf.stagingUnmodRet.getMappedRange()).slice();
      const compRetFlat = new Float32Array(wsBuf.stagingCompRet.getMappedRange()).slice();
      wsBuf.stagingDisplayed.unmap();
      wsBuf.stagingUnmodRet.unmap();
      wsBuf.stagingCompRet.unmap();

      let statsFlat: Float32Array | null = null;
      if (hasPreClipStats || hasAdmmStats || hasLegResidual) {
        statsFlat = new Float32Array(wsBuf.stagingStats.getMappedRange()).slice();
        wsBuf.stagingStats.unmap();
      }

      const gpuScopeErr = await popMainScope();
      if (gpuScopeErr) {
        this.lastFallbackReason = `WebGPU async error: ${gpuScopeErr}`;
        console.warn(this.lastFallbackReason);
        return null;
      }

      // Guard against non-finite GPU outputs (NaN/Inf) and cleanly fall back to CPU worker
      if (
        !isArrayAllFinite(dispFlat) ||
        !isArrayAllFinite(unmodRetFlat) ||
        !isArrayAllFinite(compRetFlat)
      ) {
        this.lastFallbackReason = 'WebGPU produced non-finite output (fell back to CPU worker)';
        console.warn(this.lastFallbackReason);
        return null;
      }

      const gpuComputeMs = performance.now() - t0;
      const tGpu = performance.now();

      const displayedImg = splitPlanar3(dispFlat, width, height);
      const unmodRetImg = splitPlanar3(unmodRetFlat, width, height);
      const compRetImg = splitPlanar3(compRetFlat, width, height);

      // Compute clipping fraction & HDR stats directly on displayed linear radiance
      let clippedCount = 0;
      const hiClip = maxVal - 0.001;
      for (let i = 0; i < dispFlat.length; i++) {
        const v = dispFlat[i];
        if (v <= 0.001 || v >= hiClip) clippedCount++;
      }
      const clippedFraction = clippedCount / dispFlat.length;
      const hdrStats = computeLinearHdrStats(displayedImg);

      // Aggregate compact GPU solver diagnostics matching boundedAdmm.ts / realtimeKernel.ts / wiener.ts
      let preClipMin = 0;
      let preClipMax = 1;
      let objectiveInitial: number | undefined;
      let objectiveSolverFinal: number | undefined;
      let objectiveFinal: number | undefined;
      let primalResidual: number | undefined;
      let dualResidual: number | undefined;
      let converged: boolean | undefined;

      if (
        (algorithmId === 'csf-perceptual-admm' || algorithmId === 'bounded-tv-admm') &&
        strength <= 1e-4
      ) {
        objectiveInitial = 0;
        objectiveSolverFinal = 0;
        objectiveFinal = 0;
        primalResidual = 0;
        dualResidual = 0;
        converged = true;
      }

      if (statsFlat && hasPreClipStats) {
        let mn = Infinity;
        let mx = -Infinity;
        for (let ch = 0; ch < statChannels; ch++) {
          const base = ch * wgPlane;
          for (let wg = 0; wg < wgInterior; wg++) {
            const o = (base + wg) * 2;
            if (statsFlat[o] < mn) mn = statsFlat[o];
            if (statsFlat[o + 1] > mx) mx = statsFlat[o + 1];
          }
        }
        if (Number.isFinite(mn) && Number.isFinite(mx)) {
          preClipMin = mn;
          preClipMax = mx;
        }
      }

      if (statsFlat && hasAdmmStats) {
        const sumObjectiveSlot = (slotIdx: number): number => {
          const slotBase = slotIdx * slotStride;
          let objSum = 0;
          for (let ch = 0; ch < 3; ch++) {
            let dataFreq = 0;
            let tvSum = 0;
            const chBase = slotBase + ch * wgPlane;
            for (let wg = 0; wg < wgPlane; wg++) {
              const o = (chBase + wg) * 2;
              dataFreq += statsFlat![o];
              tvSum += statsFlat![o + 1];
            }
            objSum += 0.5 * (dataFreq / planeSize) + admmLambdas[ch] * tvSum;
          }
          return objSum / 3;
        };

        objectiveInitial = sumObjectiveSlot(1);
        objectiveSolverFinal = sumObjectiveSlot(2);
        objectiveFinal = admmHasPostProc ? sumObjectiveSlot(3) : objectiveSolverFinal;

        const resSlotBase = 4 * slotStride;
        let maxPrimal = 0;
        let maxDual = 0;
        for (let ch = 0; ch < 3; ch++) {
          let pNorm2 = 0;
          let dNorm2 = 0;
          const chBase = resSlotBase + ch * wgPlane;
          for (let wg = 0; wg < wgPlane; wg++) {
            const o = (chBase + wg) * 2;
            pNorm2 += statsFlat[o];
            dNorm2 += statsFlat[o + 1];
          }
          const pRms = Math.sqrt(Math.max(0, pNorm2) / (3 * planeSize));
          const dRms = Math.sqrt(Math.max(0, dNorm2) / planeSize);
          if (pRms > maxPrimal) maxPrimal = pRms;
          if (dRms > maxDual) maxDual = dRms;
        }
        primalResidual = maxPrimal;
        dualResidual = maxDual;
        converged =
          objectiveSolverFinal <= objectiveInitial * 1.0001 &&
          primalResidual < 0.03 &&
          dualResidual < 0.03;
      }

      if (statsFlat && hasLegResidual) {
        // Matches legibilityAdmm.ts: primalResidual = sqrt(p2 / (3 * fftW * fftH)) on the single plane
        let pNorm2 = 0;
        const base = 4 * slotStride;
        for (let wg = 0; wg < wgPlane; wg++) pNorm2 += statsFlat[(base + wg) * 2];
        primalResidual = Math.sqrt(Math.max(0, pNorm2) / (3 * planeSize));
      }

      const tStats = performance.now();
      // Unified canonical CSS-grid metric evaluation (identical to computeWorker.ts)
      // Reading views skip the Lab-only fidelity metrics (~80 ms of main-thread CPU per frame)
      const reading = args.detail === 'reading';
      const unmodMetrics = reading
        ? evaluateReadingRetinalMetrics(unmodRetImg, scale, 0, 0)
        : evaluateCanonicalRetinalMetrics(
            linearSrc,
            unmodRetImg,
            previewPsf,
            cssPsf,
            scale,
            config.displayLuminanceCdM2,
            0,
            0
          );
      const compMetrics = reading
        ? evaluateReadingRetinalMetrics(compRetImg, scale, clippedFraction, gpuComputeMs)
        : evaluateCanonicalRetinalMetrics(
            linearSrc,
            compRetImg,
            previewPsf,
            cssPsf,
            scale,
            config.displayLuminanceCdM2,
            clippedFraction,
            gpuComputeMs
          );

      // Optional fellow-eye retinal simulation:
      // - Fast path: reuse cached GPU workspace when padded FFT dimensions match.
      // - Fallback path: when anisometropic fellow eye has different padded FFT size (or GPU error),
      //   compute exact reflect-padded convolution via `simulateRetinalImage` so output is never omitted.
      const tMetrics = performance.now();
      let otherEyeRetinalRgba: Uint8ClampedArray | null = null;
      if (args.simulateOtherEye && previewConfig.otherEye) {
        const otherPsf = generatePsf(previewConfig, {
          maxKernelSize: previewMaxKernel,
          eyeOverride: previewConfig.otherEye,
        });
        const otherWs = createPaddedWorkspace(width, height, otherPsf.size);
        if (otherWs.fftW === ws.fftW && otherWs.fftH === ws.fftH) {
          const fellowScope = pushAllGpuErrorScopes(this.device);
          const okTotal = otherPsf.size * otherPsf.size;
          const okFlat = new Float32Array(3 * okTotal);
          okFlat.set(otherPsf.channels[0], 0);
          okFlat.set(otherPsf.channels[1], okTotal);
          okFlat.set(otherPsf.channels[2], 2 * okTotal);
          const okBuf = this.device.createBuffer({
            size: Math.max(16, okFlat.byteLength),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          this.device.queue.writeBuffer(okBuf, 0, okFlat);
          temps.push(okBuf);

          const enc2 = this.device.createCommandEncoder();
          enc2.clearBuffer(wsBuf.kHatBuf);
          const opU = this.makeUniform(new Uint32Array([ws.fftW, ws.fftH, otherPsf.size, 0]));
          temps.push(opU);
          const bgOp = this.device.createBindGroup({
            layout: this.pipes.psfScatter.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: okBuf } },
              { binding: 1, resource: { buffer: wsBuf.kHatBuf } },
              { binding: 2, resource: { buffer: opU } },
            ],
          });
          const pOp = enc2.beginComputePass();
          pOp.setPipeline(this.pipes.psfScatter);
          pOp.setBindGroup(0, bgOp);
          pOp.dispatchWorkgroups(Math.ceil(okTotal / 256), 3, 1);
          pOp.end();
          this.encodeFft2d(enc2, wsBuf.kHatBuf, wsBuf, false);
          this.encodeConvolveToPlanar(
            enc2,
            wsBuf.displayedBuf,
            wsBuf.compRetBuf,
            wsBuf,
            otherWs.pad,
            maxVal,
            maxVal,
            temps
          );
          enc2.copyBufferToBuffer(wsBuf.compRetBuf, 0, wsBuf.stagingCompRet, 0, n3Bytes);
          this.device.queue.submit([enc2.finish()]);
          await wsBuf.stagingCompRet.mapAsync(GPUMapMode_READ);
          const otherFlat = new Float32Array(wsBuf.stagingCompRet.getMappedRange()).slice();
          wsBuf.stagingCompRet.unmap();
          const fellowErr = await popAllGpuErrorScopes(this.device, fellowScope);
          if (!fellowErr && isArrayAllFinite(otherFlat)) {
            otherEyeRetinalRgba = linearRgbToRgba(splitPlanar3(otherFlat, width, height));
          } else {
            const otherRet = simulateRetinalImage(displayedImg, otherPsf, maxVal);
            otherEyeRetinalRgba = linearRgbToRgba(otherRet);
          }
        } else {
          // Different padded FFT dimensions (e.g., anisometropia): exact CPU reflect-padded convolution
          const otherRet = simulateRetinalImage(displayedImg, otherPsf, maxVal);
          otherEyeRetinalRgba = linearRgbToRgba(otherRet);
        }
      }

      const tOther = performance.now();
      const displayedRgba = linearRgbToRgba(displayedImg);
      const displayedLinearRgba =
        maxVal > 1.001 ? linearRgbToFloat32Rgba(displayedImg, maxVal) : null;
      const unmodifiedRetinalRgba = linearRgbToRgba(unmodRetImg);
      const compensatedRetinalRgba = linearRgbToRgba(compRetImg);
      const compensatedRetinalLinearRgba =
        maxVal > 1.001 ? linearRgbToFloat32Rgba(compRetImg, maxVal) : null;

      this.lastFallbackReason = null;
      const tEnd = performance.now();

      return {
        type: 'single-result',
        metricsDetail: reading ? 'reading' : 'full',
        stageTimingsMs: {
          setup: tSetup - t0,
          encode: tSubmit - tSetup,
          gpuWaitReadback: tGpu - tSubmit,
          statsAndGuards: tStats - tGpu,
          metrics: tMetrics - tStats,
          otherEye: tOther - tMetrics,
          encodeRgba: tEnd - tOther,
          total: tEnd - t0,
        },
        requestId: 0,
        width,
        height,
        renderScale: scale,
        maxDisplayRadiance: maxVal,
        peakRadiance: hdrStats.peakRadiance,
        hdrPixelFraction: hdrStats.hdrPixelFraction,
        psf: cssPsf,
        previewPsf,
        displayedRgba,
        displayedLinearRgba,
        unmodifiedRetinalRgba,
        compensatedRetinalRgba,
        compensatedRetinalLinearRgba,
        otherEyeRetinalRgba,
        unmodifiedMetrics: unmodMetrics,
        compensatedMetrics: compMetrics,
        preClipMin,
        preClipMax,
        iterationsUsed,
        objectiveInitial,
        objectiveSolverFinal,
        objectiveFinal,
        primalResidual,
        dualResidual,
        converged,
        computeBackend: 'webgpu',
      };
    } catch (err) {
      if (mainScopeActive && !mainScopePopped) {
        await popAllGpuErrorScopes(this.device, true).catch(() => null);
      }
      this.lastFallbackReason = `WebGPU compute error: ${err instanceof Error ? err.message : String(err)}`;
      console.warn('WebGPU optical engine failed, falling back to CPU worker:', err);
      return null;
    } finally {
      for (const b of temps) {
        try {
          b.destroy();
        } catch {
          // ignore cleanup errors on lost device
        }
      }
    }
  }
}

let sharedEnginePromise: Promise<WebGpuOpticalEngine | null> | null = null;

export function getSharedWebGpuOpticalEngine(): Promise<WebGpuOpticalEngine | null> {
  if (!sharedEnginePromise) {
    sharedEnginePromise = WebGpuOpticalEngine.create();
  }
  return sharedEnginePromise;
}

export interface WebGpuParityCheckRow {
  label: string;
  algorithmId: AlgorithmId;
  renderScale: number;
  hdrMaxRadiance: number;
  maxDisplayedByteErr: number;
  maxRetinalByteErr: number;
  maxLinearHdrErr: number;
  maxMetricSsimErr: number;
  diagnosticsMatch: boolean;
  allFinite: boolean;
  gpuMs: number;
  cpuMs: number;
  passed: boolean;
}

export interface WebGpuParityReport {
  supported: boolean;
  adapterLabel: string;
  rows: WebGpuParityCheckRow[];
  allPassed: boolean;
}

/**
 * Pure, strictly enforced parity validator comparing a GPU `SingleProcessResponse`
 * against the CPU reference output. Exported so both live browser parity verification
 * and Node unit tests verify every required buffer and diagnostic invariant:
 *   - Missing or wrong-length `displayedLinearRgba` or `compensatedRetinalLinearRgba`
 *     when `hdrMaxRadiance > 1.001` strictly FAILS (never silently skipped).
 *   - Missing or wrong-length `otherEyeRetinalRgba` when `simulateOtherEye` is true strictly FAILS.
 *   - Missing or mismatched `objectiveInitial`, `objectiveSolverFinal`, `objectiveFinal`,
 *     `primalResidual`, `dualResidual`, `converged`, or `preClipMin/Max` strictly FAILS.
 *   - Non-finite values in any linear buffer or metric strictly FAIL.
 */
export function evaluateWebGpuParityResult(args: {
  label: string;
  algorithmId: AlgorithmId;
  renderScale: number;
  hdrMaxRadiance: number;
  strength: number;
  simulateOtherEye: boolean;
  gpuRes: SingleProcessResponse | null;
  cpuDisplayed: LinearRgbImage;
  cpuRetinal: LinearRgbImage;
  cpuOtherEyeRetinal: LinearRgbImage | null;
  cpuMetrics: { ssim: number; psnrDb: number };
  cpuOut: {
    preClipMin: number;
    preClipMax: number;
    objectiveInitial?: number;
    objectiveSolverFinal?: number;
    objectiveFinal?: number;
    primalResidual?: number;
    dualResidual?: number;
    converged?: boolean;
  };
  cpuMs: number;
}): WebGpuParityCheckRow {
  const {
    label,
    algorithmId,
    renderScale,
    hdrMaxRadiance,
    strength,
    simulateOtherEye,
    gpuRes,
    cpuDisplayed,
    cpuRetinal,
    cpuOtherEyeRetinal,
    cpuMetrics,
    cpuOut,
    cpuMs,
  } = args;

  if (!gpuRes) {
    return {
      label,
      algorithmId,
      renderScale,
      hdrMaxRadiance,
      maxDisplayedByteErr: 255,
      maxRetinalByteErr: 255,
      maxLinearHdrErr: Infinity,
      maxMetricSsimErr: 1,
      diagnosticsMatch: false,
      allFinite: false,
      gpuMs: 0,
      cpuMs,
      passed: false,
    };
  }

  const cpuDispRgba = linearRgbToRgba(cpuDisplayed);
  const cpuRetRgba = linearRgbToRgba(cpuRetinal);
  const expectedRgbaLen = cpuDispRgba.length;

  let maxDispErr = 0;
  let maxRetErr = 0;
  if (
    gpuRes.displayedRgba.length !== expectedRgbaLen ||
    gpuRes.compensatedRetinalRgba.length !== expectedRgbaLen
  ) {
    maxDispErr = 255;
    maxRetErr = 255;
  } else {
    for (let i = 0; i < expectedRgbaLen; i++) {
      const de = Math.abs(gpuRes.displayedRgba[i] - cpuDispRgba[i]);
      const re = Math.abs(gpuRes.compensatedRetinalRgba[i] - cpuRetRgba[i]);
      if (de > maxDispErr) maxDispErr = de;
      if (re > maxRetErr) maxRetErr = re;
    }
  }

  let otherEyeOk = true;
  if (simulateOtherEye && cpuOtherEyeRetinal) {
    const cpuOtherRgba = linearRgbToRgba(cpuOtherEyeRetinal);
    if (!gpuRes.otherEyeRetinalRgba || gpuRes.otherEyeRetinalRgba.length !== cpuOtherRgba.length) {
      otherEyeOk = false;
      maxRetErr = 255;
    } else {
      for (let i = 0; i < cpuOtherRgba.length; i++) {
        const oe = Math.abs(gpuRes.otherEyeRetinalRgba[i] - cpuOtherRgba[i]);
        if (oe > maxRetErr) maxRetErr = oe;
      }
    }
  }

  let maxLinErr = 0;
  let allFinite =
    Number.isFinite(gpuRes.preClipMin) &&
    Number.isFinite(gpuRes.preClipMax) &&
    Number.isFinite(gpuRes.compensatedMetrics.psnrDb) &&
    Number.isFinite(gpuRes.compensatedMetrics.ssim);

  // Strictly REQUIRE both displayed & compensated retinal linear HDR float32 buffers when HDR > 1.0
  if (hdrMaxRadiance > 1.001) {
    const cpuDispLin = linearRgbToFloat32Rgba(cpuDisplayed, hdrMaxRadiance);
    const cpuRetLin = linearRgbToFloat32Rgba(cpuRetinal, hdrMaxRadiance);
    if (
      !gpuRes.displayedLinearRgba ||
      gpuRes.displayedLinearRgba.length !== cpuDispLin.length ||
      !gpuRes.compensatedRetinalLinearRgba ||
      gpuRes.compensatedRetinalLinearRgba.length !== cpuRetLin.length
    ) {
      maxLinErr = Infinity;
      allFinite = false;
    } else {
      for (let i = 0; i < cpuDispLin.length; i++) {
        const gd = gpuRes.displayedLinearRgba[i];
        const gr = gpuRes.compensatedRetinalLinearRgba[i];
        if (!Number.isFinite(gd) || !Number.isFinite(gr)) {
          allFinite = false;
        }
        const le = Math.max(Math.abs(gd - cpuDispLin[i]), Math.abs(gr - cpuRetLin[i]));
        if (le > maxLinErr) maxLinErr = le;
      }
    }
  }

  const maxMetricSsimErr = Math.abs(gpuRes.compensatedMetrics.ssim - cpuMetrics.ssim);
  const psnrErr = Math.abs(gpuRes.compensatedMetrics.psnrDb - cpuMetrics.psnrDb);

  // Check solver diagnostics parity (preClip range, all 3 ADMM objectives & complete residuals)
  let diagnosticsMatch =
    Math.abs(gpuRes.preClipMin - cpuOut.preClipMin) <= 0.02 &&
    Math.abs(gpuRes.preClipMax - cpuOut.preClipMax) <= 0.02 &&
    psnrErr <= 0.15;

  const isAdmm = algorithmId === 'csf-perceptual-admm' || algorithmId === 'bounded-tv-admm';
  if (isAdmm && strength > 1e-4) {
    const relErr = (a: number | undefined, b: number | undefined): number => {
      if (a === undefined || b === undefined || !Number.isFinite(a) || !Number.isFinite(b)) {
        return Infinity;
      }
      return Math.abs(a - b) / Math.max(1e-6, Math.abs(b));
    };
    const objInitRelErr = relErr(gpuRes.objectiveInitial, cpuOut.objectiveInitial);
    const objSolverRelErr = relErr(gpuRes.objectiveSolverFinal, cpuOut.objectiveSolverFinal);
    const objFinRelErr = relErr(gpuRes.objectiveFinal, cpuOut.objectiveFinal);
    const primErr =
      cpuOut.primalResidual !== undefined && gpuRes.primalResidual !== undefined
        ? Math.abs(gpuRes.primalResidual - cpuOut.primalResidual)
        : Infinity;
    const dualErr =
      cpuOut.dualResidual !== undefined && gpuRes.dualResidual !== undefined
        ? Math.abs(gpuRes.dualResidual - cpuOut.dualResidual)
        : Infinity;
    diagnosticsMatch =
      diagnosticsMatch &&
      gpuRes.converged === cpuOut.converged &&
      objInitRelErr <= 0.01 &&
      objSolverRelErr <= 0.01 &&
      objFinRelErr <= 0.01 &&
      primErr <= 0.005 &&
      dualErr <= 0.005;
  }

  // Legibility ADMM reports the single-plane primal residual exactly like legibilityAdmm.ts
  if (algorithmId === 'clearsight-legibility' && strength > 1e-4) {
    const primErr =
      cpuOut.primalResidual !== undefined && gpuRes.primalResidual !== undefined
        ? Math.abs(gpuRes.primalResidual - cpuOut.primalResidual)
        : Infinity;
    diagnosticsMatch = diagnosticsMatch && primErr <= 0.005;
  }

  // Strength = 0 must remain bit-exact (0/255). For non-zero iterative f32 GPU FFT vs f64 CPU FFT,
  // allow <= 3/255 sRGB codes (<= 0.00091 linear radiance on the 12.92x dark sRGB slope across
  // non-FMA SwiftShader/Vulkan drivers) while keeping retinal error <= 2/255 and SSIM <= 0.005.
  // ClearSight Legibility v2 keeps text at true display black, so many output pixels sit on the steepest
  // (12.92x) part of the sRGB curve: the same f32-vs-f64 linear deviation spans more 8-bit codes there
  // (SwiftShader CI: 4/255 displayed, 1/255 retinal). Allow <= 5/255 displayed for that algorithm only;
  // the retinal (<= 2/255), linear, SSIM and diagnostic bounds stay unchanged and strength 0 stays exact.
  const dispTol = algorithmId === 'clearsight-legibility' ? 5 : 3;
  const identityStrict = strength === 0 ? maxDispErr === 0 : maxDispErr <= dispTol;
  const passed =
    allFinite &&
    otherEyeOk &&
    identityStrict &&
    maxRetErr <= 2 &&
    maxLinErr <= 0.01 &&
    maxMetricSsimErr <= 0.005 &&
    diagnosticsMatch;

  return {
    label,
    algorithmId,
    renderScale,
    hdrMaxRadiance,
    maxDisplayedByteErr: maxDispErr,
    maxRetinalByteErr: maxRetErr,
    maxLinearHdrErr: maxLinErr,
    maxMetricSsimErr,
    diagnosticsMatch,
    allFinite,
    gpuMs: gpuRes.compensatedMetrics.computeTimeMs,
    cpuMs,
    passed,
  };
}

function makeParityTestPattern(w: number, h: number, scale: number): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const px = Math.max(1, Math.round(scale));
  for (let y = 0; y < h; y++) {
    const cy = Math.floor(y / px);
    for (let x = 0; x < w; x++) {
      const cx = Math.floor(x / px);
      const idx = (y * w + x) * 4;
      const isStroke = (cx % 14 < 3 && cy % 20 < 14) || (cy % 20 === 6 && cx % 14 < 8);
      const val = isStroke ? 20 : 242;
      rgba[idx] = val;
      rgba[idx + 1] = val;
      rgba[idx + 2] = val;
      rgba[idx + 3] = 255;
    }
  }
  return rgba;
}

/**
 * Fast (~10-25 ms) live hardware self-check run once before automatic WebGPU selection.
 * Refuses to enable WebGPU automatically if the host GPU/driver fails HDR ADMM or asymmetric FIR parity.
 */
/**
 * Cases the startup numerical self-check runs before WebGPU is auto-selected. They must cover the
 * default consumer paths (both Legibility tiers) as well as the comparison solvers.
 */
export function buildWebGpuStartupChecks(): Array<{
  label: string;
  algorithmId: AlgorithmId;
  hdrMaxRadiance: number;
  config: OpticalConfig;
  /** Use the inverted (light-on-dark) pattern: exercises the polarity-aware dark-background lift. */
  inverted?: boolean;
}> {
  const comaCfg: OpticalConfig = {
    ...DEFAULT_OPTICAL_CONFIG,
    psfModel: 'wave-monochromatic',
    hoa: { ...DEFAULT_OPTICAL_CONFIG.hoa, c3m1: 0.45 },
  };
  return [
    {
      label: 'Startup CSF-ADMM HDR 2×',
      algorithmId: 'csf-perceptual-admm',
      hdrMaxRadiance: 2.0,
      config: DEFAULT_OPTICAL_CONFIG,
    },
    {
      label: 'Startup RT-FIR Coma',
      algorithmId: 'realtime-fir',
      hdrMaxRadiance: 1.0,
      config: comaCfg,
    },
    // The default consumer paths must be verified before WebGPU is auto-selected for them
    {
      label: 'Startup Legibility ADMM',
      algorithmId: 'clearsight-legibility',
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
    },
    {
      label: 'Startup Legibility ADMM dark page',
      algorithmId: 'clearsight-legibility',
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      inverted: true,
    },
    {
      label: 'Startup Legibility-RT',
      algorithmId: 'legibility-realtime',
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
    },
  ];
}

async function verifyEngineOnStartup(engine: WebGpuOpticalEngine): Promise<boolean> {
  const w = 32;
  const h = 32;
  const rgbaPos = makeParityTestPattern(w, h, 1);
  const rgbaNeg = new Uint8ClampedArray(rgbaPos);
  for (let i = 0; i < rgbaNeg.length; i += 4) {
    rgbaNeg[i] = 255 - rgbaNeg[i];
    rgbaNeg[i + 1] = 255 - rgbaNeg[i + 1];
    rgbaNeg[i + 2] = 255 - rgbaNeg[i + 2];
  }
  const linearPos = rgbaToLinearRgb(rgbaPos, w, h);
  const linearNeg = rgbaToLinearRgb(rgbaNeg, w, h);
  const params: AlgorithmParams = {
    strength: 0.78,
    contrastHeadroom: 0.12,
    wienerReg: 0.025,
    tvWeight: 0.007,
    admmIterations: 6,
    jiBalance: 0.55,
    unsharpAmount: 1.4,
    unsharpSigmaPx: 2.2,
    highContrastGain: 1.35,
  };
  const checks = buildWebGpuStartupChecks();
  for (const tc of checks) {
    const rgba = tc.inverted ? rgbaNeg : rgbaPos;
    const linearSrc = tc.inverted ? linearNeg : linearPos;
    const gpuRes = await engine.processSingle({
      rgba,
      width: w,
      height: h,
      renderScale: 1,
      maxDisplayRadiance: tc.hdrMaxRadiance,
      config: tc.config,
      algorithmId: tc.algorithmId,
      params,
      simulateOtherEye: false,
    });
    const cpuPsf = generatePsf(tc.config, { maxKernelSize: 65 });
    const cpuOut = runAlgorithm(
      tc.algorithmId,
      linearSrc,
      {
        psf: cpuPsf,
        psfEnsemble: legibilityContextEnsemble(tc.algorithmId, tc.config, 65, cpuPsf),
        luminanceCdM2: tc.config.displayLuminanceCdM2,
        maxDisplayRadiance: tc.hdrMaxRadiance,
        pixelScale: 1,
      },
      params
    );
    const cpuRet = simulateRetinalImage(cpuOut.displayed, cpuPsf, tc.hdrMaxRadiance);
    const cpuMetrics = evaluateCanonicalRetinalMetrics(
      linearSrc,
      cpuRet,
      cpuPsf,
      cpuPsf,
      1,
      tc.config.displayLuminanceCdM2,
      cpuOut.clippedFraction,
      0
    );
    const row = evaluateWebGpuParityResult({
      label: tc.label,
      algorithmId: tc.algorithmId,
      renderScale: 1,
      hdrMaxRadiance: tc.hdrMaxRadiance,
      strength: params.strength,
      simulateOtherEye: false,
      gpuRes,
      cpuDisplayed: cpuOut.displayed,
      cpuRetinal: cpuRet,
      cpuOtherEyeRetinal: null,
      cpuMetrics,
      cpuOut,
      cpuMs: 0,
    });
    if (!row.passed) return false;
  }
  return true;
}

/**
 * Independently verify WebGPU compute engine outputs pixel-for-pixel and metric-for-metric
 * against the CPU TypeScript reference across:
 *   - CSF-ADMM (SDR 1x, HDR 4x, HiDPI 2x, and strength=0 exact identity)
 *   - TV-ADMM (SDR 1x + objective, residual, pre-clip, and convergence parity)
 *   - RT-FIR with asymmetric vertical coma (1x 15x15 and 2x HiDPI 29x29)
 *   - Wiener Clipped (SDR 1x + pre-clip parity)
 *   - Fellow-Eye Anisometropia (primary eye vs mismatched-FFT fellow eye)
 */
export async function runWebGpuParityVerification(): Promise<WebGpuParityReport> {
  let engine = await getSharedWebGpuOpticalEngine();
  let ephemeralEngine = false;
  if (!engine) {
    // Allow explicit parity verification on software fallback WebGPU adapters (e.g. SwiftShader Vulkan
    // in headless Linux CI) even though automatic production preview selection rejects them for speed.
    engine = await WebGpuOpticalEngine.create({
      allowSoftwareAdapter: true,
      skipStartupSelfCheck: true,
    });
    ephemeralEngine = engine !== null;
  }
  if (!engine) {
    return { supported: false, adapterLabel: 'WebGPU unavailable', rows: [], allPassed: false };
  }

  const baseParams: AlgorithmParams = {
    strength: 0.78,
    contrastHeadroom: 0.12,
    wienerReg: 0.025,
    tvWeight: 0.007,
    admmIterations: 8,
    jiBalance: 0.55,
    unsharpAmount: 1.4,
    unsharpSigmaPx: 2.2,
    highContrastGain: 1.35,
  };

  const comaConfig: OpticalConfig = {
    ...DEFAULT_OPTICAL_CONFIG,
    psfModel: 'wave-monochromatic',
    hoa: { ...DEFAULT_OPTICAL_CONFIG.hoa, c3m1: 0.45 },
  };

  // Anisometropic binocular config at 96x96 where primary eye (-1.50 D -> 25px PSF -> 128 FFT)
  // and fellow eye (-4.50 D / -1.00 D -> 65px PSF -> 256 FFT) strictly have mismatched padded FFT sizes!
  const anisoConfig: OpticalConfig = {
    ...DEFAULT_OPTICAL_CONFIG,
    viewingDistanceCm: 70,
    eye: { ...DEFAULT_OPTICAL_CONFIG.eye, sphereD: -1.5, cylinderD: 0 },
    otherEye: { ...DEFAULT_OPTICAL_CONFIG.eye, sphereD: -4.5, cylinderD: -1.0, axisDeg: 90 },
  };

  const testCases: Array<{
    label: string;
    algorithmId: AlgorithmId;
    renderScale: number;
    baseSize?: number;
    hdrMaxRadiance: number;
    config: OpticalConfig;
    params: AlgorithmParams;
    simulateOtherEye?: boolean;
    requireMismatchedFellowFft?: boolean;
    /** Light-on-dark pattern: exercises the polarity-aware dark-background lift. */
    inverted?: boolean;
  }> = [
    {
      label: 'CSF-ADMM SDR 1×',
      algorithmId: 'csf-perceptual-admm',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'CSF-ADMM HDR 4×',
      algorithmId: 'csf-perceptual-admm',
      renderScale: 1,
      hdrMaxRadiance: 4.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'CSF-ADMM HiDPI 2×',
      algorithmId: 'csf-perceptual-admm',
      renderScale: 2,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'CSF-ADMM Strength 0 Identity',
      algorithmId: 'csf-perceptual-admm',
      renderScale: 1,
      hdrMaxRadiance: 2.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: { ...baseParams, strength: 0 },
    },
    {
      label: 'TV-ADMM SDR 1× + Diagnostics',
      algorithmId: 'bounded-tv-admm',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'RT-FIR Asymmetric Coma 1×',
      algorithmId: 'realtime-fir',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: comaConfig,
      params: baseParams,
    },
    {
      label: 'RT-FIR Asymmetric Coma HiDPI 2×',
      algorithmId: 'realtime-fir',
      renderScale: 2,
      hdrMaxRadiance: 1.0,
      config: comaConfig,
      params: baseParams,
    },
    {
      label: 'Legibility ADMM ±0.125 D Ensemble 1×',
      algorithmId: 'clearsight-legibility',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'Legibility ADMM HiDPI 2×',
      algorithmId: 'clearsight-legibility',
      renderScale: 2,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'Legibility ADMM Dark Page HiDPI 2× (background lift)',
      algorithmId: 'clearsight-legibility',
      renderScale: 2,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
      inverted: true,
    },
    {
      label: 'Legibility ADMM HDR 2× (low strength blend)',
      algorithmId: 'clearsight-legibility',
      renderScale: 1,
      hdrMaxRadiance: 2.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: { ...baseParams, strength: 0.15 },
    },
    {
      label: 'Legibility-RT Polychromatic ±0.25 D Ensemble 1×',
      algorithmId: 'legibility-realtime',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'Wiener-Clipped SDR 1×',
      algorithmId: 'wiener-clipped',
      renderScale: 1,
      hdrMaxRadiance: 1.0,
      config: DEFAULT_OPTICAL_CONFIG,
      params: baseParams,
    },
    {
      label: 'Fellow-Eye Anisometropia (Mismatched FFT)',
      algorithmId: 'csf-perceptual-admm',
      renderScale: 1,
      baseSize: 96,
      hdrMaxRadiance: 1.0,
      config: anisoConfig,
      params: baseParams,
      simulateOtherEye: true,
      requireMismatchedFellowFft: true,
    },
  ];

  const rows: WebGpuParityCheckRow[] = [];
  try {
    for (const tc of testCases) {
      const base = tc.baseSize ?? 64;
      const w = Math.round(base * tc.renderScale);
      const h = Math.round(base * tc.renderScale);
      const rgba = makeParityTestPattern(w, h, tc.renderScale);
      if (tc.inverted) {
        for (let i = 0; i < rgba.length; i += 4) {
          rgba[i] = 255 - rgba[i];
          rgba[i + 1] = 255 - rgba[i + 1];
          rgba[i + 2] = 255 - rgba[i + 2];
        }
      }
      const linearSrc = rgbaToLinearRgb(rgba, w, h);
      const simOther = Boolean(tc.simulateOtherEye);

      const gpuRes = await engine.processSingle({
        rgba,
        width: w,
        height: h,
        renderScale: tc.renderScale,
        maxDisplayRadiance: tc.hdrMaxRadiance,
        config: tc.config,
        algorithmId: tc.algorithmId,
        params: tc.params,
        simulateOtherEye: simOther,
      });

      const tCpu0 = performance.now();
      const previewConfig: OpticalConfig =
        tc.renderScale > 1
          ? { ...tc.config, displayPpi: tc.config.displayPpi * tc.renderScale }
          : tc.config;
      const previewMaxKernel =
        tc.renderScale > 1 ? Math.min(129, Math.round(65 * tc.renderScale) | 1) : 65;
      const cpuPreviewPsf = generatePsf(previewConfig, { maxKernelSize: previewMaxKernel });
      const cpuCssPsf =
        tc.renderScale > 1 ? generatePsf(tc.config, { maxKernelSize: 65 }) : cpuPreviewPsf;
      const cpuOut = runAlgorithm(
        tc.algorithmId,
        linearSrc,
        {
          psf: cpuPreviewPsf,
          psfEnsemble: legibilityContextEnsemble(tc.algorithmId, previewConfig, previewMaxKernel, cpuPreviewPsf),
          luminanceCdM2: previewConfig.displayLuminanceCdM2,
          maxDisplayRadiance: tc.hdrMaxRadiance,
          pixelScale: tc.renderScale,
        },
        tc.params
      );
      const cpuRet = simulateRetinalImage(cpuOut.displayed, cpuPreviewPsf, tc.hdrMaxRadiance);
      let cpuOtherRet: LinearRgbImage | null = null;
      let fellowFftMismatched = true;
      if (simOther && previewConfig.otherEye) {
        const otherPsf = generatePsf(previewConfig, {
          maxKernelSize: previewMaxKernel,
          eyeOverride: previewConfig.otherEye,
        });
        if (tc.requireMismatchedFellowFft) {
          const ws1 = createPaddedWorkspace(w, h, cpuPreviewPsf.size);
          const ws2 = createPaddedWorkspace(w, h, otherPsf.size);
          fellowFftMismatched = ws1.fftW !== ws2.fftW || ws1.fftH !== ws2.fftH;
        }
        cpuOtherRet = simulateRetinalImage(cpuOut.displayed, otherPsf, tc.hdrMaxRadiance);
      }
      const cpuMetrics = evaluateCanonicalRetinalMetrics(
        linearSrc,
        cpuRet,
        cpuPreviewPsf,
        cpuCssPsf,
        tc.renderScale,
        previewConfig.displayLuminanceCdM2,
        cpuOut.clippedFraction,
        0
      );
      const cpuMs = performance.now() - tCpu0;

      const row = evaluateWebGpuParityResult({
        label: tc.label,
        algorithmId: tc.algorithmId,
        renderScale: tc.renderScale,
        hdrMaxRadiance: tc.hdrMaxRadiance,
        strength: tc.params.strength,
        simulateOtherEye: simOther,
        gpuRes,
        cpuDisplayed: cpuOut.displayed,
        cpuRetinal: cpuRet,
        cpuOtherEyeRetinal: cpuOtherRet,
        cpuMetrics,
        cpuOut,
        cpuMs,
      });
      if (tc.requireMismatchedFellowFft && !fellowFftMismatched) {
        row.passed = false;
      }
      rows.push(row);
    }

    return {
      supported: true,
      adapterLabel: engine.adapterLabel,
      rows,
      allPassed: rows.length > 0 && rows.every((r) => r.passed),
    };
  } finally {
    if (ephemeralEngine) {
      engine.destroyWorkspace();
    }
  }
}
