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
  designCompactInverseKernel,
  runAlgorithm,
  simulateRetinalImage,
} from '../algorithms';
import { evaluateRetinalMetrics } from '../metrics/metrics';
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
import type { SingleProcessResponse } from '../worker/computeWorker';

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
  lost?: Promise<unknown>;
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

// 12. Crop padded complex buffer real part into planar [0, maxVal] (with optional headroom/blend for Wiener clipped)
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
  _p0: f32,
  _p1: f32,
};

@group(0) @binding(0) var<storage, read> fftWorkBuf: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> srcBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> outPlanar: array<f32>;
@group(0) @binding(3) var<uniform> p: CropParams;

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

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = p.width * p.height;
  let i = gid.x;
  let ch = gid.y;
  if (i >= n || ch >= 3u) { return; }

  let chOff = ch * n;
  if (p.isIdentity == 1u) {
    outPlanar[chOff + i] = srcBuf[chOff + i];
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
  outPlanar[chOff + i] = softKneeRange(sumVal, p.maxVal, 0.04);
}
`;

export const WEBGPU_SUPPORTED_ALGORITHMS = new Set<AlgorithmId>([
  'unmodified',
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
}

interface WorkspaceBuffers {
  width: number;
  height: number;
  fftW: number;
  fftH: number;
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
  stagingDisplayed: WgpuBuffer;
  stagingUnmodRet: WgpuBuffer;
  stagingCompRet: WgpuBuffer;
  fftRowFwdU: WgpuBuffer;
  fftColFwdU: WgpuBuffer;
  fftRowInvU: WgpuBuffer;
  fftColInvU: WgpuBuffer;
}

function downsampleLinear2x(img: LinearRgbImage): LinearRgbImage {
  const dw = img.width >> 1;
  const dh = img.height >> 1;
  const r = new Float32Array(dw * dh);
  const g = new Float32Array(dw * dh);
  const b = new Float32Array(dw * dh);
  const w = img.width;
  for (let y = 0; y < dh; y++) {
    const r0 = (y * 2) * w;
    const r1 = r0 + w;
    const dst = y * dw;
    for (let x = 0; x < dw; x++) {
      const x0 = x * 2;
      r[dst + x] = 0.25 * (img.r[r0 + x0] + img.r[r0 + x0 + 1] + img.r[r1 + x0] + img.r[r1 + x0 + 1]);
      g[dst + x] = 0.25 * (img.g[r0 + x0] + img.g[r0 + x0 + 1] + img.g[r1 + x0] + img.g[r1 + x0 + 1]);
      b[dst + x] = 0.25 * (img.b[r0 + x0] + img.b[r0 + x0 + 1] + img.b[r1 + x0] + img.b[r1 + x0 + 1]);
    }
  }
  return { width: dw, height: dh, r, g, b };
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

export class WebGpuOpticalEngine {
  private device: WgpuDevice;
  private pipes: Pipelines;
  private wsBuf: WorkspaceBuffers | null = null;
  private cachedPsfKey: string | null = null;
  private cachedPreviewPsf: PsfResult | null = null;
  private cachedCssPsf: PsfResult | null = null;
  private busyQueue: Promise<void> = Promise.resolve();
  public readonly adapterLabel: string;

  private constructor(device: WgpuDevice, pipes: Pipelines, adapterLabel: string) {
    this.device = device;
    this.pipes = pipes;
    this.adapterLabel = adapterLabel;
  }

  public static async create(): Promise<WebGpuOpticalEngine | null> {
    if (typeof navigator === 'undefined') return null;
    const navGpu = (
      navigator as unknown as {
        gpu?: {
          requestAdapter: (opts?: { powerPreference?: string }) => Promise<{
            requestDevice: () => Promise<WgpuDevice>;
            info?: { vendor?: string; architecture?: string; description?: string };
          } | null>;
        };
      }
    ).gpu;
    if (!navGpu || typeof navGpu.requestAdapter !== 'function') return null;

    try {
      const adapter = await navGpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const device = await adapter.requestDevice();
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
      };
      const info = adapter.info;
      const label = [info?.vendor, info?.architecture, info?.description]
        .filter(Boolean)
        .join(' ')
        .trim() || 'WebGPU Compute';
      return new WebGpuOpticalEngine(device, pipes, label);
    } catch {
      return null;
    }
  }

  private ensureWorkspace(width: number, height: number, fftW: number, fftH: number): WorkspaceBuffers {
    if (
      this.wsBuf &&
      this.wsBuf.width === width &&
      this.wsBuf.height === height &&
      this.wsBuf.fftW === fftW &&
      this.wsBuf.fftH === fftH
    ) {
      return this.wsBuf;
    }
    if (this.wsBuf) {
      for (const b of Object.values(this.wsBuf)) {
        if (b && typeof b === 'object' && 'destroy' in b) {
          (b as WgpuBuffer).destroy();
        }
      }
      this.wsBuf = null;
    }

    const n3Bytes = 3 * width * height * 4;
    const total3F32Bytes = 3 * fftW * fftH * 4;
    const total3Vec2Bytes = 3 * fftW * fftH * 8;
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
      stagingDisplayed: mkBuf(n3Bytes, readback),
      stagingUnmodRet: mkBuf(n3Bytes, readback),
      stagingCompRet: mkBuf(n3Bytes, readback),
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
    inverse: boolean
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
    p1.dispatchWorkgroups(wsBuf.fftH, 3, 1);
    p1.end();

    const p2 = encoder.beginComputePass();
    p2.setPipeline(this.pipes.fft1d);
    p2.setBindGroup(0, bgCol);
    p2.dispatchWorkgroups(wsBuf.fftW, 3, 1);
    p2.end();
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
    const cropU = this.makeUniform(new Uint8Array(cropData));
    temps.push(cropU);

    const bgCrop = this.device.createBindGroup({
      layout: this.pipes.cropPlanar.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
        { binding: 1, resource: { buffer: srcPlanarBuf } },
        { binding: 2, resource: { buffer: outPlanarBuf } },
        { binding: 3, resource: { buffer: cropU } },
      ],
    });
    const pCrop = encoder.beginComputePass();
    pCrop.setPipeline(this.pipes.cropPlanar);
    pCrop.setBindGroup(0, bgCrop);
    pCrop.dispatchWorkgroups(Math.ceil(n / 256), 3, 1);
    pCrop.end();
  }

  /**
   * Run full optical pre-compensation + identical-PSF retinal simulation on WebGPU.
   * Returns null if this algorithm/size should fall back to the CPU worker.
   */
  public async processSingle(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    renderScale: number;
    maxDisplayRadiance: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
  }): Promise<SingleProcessResponse | null> {
    if (!WEBGPU_SUPPORTED_ALGORITHMS.has(args.algorithmId)) return null;

    // Serialize GPU workspace access cleanly across overlapping calls
    let release!: () => void;
    const prev = this.busyQueue;
    this.busyQueue = new Promise<void>((res) => {
      release = res;
    });
    await prev;

    const temps: WgpuBuffer[] = [];
    try {
      const t0 = performance.now();
      const { width, height, renderScale, config, algorithmId, params } = args;
      const maxVal = Math.max(1.0, args.maxDisplayRadiance);
      const previewConfig: OpticalConfig =
        renderScale > 1 ? { ...config, displayPpi: config.displayPpi * renderScale } : config;
      const previewMaxKernel = renderScale > 1 ? Math.min(129, Math.round(65 * renderScale) | 1) : 65;

      // Reuse cached PSFs across strength/algorithm/polarity/HDR drags (saves ~55 ms CPU per update!)
      const psfKey = `${computeOpticalFingerprint(config)}|${renderScale}`;
      let previewPsf: PsfResult;
      let cssPsf: PsfResult;
      if (this.cachedPsfKey === psfKey && this.cachedPreviewPsf && this.cachedCssPsf) {
        previewPsf = this.cachedPreviewPsf;
        cssPsf = this.cachedCssPsf;
      } else {
        previewPsf = generatePsf(previewConfig, { maxKernelSize: previewMaxKernel });
        cssPsf = renderScale > 1 ? generatePsf(config, { maxKernelSize: 65 }) : previewPsf;
        this.cachedPsfKey = psfKey;
        this.cachedPreviewPsf = previewPsf;
        this.cachedCssPsf = cssPsf;
      }

      const ws = createPaddedWorkspace(width, height, previewPsf.size);
      if (ws.fftW > 1024 || ws.fftH > 1024) {
        return null; // Fall back to CPU worker for extreme FFT sizes > 1024
      }

      const wsBuf = this.ensureWorkspace(width, height, ws.fftW, ws.fftH);
      const n = width * height;
      const planeSize = ws.fftW * ws.fftH;
      const total3 = 3 * planeSize;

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
        const baseLambda = params.tvWeight * (1.5 - 0.8 * effStrength);
        const lambdaR = Math.max(1e-4, baseLambda * (useCsf ? 1.05 : 1.0));
        const lambdaG = Math.max(1e-4, baseLambda);
        const lambdaB = Math.max(1e-4, baseLambda * (useCsf ? 1.35 : 1.0));
        const rhoZ = 0.08 + 0.35 * (1 - effStrength);
        const rhoWR = Math.max(0.04, lambdaR * 14);
        const rhoWG = Math.max(0.04, lambdaG * 14);
        const rhoWB = Math.max(0.04, lambdaB * 14);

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
        pTarget.dispatchWorkgroups(Math.ceil(planeSize / 256), 3, 1);
        pTarget.end();

        this.encodeFft2d(encoder, wsBuf.tHatBuf, wsBuf, false);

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
        pSpec.dispatchWorkgroups(Math.ceil(planeSize / 256), 3, 1);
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
        const scatU = this.makeUniform(new Uint32Array([width, height, ws.pad, ws.fftW, ws.fftH, 0, 0, 0]));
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
        const wgPlane = Math.ceil(planeSize / 256);
        const wgTotal3 = Math.ceil(total3 / 256);
        const wgInterior = Math.ceil(n / 256);

        for (let iter = 0; iter < iterationsUsed; iter++) {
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

          const pW = encoder.beginComputePass();
          pW.setPipeline(this.pipes.admmUpdateW);
          pW.setBindGroup(0, bgW);
          pW.dispatchWorkgroups(wgPlane, 3, 1);
          pW.end();
        }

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
      } else if (algorithmId === 'realtime-fir') {
        const compact = designCompactInverseKernel(
          previewPsf,
          params,
          previewConfig.displayLuminanceCdM2,
          15,
          maxVal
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

        const cLow = compact.headroom * 0.65;
        const topReserve = Math.max(0, compact.headroom - (maxVal - 1.0));
        const cSpan = 1.0 - topReserve - cLow;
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
          ],
        });
        const pFir = encoder.beginComputePass();
        pFir.setPipeline(this.pipes.realtimeFir);
        pFir.setBindGroup(0, bgFir);
        pFir.dispatchWorkgroups(Math.ceil(n / 256), 3, 1);
        pFir.end();
      } else if (algorithmId === 'wiener-clipped') {
        const effectiveK = Math.max(0.002, params.wienerReg * Math.pow(1.4 - strength, 2.2));
        const smoothGamma = params.tvWeight * 2.5;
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
        pPad.dispatchWorkgroups(Math.ceil(planeSize / 256), 3, 1);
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
        pMul.dispatchWorkgroups(Math.ceil(total3 / 256), 1, 1);
        pMul.end();

        this.encodeFft2d(encoder, wsBuf.fftWorkBuf, wsBuf, true);

        const head = params.contrastHeadroom * strength;
        const topReserve = Math.max(0, head - (maxVal - 1.0));
        const scale = 1 - head - topReserve;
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
        cF32[7] = scale;
        cF32[8] = strength < 0.25 ? strength / 0.25 : 1.0;
        cF32[9] = maxVal;
        const cropU = this.makeUniform(new Uint8Array(cropData));
        temps.push(cropU);
        const bgCrop = this.device.createBindGroup({
          layout: this.pipes.cropPlanar.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: wsBuf.fftWorkBuf } },
            { binding: 1, resource: { buffer: wsBuf.srcBuf } },
            { binding: 2, resource: { buffer: wsBuf.displayedBuf } },
            { binding: 3, resource: { buffer: cropU } },
          ],
        });
        const pCrop = encoder.beginComputePass();
        pCrop.setPipeline(this.pipes.cropPlanar);
        pCrop.setBindGroup(0, bgCrop);
        pCrop.dispatchWorkgroups(Math.ceil(n / 256), 3, 1);
        pCrop.end();
      }

      // 3. Identical-PSF retinal simulation on GPU for BOTH unmodified & compensated
      this.encodeConvolveToPlanar(encoder, wsBuf.srcBuf, wsBuf.unmodRetBuf, wsBuf, ws.pad, 1.0, 1.0, temps);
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

      // Copy GPU outputs to staging readback buffers
      const n3Bytes = 3 * n * 4;
      encoder.copyBufferToBuffer(wsBuf.displayedBuf, 0, wsBuf.stagingDisplayed, 0, n3Bytes);
      encoder.copyBufferToBuffer(wsBuf.unmodRetBuf, 0, wsBuf.stagingUnmodRet, 0, n3Bytes);
      encoder.copyBufferToBuffer(wsBuf.compRetBuf, 0, wsBuf.stagingCompRet, 0, n3Bytes);

      this.device.queue.submit([encoder.finish()]);

      await Promise.all([
        wsBuf.stagingDisplayed.mapAsync(GPUMapMode_READ),
        wsBuf.stagingUnmodRet.mapAsync(GPUMapMode_READ),
        wsBuf.stagingCompRet.mapAsync(GPUMapMode_READ),
      ]);

      const dispFlat = new Float32Array(wsBuf.stagingDisplayed.getMappedRange()).slice();
      const unmodRetFlat = new Float32Array(wsBuf.stagingUnmodRet.getMappedRange()).slice();
      const compRetFlat = new Float32Array(wsBuf.stagingCompRet.getMappedRange()).slice();
      wsBuf.stagingDisplayed.unmap();
      wsBuf.stagingUnmodRet.unmap();
      wsBuf.stagingCompRet.unmap();

      const gpuComputeMs = performance.now() - t0;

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

      // Evaluate simulated retinal metrics on canonical CSS resolution when HiDPI 2x
      // (avoids 250ms scalar JS 1024x1024 CSF FFT while keeping metrics scale-invariant!)
      const useDown2x = renderScale === 2 && width % 2 === 0 && height % 2 === 0;
      const mSrc = useDown2x ? downsampleLinear2x(linearSrc) : linearSrc;
      const mUnmod = useDown2x ? downsampleLinear2x(unmodRetImg) : unmodRetImg;
      const mComp = useDown2x ? downsampleLinear2x(compRetImg) : compRetImg;
      const mPsf = useDown2x ? cssPsf : previewPsf;

      const unmodMetrics = evaluateRetinalMetrics(
        mSrc,
        mUnmod,
        mPsf,
        config.displayLuminanceCdM2,
        0,
        0
      );
      const compMetrics = evaluateRetinalMetrics(
        mSrc,
        mComp,
        mPsf,
        config.displayLuminanceCdM2,
        clippedFraction,
        gpuComputeMs
      );

      // Optional fellow-eye retinal simulation (reuses GPU convolution if requested)
      let otherEyeRetinalRgba: Uint8ClampedArray | null = null;
      if (args.simulateOtherEye && previewConfig.otherEye) {
        const otherPsf = generatePsf(previewConfig, {
          maxKernelSize: previewMaxKernel,
          eyeOverride: previewConfig.otherEye,
        });
        const otherWs = createPaddedWorkspace(width, height, otherPsf.size);
        if (otherWs.fftW === ws.fftW && otherWs.fftH === ws.fftH) {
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
          otherEyeRetinalRgba = linearRgbToRgba(splitPlanar3(otherFlat, width, height));
        }
      }

      const displayedRgba = linearRgbToRgba(displayedImg);
      const displayedLinearRgba =
        maxVal > 1.001 ? linearRgbToFloat32Rgba(displayedImg, maxVal) : null;
      const unmodifiedRetinalRgba = linearRgbToRgba(unmodRetImg);
      const compensatedRetinalRgba = linearRgbToRgba(compRetImg);

      return {
        type: 'single-result',
        requestId: 0,
        width,
        height,
        renderScale,
        maxDisplayRadiance: maxVal,
        peakRadiance: hdrStats.peakRadiance,
        hdrPixelFraction: hdrStats.hdrPixelFraction,
        psf: cssPsf,
        previewPsf,
        displayedRgba,
        displayedLinearRgba,
        unmodifiedRetinalRgba,
        compensatedRetinalRgba,
        otherEyeRetinalRgba,
        unmodifiedMetrics: unmodMetrics,
        compensatedMetrics: compMetrics,
        preClipMin: 0,
        preClipMax: hdrStats.peakRadiance,
        iterationsUsed,
        computeBackend: 'webgpu',
      };
    } catch (err) {
      console.warn('WebGPU optical engine failed, falling back to CPU worker:', err);
      return null;
    } finally {
      for (const b of temps) b.destroy();
      release();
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
  algorithmId: AlgorithmId;
  hdrMaxRadiance: number;
  maxDisplayedByteErr: number;
  maxRetinalByteErr: number;
  maxLinearHdrErr: number;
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
 * Independently verify WebGPU compute engine outputs pixel-for-pixel against the CPU TypeScript
 * reference across CSF-ADMM, TV-ADMM, RT-FIR (with asymmetric coma), and Wiener Clipped (SDR + HDR).
 */
export async function runWebGpuParityVerification(): Promise<WebGpuParityReport> {
  const engine = await getSharedWebGpuOpticalEngine();
  if (!engine) {
    return { supported: false, adapterLabel: 'WebGPU unavailable', rows: [], allPassed: false };
  }

  const w = 128;
  const h = 128;
  const rgba = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const isStroke = (x % 14 < 3 && y % 20 < 14) || (y % 20 === 6 && x % 14 < 8);
      const val = isStroke ? 20 : 242;
      rgba[idx] = val;
      rgba[idx + 1] = val;
      rgba[idx + 2] = val;
      rgba[idx + 3] = 255;
    }
  }
  const linearSrc = rgbaToLinearRgb(rgba, w, h);

  const testCases: Array<{
    algorithmId: AlgorithmId;
    hdrMaxRadiance: number;
    config: OpticalConfig;
  }> = [
    { algorithmId: 'csf-perceptual-admm', hdrMaxRadiance: 1.0, config: DEFAULT_OPTICAL_CONFIG },
    { algorithmId: 'csf-perceptual-admm', hdrMaxRadiance: 4.0, config: DEFAULT_OPTICAL_CONFIG },
    { algorithmId: 'bounded-tv-admm', hdrMaxRadiance: 1.0, config: DEFAULT_OPTICAL_CONFIG },
    {
      algorithmId: 'realtime-fir',
      hdrMaxRadiance: 1.0,
      config: {
        ...DEFAULT_OPTICAL_CONFIG,
        psfModel: 'wave-monochromatic',
        hoa: { ...DEFAULT_OPTICAL_CONFIG.hoa, c3m1: 0.45 },
      },
    },
    { algorithmId: 'wiener-clipped', hdrMaxRadiance: 1.0, config: DEFAULT_OPTICAL_CONFIG },
  ];

  const params: AlgorithmParams = {
    strength: 0.78,
    contrastHeadroom: 0.12,
    wienerReg: 0.025,
    tvWeight: 0.007,
    admmIterations: 12,
    jiBalance: 0.55,
    unsharpAmount: 1.4,
    unsharpSigmaPx: 2.2,
    highContrastGain: 1.35,
  };

  const rows: WebGpuParityCheckRow[] = [];
  for (const tc of testCases) {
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
    if (!gpuRes) {
      rows.push({
        algorithmId: tc.algorithmId,
        hdrMaxRadiance: tc.hdrMaxRadiance,
        maxDisplayedByteErr: 255,
        maxRetinalByteErr: 255,
        maxLinearHdrErr: Infinity,
        gpuMs: 0,
        cpuMs: 0,
        passed: false,
      });
      continue;
    }

    const tCpu0 = performance.now();
    const cpuPsf = generatePsf(tc.config, { maxKernelSize: 65 });
    const cpuOut = runAlgorithm(
      tc.algorithmId,
      linearSrc,
      {
        psf: cpuPsf,
        luminanceCdM2: tc.config.displayLuminanceCdM2,
        maxDisplayRadiance: tc.hdrMaxRadiance,
      },
      params
    );
    const cpuRet = simulateRetinalImage(cpuOut.displayed, cpuPsf, tc.hdrMaxRadiance);
    const cpuMs = performance.now() - tCpu0;

    const cpuDispRgba = linearRgbToRgba(cpuOut.displayed);
    const cpuRetRgba = linearRgbToRgba(cpuRet);
    let maxDispErr = 0;
    let maxRetErr = 0;
    for (let i = 0; i < cpuDispRgba.length; i++) {
      const de = Math.abs(gpuRes.displayedRgba[i] - cpuDispRgba[i]);
      const re = Math.abs(gpuRes.compensatedRetinalRgba[i] - cpuRetRgba[i]);
      if (de > maxDispErr) maxDispErr = de;
      if (re > maxRetErr) maxRetErr = re;
    }

    let maxLinErr = 0;
    if (tc.hdrMaxRadiance > 1.001 && gpuRes.displayedLinearRgba) {
      const cpuLin = linearRgbToFloat32Rgba(cpuOut.displayed, tc.hdrMaxRadiance);
      for (let i = 0; i < cpuLin.length; i++) {
        const le = Math.abs(gpuRes.displayedLinearRgba[i] - cpuLin[i]);
        if (le > maxLinErr) maxLinErr = le;
      }
    }

    const passed = maxDispErr <= 2 && maxRetErr <= 2 && maxLinErr <= 0.01;
    rows.push({
      algorithmId: tc.algorithmId,
      hdrMaxRadiance: tc.hdrMaxRadiance,
      maxDisplayedByteErr: maxDispErr,
      maxRetinalByteErr: maxRetErr,
      maxLinearHdrErr: maxLinErr,
      gpuMs: gpuRes.compensatedMetrics.computeTimeMs,
      cpuMs,
      passed,
    });
  }

  return {
    supported: true,
    adapterLabel: engine.adapterLabel,
    rows,
    allPassed: rows.length > 0 && rows.every((r) => r.passed),
  };
}
