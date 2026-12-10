/**
 * Browser HDR / Extended Dynamic Range (EDR) capability detection and linear-light GPU presentation.
 *
 * Presentation cascade for unclamped linear radiance [0, H] (where 1.0 = SDR diffuse white):
 *   1. WebGPU `rgba16float` canvas with `toneMapping: { mode: 'extended' }` (Chrome 129+, Safari 18+):
 *      - Prefers `colorSpace: 'srgb-linear'` (direct linear radiance output).
 *      - Falls back to `colorSpace: 'srgb'` with exact unclamped extended IEC 61966-2-1 OETF.
 *      - Uploads Float32 RGBA directly to an unfilterable `rgba32float` texture and reads via `textureLoad`
 *        (zero CPU float16 packing, zero extension requirements, exact 1:1 texel parity).
 *   2. WebGL2 `RGBA16F` drawingBufferStorage + `configureHighDynamicRange({ mode: 'extended' })`.
 *   3. Standard SDR 2D canvas fallback (`Uint8ClampedArray`, strictly clamped to [0, 1]).
 */

export type HdrBackend = 'webgpu-hdr' | 'webgl2-hdr' | 'sdr-2d';

/**
 * Explicit provenance for the active upper linear-light radiance bound (1.0 = SDR diffuse white).
 * Never conflates an unverified estimate or user request with OS-reported or physically measured panel emission.
 */
export type HdrHeadroomProvenance =
  | 'sdr'
  | 'os-reported'
  | 'unverified-estimate'
  | 'user-requested'
  | 'simulated-on-sdr';

/** Conservative default HDR headroom (1 stop = 2.0× SDR white) when OS does not expose exact headroom. */
export const DEFAULT_CONSERVATIVE_HDR_HEADROOM = 2.0;

export interface EffectiveHdrState {
  effectiveMaxRadiance: number;
  usesHdrPresentation: boolean;
  provenance: HdrHeadroomProvenance;
  shortLabel: string;
  detail: string;
}

export interface HdrDisplayCapabilities {
  /** True when the OS and active monitor report `(dynamic-range: high)`. */
  dynamicRangeHigh: boolean;
  /** Detected display color gamut from CSS media queries. */
  colorGamut: 'rec2020' | 'p3' | 'srgb';
  /** Best supported HDR canvas presentation backend on this browser. */
  backend: HdrBackend;
  /** True if Tier-2 WebGL2 RGBA16F drawingBufferStorage fallback is available. */
  webgl2HdrFallbackAvailable: boolean;
  /** Color space used by the active HDR backend. */
  colorSpace: 'srgb-linear' | 'srgb';
  /** True if both the display reports `(dynamic-range: high)` AND an extended canvas surface initialized. */
  canPresentHdr: boolean;
  /** OS-reported linear HDR headroom ratio (>= 1.0) from `highDynamicRangeHeadroom`, else null. */
  detectedHeadroom: number | null;
  /** True if `window.getScreenDetails` is available for user-triggered headroom detection. */
  canRequestScreenDetails: boolean;
  /** Human-readable capability summary for honest diagnostics. */
  summary: string;
}

// Minimal runtime typings for WebGPU / experimental HDR DOM APIs so strict TS compiles cleanly
// without adding external @webgpu/types dependencies.
interface GpuAdapterLike {
  requestDevice(): Promise<GpuDeviceLike>;
}
interface GpuDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createRenderPipeline(desc: unknown): unknown;
  createBuffer(desc: { size: number; usage: number }): unknown;
  createTexture(desc: {
    size: [number, number];
    format: string;
    usage: number;
  }): GpuTextureLike;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  queue: {
    writeBuffer(buffer: unknown, offset: number, data: BufferSource): void;
    writeTexture(
      dest: { texture: GpuTextureLike },
      data: ArrayBufferView,
      layout: { bytesPerRow: number; rowsPerImage?: number },
      size: [number, number]
    ): void;
    submit(commands: unknown[]): void;
  };
  pushErrorScope?: (filter: 'validation' | 'out-of-memory' | 'internal') => void;
  popErrorScope?: () => Promise<{ message?: string } | null>;
  lost?: Promise<unknown>;
}
interface GpuTextureLike {
  createView(): unknown;
  destroy(): void;
}
interface GpuCommandEncoderLike {
  beginRenderPass(desc: unknown): {
    setPipeline(p: unknown): void;
    setBindGroup(i: number, bg: unknown): void;
    draw(count: number): void;
    end(): void;
  };
  finish(): unknown;
}
interface GpuCanvasContextLike {
  configure(desc: {
    device: GpuDeviceLike;
    format: string;
    colorSpace?: string;
    alphaMode?: string;
    toneMapping?: { mode: 'standard' | 'extended' };
  }): void;
  getConfiguration?: () => {
    format?: string;
    colorSpace?: string;
    toneMapping?: { mode?: string };
  } | null;
  getCurrentTexture(): GpuTextureLike;
  unconfigure(): void;
}
interface CanvasWithHdr extends HTMLCanvasElement {
  configureHighDynamicRange?: (opts: { mode: 'standard' | 'extended' }) => void;
}
type WebGl2WithHdr = WebGL2RenderingContext & {
  drawingBufferStorage?: (internalformat: number, width: number, height: number) => void;
};

function trySetWebGl2LinearColorSpace(gl: WebGL2RenderingContext): boolean {
  if (!('drawingBufferColorSpace' in gl)) return false;
  try {
    const rec = gl as unknown as { drawingBufferColorSpace: string };
    rec.drawingBufferColorSpace = 'srgb-linear';
    return rec.drawingBufferColorSpace === 'srgb-linear';
  } catch {
    return false;
  }
}

const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;
const GPU_TEXTURE_USAGE_COPY_DST = 0x02;
const GPU_BUFFER_USAGE_UNIFORM = 0x40;
const GPU_BUFFER_USAGE_COPY_DST = 0x08;

const WEBGPU_HDR_WGSL = /* wgsl */ `
struct Params {
  encodeExtendedSrgb: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  return vec4<f32>(pos[vid], 0.0, 1.0);
}

fn linearToExtendedSrgb(l: f32) -> f32 {
  let x = max(l, 0.0);
  if (x <= 0.0031308) {
    return 12.92 * x;
  }
  return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

@fragment
fn fsMain(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = textureDimensions(srcTex, 0);
  let coord = clamp(
    vec2<i32>(fragPos.xy),
    vec2<i32>(0, 0),
    vec2<i32>(dims) - vec2<i32>(1, 1)
  );
  let lin = max(textureLoad(srcTex, coord, 0).rgb, vec3<f32>(0.0));
  if (params.encodeExtendedSrgb == 1u) {
    return vec4<f32>(
      linearToExtendedSrgb(lin.r),
      linearToExtendedSrgb(lin.g),
      linearToExtendedSrgb(lin.b),
      1.0
    );
  }
  return vec4<f32>(lin, 1.0);
}
`;

interface SharedWebGpuState {
  device: GpuDeviceLike;
  pipeline: unknown;
  bindGroupLayout: unknown;
  colorSpace: 'srgb-linear' | 'srgb';
}

let sharedGpuPromise: Promise<SharedWebGpuState | null> | null = null;

/**
 * Strictly reads linear HDR headroom ratio (>= 1.0) from `ScreenDetailed.highDynamicRangeHeadroom`.
 * Deliberately ignores unit-ambiguous draft `hdrHeadroom` properties (where browsers differ between
 * log2 stops and linear ratios) so ClearSight never misinterprets stops as linear multipliers.
 */
export function readLinearScreenHeadroom(screenObj: unknown): number | null {
  if (!screenObj || typeof screenObj !== 'object') return null;
  const s = screenObj as Record<string, unknown>;
  if (
    typeof s.highDynamicRangeHeadroom === 'number' &&
    Number.isFinite(s.highDynamicRangeHeadroom) &&
    s.highDynamicRangeHeadroom >= 1.0
  ) {
    return clampHdrHeadroom(s.highDynamicRangeHeadroom, 'floor');
  }
  return null;
}

/**
 * Normalize an OS-reported or user-configured HDR headroom multiplier into [1.0, 12.0].
 * Use `mode = 'floor'` for OS-reported ceilings so rounding never exceeds what the OS reported.
 */
export function clampHdrHeadroom(headroom: number, mode: 'round' | 'floor' = 'round'): number {
  if (!Number.isFinite(headroom)) return 1.0;
  const stepped =
    mode === 'floor'
      ? Math.floor(headroom * 20 + 1e-9) / 20
      : Math.round(headroom * 20) / 20;
  return Math.max(1.0, Math.min(12.0, stepped));
}

/**
 * Resolve the effective linear-light upper radiance ceiling and honest provenance label.
 * Distinguishes SDR, OS-reported linear headroom (including explicit 1.0×), conservative
 * unverified estimates, explicit user-requested targets, and SDR-screen mathematical simulations.
 */
export function resolveEffectiveHdrState(args: {
  canPresentHdr: boolean;
  detectedHeadroom: number | null;
  hdrEnabled: boolean;
  userRequestedHeadroom: number;
  userModifiedHeadroom: boolean;
  simulateOnSdr: boolean;
}): EffectiveHdrState {
  const requested = clampHdrHeadroom(args.userRequestedHeadroom, 'round');

  if (args.canPresentHdr && args.hdrEnabled) {
    if (
      args.detectedHeadroom !== null &&
      Number.isFinite(args.detectedHeadroom) &&
      args.detectedHeadroom >= 1.0
    ) {
      const osMax = clampHdrHeadroom(args.detectedHeadroom, 'floor');
      if (osMax <= 1.001) {
        return {
          effectiveMaxRadiance: 1.0,
          usesHdrPresentation: false,
          provenance: 'os-reported',
          shortLabel: 'SDR 1.0× (OS reports 1.0× headroom)',
          detail:
            'OS explicitly reported 1.0× HDR headroom (no extended luminance above SDR white is currently available). Optimization stays strictly in [0, 1] SDR.',
        };
      }
      const eff = clampHdrHeadroom(Math.min(requested, osMax), 'floor');
      const isCappedByUser = args.userModifiedHeadroom && requested < osMax - 0.01;
      return {
        effectiveMaxRadiance: eff,
        usesHdrPresentation: eff > 1.001,
        provenance: isCappedByUser ? 'user-requested' : 'os-reported',
        shortLabel: isCappedByUser
          ? `HDR ${eff.toFixed(1)}× requested (OS reports ${osMax.toFixed(1)}×)`
          : `HDR ${eff.toFixed(1)}× OS-reported`,
        detail:
          'Upper radiance bound uses OS-reported ScreenDetailed.highDynamicRangeHeadroom (floored to 0.05× steps so it never exceeds the OS ceiling). Physical panel emission still depends on display brightness and OS tone mapping.',
      };
    }

    if (args.userModifiedHeadroom) {
      return {
        effectiveMaxRadiance: requested,
        usesHdrPresentation: requested > 1.001,
        provenance: 'user-requested',
        shortLabel: `HDR ${requested.toFixed(1)}× requested (OS headroom unknown)`,
        detail:
          'Display reports (dynamic-range: high), but the browser did not expose exact numeric headroom; values above the panel ceiling are tone-mapped or clipped by the OS compositor.',
      };
    }

    const est = clampHdrHeadroom(Math.min(requested, DEFAULT_CONSERVATIVE_HDR_HEADROOM), 'floor');
    return {
      effectiveMaxRadiance: est,
      usesHdrPresentation: est > 1.001,
      provenance: 'unverified-estimate',
      shortLabel: `HDR ${est.toFixed(1)}× estimated (OS headroom unknown)`,
      detail:
        'Conservative 2.0× (1-stop) default estimate because the browser does not expose exact numeric panel headroom. Raise the ceiling manually or detect OS headroom if supported.',
    };
  }

  if (!args.canPresentHdr && args.simulateOnSdr) {
    return {
      effectiveMaxRadiance: requested,
      usesHdrPresentation: false,
      provenance: 'simulated-on-sdr',
      shortLabel: `HDR ${requested.toFixed(1)}× simulated (SDR display clips at 1.0×)`,
      detail:
        'Mathematical HDR headroom simulation only. Your current display/browser surface cannot emit radiance > 1.0; emitted pixels remain clamped to SDR [0, 1].',
    };
  }

  return {
    effectiveMaxRadiance: 1.0,
    usesHdrPresentation: false,
    provenance: 'sdr',
    shortLabel: 'SDR 1.0× [0, 1]',
    detail: 'Standard Dynamic Range linear light bounded strictly in [0, 1].',
  };
}

async function initSharedWebGpuHdr(): Promise<SharedWebGpuState | null> {
  if (typeof navigator === 'undefined' || typeof document === 'undefined') return null;
  const navGpu = (navigator as unknown as { gpu?: { requestAdapter: () => Promise<GpuAdapterLike | null> } }).gpu;
  if (!navGpu || typeof navGpu.requestAdapter !== 'function') return null;

  try {
    const adapter = await navGpu.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice();

    // Probe extended tone mapping on an offscreen canvas before declaring WebGPU HDR ready
    const probe = document.createElement('canvas');
    probe.width = 2;
    probe.height = 2;
    const ctx = probe.getContext('webgpu') as GpuCanvasContextLike | null;
    if (!ctx) return null;

    let chosenColorSpace: 'srgb-linear' | 'srgb' | null = null;
    for (const cs of ['srgb-linear', 'srgb'] as const) {
      try {
        ctx.configure({
          device,
          format: 'rgba16float',
          colorSpace: cs,
          alphaMode: 'opaque',
          toneMapping: { mode: 'extended' },
        });
        const cfg = typeof ctx.getConfiguration === 'function' ? ctx.getConfiguration() : null;
        if (cfg) {
          if (cfg.toneMapping?.mode === 'extended' && (!cfg.colorSpace || cfg.colorSpace === cs)) {
            chosenColorSpace = cs;
            break;
          }
        } else {
          // Older WebGPU implementations without getConfiguration() that accepted toneMapping: 'extended'
          chosenColorSpace = cs;
          break;
        }
      } catch {
        // Try next colorSpace
      }
    }
    try {
      ctx.unconfigure();
    } catch {
      // Ignore cleanup error
    }
    if (!chosenColorSpace) return null;

    const module = device.createShaderModule({ code: WEBGPU_HDR_WGSL });
    const pipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vsMain' },
      fragment: {
        module,
        entryPoint: 'fsMain',
        targets: [{ format: 'rgba16float' }],
      },
      primitive: { topology: 'triangle-list' },
    }) as { getBindGroupLayout: (idx: number) => unknown };

    const bindGroupLayout = pipeline.getBindGroupLayout(0);

    // Reset singleton if GPU device is ever lost
    device.lost?.then(() => {
      sharedGpuPromise = null;
    });

    return { device, pipeline, bindGroupLayout, colorSpace: chosenColorSpace };
  } catch {
    return null;
  }
}

function getSharedWebGpuHdr(): Promise<SharedWebGpuState | null> {
  if (!sharedGpuPromise) {
    sharedGpuPromise = initSharedWebGpuHdr();
  }
  return sharedGpuPromise;
}

function probeWebGl2Hdr(): { supported: boolean; colorSpace: 'srgb-linear' | 'srgb' } {
  if (typeof document === 'undefined') return { supported: false, colorSpace: 'srgb' };
  try {
    const probe = document.createElement('canvas') as CanvasWithHdr;
    probe.width = 2;
    probe.height = 2;
    const gl = probe.getContext('webgl2') as WebGl2WithHdr | null;
    if (!gl || typeof gl.drawingBufferStorage !== 'function') {
      return { supported: false, colorSpace: 'srgb' };
    }
    // WebGL2 requires enabling EXT_color_buffer_float or EXT_color_buffer_half_float for RGBA16F drawingBufferStorage
    const hasFloatBuf = Boolean(
      gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
    );
    if (!hasFloatBuf) {
      return { supported: false, colorSpace: 'srgb' };
    }
    // Check RGBA32F upload support (standard in WebGL2) + RGBA16F drawing buffer
    gl.drawingBufferStorage(gl.RGBA16F, 2, 2);
    if (gl.getError() !== gl.NO_ERROR) {
      return { supported: false, colorSpace: 'srgb' };
    }
    if (typeof probe.configureHighDynamicRange === 'function') {
      try {
        probe.configureHighDynamicRange({ mode: 'extended' });
      } catch {
        // Optional hook
      }
    }
    const cs: 'srgb-linear' | 'srgb' = trySetWebGl2LinearColorSpace(gl) ? 'srgb-linear' : 'srgb';
    const lose = gl.getExtension('WEBGL_lose_context');
    lose?.loseContext();
    return { supported: true, colorSpace: cs };
  } catch {
    return { supported: false, colorSpace: 'srgb' };
  }
}

export function readSyncHdrMediaState(): {
  dynamicRangeHigh: boolean;
  colorGamut: 'rec2020' | 'p3' | 'srgb';
  detectedHeadroom: number | null;
  canRequestScreenDetails: boolean;
} {
  if (typeof window === 'undefined') {
    return {
      dynamicRangeHigh: false,
      colorGamut: 'srgb',
      detectedHeadroom: null,
      canRequestScreenDetails: false,
    };
  }
  const dynamicRangeHigh = window.matchMedia?.('(dynamic-range: high)')?.matches ?? false;
  const colorGamut = window.matchMedia?.('(color-gamut: rec2020)')?.matches
    ? 'rec2020'
    : window.matchMedia?.('(color-gamut: p3)')?.matches
      ? 'p3'
      : 'srgb';
  const detectedHeadroom = readLinearScreenHeadroom(window.screen);
  const canRequestScreenDetails = typeof (window as unknown as { getScreenDetails?: unknown }).getScreenDetails === 'function';
  return { dynamicRangeHigh, colorGamut, detectedHeadroom, canRequestScreenDetails };
}

/**
 * Asynchronously probe browser HDR canvas capability (WebGPU extended float16 -> WebGL2 RGBA16F -> SDR 2D).
 */
export async function detectHdrDisplayCapabilities(): Promise<HdrDisplayCapabilities> {
  const media = readSyncHdrMediaState();
  const gl2 = probeWebGl2Hdr();

  const gpu = await getSharedWebGpuHdr();
  if (gpu) {
    const canPresentHdr = media.dynamicRangeHigh;
    return {
      ...media,
      backend: 'webgpu-hdr',
      webgl2HdrFallbackAvailable: gl2.supported,
      colorSpace: gpu.colorSpace,
      canPresentHdr,
      summary: canPresentHdr
        ? `HDR display reported · WebGPU rgba16float extended (${gpu.colorSpace})`
        : `SDR display detected (WebGPU float16 ready if moved to an HDR screen)`,
    };
  }

  if (gl2.supported) {
    const canPresentHdr = media.dynamicRangeHigh;
    return {
      ...media,
      backend: 'webgl2-hdr',
      webgl2HdrFallbackAvailable: true,
      colorSpace: gl2.colorSpace,
      canPresentHdr,
      summary: canPresentHdr
        ? `HDR display reported · WebGL2 RGBA16F (${gl2.colorSpace})`
        : `SDR display detected (WebGL2 RGBA16F ready if moved to an HDR screen)`,
    };
  }

  return {
    ...media,
    backend: 'sdr-2d',
    webgl2HdrFallbackAvailable: false,
    colorSpace: 'srgb',
    canPresentHdr: false,
    summary: media.dynamicRangeHigh
      ? 'HDR display detected, but this browser does not expose extended float16 canvas output (using SDR [0, 1]).'
      : 'Standard SDR display ([0, 1] linear light).',
  };
}

/**
 * User-gesture helper: queries Window Management API `window.getScreenDetails()`
 * to read the active screen's exact OS-reported linear HDR headroom when supported.
 */
export async function requestExactScreenHeadroom(): Promise<number | null> {
  if (typeof window === 'undefined') return null;
  const getter = (window as unknown as { getScreenDetails?: () => Promise<{ currentScreen?: unknown }> })
    .getScreenDetails;
  if (typeof getter !== 'function') return null;
  try {
    const details = await getter();
    return readLinearScreenHeadroom(details?.currentScreen);
  } catch {
    return null;
  }
}

/**
 * Per-canvas WebGPU HDR linear-light frame presenter (rgba32float -> rgba16float extended swapchain).
 */
export class WebGpuHdrCanvasPresenter {
  private canvas: HTMLCanvasElement;
  private ctx: GpuCanvasContextLike | null = null;
  private state: SharedWebGpuState | null = null;
  private srcTex: GpuTextureLike | null = null;
  private paramBuf: unknown = null;
  private bindGroup: unknown = null;
  private texW = 0;
  private texH = 0;
  private disposed = false;
  private lost = false;
  private onContextLost?: (reason: string) => void;

  constructor(canvas: HTMLCanvasElement, onContextLost?: (reason: string) => void) {
    this.canvas = canvas;
    this.onContextLost = onContextLost;
  }

  public async renderLinearRgba(
    linearRgba: Float32Array,
    width: number,
    height: number
  ): Promise<boolean> {
    if (this.disposed || this.lost || width <= 0 || height <= 0 || linearRgba.length !== width * height * 4) {
      return false;
    }
    try {
      const state = this.state ?? (await getSharedWebGpuHdr());
      if (!state || this.disposed || this.lost) return false;
      if (!this.state) {
        this.state = state;
        state.device.lost?.then(() => {
          this.lost = true;
          sharedGpuPromise = null;
          if (!this.disposed) {
            this.onContextLost?.('WebGPU device lost');
          }
        });
      }

      const hasErrorScopes =
        typeof state.device.pushErrorScope === 'function' &&
        typeof state.device.popErrorScope === 'function';
      if (hasErrorScopes) {
        state.device.pushErrorScope!('validation');
        state.device.pushErrorScope!('out-of-memory');
        state.device.pushErrorScope!('internal');
      }

      let renderedOk = false;
      let scopeError = false;
      try {
        if (!this.ctx) {
          const ctx = this.canvas.getContext('webgpu') as GpuCanvasContextLike | null;
          if (!ctx) return false;
          this.ctx = ctx;
          ctx.configure({
            device: state.device,
            format: 'rgba16float',
            colorSpace: state.colorSpace,
            alphaMode: 'opaque',
            toneMapping: { mode: 'extended' },
          });
          const cfg = typeof ctx.getConfiguration === 'function' ? ctx.getConfiguration() : null;
          if (cfg && cfg.toneMapping?.mode !== 'extended') {
            return false;
          }
          this.paramBuf = state.device.createBuffer({
            size: 16,
            usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
          });
          const encodeFlag = state.colorSpace === 'srgb-linear' ? 0 : 1;
          state.device.queue.writeBuffer(this.paramBuf, 0, new Uint32Array([encodeFlag, 0, 0, 0]));
        }

        if (this.canvas.width !== width || this.canvas.height !== height) {
          this.canvas.width = width;
          this.canvas.height = height;
        }

        if (!this.srcTex || this.texW !== width || this.texH !== height) {
          this.srcTex?.destroy();
          this.srcTex = state.device.createTexture({
            size: [width, height],
            format: 'rgba32float',
            usage: GPU_TEXTURE_USAGE_TEXTURE_BINDING | GPU_TEXTURE_USAGE_COPY_DST,
          });
          this.texW = width;
          this.texH = height;
          this.bindGroup = state.device.createBindGroup({
            layout: state.bindGroupLayout,
            entries: [
              { binding: 0, resource: this.srcTex.createView() },
              { binding: 1, resource: { buffer: this.paramBuf } },
            ],
          });
        }

        state.device.queue.writeTexture(
          { texture: this.srcTex },
          linearRgba,
          { bytesPerRow: width * 16, rowsPerImage: height },
          [width, height]
        );

        const view = this.ctx.getCurrentTexture().createView();
        const encoder = state.device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view,
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        pass.setPipeline(this.state.pipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.draw(3);
        pass.end();
        state.device.queue.submit([encoder.finish()]);
        renderedOk = true;
      } finally {
        if (hasErrorScopes) {
          const [intErr, oomErr, valErr] = await Promise.all([
            state.device.popErrorScope!(),
            state.device.popErrorScope!(),
            state.device.popErrorScope!(),
          ]);
          if (intErr || oomErr || valErr) {
            scopeError = true;
          }
        }
      }
      return renderedOk && !scopeError;
    } catch {
      return false;
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.srcTex?.destroy();
    this.srcTex = null;
    try {
      this.ctx?.unconfigure();
    } catch {
      // Ignore cleanup error
    }
    this.ctx = null;
  }
}

const WEBGL2_HDR_VERT = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
void main() {
  gl_Position = vec4(POS[gl_VertexID], 0.0, 1.0);
}
`;

const WEBGL2_HDR_FRAG = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform ivec2 uSize;
uniform int uEncodeExtendedSrgb;
out vec4 fragColor;

vec3 linearToExtendedSrgb(vec3 l) {
  vec3 x = max(l, vec3(0.0));
  vec3 lo = 12.92 * x;
  vec3 hi = 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, step(x, vec3(0.0031308)));
}

void main() {
  // Exact integer canvas coordinates (x = 0..w-1 left-to-right, y = 0..h-1 top-to-bottom).
  // Uses int(gl_FragCoord.y) BEFORE subtracting from (uSize.y - 1) so half-integer pixel centers
  // (0.5..H-0.5) map bijectively to 0..H-1 without duplicating row 0 or omitting row H-1!
  ivec2 px = ivec2(int(gl_FragCoord.x), (uSize.y - 1) - int(gl_FragCoord.y));
  px = clamp(px, ivec2(0), uSize - ivec2(1));
  vec3 lin = max(texelFetch(uSrc, px, 0).rgb, vec3(0.0));
  if (uEncodeExtendedSrgb == 1) {
    fragColor = vec4(linearToExtendedSrgb(lin), 1.0);
  } else {
    fragColor = vec4(lin, 1.0);
  }
}
`;

/**
 * Tier-2 WebGL2 RGBA16F linear-light HDR frame presenter.
 */
export class WebGl2HdrCanvasPresenter {
  private canvas: CanvasWithHdr;
  private gl: WebGl2WithHdr | null = null;
  private program: WebGLProgram | null = null;
  private tex: WebGLTexture | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private encodeExtendedSrgb = 1;
  private allocatedW = 0;
  private allocatedH = 0;
  private contextLost = false;
  private onContextLost?: (reason: string) => void;
  private handleLostEvent = (e: Event) => {
    e.preventDefault();
    this.contextLost = true;
    this.onContextLost?.('WebGL2 context lost');
  };

  constructor(canvas: HTMLCanvasElement, onContextLost?: (reason: string) => void) {
    this.canvas = canvas as CanvasWithHdr;
    this.onContextLost = onContextLost;
    this.canvas.addEventListener('webglcontextlost', this.handleLostEvent);
  }

  private ensureInit(width: number, height: number): boolean {
    if (this.contextLost) return false;
    if (!this.gl) {
      const gl = this.canvas.getContext('webgl2', {
        alpha: true, // Required by WebGL2 spec for RGBA16F drawingBufferStorage
        antialias: false,
        depth: false,
        stencil: false,
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
      }) as WebGl2WithHdr | null;
      if (!gl || gl.isContextLost() || typeof gl.drawingBufferStorage !== 'function') return false;
      const hasFloatBuf = Boolean(
        gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
      );
      if (!hasFloatBuf) return false;
      this.gl = gl;

      if (typeof this.canvas.configureHighDynamicRange === 'function') {
        try {
          this.canvas.configureHighDynamicRange({ mode: 'extended' });
        } catch {
          // Optional hook
        }
      }

      this.encodeExtendedSrgb = trySetWebGl2LinearColorSpace(gl) ? 0 : 1;

      const compile = (type: number, src: string) => {
        const s = gl.createShader(type);
        if (!s) return null;
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
          gl.deleteShader(s);
          return null;
        }
        return s;
      };
      const vs = compile(gl.VERTEX_SHADER, WEBGL2_HDR_VERT);
      const fs = compile(gl.FRAGMENT_SHADER, WEBGL2_HDR_FRAG);
      if (!vs || !fs) return false;
      const prog = gl.createProgram();
      if (!prog) return false;
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return false;
      }
      this.program = prog;
      this.vao = gl.createVertexArray();
      this.tex = gl.createTexture();
    }

    const gl = this.gl;
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    if (this.allocatedW !== width || this.allocatedH !== height) {
      gl.drawingBufferStorage?.(gl.RGBA16F, width, height);
      if (gl.getError() !== gl.NO_ERROR) return false;
      this.allocatedW = width;
      this.allocatedH = height;
    }
    return true;
  }

  public renderLinearRgba(linearRgba: Float32Array, width: number, height: number): boolean {
    if (this.contextLost || width <= 0 || height <= 0 || linearRgba.length !== width * height * 4) {
      return false;
    }
    try {
      if (!this.ensureInit(width, height) || !this.gl || !this.program || !this.tex || this.gl.isContextLost()) {
        return false;
      }
      const gl = this.gl;

      gl.viewport(0, 0, width, height);
      gl.useProgram(this.program);
      gl.bindVertexArray(this.vao);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, linearRgba);

      gl.uniform1i(gl.getUniformLocation(this.program, 'uSrc'), 0);
      gl.uniform2i(gl.getUniformLocation(this.program, 'uSize'), width, height);
      gl.uniform1i(gl.getUniformLocation(this.program, 'uEncodeExtendedSrgb'), this.encodeExtendedSrgb);

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      return gl.getError() === gl.NO_ERROR;
    } catch {
      return false;
    }
  }

  public dispose(): void {
    this.canvas.removeEventListener('webglcontextlost', this.handleLostEvent);
    const gl = this.gl;
    if (!gl) return;
    if (this.tex) gl.deleteTexture(this.tex);
    if (this.program) gl.deleteProgram(this.program);
    if (this.vao) gl.deleteVertexArray(this.vao);
    this.tex = null;
    this.program = null;
    this.vao = null;
    this.gl = null;
  }
}

/**
 * Self-test verifying exact row-by-row top-to-bottom bijective mapping (0..H-1) in WebGl2HdrCanvasPresenter
 * (regression guard against half-pixel gl_FragCoord.y off-by-one row duplication/omission).
 */
export function verifyWebGl2HdrRowMapping(): {
  supported: boolean;
  passed: boolean;
  maxRowErr: number;
  firstRowOk: boolean;
  lastRowOk: boolean;
} {
  if (typeof document === 'undefined') {
    return { supported: false, passed: false, maxRowErr: 1, firstRowOk: false, lastRowOk: false };
  }
  const w = 4;
  const h = 8;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const presenter = new WebGl2HdrCanvasPresenter(canvas);

  // Encode distinct linear row ramp [0.05 .. 0.95] across rows 0..7
  const src = new Float32Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const val = (y + 0.5) / h;
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      src[idx] = val;
      src[idx + 1] = val;
      src[idx + 2] = val;
      src[idx + 3] = 1.0;
    }
  }

  const ok = presenter.renderLinearRgba(src, w, h);
  if (!ok) {
    presenter.dispose();
    return { supported: false, passed: false, maxRowErr: 1, firstRowOk: false, lastRowOk: false };
  }

  const gl = canvas.getContext('webgl2');
  if (!gl) {
    presenter.dispose();
    return { supported: false, passed: false, maxRowErr: 1, firstRowOk: false, lastRowOk: false };
  }
  const readback = new Float32Array(w * h * 4);
  gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, readback);
  // Determine whether presenter encoded linear or extended sRGB
  const cs = (gl as unknown as { drawingBufferColorSpace?: string }).drawingBufferColorSpace;
  const isLinear = cs === 'srgb-linear';
  const expectedVal = (lin: number) =>
    isLinear ? lin : lin <= 0.0031308 ? 12.92 * lin : 1.055 * Math.pow(lin, 1 / 2.4) - 0.055;

  let maxRowErr = 0;
  let firstRowOk = true;
  let lastRowOk = true;
  // gl.readPixels row 0 is bottom (canvas y = h - 1), row h - 1 is top (canvas y = 0)
  for (let y = 0; y < h; y++) {
    const glRow = h - 1 - y;
    const got = readback[glRow * w * 4];
    const exp = expectedVal((y + 0.5) / h);
    const err = Math.abs(got - exp);
    if (err > maxRowErr) maxRowErr = err;
    if (y === 0 && err > 0.02) firstRowOk = false;
    if (y === h - 1 && err > 0.02) lastRowOk = false;
  }
  presenter.dispose();
  return {
    supported: true,
    passed: maxRowErr < 0.02 && firstRowOk && lastRowOk,
    maxRowErr,
    firstRowOk,
    lastRowOk,
  };
}
