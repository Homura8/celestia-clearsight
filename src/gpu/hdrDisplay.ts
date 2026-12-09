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

export interface HdrDisplayCapabilities {
  /** True when the OS and active monitor report `(dynamic-range: high)`. */
  dynamicRangeHigh: boolean;
  /** Detected display color gamut from CSS media queries. */
  colorGamut: 'rec2020' | 'p3' | 'srgb';
  /** Best supported HDR canvas presentation backend on this browser. */
  backend: HdrBackend;
  /** Color space used by the active HDR backend. */
  colorSpace: 'srgb-linear' | 'srgb';
  /** True if both the display is HDR-capable AND a true HDR canvas surface is available. */
  canPresentHdr: boolean;
  /** OS-reported linear HDR headroom ratio (>= 1.0) if exposed, else null. */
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

function readScreenHeadroomFromObject(screenObj: unknown): number | null {
  if (!screenObj || typeof screenObj !== 'object') return null;
  const s = screenObj as Record<string, unknown>;
  // Draft W3C ScreenDetailed.highDynamicRangeHeadroom (linear ratio >= 1.0)
  if (typeof s.highDynamicRangeHeadroom === 'number' && Number.isFinite(s.highDynamicRangeHeadroom)) {
    const val = s.highDynamicRangeHeadroom;
    if (val >= 1.0) return Math.min(16.0, val);
  }
  // Newer W3C draft ScreenDetailed.hdrHeadroom (may be log2 stops >= 0 or linear ratio >= 1)
  if (typeof s.hdrHeadroom === 'number' && Number.isFinite(s.hdrHeadroom)) {
    const val = s.hdrHeadroom;
    // In stops encoding, 0 = SDR (1x), 1..4 = 2x..16x; if value is strictly in (0, 0.99] it is stops.
    if (val > 0 && val < 1.0) return Math.min(16.0, Math.pow(2, val));
    if (val >= 1.0) return Math.min(16.0, val);
  }
  return null;
}

/**
 * Normalize an OS-reported or user-configured HDR headroom multiplier into [1.0, 12.0].
 */
export function clampHdrHeadroom(headroom: number): number {
  if (!Number.isFinite(headroom)) return 1.0;
  return Math.max(1.0, Math.min(12.0, Math.round(headroom * 20) / 20));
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
  const detectedHeadroom = readScreenHeadroomFromObject(window.screen);
  const canRequestScreenDetails = typeof (window as unknown as { getScreenDetails?: unknown }).getScreenDetails === 'function';
  return { dynamicRangeHigh, colorGamut, detectedHeadroom, canRequestScreenDetails };
}

/**
 * Asynchronously probe browser HDR canvas capability (WebGPU extended float16 -> WebGL2 RGBA16F -> SDR 2D).
 */
export async function detectHdrDisplayCapabilities(): Promise<HdrDisplayCapabilities> {
  const media = readSyncHdrMediaState();

  const gpu = await getSharedWebGpuHdr();
  if (gpu) {
    const canPresentHdr = media.dynamicRangeHigh;
    return {
      ...media,
      backend: 'webgpu-hdr',
      colorSpace: gpu.colorSpace,
      canPresentHdr,
      summary: canPresentHdr
        ? `HDR display active · WebGPU rgba16float extended (${gpu.colorSpace})`
        : `SDR display detected (WebGPU float16 ready if moved to an HDR screen)`,
    };
  }

  const gl2 = probeWebGl2Hdr();
  if (gl2.supported) {
    const canPresentHdr = media.dynamicRangeHigh;
    return {
      ...media,
      backend: 'webgl2-hdr',
      colorSpace: gl2.colorSpace,
      canPresentHdr,
      summary: canPresentHdr
        ? `HDR display active · WebGL2 RGBA16F (${gl2.colorSpace})`
        : `SDR display detected (WebGL2 RGBA16F ready if moved to an HDR screen)`,
    };
  }

  return {
    ...media,
    backend: 'sdr-2d',
    colorSpace: 'srgb',
    canPresentHdr: false,
    summary: media.dynamicRangeHigh
      ? 'HDR display detected, but this browser does not expose extended float16 canvas output (using SDR [0, 1]).'
      : 'Standard SDR display ([0, 1] linear light).',
  };
}

/**
 * User-gesture helper: queries Window Management API `window.getScreenDetails()`
 * to read the active screen's exact OS-reported HDR headroom when supported.
 */
export async function requestExactScreenHeadroom(): Promise<number | null> {
  if (typeof window === 'undefined') return null;
  const getter = (window as unknown as { getScreenDetails?: () => Promise<{ currentScreen?: unknown }> })
    .getScreenDetails;
  if (typeof getter !== 'function') return null;
  try {
    const details = await getter();
    return readScreenHeadroomFromObject(details?.currentScreen);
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

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  public async renderLinearRgba(
    linearRgba: Float32Array,
    width: number,
    height: number
  ): Promise<boolean> {
    if (this.disposed || width <= 0 || height <= 0 || linearRgba.length !== width * height * 4) {
      return false;
    }
    const state = this.state ?? (await getSharedWebGpuHdr());
    if (!state || this.disposed) return false;
    this.state = state;

    if (!this.ctx) {
      const ctx = this.canvas.getContext('webgpu') as GpuCanvasContextLike | null;
      if (!ctx) return false;
      this.ctx = ctx;
      try {
        ctx.configure({
          device: state.device,
          format: 'rgba16float',
          colorSpace: state.colorSpace,
          alphaMode: 'opaque',
          toneMapping: { mode: 'extended' },
        });
      } catch {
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
    return true;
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
  ivec2 px = ivec2(gl_FragCoord.x, float(uSize.y - 1) - gl_FragCoord.y);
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

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas as CanvasWithHdr;
  }

  private ensureInit(width: number, height: number): boolean {
    if (!this.gl) {
      const gl = this.canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
      }) as WebGl2WithHdr | null;
      if (!gl || typeof gl.drawingBufferStorage !== 'function') return false;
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
      this.allocatedW = width;
      this.allocatedH = height;
    }
    return true;
  }

  public renderLinearRgba(linearRgba: Float32Array, width: number, height: number): boolean {
    if (width <= 0 || height <= 0 || linearRgba.length !== width * height * 4) return false;
    if (!this.ensureInit(width, height) || !this.gl || !this.program || !this.tex) return false;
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
    return true;
  }

  public dispose(): void {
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
