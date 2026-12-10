import { CompactInverseKernel, compactKernelAffine } from '../algorithms/realtimeKernel';

/**
 * Real-time WebGL2 linear-light spatial pre-compensation filter.
 *
 * Executes an exact IEC 61966-2-1 sRGB -> linear -> headroom -> 15x15 RGB FIR convolution ->
 * soft-knee [0,1] preservation -> linear -> sRGB pass on the GPU.
 *
 * Mirrors the exact single-pass shader architecture portable to Android OpenGL ES 3.0 /
 * Vulkan / Android 13+ AGSL RenderEffect for 60 fps screen-wide accessibility filtering.
 */

const VERTEX_SHADER = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;

uniform sampler2D uSource;
uniform sampler2D uKernel; // 15x15 RGBA32F (r=kR, g=kG, b=kB)
uniform ivec2 uSrcSize;
uniform int uKernelSize;
uniform float uCLow;  // display affine out = cLow + cSpan * (K * src), from compactKernelAffine()
uniform float uCSpan;
uniform float uMaxRadiance; // 1.0 = SDR [0, 1], >1.0 = HDR headroom [0, H]
uniform int uHdrOutputMode; // 0 = clamped SDR sRGB, 1 = linear extended, 2 = unclamped extended sRGB
uniform float uBlend; // 0 = exact unmodified identity (bypasses soft-knee), 1 = pre-compensated

in vec2 vUv;
out vec4 fragColor;

vec3 srgbToLinear(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(hi, lo, lessThanEqual(c, vec3(0.04045)));
}

vec3 linearToSrgb(vec3 l) {
  vec3 c = clamp(l, 0.0, 1.0);
  vec3 lo = 12.92 * c;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, lessThanEqual(c, vec3(0.0031308)));
}

vec3 linearToExtendedSrgb(vec3 l) {
  vec3 c = max(l, vec3(0.0));
  vec3 lo = 12.92 * c;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, lessThanEqual(c, vec3(0.0031308)));
}

float softKnee(float v, float maxVal) {
  if (v <= 0.0) return 0.0;
  if (v >= maxVal) return maxVal;
  float k = 0.04;
  if (v < k) {
    float t = v / k;
    return k * (t * t * (2.0 - t));
  }
  if (v > maxVal - k) {
    float t = (maxVal - v) / k;
    return maxVal - k * (t * t * (2.0 - t));
  }
  return v;
}

void main() {
  int halfK = uKernelSize / 2;
  float maxVal = max(1.0, uMaxRadiance);
  float cLow = uCLow;
  float cSpan = uCSpan;

  // Exact integer canvas coordinates (x = 0..w-1 left-to-right, y = 0..h-1 top-to-bottom)
  ivec2 px = ivec2(int(gl_FragCoord.x), (uSrcSize.y - 1) - int(gl_FragCoord.y));
  ivec2 maxCoord = uSrcSize - ivec2(1);

  vec3 origSrgb = texelFetch(uSource, clamp(px, ivec2(0), maxCoord), 0).rgb;
  if (uBlend <= 0.0001) {
    if (uHdrOutputMode == 1) {
      fragColor = vec4(srgbToLinear(origSrgb), 1.0);
    } else {
      fragColor = vec4(origSrgb, 1.0);
    }
    return;
  }
  vec3 origLin = srgbToLinear(origSrgb);

  vec3 acc = vec3(0.0);
  // Exact 2D spatial CONVOLUTION: (I * g)[x, y] = sum_{dx, dy} I[x - dx, y - dy] * g[dx, dy]
  // Loop ceiling 31 supports both 15x15 (1x CSS) and up to 29x29 (2x HiDPI) scaled FIR kernels.
  for (int ky = 0; ky < 31; ky++) {
    if (ky >= uKernelSize) break;
    int dy = ky - halfK;
    for (int kx = 0; kx < 31; kx++) {
      if (kx >= uKernelSize) break;
      int dx = kx - halfK;
      ivec2 sampleCoord = clamp(px - ivec2(dx, dy), ivec2(0), maxCoord);
      vec3 sampleLin = cLow + cSpan * srgbToLinear(texelFetch(uSource, sampleCoord, 0).rgb);
      vec3 w = texelFetch(uKernel, ivec2(kx, ky), 0).rgb;
      acc += sampleLin * w;
    }
  }

  vec3 compLin = vec3(softKnee(acc.r, maxVal), softKnee(acc.g, maxVal), softKnee(acc.b, maxVal));
  vec3 finalLin = mix(origLin, compLin, uBlend);
  if (uHdrOutputMode == 1) {
    fragColor = vec4(max(finalLin, vec3(0.0)), 1.0);
  } else if (uHdrOutputMode == 2) {
    fragColor = vec4(linearToExtendedSrgb(finalLin), 1.0);
  } else {
    fragColor = vec4(linearToSrgb(finalLin), 1.0);
  }
}
`;

export interface WebGlRenderStats {
  supported: boolean;
  gpuFrameTimeMs: number; // Isolated fragment shader draw microbenchmark (ms)
  uploadAndDrawMs: number; // Texture upload + fragment draw + gl.finish() (ms)
  estimatedFps: number;
  width: number;
  height: number;
  rendererInfo: string;
  benchmarkCaveat: string;
}

export class WebGl2PrecompRenderer {
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private srcTex: WebGLTexture | null = null;
  private kernelTex: WebGLTexture | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private rendererInfo = 'Unavailable';

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
    });
    if (!gl) return;
    // Check float texture support (core in WebGL2 for R/RGBA32F with NEAREST filtering!)
    this.gl = gl;
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    this.rendererInfo = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL))
      : String(gl.getParameter(gl.RENDERER));
    this.initPipeline(gl);
  }

  public isSupported(): boolean {
    return this.gl !== null && this.program !== null;
  }

  public getRendererInfo(): string {
    return this.rendererInfo;
  }

  private compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader | null {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, source);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error('WebGL2 shader compile error:', gl.getShaderInfoLog(sh));
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  private initPipeline(gl: WebGL2RenderingContext): void {
    const vs = this.compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('WebGL2 link error:', gl.getProgramInfoLog(prog));
      return;
    }
    this.program = prog;
    this.vao = gl.createVertexArray();

    this.srcTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    this.kernelTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.kernelTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  }

  public render(
    sourceCanvas: HTMLCanvasElement,
    kernel: CompactInverseKernel,
    blend: number = 1.0,
    benchmarkPasses: number = 16
  ): WebGlRenderStats {
    const gl = this.gl;
    const caveat =
      'Isolated WebGL2 draw microbenchmark on host GPU; excludes screen capture, compositor synchronization, and mobile thermal/memory overhead.';
    if (!gl || !this.program || !this.srcTex || !this.kernelTex) {
      return {
        supported: false,
        gpuFrameTimeMs: 0,
        uploadAndDrawMs: 0,
        estimatedFps: 0,
        width: sourceCanvas.width,
        height: sourceCanvas.height,
        rendererInfo: this.rendererInfo,
        benchmarkCaveat: caveat,
      };
    }

    const w = sourceCanvas.width;
    const h = sourceCanvas.height;
    const maxRadiance = Math.max(1.0, kernel.maxRadiance ?? 1.0);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    let hdrOutputMode = 0;
    const glExt = gl as WebGL2RenderingContext & {
      drawingBufferStorage?: (internalformat: number, width: number, height: number) => void;
    };
    const canvasExt = this.canvas as HTMLCanvasElement & {
      configureHighDynamicRange?: (opts: { mode: 'standard' | 'extended' }) => void;
    };
    if (
      maxRadiance > 1.001 &&
      typeof glExt.drawingBufferStorage === 'function' &&
      Boolean(
        gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float')
      )
    ) {
      try {
        glExt.drawingBufferStorage(gl.RGBA16F, w, h);
        canvasExt.configureHighDynamicRange?.({ mode: 'extended' });
        if ('drawingBufferColorSpace' in gl) {
          try {
            const rec = gl as unknown as { drawingBufferColorSpace: string };
            rec.drawingBufferColorSpace = 'srgb-linear';
            hdrOutputMode = rec.drawingBufferColorSpace === 'srgb-linear' ? 1 : 2;
          } catch {
            hdrOutputMode = 2;
          }
        } else {
          hdrOutputMode = 2;
        }
      } catch {
        hdrOutputMode = 0;
      }
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    // Pack R/G/B FIR kernels into RGBA32F texture
    const kSize = kernel.size;
    const kData = new Float32Array(kSize * kSize * 4);
    for (let i = 0; i < kSize * kSize; i++) {
      kData[i * 4] = kernel.channels[0][i];
      kData[i * 4 + 1] = kernel.channels[1][i];
      kData[i * 4 + 2] = kernel.channels[2][i];
      kData[i * 4 + 3] = 1.0;
    }
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.kernelTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, kSize, kSize, 0, gl.RGBA, gl.FLOAT, kData);
    gl.uniform1i(gl.getUniformLocation(this.program, 'uKernel'), 1);

    gl.uniform2i(gl.getUniformLocation(this.program, 'uSrcSize'), w, h);
    gl.uniform1i(gl.getUniformLocation(this.program, 'uKernelSize'), kSize);
    const { cLow, cSpan } = compactKernelAffine(kernel, maxRadiance);
    gl.uniform1f(gl.getUniformLocation(this.program, 'uCLow'), cLow);
    gl.uniform1f(gl.getUniformLocation(this.program, 'uCSpan'), cSpan);
    gl.uniform1f(gl.getUniformLocation(this.program, 'uMaxRadiance'), maxRadiance);
    gl.uniform1i(gl.getUniformLocation(this.program, 'uHdrOutputMode'), hdrOutputMode);
    // Bypass soft-knee completely when kernel is exact identity (strength == 0)
    const effectiveBlend = kernel.isIdentity ? 0.0 : Math.max(0, Math.min(1, blend));
    gl.uniform1f(gl.getUniformLocation(this.program, 'uBlend'), effectiveBlend);

    // Measure texture upload + draw + sync (closer to dynamic frame update cost)
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.srcTex);
    gl.uniform1i(gl.getUniformLocation(this.program, 'uSource'), 0);

    const tUpload0 = performance.now();
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.finish();
    const uploadAndDrawMs = performance.now() - tUpload0;

    // Measure isolated shader draw cost across benchmarkPasses
    const passes = Math.max(1, benchmarkPasses);
    const t0 = performance.now();
    for (let p = 0; p < passes; p++) {
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    gl.finish();
    const dt = (performance.now() - t0) / passes;

    return {
      supported: true,
      gpuFrameTimeMs: dt,
      uploadAndDrawMs,
      estimatedFps: uploadAndDrawMs > 0.05 ? Math.min(240, 1000 / uploadAndDrawMs) : 240,
      width: w,
      height: h,
      rendererInfo: this.rendererInfo,
      benchmarkCaveat: caveat,
    };
  }

  /**
   * Read back rendered WebGL2 RGBA framebuffer pixels in top-to-bottom canvas row order
   * (for live GPU vs. CPU numerical parity verification).
   */
  public readPixelsTopDown(): Uint8ClampedArray | null {
    const gl = this.gl;
    if (!gl) return null;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const bottomUp = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bottomUp);
    const topDown = new Uint8ClampedArray(w * h * 4);
    const rowBytes = w * 4;
    for (let y = 0; y < h; y++) {
      const srcOff = (h - 1 - y) * rowBytes;
      topDown.set(bottomUp.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
    }
    return topDown;
  }

  public dispose(): void {
    const gl = this.gl;
    if (!gl) return;
    if (this.srcTex) gl.deleteTexture(this.srcTex);
    if (this.kernelTex) gl.deleteTexture(this.kernelTex);
    if (this.program) gl.deleteProgram(this.program);
    if (this.vao) gl.deleteVertexArray(this.vao);
    this.gl = null;
  }
}
