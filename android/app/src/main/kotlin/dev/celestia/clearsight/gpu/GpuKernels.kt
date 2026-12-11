package dev.celestia.clearsight.gpu

/**
 * GLSL ES 3.10 compute kernels for the GPU executors. Conventions shared with the CPU reference:
 * planes are row-major with row 0 = image top; padded grids use reflect maps rx[fftW], ry[fftH];
 * reflected copies of an interior pixel are the Cartesian product of CSR column/row copy lists.
 */
object GpuKernels {
    const val LOCAL = 256
    private const val HEADER = "#version 310 es\nprecision highp float;\nprecision highp int;\nlayout(local_size_x = $LOCAL) in;\n"

    /** Fill a vec2 buffer with zeros. */
    val ZERO_VEC2 = HEADER + """
layout(std430, binding = 0) writeonly buffer D { vec2 d[]; };
uniform uint uCount;
void main() { uint i = gl_GlobalInvocationID.x; if (i < uCount) d[i] = vec2(0.0); }"""

    /** Fill a float buffer with zeros. */
    val ZERO_FLOAT = HEADER + """
layout(std430, binding = 0) writeonly buffer D { float d[]; };
uniform uint uCount;
void main() { uint i = gl_GlobalInvocationID.x; if (i < uCount) d[i] = 0.0; }"""

    /** Zero-phase-centred PSF scatter into a cleared complex buffer (port of kernelToOtf placement). */
    val SCATTER_PSF = HEADER + """
layout(std430, binding = 0) buffer D { vec2 d[]; };
layout(std430, binding = 1) readonly buffer K { float k[]; };
uniform int uK; uniform int uW; uniform int uH;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= uK * uK) return;
    int y = i / uK; int x = i - y * uK; int halfK = (uK - 1) / 2;
    int ty = ((y - halfK) % uH + uH) % uH;
    int tx = ((x - halfK) % uW + uW) % uW;
    d[ty * uW + tx] = vec2(k[i], 0.0);
}"""

    /** Accumulate p |K|^2 and p K of one ensemble member OTF. */
    val ACCUMULATE_SPECTRA = HEADER + """
layout(std430, binding = 0) readonly buffer O { vec2 otf[]; };
layout(std430, binding = 1) buffer H2 { float h2[]; };
layout(std430, binding = 2) buffer KB { vec2 kbar[]; };
uniform uint uCount; uniform float uP;
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= uCount) return;
    vec2 o = otf[i];
    h2[i] += uP * dot(o, o);
    kbar[i] += uP * o;
}"""

    /**
     * Barten CSF weight (port of normalizedCsfWeight; algebraically rearranged a u e^{-bu} sqrt(1 + c e^{bu})
     * = a u sqrt(e^{-2bu} + c e^{-bu}) for fp32 range) and the ADMM Fourier coefficients:
     *   invDenom = 1 / (w^2 E|K|^2 + rhoZ + rhoW (|Dx|^2 + |Dy|^2)),  P = w^2 conj(E K).
     * |D|^2 = 2 - 2 cos(theta) is evaluated as 4 sin^2(theta / 2) (identical, no fp32 cancellation).
     * Outputs use the transposed spectral layout of GpuFft.forward2d.
     */
    val ADMM_COEFFS = HEADER + """
layout(std430, binding = 0) readonly buffer H2 { float h2[]; };
layout(std430, binding = 1) readonly buffer KB { vec2 kbar[]; };
layout(std430, binding = 2) writeonly buffer ID { float invDenom[]; };
layout(std430, binding = 3) writeonly buffer PP { vec2 pre[]; };
uniform uint uW; uniform uint uH; uniform float uDfX; uniform float uDfY;
uniform float uA0; uniform float uB; uniform float uPeak; uniform float uFloor; uniform float uX0;
uniform float uRhoZ; uniform float uRhoW;
const float PI = 3.14159265358979;
float csfWeight(float u) {
    if (u <= 0.0) return 1.0;
    float t = 1.0 + u / 3.0;
    float a = uA0 / (1.0 + 12.0 / (uX0 * t * t));
    float bu = uB * u;
    if (bu > 100.0) return uFloor;
    float s = a * u * sqrt(exp(-2.0 * bu) + 0.06 * exp(-bu));
    return clamp(s / uPeak, uFloor, 1.0);
}
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= uW * uH) return;
    uint x = i / uH; uint y = i - x * uH;   // transposed spectral layout: i = kx * H + ky
    int sy = (y <= uH / 2u) ? int(y) : int(y) - int(uH);
    int sx = (x <= uW / 2u) ? int(x) : int(x) - int(uW);
    float w = csfWeight(length(vec2(float(sx) * uDfX, float(sy) * uDfY)));
    float w2 = w * w;
    float sx2 = sin(PI * float(x) / float(uW)); float sy2 = sin(PI * float(y) / float(uH));
    float d2 = 4.0 * (sx2 * sx2 + sy2 * sy2);
    invDenom[i] = 1.0 / (w2 * h2[i] + uRhoZ + uRhoW * d2);
    vec2 k = kbar[i];
    pre[i] = vec2(w2 * k.x, -w2 * k.y);
}"""

    /** rhs = P * T_hat (complex), in place on the T_hat buffer. */
    val COMPLEX_MUL_INPLACE = HEADER + """
layout(std430, binding = 0) buffer T { vec2 t[]; };
layout(std430, binding = 1) readonly buffer PP { vec2 pre[]; };
uniform uint uCount;
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= uCount) return;
    vec2 a = t[i]; vec2 p = pre[i];
    t[i] = vec2(p.x * a.x - p.y * a.y, p.x * a.y + p.y * a.x);
}"""

    /** Source luminance and contrast-scaled target from the linear input texture. */
    val LEGIBILITY_PREPARE = HEADER + """
layout(binding = 0) uniform highp sampler2D uSrc;
layout(std430, binding = 1) writeonly buffer SY { float srcY[]; };
layout(std430, binding = 2) writeonly buffer ZS { float zs[]; };
uniform int uImgW; uniform int uImgH; uniform float uLo; uniform float uAlpha;
void main() {
    int i = int(gl_GlobalInvocationID.x); if (i >= uImgW * uImgH) return;
    int y = i / uImgW; int x = i - y * uImgW;
    vec3 c = texelFetch(uSrc, ivec2(x, y), 0).rgb;
    float yv = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    srcY[i] = yv;
    zs[i] = uLo + uAlpha * yv;
}"""

    /**
     * Polarity-aware target, step 1: Gaussian low-pass of the source luminance spectrum (transposed
     * spectral layout i = kx * H + ky), exp(-2 pi^2 sigma^2 |f|^2) with f in cycles per sample.
     */
    val BACKGROUND_GAUSS = HEADER + """
layout(std430, binding = 0) buffer F { vec2 fq[]; };
uniform uint uW; uniform uint uH; uniform float uSigma;
void main() {
    uint i = gl_GlobalInvocationID.x; if (i >= uW * uH) return;
    uint x = i / uH; uint y = i - x * uH;
    float fx = float((x <= uW / 2u) ? int(x) : int(x) - int(uW)) / float(uW);
    float fy = float((y <= uH / 2u) ? int(y) : int(y) - int(uH)) / float(uH);
    fq[i] *= exp(-19.7392088 * uSigma * uSigma * (fx * fx + fy * fy));
}"""

    /** Step 2: add lift = amp (1 - smoothstep(lo, hi, B)) of the local mean luminance B to the interior target. */
    val BACKGROUND_LIFT = HEADER + """
layout(std430, binding = 0) readonly buffer X { vec2 xb[]; };
layout(std430, binding = 1) buffer ZS { float zs[]; };
uniform int uImgW; uniform int uImgH; uniform int uW; uniform int uPad;
uniform float uAmp; uniform float uEdgeLo; uniform float uEdgeHi;
void main() {
    int p = int(gl_GlobalInvocationID.x); if (p >= uImgW * uImgH) return;
    int py = p / uImgW; int px = p - py * uImgW;
    float b = xb[(py + uPad) * uW + px + uPad].x;
    float t = clamp((b - uEdgeLo) / (uEdgeHi - uEdgeLo), 0.0, 1.0);
    zs[p] += uAmp * (1.0 - t * t * (3.0 - 2.0 * t));
}"""

    /**
     * Exact Euclidean projection onto the reflect-consistent box (port of projectReflectBoxInPlace):
     * z_p = clip(mean over reflected copies q of (x_q + uZ_q), 0, H).
     */
    val PROJECT = HEADER + """
layout(std430, binding = 0) readonly buffer X { vec2 xb[]; };
layout(std430, binding = 1) readonly buffer UZ { float uZ[]; };
layout(std430, binding = 2) writeonly buffer ZS { float zs[]; };
layout(std430, binding = 3) readonly buffer XO { int xOff[]; };
layout(std430, binding = 4) readonly buffer XI { int xIdx[]; };
layout(std430, binding = 5) readonly buffer YO { int yOff[]; };
layout(std430, binding = 6) readonly buffer YI { int yIdx[]; };
uniform int uImgW; uniform int uImgH; uniform int uW; uniform float uMax;
void main() {
    int p = int(gl_GlobalInvocationID.x); if (p >= uImgW * uImgH) return;
    int py = p / uImgW; int px = p - py * uImgW;
    float sum = 0.0; float cnt = 0.0;
    for (int a = yOff[py]; a < yOff[py + 1]; a++) {
        int row = yIdx[a] * uW;
        for (int b = xOff[px]; b < xOff[px + 1]; b++) {
            int q = row + xIdx[b];
            sum += xb[q].x + uZ[q];
            cnt += 1.0;
        }
    }
    zs[p] = clamp(sum / cnt, 0.0, uMax);
}"""

    /** Dual update of the Z block and the TV (W) block with isotropic shrinkage; optional residual^2 output. */
    val DUAL_TV = HEADER + """
layout(std430, binding = 0) readonly buffer X { vec2 xb[]; };
layout(std430, binding = 1) buffer UZ { float uZ[]; };
layout(std430, binding = 2) readonly buffer ZS { float zs[]; };
layout(std430, binding = 3) buffer WXY { vec2 wXY[]; };
layout(std430, binding = 4) buffer UXY { vec2 uXY[]; };
layout(std430, binding = 5) readonly buffer RX { int rx[]; };
layout(std430, binding = 6) readonly buffer RY { int ry[]; };
layout(std430, binding = 7) writeonly buffer R2 { float res2[]; };
uniform uint uW; uniform uint uH; uniform int uImgW; uniform float uThresh; uniform int uDiag;
void main() {
    uint q = gl_GlobalInvocationID.x; if (q >= uW * uH) return;
    uint y = q / uW; uint x = q - y * uW;
    uint xn = (x == uW - 1u) ? 0u : x + 1u;
    uint yn = (y == uH - 1u) ? 0u : y + 1u;
    float xv = xb[q].x;
    float z = zs[ry[y] * uImgW + rx[x]];
    float dz = xv - z;
    uZ[q] += dz;
    float gx = xb[y * uW + xn].x - xv;
    float gy = xb[yn * uW + x].x - xv;
    vec2 u = uXY[q];
    vec2 v = vec2(gx, gy) + u;
    float mag = length(v);
    vec2 nw = (mag > uThresh) ? v * ((mag - uThresh) / mag) : vec2(0.0);
    wXY[q] = nw;
    uXY[q] = u + vec2(gx, gy) - nw;
    if (uDiag == 1) { vec2 r = vec2(gx, gy) - nw; res2[q] = dz * dz + dot(r, r); }
}"""

    /** Crop the solved luminance (already clipped by the projection), blend and re-add scaled chroma. */
    val LEGIBILITY_FINALIZE = HEADER + """
layout(binding = 0) uniform highp sampler2D uSrc;
layout(std430, binding = 1) readonly buffer SY { float srcY[]; };
layout(std430, binding = 2) readonly buffer ZS { float zs[]; };
layout(rgba32f, binding = 3) writeonly uniform highp image2D uOut;
uniform int uImgW; uniform int uImgH; uniform float uStrength; uniform float uChroma; uniform float uMax;
void main() {
    int i = int(gl_GlobalInvocationID.x); if (i >= uImgW * uImgH) return;
    int y = i / uImgW; int x = i - y * uImgW;
    vec3 c = texelFetch(uSrc, ivec2(x, y), 0).rgb;
    float sy = srcY[i];
    float yv = zs[i];
    if (uStrength < 1.0) yv = sy * (1.0 - uStrength) + yv * uStrength;
    vec3 o = clamp(vec3(yv) + (c - vec3(sy)) * uChroma, 0.0, uMax);
    imageStore(uOut, ivec2(x, y), vec4(o, 1.0));
}"""

    /** Workgroup min/max/sum partial reduction for diagnostics (never on the frame path). */
    val REDUCE_INTERIOR_MINMAX = HEADER + """
layout(std430, binding = 0) readonly buffer X { vec2 xb[]; };
layout(std430, binding = 1) writeonly buffer P { vec2 part[]; };
uniform int uImgW; uniform int uImgH; uniform int uW; uniform int uPad;
shared vec2 s[$LOCAL];
void main() {
    int i = int(gl_GlobalInvocationID.x);
    vec2 m = vec2(3.4e38, -3.4e38);
    if (i < uImgW * uImgH) { int y = i / uImgW; int x = i - y * uImgW; float v = xb[(y + uPad) * uW + x + uPad].x; m = vec2(v, v); }
    s[gl_LocalInvocationID.x] = m; barrier();
    for (uint st = ${LOCAL / 2}u; st > 0u; st >>= 1u) {
        if (gl_LocalInvocationID.x < st) { vec2 o = s[gl_LocalInvocationID.x + st]; vec2 c = s[gl_LocalInvocationID.x]; s[gl_LocalInvocationID.x] = vec2(min(c.x, o.x), max(c.y, o.y)); }
        barrier();
    }
    if (gl_LocalInvocationID.x == 0u) part[gl_WorkGroupID.x] = s[0];
}"""

    val REDUCE_SUM = HEADER + """
layout(std430, binding = 0) readonly buffer X { float v[]; };
layout(std430, binding = 1) writeonly buffer P { float part[]; };
uniform uint uCount;
shared float s[$LOCAL];
void main() {
    uint i = gl_GlobalInvocationID.x;
    s[gl_LocalInvocationID.x] = (i < uCount) ? v[i] : 0.0; barrier();
    for (uint st = ${LOCAL / 2}u; st > 0u; st >>= 1u) { if (gl_LocalInvocationID.x < st) s[gl_LocalInvocationID.x] += s[gl_LocalInvocationID.x + st]; barrier(); }
    if (gl_LocalInvocationID.x == 0u) part[gl_WorkGroupID.x] = s[0];
}"""

    /**
     * Single-pass linear-light FIR (port of applyCompactKernel): true 2D convolution (-dx, -dy) with
     * clamped borders, display affine out = cLow + cSpan (K * src), 0.04 soft knee into [0, H].
     * One kernel shared by R, G and B (Legibility-RT keeps achromatic content exactly achromatic).
     */
    /** Largest FIR the direct kernel accepts (reference/WebGL cap). */
    const val FIR_MAX_K = 29

    /**
     * Single-pass linear-light FIR (port of applyCompactKernel): true 2D convolution (-dx, -dy) with
     * clamped borders, display affine out = cLow + cSpan (K * src), 0.04 soft knee into [0, H].
     * One kernel shared by R, G and B (Legibility-RT keeps achromatic content exactly achromatic).
     * Direct texture fetches: on Adreno 830 this measured 2.7x faster than a shared-memory tiled
     * variant (117 vs 314 ms at 1440x3200, 29x29), the texture cache outperforming local memory.
     */
    val FIR = "#version 310 es\nprecision highp float;\nprecision highp int;\nlayout(local_size_x = 16, local_size_y = 16) in;\n" + """
layout(binding = 0) uniform highp sampler2D uSrc;
layout(std430, binding = 1) readonly buffer K { float k[]; };
layout(rgba32f, binding = 2) writeonly uniform highp image2D uOut;
uniform int uImgW; uniform int uImgH; uniform int uK; uniform float uCLow; uniform float uCSpan; uniform float uMax;
float softKnee(float v, float hi, float knee) {
    if (v <= 0.0) return 0.0;
    if (v >= hi) return hi;
    if (v < knee) { float t = v / knee; return knee * (t * t * (2.0 - t)); }
    if (v > hi - knee) { float t = (hi - v) / knee; return hi - knee * (t * t * (2.0 - t)); }
    return v;
}
void main() {
    ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    if (g.x >= uImgW || g.y >= uImgH) return;
    int halfK = (uK - 1) / 2;
    vec3 acc = vec3(0.0);
    for (int ky = 0; ky < uK; ky++) {
        int sy = clamp(g.y - (ky - halfK), 0, uImgH - 1);
        int kr = ky * uK;
        for (int kx = 0; kx < uK; kx++) {
            int sx = clamp(g.x - (kx - halfK), 0, uImgW - 1);
            acc += texelFetch(uSrc, ivec2(sx, sy), 0).rgb * k[kr + kx];
        }
    }
    vec3 s = vec3(uCLow) + uCSpan * acc;
    imageStore(uOut, g, vec4(softKnee(s.r, uMax, 0.04), softKnee(s.g, uMax, 0.04), softKnee(s.b, uMax, 0.04), 1.0));
}"""

    /** Decode the captured sRGB frame (external OES texture) to linear light with the exact 8-bit EOTF table. */
    const val DECODE_FS = """#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES uTex0;
uniform mat4 uTex;
uniform float uLut[256];
uniform vec2 uSize;     // processing size
uniform int uFactor;    // integer box-downsample factor (1 = native)
uniform vec2 uInSize;   // capture size
out vec4 o;
void main() {
    // Processing pixel (x, y), y from the image top: framebuffer row r is stored as texture row r,
    // and every compute kernel treats texture row 0 as the image top, so row r = image row r.
    vec2 pix = gl_FragCoord.xy - 0.5;
    vec3 acc = vec3(0.0);
    for (int j = 0; j < uFactor; j++) for (int i = 0; i < uFactor; i++) {
        vec2 src = pix * float(uFactor) + vec2(float(i) + 0.5, float(j) + 0.5);
        vec2 uv = vec2(src.x / uInSize.x, 1.0 - src.y / uInSize.y);
        vec3 c = texture(uTex0, (uTex * vec4(uv, 0.0, 1.0)).xy).rgb;
        ivec3 k = ivec3(round(clamp(c, 0.0, 1.0) * 255.0));
        acc += vec3(uLut[k.r], uLut[k.g], uLut[k.b]);
    }
    o = vec4(acc / float(uFactor * uFactor), 1.0);
}"""

    /** Luminance thumbnail of the captured frame for change detection (4 point samples per texel). */
    const val THUMB_FS = """#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES uTex0;
uniform mat4 uTex;
uniform vec2 uThumbSize;
out vec4 o;
void main() {
    float acc = 0.0;
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        vec2 t = (gl_FragCoord.xy - 0.5 + (vec2(float(i), float(j)) + 0.5) * 0.5) / uThumbSize;
        vec3 c = texture(uTex0, (uTex * vec4(t.x, 1.0 - t.y, 0.0, 1.0)).xy).rgb;
        acc += dot(c, vec3(0.2126, 0.7152, 0.0722));
    }
    o = vec4(acc * 0.25, 0.0, 0.0, 1.0);
}"""

    /** Count thumbnail texels whose luminance changed by more than uThresh (atomic counter in an SSBO). */
    val THUMB_DIFF = HEADER + """
layout(binding = 0) uniform highp sampler2D uA;
layout(binding = 1) uniform highp sampler2D uB;
layout(std430, binding = 2) buffer C { uint changed; };
uniform int uW; uniform int uH; uniform float uThresh;
void main() {
    int i = int(gl_GlobalInvocationID.x); if (i >= uW * uH) return;
    ivec2 p = ivec2(i % uW, i / uW);
    if (abs(texelFetch(uA, p, 0).r - texelFetch(uB, p, 0).r) > uThresh) atomicAdd(changed, 1u);
}"""

    /** Encode linear light to the 8-bit sRGB overlay with the exact IEC 61966-2-1 OETF (SDR: clamp to [0, 1]). */
    const val ENCODE_FS = """#version 310 es
precision highp float;
uniform highp sampler2D uLin;
uniform vec2 uOutSize;   // overlay size
uniform vec2 uLinSize;   // processing size
uniform int uNearest;
out vec4 o;
float oetf(float l) { float x = clamp(l, 0.0, 1.0); return x <= 0.0031308 ? 12.92 * x : 1.055 * pow(x, 1.0 / 2.4) - 0.055; }
void main() {
    vec2 top = vec2(gl_FragCoord.x, uOutSize.y - gl_FragCoord.y); // pixel centre, y from top
    vec3 c;
    if (uNearest == 1) c = texelFetch(uLin, ivec2(top * uLinSize / uOutSize), 0).rgb;
    else c = texture(uLin, top / uOutSize).rgb;
    o = vec4(oetf(c.r), oetf(c.g), oetf(c.b), 1.0);
}"""
}
