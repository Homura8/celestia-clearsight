package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import kotlin.math.cos
import kotlin.math.sin

/**
 * In-shared-memory radix-2 decimation-in-time FFT over rows or columns of a complex (vec2) SSBO,
 * one workgroup per line. Same algorithm, butterfly order and double-precision twiddle tables
 * (stored as fp32) as src/optics/fft.ts, so the GPU differs from the CPU reference only by fp32
 * rounding. The inverse scales by 1/N per 1D pass like the reference.
 *
 * Optional fused "load" stages avoid separate full-buffer passes in the ADMM loop:
 *   LOAD_PLAIN        d[q]
 *   LOAD_ADMM_B       (rhoZ (z - uZ) + rhoW (div W - div U), 0)  -- builds the X-update right-hand side
 *   LOAD_SOLVE        (rhs[q] + d[q]) * invDenom[q]               -- Fourier-domain X solve
 *   LOAD_REAL_PLANE   (plane[map(q)], 0)                          -- reflect-padded real plane
 */
class GpuFft(private val maxN: Int) {
    private val programs = HashMap<Int, Int>()
    private val twiddles = HashMap<Int, Ssbo>()

    private fun program(load: Int): Int = programs.getOrPut(load) { GlUtil.computeProgram(source(load, maxN)) }

    private fun twiddle(n: Int): Ssbo = twiddles.getOrPut(n) {
        val a = FloatArray(n) // (cos, -sin) for k < n/2: forward table of the reference
        for (k in 0 until n / 2) { val t = 2 * Math.PI * k / n; a[2 * k] = cos(t).toFloat(); a[2 * k + 1] = (-sin(t)).toFloat() }
        Ssbo(n * 4L).also { it.upload(a) }
    }

    /**
     * Run a 1D FFT along every row (rows=true) or column of a w x h complex buffer bound at binding 0.
     * Extra buffers for fused loads must already be bound by the caller (bindings 2..9).
     */
    fun pass(data: Ssbo, w: Int, h: Int, rows: Boolean, inverse: Boolean, load: Int = LOAD_PLAIN, setUniforms: (Int) -> Unit = {}) {
        val n = if (rows) w else h
        require(n <= maxN && Integer.bitCount(n) == 1) { "FFT length $n unsupported (max $maxN)" }
        val p = program(load)
        GLES31.glUseProgram(p)
        data.bind(0); twiddle(n).bind(1)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uN"), n)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uLog2N"), Integer.numberOfTrailingZeros(n))
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uStride"), if (rows) 1 else w)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uLineStep"), if (rows) w else 1)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uW"), w)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "uInverse"), if (inverse) 1 else 0)
        setUniforms(p)
        GLES31.glDispatchCompute(if (rows) h else w, 1, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
    }

    private val transposeLazy = lazy { GlUtil.computeProgram(TRANSPOSE) }
    private val transposeProgram by transposeLazy

    /** out[x * h + y] = in[y * w + x] for a w x h complex buffer (32 x 32 shared-memory tiles, coalesced). */
    fun transpose(src: Ssbo, dst: Ssbo, w: Int, h: Int) {
        val p = transposeProgram
        GLES31.glUseProgram(p); src.bind(0); dst.bind(1)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uW"), w)
        GLES31.glUniform1ui(GLES31.glGetUniformLocation(p, "uH"), h)
        GLES31.glDispatchCompute((w + 31) / 32, (h + 31) / 32, 1)
        GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)
    }

    /**
     * Forward 2D FFT of the spatial w x h buffer [spatial] (destroyed) into [freq] in TRANSPOSED layout
     * (freq[kx * h + ky]): row pass, coalesced transpose, row pass. Every frequency-domain buffer of a
     * solver must use this layout; [inverse2d] consumes it. Same values as the reference's rows-then-columns.
     */
    fun forward2d(spatial: Ssbo, freq: Ssbo, w: Int, h: Int, firstLoad: Int = LOAD_PLAIN, setUniforms: (Int) -> Unit = {}) {
        pass(spatial, w, h, rows = true, inverse = false, load = firstLoad, setUniforms = setUniforms)
        transpose(spatial, freq, w, h)
        pass(freq, h, w, rows = true, inverse = false)
    }

    /** Inverse of [forward2d]: transposed spectrum [freq] (destroyed) back to the spatial buffer [spatial]. */
    fun inverse2d(freq: Ssbo, spatial: Ssbo, w: Int, h: Int, firstLoad: Int = LOAD_PLAIN, setUniforms: (Int) -> Unit = {}) {
        pass(freq, h, w, rows = true, inverse = true, load = firstLoad, setUniforms = setUniforms)
        transpose(freq, spatial, h, w)
        pass(spatial, w, h, rows = true, inverse = true)
    }

    fun release() {
        programs.values.forEach { GLES31.glDeleteProgram(it) }
        if (transposeLazy.isInitialized()) GLES31.glDeleteProgram(transposeProgram)
        twiddles.values.forEach { it.release() }
    }

    companion object {
        const val LOAD_PLAIN = 0
        const val LOAD_ADMM_B = 1
        const val LOAD_SOLVE = 2
        const val LOAD_REAL_PLANE = 3
        const val THREADS = 256

        private const val TRANSPOSE = """#version 310 es
layout(local_size_x = 32, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer S { vec2 src[]; };
layout(std430, binding = 1) writeonly buffer D { vec2 dst[]; };
uniform uint uW; uniform uint uH;
shared vec2 tile[32][33];
void main() {
    uint bx = gl_WorkGroupID.x * 32u; uint by = gl_WorkGroupID.y * 32u;
    uint tx = gl_LocalInvocationID.x; uint ty = gl_LocalInvocationID.y;
    for (uint j = ty; j < 32u; j += 8u) {
        uint x = bx + tx; uint y = by + j;
        if (x < uW && y < uH) tile[j][tx] = src[y * uW + x];
    }
    barrier();
    for (uint j = ty; j < 32u; j += 8u) {
        uint x = by + tx; uint y = bx + j;   // output is uH wide, uW tall
        if (x < uH && y < uW) dst[y * uH + x] = tile[tx][j];
    }
}"""

        private fun source(load: Int, maxN: Int) = """#version 310 es
layout(local_size_x = $THREADS) in;
layout(std430, binding = 0) buffer Data { vec2 d[]; };
layout(std430, binding = 1) readonly buffer Tw { vec2 tw[]; };
// Fused-load inputs (only referenced by the selected load stage)
layout(std430, binding = 2) readonly buffer B2 { float zs[]; };      // interior z (ADMM) or real plane (REAL_PLANE)
layout(std430, binding = 3) readonly buffer B3 { float uZ[]; };
layout(std430, binding = 4) readonly buffer B4 { vec2 wXY[]; };
layout(std430, binding = 5) readonly buffer B5 { vec2 uXY[]; };
layout(std430, binding = 6) readonly buffer B6 { int rx[]; };
layout(std430, binding = 7) readonly buffer B7 { int ry[]; };
layout(std430, binding = 8) readonly buffer B8 { vec2 rhs[]; };
layout(std430, binding = 9) readonly buffer B9 { float invDenom[]; };
uniform uint uN; uniform uint uLog2N; uniform uint uStride; uniform uint uLineStep; uniform uint uW; uniform int uInverse;
uniform uint uH; uniform uint uImgW; uniform float uRhoZ; uniform float uRhoW;
shared vec2 s[$maxN];

vec2 loadValue(uint q) {
${when (load) {
    LOAD_ADMM_B -> """    uint y = q / uW; uint x = q - y * uW;
    uint xl = (x == 0u) ? uW - 1u : x - 1u;
    uint yu = (y == 0u) ? uH - 1u : y - 1u;
    uint ql = y * uW + xl; uint qu = yu * uW + x;
    float divX = wXY[ql].x - uXY[ql].x - (wXY[q].x - uXY[q].x);
    float divY = wXY[qu].y - uXY[qu].y - (wXY[q].y - uXY[q].y);
    float z = zs[ry[y] * int(uImgW) + rx[x]];
    return vec2(uRhoZ * (z - uZ[q]) + uRhoW * (divX + divY), 0.0);"""
    LOAD_SOLVE -> """    return (rhs[q] + d[q]) * invDenom[q];"""
    LOAD_REAL_PLANE -> """    uint y = q / uW; uint x = q - y * uW;
    return vec2(zs[ry[y] * int(uImgW) + rx[x]], 0.0);"""
    else -> """    return d[q];"""
}}
}

void main() {
    uint line = gl_WorkGroupID.x;
    uint base = line * uLineStep;
    uint tid = gl_LocalInvocationID.x;
    uint shift = 32u - uLog2N;
    for (uint i = tid; i < uN; i += ${THREADS}u) {
        uint r = bitfieldReverse(i) >> shift;
        s[r] = loadValue(base + i * uStride);
    }
    barrier();
    uint halfN = uN >> 1u;
    for (uint size = 2u; size <= uN; size <<= 1u) {
        uint halfSize = size >> 1u;
        uint step = uN / size;
        for (uint t = tid; t < halfN; t += ${THREADS}u) {
            uint grp = t / halfSize;
            uint j = t - grp * halfSize;
            uint i1 = grp * size + j;
            uint i2 = i1 + halfSize;
            vec2 w = tw[j * step];
            if (uInverse == 1) w.y = -w.y;
            vec2 b = s[i2];
            vec2 v = vec2(b.x * w.x - b.y * w.y, b.x * w.y + b.y * w.x);
            vec2 a = s[i1];
            s[i2] = a - v;
            s[i1] = a + v;
        }
        barrier();
    }
    float scale = (uInverse == 1) ? 1.0 / float(uN) : 1.0;
    for (uint i = tid; i < uN; i += ${THREADS}u) d[base + i * uStride] = s[i] * scale;
}
"""
    }
}
