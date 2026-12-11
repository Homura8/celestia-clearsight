package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import dev.celestia.clearsight.engine.algorithms.CompactInverseKernel

/**
 * Direct-form GLES compute executor for Legibility-RT (port of applyCompactKernel): one achromatic
 * kernel shared by R, G and B, true 2D convolution with clamped borders, explicit display affine and
 * 0.04 soft knee. Strength 0 (isIdentity) is bypassed by the caller.
 */
class GpuFir(kernel: CompactInverseKernel) {
    private val maxDisplayRadiance = kernel.maxRadiance
    val size = kernel.size.also { require(it <= GpuKernels.FIR_MAX_K) { "FIR $it exceeds ${GpuKernels.FIR_MAX_K} taps" } }
    private val affine = kernel.resolveAffine()
    private val taps = Ssbo(size * size * 4L).also { it.upload(kernel.channels[0]) }
    private val program = GlUtil.computeProgram(GpuKernels.FIR)

    fun run(src: LinearTexture, out: LinearTexture) {
        val p = program
        GLES31.glUseProgram(p)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0); GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, src.id)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "uSrc"), 0)
        taps.bind(1)
        GLES31.glBindImageTexture(2, out.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES31.GL_RGBA32F)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "uImgW"), src.width)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "uImgH"), src.height)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(p, "uK"), size)
        GLES31.glUniform1f(GLES31.glGetUniformLocation(p, "uCLow"), affine.cLow.toFloat())
        GLES31.glUniform1f(GLES31.glGetUniformLocation(p, "uCSpan"), affine.cSpan.toFloat())
        GLES31.glUniform1f(GLES31.glGetUniformLocation(p, "uMax"), maxOf(1.0, maxDisplayRadiance).toFloat())
        GLES31.glDispatchCompute((src.width + 15) / 16, (src.height + 15) / 16, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT or GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_FRAMEBUFFER_BARRIER_BIT)
    }

    fun release() { taps.release(); GLES31.glDeleteProgram(program) }
}
