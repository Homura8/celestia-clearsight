package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Shader storage buffer owned by the GL thread. Sizes are in bytes. */
class Ssbo(val bytes: Long) {
    val id: Int
    init {
        require(bytes in 1..Int.MAX_VALUE) { "SSBO too large: $bytes" }
        val t = IntArray(1)
        GLES31.glGenBuffers(1, t, 0); id = t[0]
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
        GLES31.glBufferData(GLES31.GL_SHADER_STORAGE_BUFFER, bytes.toInt(), null, GLES31.GL_DYNAMIC_COPY)
        GlUtil.checkError("glBufferData ${bytes / 1_048_576} MiB")
    }
    fun bind(binding: Int) = GLES31.glBindBufferBase(GLES31.GL_SHADER_STORAGE_BUFFER, binding, id)
    fun upload(data: FloatArray) = upload(floatsToBuffer(data))
    fun upload(data: IntArray) {
        val b = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder())
        b.asIntBuffer().put(data); upload(b)
    }
    fun upload(b: ByteBuffer) {
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
        GLES31.glBufferSubData(GLES31.GL_SHADER_STORAGE_BUFFER, 0, b.capacity(), b)
    }
    /** Debug/test readback only; never used on the frame path. */
    fun readFloats(count: Int): FloatArray {
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
        val mapped = GLES31.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, count * 4, GLES31.GL_MAP_READ_BIT) as ByteBuffer
        val out = FloatArray(count)
        mapped.order(ByteOrder.nativeOrder()).asFloatBuffer().get(out)
        GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        return out
    }
    /** Small synchronous readback (e.g. an atomic counter). */
    fun readInts(count: Int): IntArray {
        GLES31.glMemoryBarrier(GLES31.GL_BUFFER_UPDATE_BARRIER_BIT)
        GLES31.glBindBuffer(GLES31.GL_SHADER_STORAGE_BUFFER, id)
        val mapped = GLES31.glMapBufferRange(GLES31.GL_SHADER_STORAGE_BUFFER, 0, count * 4, GLES31.GL_MAP_READ_BIT) as ByteBuffer
        val out = IntArray(count)
        mapped.order(ByteOrder.nativeOrder()).asIntBuffer().get(out)
        GLES31.glUnmapBuffer(GLES31.GL_SHADER_STORAGE_BUFFER)
        return out
    }
    fun release() = GLES31.glDeleteBuffers(1, intArrayOf(id), 0)

    companion object {
        fun floatsToBuffer(a: FloatArray): ByteBuffer {
            val b = ByteBuffer.allocateDirect(a.size * 4).order(ByteOrder.nativeOrder())
            b.asFloatBuffer().put(a); return b
        }
    }
}

/** RGBA32F 2D texture used as the canonical linear-light frame (input or output of an executor). */
class LinearTexture(val width: Int, val height: Int) {
    val id: Int
    private var fbo = 0
    init {
        val t = IntArray(1)
        GLES31.glGenTextures(1, t, 0); id = t[0]
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
        GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA32F, width, height)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_S, GLES31.GL_CLAMP_TO_EDGE)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_WRAP_T, GLES31.GL_CLAMP_TO_EDGE)
        GlUtil.checkError("RGBA32F texture ${width}x$height")
    }
    fun framebuffer(): Int {
        if (fbo == 0) {
            val t = IntArray(1); GLES31.glGenFramebuffers(1, t, 0); fbo = t[0]
            GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, fbo)
            GLES31.glFramebufferTexture2D(GLES31.GL_FRAMEBUFFER, GLES31.GL_COLOR_ATTACHMENT0, GLES31.GL_TEXTURE_2D, id, 0)
            check(GLES31.glCheckFramebufferStatus(GLES31.GL_FRAMEBUFFER) == GLES31.GL_FRAMEBUFFER_COMPLETE) { "RGBA32F FBO incomplete (EXT_color_buffer_float?)" }
            GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        }
        return fbo
    }
    fun upload(rgba: FloatArray) {
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, id)
        GLES31.glTexSubImage2D(GLES31.GL_TEXTURE_2D, 0, 0, 0, width, height, GLES31.GL_RGBA, GLES31.GL_FLOAT, Ssbo.floatsToBuffer(rgba))
    }
    /** Debug/test readback (RGBA float, row 0 = image top). */
    fun read(): FloatArray {
        GLES31.glMemoryBarrier(GLES31.GL_FRAMEBUFFER_BARRIER_BIT or GLES31.GL_TEXTURE_UPDATE_BARRIER_BIT)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, framebuffer())
        val b = ByteBuffer.allocateDirect(width * height * 16).order(ByteOrder.nativeOrder())
        GLES31.glReadPixels(0, 0, width, height, GLES31.GL_RGBA, GLES31.GL_FLOAT, b)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        val out = FloatArray(width * height * 4); b.asFloatBuffer().get(out); return out
    }
    fun release() {
        if (fbo != 0) GLES31.glDeleteFramebuffers(1, intArrayOf(fbo), 0)
        GLES31.glDeleteTextures(1, intArrayOf(id), 0)
    }
}
