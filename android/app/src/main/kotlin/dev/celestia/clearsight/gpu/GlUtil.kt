package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import android.util.Log

object GlUtil {
    fun compile(type: Int, src: String): Int {
        val s = GLES31.glCreateShader(type)
        GLES31.glShaderSource(s, src)
        GLES31.glCompileShader(s)
        val ok = IntArray(1)
        GLES31.glGetShaderiv(s, GLES31.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val log = GLES31.glGetShaderInfoLog(s)
            GLES31.glDeleteShader(s)
            error("shader compile failed: $log\n$src")
        }
        return s
    }

    fun program(vs: String, fs: String): Int {
        val p = GLES31.glCreateProgram()
        GLES31.glAttachShader(p, compile(GLES31.GL_VERTEX_SHADER, vs))
        GLES31.glAttachShader(p, compile(GLES31.GL_FRAGMENT_SHADER, fs))
        GLES31.glLinkProgram(p)
        return checkLinked(p)
    }

    fun computeProgram(cs: String): Int {
        val p = GLES31.glCreateProgram()
        GLES31.glAttachShader(p, compile(GLES31.GL_COMPUTE_SHADER, cs))
        GLES31.glLinkProgram(p)
        return checkLinked(p)
    }

    private fun checkLinked(p: Int): Int {
        val ok = IntArray(1)
        GLES31.glGetProgramiv(p, GLES31.GL_LINK_STATUS, ok, 0)
        if (ok[0] == 0) error("program link failed: ${GLES31.glGetProgramInfoLog(p)}")
        return p
    }

    fun checkError(what: String) {
        val e = GLES31.glGetError()
        if (e != GLES31.GL_NO_ERROR) {
            Log.e("ClearSightGL", "GL error 0x${Integer.toHexString(e)} after $what")
            error("GL error 0x${Integer.toHexString(e)} after $what")
        }
    }

    /** Full-screen triangle vertex shader shared by all fragment passes (no vertex buffers). */
    const val FULLSCREEN_VS = """#version 310 es
out vec2 vUv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    vUv = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"""
}
