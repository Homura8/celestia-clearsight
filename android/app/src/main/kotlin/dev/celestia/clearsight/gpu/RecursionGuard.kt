package dev.celestia.clearsight.gpu

import android.opengl.GLES11Ext
import android.opengl.GLES31
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Detects capture recursion: whole-display MediaProjection captures ClearSight's own overlay, which
 * feeds compensated frames back into the compensator (measured on a Xiaomi 15 Pro / Android 17:
 * continuous 120 fps self-triggering and runaway colour drift within seconds).
 *
 * The overlay writes a tiny near-black, per-frame-varying 3x3 marker where the panel has no visible
 * pixels (camera punch-hole or outside the rounded corner), drawn after window holes are cut.
 * If the captured input contains one of the recently emitted markers on several consecutive checks,
 * the input contains our own output and the session must stop. Single-app capture never contains
 * the overlay, so the marker can never be observed there.
 */
class RecursionGuard(private val overlayWidth: Int, private val overlayHeight: Int, marker: android.graphics.Point?) {
    private val recent = ArrayDeque<Int>()
    private var seq = 0
    private var hits = 0
    private var checks = 0
    private var fbo = 0
    private var fboTex = 0
    private var program = 0
    private val px: ByteBuffer = ByteBuffer.allocateDirect(4).order(ByteOrder.nativeOrder())

    /**
     * Marker top-left in window pixels (top-left origin). Placed where the panel has no visible pixels:
     * inside the camera punch-hole when the display has a cutout, else outside the rounded corner arc.
     */
    val markerX = marker?.x ?: (overlayWidth * 0.2).toInt()
    val markerY = marker?.y ?: 2

    fun init() {
        val t = IntArray(1)
        GLES31.glGenTextures(1, t, 0); fboTex = t[0]
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, fboTex)
        GLES31.glTexStorage2D(GLES31.GL_TEXTURE_2D, 1, GLES31.GL_RGBA8, 1, 1)
        GLES31.glGenFramebuffers(1, t, 0); fbo = t[0]
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, fbo)
        GLES31.glFramebufferTexture2D(GLES31.GL_FRAMEBUFFER, GLES31.GL_COLOR_ATTACHMENT0, GLES31.GL_TEXTURE_2D, fboTex, 0)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        program = GlUtil.program(GlUtil.FULLSCREEN_VS, PROBE_FS)
    }

    /** Thread-safe snapshot of recently emitted marker codes (for diagnostics). */
    @Volatile var recentSnapshot: IntArray = IntArray(0)
        private set

    /** Encodes three dark channel values in [10, 41] (visually indistinguishable from black). */
    private fun code(s: Int): Int {
        val h = (s * 2654435761L).toInt()
        val r = 10 + (h ushr 3 and 31); val g = 10 + (h ushr 11 and 31); val b = 10 + (h ushr 19 and 31)
        return (r shl 16) or (g shl 8) or b
    }

    /** Draw the marker into the currently bound overlay framebuffer (GL bottom-left origin). */
    fun drawMarker() {
        val c = code(++seq)
        recent.addLast(c); if (recent.size > 12) recent.removeFirst()
        recentSnapshot = recent.toIntArray()
        GLES31.glEnable(GLES31.GL_SCISSOR_TEST)
        GLES31.glScissor(markerX, overlayHeight - markerY - 3, 3, 3)
        GLES31.glClearColor((c shr 16 and 255) / 255f, (c shr 8 and 255) / 255f, (c and 255) / 255f, 1f)
        GLES31.glClear(GLES31.GL_COLOR_BUFFER_BIT)
        GLES31.glDisable(GLES31.GL_SCISSOR_TEST)
    }

    /**
     * Sample the captured input at the marker centre (every few frames; one 1x1 readback).
     * Returns true once recursion is established (3 consecutive matching checks).
     */
    fun check(oesTex: Int, texMatrix: FloatArray, inputWidth: Int, inputHeight: Int, everyFrame: Boolean = false): Boolean {
        if (!everyFrame && ++checks % 6 != 0) return false
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, fbo)
        GLES31.glViewport(0, 0, 1, 1)
        GLES31.glUseProgram(program)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        GLES31.glUniformMatrix4fv(GLES31.glGetUniformLocation(program, "uTex"), 1, false, texMatrix, 0)
        // Centre of the 3x3 marker in normalised GL texture coordinates (bottom-left origin)
        val u = (markerX + 1.5f) / inputWidth
        val v = 1f - (markerY + 1.5f) / inputHeight
        GLES31.glUniform2f(GLES31.glGetUniformLocation(program, "uAt"), u, v)
        GLES31.glDrawArrays(GLES31.GL_TRIANGLES, 0, 3)
        px.clear()
        GLES31.glReadPixels(0, 0, 1, 1, GLES31.GL_RGBA, GLES31.GL_UNSIGNED_BYTE, px)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        val r = px.get(0).toInt() and 255; val g = px.get(1).toInt() and 255; val b = px.get(2).toInt() and 255
        val match = recent.any { c ->
            kotlin.math.abs((c shr 16 and 255) - r) <= 2 && kotlin.math.abs((c shr 8 and 255) - g) <= 2 && kotlin.math.abs((c and 255) - b) <= 2
        }
        hits = if (match) hits + 1 else 0
        return hits >= (if (everyFrame) 2 else 3)
    }

    companion object {
        private const val PROBE_FS = """#version 310 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES uTex0;
uniform mat4 uTex;
uniform vec2 uAt;
out vec4 o;
void main() { o = vec4(texture(uTex0, (uTex * vec4(uAt, 0.0, 1.0)).xy).rgb, 1.0); }"""
    }
}
