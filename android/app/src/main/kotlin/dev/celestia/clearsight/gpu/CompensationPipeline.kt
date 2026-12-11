package dev.celestia.clearsight.gpu

import android.opengl.GLES11Ext
import android.opengl.GLES31
import android.os.Handler
import android.os.SystemClock
import android.util.Log
import dev.celestia.clearsight.engine.optics.Chromatic
import dev.celestia.clearsight.engine.optics.OpticalModelReliability
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.DesignContext
import dev.celestia.clearsight.engine.pipeline.LuminanceAdmmPlan
import dev.celestia.clearsight.settings.CompensationSettings
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * GPU compensation of captured frames for live mode, entirely on the GL thread without CPU readbacks:
 *
 *   OES capture (8-bit sRGB) --exact EOTF LUT, optional f x f box--> RGBA32F linear (processing grid)
 *     --Legibility v2 ADMM--> RGBA32F linear --exact OETF, bilinear if f > 1--> overlay
 *
 * Settle-then-solve: while the captured app changes (scrolling, animation, typing) nothing is shown,
 * so the user sees the untouched app with no added latency. Once content has been unchanged for
 * [SETTLE_MS], the latest frame is solved one ADMM iteration per GL-thread slice; any new frame
 * cancels the solve within one slice. (Legibility-RT is not used live: on-device it lagged, and at
 * 522 ppi its 29-tap support truncates the kernel; see docs/ANDROID.md.)
 *
 * Control-rate design (wave-optics PSF ensembles) runs on a background thread; executors are rebuilt
 * on the GL thread when a new design arrives (latest wins).
 */
class CompensationPipeline(
    private val captureW: Int,
    private val captureH: Int,
    private val glHandler: Handler,
    private val density: Double,
    /** Redraw the overlay (e.g. after a solve completes or a design changes). */
    private val requestRedraw: () -> Unit,
    /** False while bypassed or the captured app is hidden: no solves are started. */
    private val isActive: () -> Boolean = { true },
) {
    private class Design(val settings: CompensationSettings, val factor: Int, val admm: LuminanceAdmmPlan?, val reliability: OpticalModelReliability)

    private val designer = Executors.newSingleThreadExecutor { r -> Thread(r, "clearsight-design").apply { priority = Thread.NORM_PRIORITY - 1 } }
    @Volatile private var designSeq = 0
    private var design: Design? = null
    private var factor = 0
    private var procW = 0
    private var procH = 0
    private var lin: LinearTexture? = null
    private var out: LinearTexture? = null
    private var admm: GpuLegibilityAdmm? = null
    private var decode = 0
    private var encode = 0
    private val lut = FloatArray(256) { Chromatic.SRGB_U8_TO_LINEAR[it] }

    /** True when [drawToOverlay] has a finished compensation of the current content to show. */
    var showing = false; private set
    var lastSolveMs = 0.0; private set
    var reliability: OpticalModelReliability? = null; private set

    private var oesTex = 0
    private var texMatrix = FloatArray(16)
    private var solving = false
    private var solveStart = 0L
    private var contentSeq = 0L
    private var solvedSeq = -1L
    private val settleRunnable = Runnable { startSolve() }
    // Change detection: luminance thumbnails of the newest frame and of the frame being shown/solved.
    private val thumbW = (captureW + THUMB_STEP - 1) / THUMB_STEP
    private val thumbH = (captureH + THUMB_STEP - 1) / THUMB_STEP
    private var thumbNew: LinearTexture? = null
    private var thumbSolved: LinearTexture? = null
    private var thumbBlack: LinearTexture? = null
    private var thumbProgram = 0
    private var diffProgram = 0
    private var diffCounter: Ssbo? = null
    /** The latest settled frame was solid black (protected content); see [startSolve]. */
    private var protectedContent: Boolean
        get() = protectedNow
        set(v) { protectedNow = v }
    /** Fraction of the screen that changed in the last frame relative to the shown/solving frame. */
    var lastChangedFraction = 1.0; private set
    private val stepRunnable = Runnable { step() }

    fun init(oesTexture: Int) {
        oesTex = oesTexture
        decode = GlUtil.program(GlUtil.FULLSCREEN_VS, GpuKernels.DECODE_FS)
        encode = GlUtil.program(GlUtil.FULLSCREEN_VS, GpuKernels.ENCODE_FS)
        thumbProgram = GlUtil.program(GlUtil.FULLSCREEN_VS, GpuKernels.THUMB_FS)
        diffProgram = GlUtil.computeProgram(GpuKernels.THUMB_DIFF)
        thumbNew = LinearTexture(thumbW, thumbH)
        thumbSolved = LinearTexture(thumbW, thumbH)
        thumbBlack = LinearTexture(thumbW, thumbH).also { it.upload(FloatArray(thumbW * thumbH * 4)) }
        diffCounter = Ssbo(4)
    }

    /** Re-design for new settings (background thread); the GL thread swaps executors when done. */
    fun configure(s: CompensationSettings) {
        val seq = ++designSeq
        designer.execute {
            if (seq != designSeq) return@execute
            val t0 = SystemClock.elapsedRealtimeNanos()
            val f = max(1, s.processingFactor)
            val ctx = DesignContext.create(s.config, density / f)
            val strength = if (s.enabled) s.strength else 0.0
            val plan = Compensators.legibility.plan(ctx, strength) as? LuminanceAdmmPlan
            Log.i(TAG, "design: factor $f, pixelScale ${"%.3f".format(density / f)}, PSF ${ctx.psf.size}, " +
                "blur ${"%.1f".format(ctx.psf.residual.geometricBlurDiameterPx)} px, strength $strength, " +
                "reliability ${ctx.reliability.id}, ${"%.0f".format((SystemClock.elapsedRealtimeNanos() - t0) / 1e6)} ms")
            val d = Design(s, f, plan, ctx.reliability)
            glHandler.post { if (seq == designSeq) apply(d) }
        }
    }

    private fun apply(d: Design) {
        val t0 = SystemClock.elapsedRealtimeNanos()
        cancelSolve()
        if (d.factor != factor) {
            lin?.release(); out?.release()
            factor = d.factor
            procW = (captureW + factor - 1) / factor; procH = (captureH + factor - 1) / factor
            lin = LinearTexture(procW, procH)
            out = LinearTexture(procW, procH).also { setFilter(it, if (factor > 1) GLES31.GL_LINEAR else GLES31.GL_NEAREST) }
        }
        admm?.release()
        admm = d.admm?.takeIf { !it.isIdentity }?.let { GpuLegibilityAdmm(procW, procH, it) }
        design = d
        reliability = d.reliability
        showing = false
        solvedSeq = -1
        GLES31.glFinish()
        Log.i(TAG, "executor ready (${procW}x$procH, grid ${admm?.fftW}x${admm?.fftH}) in ${"%.0f".format((SystemClock.elapsedRealtimeNanos() - t0) / 1e6)} ms")
        requestRedraw()
        if (hasContent) scheduleSolve()
    }

    private fun setFilter(t: LinearTexture, filter: Int) {
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, t.id)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MIN_FILTER, filter)
        GLES31.glTexParameteri(GLES31.GL_TEXTURE_2D, GLES31.GL_TEXTURE_MAG_FILTER, filter)
    }

    private var hasContent = false

    /**
     * The captured content changed. A large change (scrolling, navigation) hides the stale result at
     * once; a small one (scrollbar fade, cursor blink, spinner: < [MINOR_CHANGE_FRACTION] of the screen)
     * keeps the current result visible while a fresh solve is scheduled, avoiding on/off flicker when
     * an app keeps animating briefly after a scroll ends.
     */
    fun onContentChanged(matrix: FloatArray) {
        System.arraycopy(matrix, 0, texMatrix, 0, 16)
        hasContent = true
        contentSeq++
        if (showing || solving) {
            val f = changedFraction()
            // Pixel-identical frame (apps re-post unchanged buffers): nothing to hide or re-solve.
            if (f == 0.0) { contentSeq--; return }
            if (f < MINOR_CHANGE_FRACTION) {
                Log.v(TAG, "minor change ${"%.2f".format(f * 100)} %: keeping result")
                cancelSolve(); scheduleSolve(); return
            }
        }
        showing = false
        cancelSolve()
        scheduleSolve()
    }

    private fun renderThumb(dst: LinearTexture) {
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, dst.framebuffer())
        GLES31.glViewport(0, 0, dst.width, dst.height)
        GLES31.glUseProgram(thumbProgram)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(thumbProgram, "uTex0"), 0)
        GLES31.glUniformMatrix4fv(GLES31.glGetUniformLocation(thumbProgram, "uTex"), 1, false, texMatrix, 0)
        GLES31.glUniform2f(GLES31.glGetUniformLocation(thumbProgram, "uThumbSize"), dst.width.toFloat(), dst.height.toFloat())
        GLES31.glDrawArrays(GLES31.GL_TRIANGLES, 0, 3)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
    }

    /** Fraction of thumbnail texels that differ from the shown/solving frame (one 4-byte readback). */
    private fun changedFraction(): Double {
        val a = thumbNew ?: return 1.0
        val b = thumbSolved ?: return 1.0
        renderThumb(a)
        val n = countDiff(a, b, 0.01f) ?: return 1.0
        lastChangedFraction = n.toDouble() / (thumbW * thumbH)
        return lastChangedFraction
    }

    /** Number of thumbnail texels whose luminance differs by more than [thresh] (atomic counter, 4-byte readback). */
    private fun countDiff(a: LinearTexture, b: LinearTexture, thresh: Float): Long? {
        val counter = diffCounter ?: return null
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
        counter.upload(IntArray(1))
        GLES31.glUseProgram(diffProgram)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0); GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, a.id)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE1); GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, b.id)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(diffProgram, "uA"), 0)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(diffProgram, "uB"), 1)
        counter.bind(2)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(diffProgram, "uW"), thumbW)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(diffProgram, "uH"), thumbH)
        GLES31.glUniform1f(GLES31.glGetUniformLocation(diffProgram, "uThresh"), thresh)
        GLES31.glDispatchCompute((thumbW * thumbH + 255) / 256, 1, 1)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        return counter.readInts(1)[0].toLong() and 0xffffffffL
    }

    /** Re-solve the current content (e.g. after bypass ends or the app becomes visible again). */
    fun resolveCurrent() {
        if (!hasContent) return
        contentSeq++
        showing = false
        cancelSolve()
        scheduleSolve()
    }

    private fun scheduleSolve() {
        glHandler.removeCallbacks(settleRunnable)
        if (admm != null) glHandler.postDelayed(settleRunnable, SETTLE_MS)
    }

    private fun cancelSolve() {
        glHandler.removeCallbacks(settleRunnable)
        glHandler.removeCallbacks(stepRunnable)
        solving = false
    }

    private fun startSolve() {
        if (!isActive()) return
        val a = admm ?: return
        val l = lin ?: return
        if (solvedSeq == contentSeq) { showing = true; requestRedraw(); return }
        solveStart = SystemClock.elapsedRealtimeNanos()
        val thumb = thumbSolved
        thumb?.let { renderThumb(it) }
        // Apps with FLAG_SECURE (banking, DRM video) reach MediaProjection as solid black frames. Never
        // draw over them: the overlay stays transparent, so the real app shows unchanged.
        val lit = thumb?.let { t -> thumbBlack?.let { countDiff(t, it, 0.002f) } }
        val blackFrame = lit == 0L
        if (blackFrame != protectedContent) Log.i(TAG, if (blackFrame) "black frame: protected content, showing the app unchanged" else "content visible again")
        protectedContent = blackFrame
        if (blackFrame) { solvedSeq = -1; showing = false; requestRedraw(); return }
        decodeInto(l)
        a.begin(l)
        GLES31.glFlush()
        solving = true
        glHandler.post(stepRunnable)
    }

    /** One iteration per GL-thread slice so new frames (and cancellation) are handled in between. */
    private fun step() {
        if (!solving) return
        val a = admm ?: return
        val done = a.iterate()
        if (!done) { GLES31.glFlush(); glHandler.post(stepRunnable); return }
        a.finish(lin!!, out!!)
        GLES31.glFinish()
        solving = false
        solvedSeq = contentSeq
        showing = true
        lastSolveMs = (SystemClock.elapsedRealtimeNanos() - solveStart) / 1e6
        Log.i(TAG, "solve ${procW}x$procH: ${"%.0f".format(lastSolveMs)} ms")
        requestRedraw()
    }

    private fun decodeInto(dst: LinearTexture) {
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, dst.framebuffer())
        GLES31.glViewport(0, 0, dst.width, dst.height)
        GLES31.glUseProgram(decode)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(decode, "uTex0"), 0)
        GLES31.glUniformMatrix4fv(GLES31.glGetUniformLocation(decode, "uTex"), 1, false, texMatrix, 0)
        GLES31.glUniform1fv(GLES31.glGetUniformLocation(decode, "uLut"), 256, lut, 0)
        GLES31.glUniform2f(GLES31.glGetUniformLocation(decode, "uInSize"), captureW.toFloat(), captureH.toFloat())
        GLES31.glUniform1i(GLES31.glGetUniformLocation(decode, "uFactor"), factor)
        GLES31.glDrawArrays(GLES31.GL_TRIANGLES, 0, 3)
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT)
    }

    /** Encode the finished result into the bound overlay framebuffer (viewport already set by the caller). */
    fun drawToOverlay(overlayW: Int, overlayH: Int) {
        val o = out ?: return
        GLES31.glUseProgram(encode)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0)
        GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, o.id)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(encode, "uLin"), 0)
        GLES31.glUniform2f(GLES31.glGetUniformLocation(encode, "uOutSize"), overlayW.toFloat(), overlayH.toFloat())
        GLES31.glUniform2f(GLES31.glGetUniformLocation(encode, "uLinSize"), captureW.toFloat() / factor, captureH.toFloat() / factor)
        GLES31.glUniform1i(GLES31.glGetUniformLocation(encode, "uNearest"), if (factor == 1) 1 else 0)
        GLES31.glDrawArrays(GLES31.GL_TRIANGLES, 0, 3)
    }

    fun release() {
        designSeq++
        designer.shutdownNow()
        cancelSolve()
        admm?.release(); lin?.release(); out?.release()
        thumbNew?.release(); thumbSolved?.release(); thumbBlack?.release(); diffCounter?.release()
        protectedNow = false
        if (thumbProgram != 0) GLES31.glDeleteProgram(thumbProgram)
        if (diffProgram != 0) GLES31.glDeleteProgram(diffProgram)
        if (decode != 0) GLES31.glDeleteProgram(decode)
        if (encode != 0) GLES31.glDeleteProgram(encode)
    }

    companion object {
        const val TAG = "ClearSightPipeline"
        /** Content must be unchanged this long before a solve starts. */
        const val SETTLE_MS = 150L
        /** Changes below this screen fraction keep the current result on screen (re-solved in the background). */
        const val MINOR_CHANGE_FRACTION = 0.03
        /** Read by the UI: the captured app currently shows protected (solid black) content. */
        @Volatile var protectedNow = false
        /** Thumbnail texel = THUMB_STEP x THUMB_STEP device pixels (90 x 200 at 1440 x 3200). */
        const val THUMB_STEP = 16
    }
}
