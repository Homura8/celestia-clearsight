package dev.celestia.clearsight.gpu

import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES31
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import dev.celestia.clearsight.capture.OverlayBus

/**
 * Live external-app compensation: MediaProjection capture surface -> GL thread -> [CompensationPipeline]
 * -> full-screen accessibility overlay. Owns recursion safety (start-up probe + periodic marker check),
 * the user bypass, transparent holes for windows outside the captured app, and visibility handling.
 */
class CaptureRenderer(
    private val width: Int,
    private val height: Int,
    private val pxPerDp: Double,
    private val onRecursion: () -> Unit,
) {
    private val thread = HandlerThread("ClearSightGL").apply { start() }
    private val handler = Handler(thread.looper)
    private lateinit var egl: EglCore
    private var oesTex = 0
    private var st: SurfaceTexture? = null
    private var inputSurface: Surface? = null
    private var overlaySurface: EGLSurface? = null
    private var overlayW = 0
    private var overlayH = 0
    private var pipeline: CompensationPipeline? = null
    private val settingsListener: (dev.celestia.clearsight.settings.CompensationSettings) -> Unit = { st -> handler.post { pipeline?.configure(st) } }
    private val texMatrix = FloatArray(16)
    @Volatile private var visible = true
    /** User bypass (accessibility button): the overlay turns transparent and frames are not processed. */
    @Volatile var bypass = false
        set(v) { field = v; handler.post { redraw(reprocess = !v) } }
    @Volatile var guard: RecursionGuard? = null
        private set
    private var stopped = false
    private var frames = 0
    private var lastLog = SystemClock.elapsedRealtime()
    private val overlayListener: (OverlayBus.OverlaySurface?) -> Unit = { o -> handler.post { bindOverlay(o) } }
    private val holeListener: () -> Unit = { handler.post { if (hasFrame) draw() } }
    private var hasFrame = false
    /** Invisible start-up probe: draw only the recursion marker until this time (no content flash). */
    private var probeUntil = 0L
    private var probeArmed = false

    fun start(onInputSurface: (Surface) -> Unit) = handler.post {
        egl = EglCore()
        val t = IntArray(1)
        GLES31.glGenTextures(1, t, 0)
        oesTex = t[0]
        GLES31.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTex)
        GLES31.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES31.GL_TEXTURE_MIN_FILTER, GLES31.GL_NEAREST)
        GLES31.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES31.GL_TEXTURE_MAG_FILTER, GLES31.GL_NEAREST)
        pipeline = CompensationPipeline(width, height, handler, pxPerDp, requestRedraw = { if (hasFrame) draw() }, isActive = { !bypass && visible }).also { p ->
            p.init(oesTex)
            dev.celestia.clearsight.settings.CompensationState.settings?.let { p.configure(it) }
        }
        dev.celestia.clearsight.settings.CompensationState.addListener(settingsListener)
        val tex = SurfaceTexture(oesTex)
        tex.setDefaultBufferSize(width, height)
        tex.setOnFrameAvailableListener({ onFrame() }, handler)
        st = tex
        val s = Surface(tex)
        inputSurface = s
        OverlayBus.addListener(overlayListener)
        OverlayBus.addHoleListener(holeListener)
        bindOverlay(OverlayBus.overlay)
        onInputSurface(s)
    }

    private fun bindOverlay(o: OverlayBus.OverlaySurface?) {
        overlaySurface?.let { egl.makeCurrentOffscreen(); egl.destroySurface(it) }
        overlaySurface = null
        if (o != null && o.surface.isValid) {
            overlaySurface = egl.createWindowSurface(o.surface)
            overlayW = o.width; overlayH = o.height
            guard = RecursionGuard(o.width, o.height, o.marker).also { it.init() }
            probeArmed = true
            Log.i(TAG, "bound overlay ${o.width}x${o.height} at ${o.x},${o.y}")
        }
    }

    private fun onFrame() {
        val tex = st ?: return
        tex.updateTexImage()
        tex.getTransformMatrix(texMatrix)
        hasFrame = true
        val g = guard
        // Never process a frame that may contain our own overlay: check recursion first.
        if (g != null && overlaySurface != null && !stopped) {
            egl.makeCurrent(overlaySurface!!)
            val probing = SystemClock.elapsedRealtime() < probeUntil || probeArmed
            if (g.check(oesTex, texMatrix, width, height, everyFrame = probing)) { stopForRecursion(); return }
        }
        pipeline?.onContentChanged(texMatrix)
        draw()
    }

    private fun redraw(reprocess: Boolean) {
        if (!hasFrame || stopped) return
        if (reprocess) pipeline?.resolveCurrent()
        draw()
    }

    private fun draw() {
        val target = overlaySurface ?: return
        if (stopped) return
        egl.makeCurrent(target)
        val g = guard
        if (probeArmed && g != null) {
            probeArmed = false
            probeUntil = SystemClock.elapsedRealtime() + PROBE_MS
            // Redraw once the probe window ends even if the captured app is static (single-app capture).
            handler.postDelayed({ if (hasFrame) draw() }, PROBE_MS + 20)
        }
        val probing = SystemClock.elapsedRealtime() < probeUntil
        val p = pipeline
        val showing = p != null && p.showing
        GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
        GLES31.glViewport(0, 0, overlayW, overlayH)
        if (probing || !visible || bypass || !OverlayBus.capturedVisible || !showing) {
            GLES31.glClearColor(0f, 0f, 0f, 0f)
            GLES31.glClear(GLES31.GL_COLOR_BUFFER_BIT)
            // Keep the (physically invisible) marker alive so recursion is detected even while transparent.
            g?.drawMarker()
        } else {
            p!!.drawToOverlay(overlayW, overlayH)
            // Transparent holes where windows outside the captured app (keyboard, system bars, shade, other apps) are visible.
            val holes = OverlayBus.holes
            if (holes.isNotEmpty()) {
                GLES31.glEnable(GLES31.GL_SCISSOR_TEST)
                GLES31.glClearColor(0f, 0f, 0f, 0f)
                for (r in holes) {
                    GLES31.glScissor(r.left, overlayH - r.bottom, r.width(), r.height())
                    GLES31.glClear(GLES31.GL_COLOR_BUFFER_BIT)
                }
                GLES31.glDisable(GLES31.GL_SCISSOR_TEST)
            }
            g?.drawMarker()
        }
        egl.swap(target)
        frames++
        val now = SystemClock.elapsedRealtime()
        if (now - lastLog > 2000) {
            Log.i(TAG, "fps=${"%.1f".format(frames * 1000f / (now - lastLog).coerceAtLeast(1))} visible=$visible showing=${pipeline?.showing} lastSolve=${"%.0f".format(pipeline?.lastSolveMs ?: 0.0)} ms")
            frames = 0; lastLog = now
        }
    }

    private fun stopForRecursion() {
        Log.e(TAG, "capture recursion detected: overlay is present in the captured input; stopping")
        stopped = true
        overlaySurface?.let { target ->
            GLES31.glBindFramebuffer(GLES31.GL_FRAMEBUFFER, 0)
            GLES31.glViewport(0, 0, overlayW, overlayH)
            GLES31.glClearColor(0f, 0f, 0f, 0f)
            GLES31.glClear(GLES31.GL_COLOR_BUFFER_BIT)
            egl.swap(target)
        }
        onRecursion()
    }

    fun onContentResize(w: Int, h: Int) = Unit
    fun onContentVisibility(v: Boolean) { visible = v; handler.post { redraw(reprocess = v) } }

    fun release() {
        OverlayBus.removeListener(overlayListener)
        OverlayBus.removeHoleListener(holeListener)
        dev.celestia.clearsight.settings.CompensationState.removeListener(settingsListener)
        handler.post {
            pipeline?.release(); pipeline = null
            overlaySurface?.let { egl.makeCurrentOffscreen(); egl.destroySurface(it) }
            st?.release(); inputSurface?.release()
            egl.release()
            thread.quitSafely()
        }
    }

    companion object {
        const val TAG = "ClearSightRender"
        const val PROBE_MS = 300L
    }
}
