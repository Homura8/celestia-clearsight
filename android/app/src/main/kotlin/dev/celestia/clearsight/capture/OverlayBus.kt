package dev.celestia.clearsight.capture

import android.view.Surface

/** In-process rendezvous between the accessibility overlay and the capture renderer. */
object OverlayBus {
    data class OverlaySurface(val surface: Surface, val width: Int, val height: Int, val x: Int, val y: Int, val marker: android.graphics.Point? = null)

    @Volatile var serviceAvailable = false
        private set
    @Volatile var overlay: OverlaySurface? = null
        private set
    private val listeners = mutableListOf<(OverlaySurface?) -> Unit>()

    /** True while a capture session wants the overlay; survives accessibility-service rebinds. */
    @Volatile var overlayRequested = false

    fun onServiceAvailable(v: Boolean) { serviceAvailable = v }

    fun requestOverlay(show: Boolean) {
        overlayRequested = show
        val svc = ClearSightAccessibilityService.instance ?: return
        svc.mainExecutor.execute { if (show) svc.showOverlay() else svc.hideOverlay() }
    }

    fun onOverlaySurface(surface: Surface?, w: Int, h: Int, x: Int, y: Int, marker: android.graphics.Point? = null) {
        overlay = surface?.let { OverlaySurface(it, w, h, x, y, marker) }
        synchronized(listeners) { listeners.toList() }.forEach { it(overlay) }
    }

    /** Package of the app being compensated (single-app capture target / followed app). */
    @Volatile var capturedPackage: String? = null
    @Volatile var holes: List<android.graphics.Rect> = emptyList()
        private set
    @Volatile var capturedVisible: Boolean = true
        private set
    private val holeListeners = mutableListOf<() -> Unit>()

    fun publishHoles(h: List<android.graphics.Rect>, visible: Boolean) {
        if (h == holes && visible == capturedVisible) return
        holes = h; capturedVisible = visible
        synchronized(holeListeners) { holeListeners.toList() }.forEach { it() }
    }
    fun addHoleListener(l: () -> Unit) = synchronized(holeListeners) { holeListeners += l }
    fun removeHoleListener(l: () -> Unit) = synchronized(holeListeners) { holeListeners -= l }

    fun addListener(l: (OverlaySurface?) -> Unit) = synchronized(listeners) { listeners += l }
    fun removeListener(l: (OverlaySurface?) -> Unit) = synchronized(listeners) { listeners -= l }
}
