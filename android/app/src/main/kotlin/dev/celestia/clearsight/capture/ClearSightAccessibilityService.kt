package dev.celestia.clearsight.capture

import android.accessibilityservice.AccessibilityService
import android.graphics.PixelFormat
import android.util.Log
import android.view.Gravity
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent

/**
 * Hosts ClearSight's trusted full-screen overlay.
 *
 * Only TYPE_ACCESSIBILITY_OVERLAY windows are exempt from Android 12+ untrusted-touch occlusion
 * (an opaque TYPE_APPLICATION_OVERLAY above another app blocks its touches once its obscuring
 * opacity exceeds InputManager.getMaximumObscuringOpacityForTouch(), 0.8 by default). An opaque
 * compensated image with touch passthrough therefore needs this service.
 */
class ClearSightAccessibilityService : AccessibilityService() {

    private var overlayView: SurfaceView? = null

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
        Log.i(TAG, "accessibility service connected")
        OverlayBus.onServiceAvailable(true)
        // The system rebinds the service when accessibility settings change (e.g. enabling the
        // shortcut); restore the overlay if a capture session is still running.
        if (OverlayBus.overlayRequested) showOverlay()
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0) registerDebugProbe()
        // One-tap kill switch: the accessibility button / floating menu toggles compensation off
        // (overlay transparent, original app fully visible) and on again.
        accessibilityButtonController.registerAccessibilityButtonCallback(object : android.accessibilityservice.AccessibilityButtonController.AccessibilityButtonCallback() {
            override fun onClicked(controller: android.accessibilityservice.AccessibilityButtonController) {
                val r = ProjectionCaptureService.activeRenderer ?: return
                r.bypass = !r.bypass
                android.widget.Toast.makeText(this@ClearSightAccessibilityService, if (r.bypass) "ClearSight paused: showing the original app" else "ClearSight compensation on", android.widget.Toast.LENGTH_SHORT).show()
            }
        })
    }

    override fun onUnbind(intent: android.content.Intent?): Boolean {
        probeReceiver?.let { unregisterReceiver(it) }; probeReceiver = null
        hideOverlay()
        if (instance === this) instance = null
        OverlayBus.onServiceAvailable(false)
        return super.onUnbind(intent)
    }

    private var probeReceiver: android.content.BroadcastReceiver? = null

    /** Debug builds only: `adb shell am broadcast -a dev.celestia.clearsight.PROBE [--ez display true]`. */
    private fun registerDebugProbe() {
        if (probeReceiver != null) return
        val r = object : android.content.BroadcastReceiver() {
            override fun onReceive(c: android.content.Context, i: android.content.Intent) {
                A11yScreenshotProbe(this@ClearSightAccessibilityService).run(display = i.getBooleanExtra("display", false))
            }
        }
        // Only shell (adb) and system callers hold DUMP, so no other app can trigger the probe.
        registerReceiver(r, android.content.IntentFilter("dev.celestia.clearsight.PROBE"), android.Manifest.permission.DUMP, null, RECEIVER_EXPORTED)
        probeReceiver = r
    }

    fun showOverlay() {
        if (overlayView != null) return
        val wm = getSystemService(WindowManager::class.java)
        val view = SurfaceView(this)
        view.setZOrderOnTop(true)
        view.holder.setFormat(PixelFormat.TRANSLUCENT)
        view.holder.addCallback(object : SurfaceHolder.Callback {
            override fun surfaceCreated(holder: SurfaceHolder) = Unit
            override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                val loc = IntArray(2).also { view.getLocationOnScreen(it) }
                Log.i(TAG, "overlay surface ${width}x$height at ${loc[0]},${loc[1]}")
                OverlayBus.onOverlaySurface(holder.surface, width, height, loc[0], loc[1], invisibleMarkerPoint())
            }
            override fun surfaceDestroyed(holder: SurfaceHolder) = OverlayBus.onOverlaySurface(null, 0, 0, 0, 0)
        })
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
            setFitInsetsTypes(0)
            title = "ClearSightOverlay"
        }
        wm.addView(view, lp)
        overlayView = view
        refreshHoles()
    }

    /** A 3x3 spot with no physical pixels: the camera punch-hole centre, else just inside the top-left corner arc. */
    private fun invisibleMarkerPoint(): android.graphics.Point? {
        val wm = getSystemService(WindowManager::class.java)
        val insets = wm.currentWindowMetrics.windowInsets
        val cut = insets.displayCutout
        val rect = cut?.boundingRects?.firstOrNull { it.top == 0 && !it.isEmpty }
        if (rect != null) return android.graphics.Point(rect.centerX() - 1, rect.centerY() - 1)
        val corner = insets.getRoundedCorner(android.view.RoundedCorner.POSITION_TOP_LEFT)
        if (corner != null && corner.radius >= 12) return android.graphics.Point(1, 1)
        return null
    }

    fun hideOverlay() {
        val v = overlayView ?: return
        getSystemService(WindowManager::class.java).removeView(v)
        overlayView = null
        OverlayBus.onOverlaySurface(null, 0, 0, 0, 0)
    }

    private val holeTracker by lazy { WindowHoleTracker(this) }

    override fun onAccessibilityEvent(event: AccessibilityEvent) {
        if (!OverlayBus.overlayRequested) return
        if (event.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED || event.eventType == AccessibilityEvent.TYPE_WINDOWS_CHANGED) {
            refreshHoles()
        }
    }

    fun refreshHoles() {
        var snap = holeTracker.snapshot(OverlayBus.capturedPackage)
        // Single-app capture launches the chosen app; adopt the first foreground app as the capture target.
        if (OverlayBus.capturedPackage == null) {
            val a = snap.activePackage
            if (a != null && a != packageName) {
                OverlayBus.capturedPackage = a
                Log.i(TAG, "capture target package: $a")
                snap = holeTracker.snapshot(a)
            }
        }
        OverlayBus.publishHoles(snap.holes, snap.capturedVisible)
    }

    override fun onInterrupt() = Unit

    override fun onDestroy() {
        hideOverlay()
        if (instance === this) instance = null
        OverlayBus.onServiceAvailable(false)
        super.onDestroy()
    }

    companion object {
        const val TAG = "ClearSightA11y"
        /** The bound service, cleared in onUnbind/onDestroy, so it never outlives the service. */
        @android.annotation.SuppressLint("StaticFieldLeak")
        @Volatile var instance: ClearSightAccessibilityService? = null
    }
}
