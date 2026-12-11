package dev.celestia.clearsight.capture

import android.accessibilityservice.AccessibilityService
import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Display
import android.view.accessibility.AccessibilityWindowInfo

/**
 * Debug-only feasibility probe for the accessibility screenshot capture path. Measures the real
 * achievable rate of takeScreenshotOfWindow()/takeScreenshot(), error codes (rate limit, secure
 * windows) and whether ClearSight's own overlay appears in the result. Logs metadata only; pixels
 * never leave the process.
 */
class A11yScreenshotProbe(private val svc: AccessibilityService) {
    private val main = Handler(Looper.getMainLooper())

    fun run(durationMs: Long = 8000, display: Boolean = false) {
        val t0 = SystemClock.elapsedRealtime()
        var ok = 0; var fail = 0; var last = 0L
        val failures = mutableMapOf<Int, Int>()
        fun step() {
            if (SystemClock.elapsedRealtime() - t0 > durationMs) {
                Log.i(TAG, "probe(display=$display) done: ok=$ok fail=$fail errors=$failures rate=${ok * 1000.0 / durationMs}/s")
                return
            }
            val cb = object : AccessibilityService.TakeScreenshotCallback {
                override fun onSuccess(r: AccessibilityService.ScreenshotResult) {
                    val now = SystemClock.elapsedRealtime()
                    ok++
                    val hb = r.hardwareBuffer
                    if (ok <= 3 || ok % 5 == 0) {
                        val overlay = overlayMarkerPresent(r)
                        Log.i(TAG, "shot ok #$ok ${hb.width}x${hb.height} dt=${now - last}ms overlayInShot=$overlay")
                    }
                    hb.close(); last = now
                    main.postDelayed({ step() }, 20)
                }
                override fun onFailure(errorCode: Int) {
                    fail++; failures[errorCode] = (failures[errorCode] ?: 0) + 1
                    main.postDelayed({ step() }, 20)
                }
            }
            if (display) {
                svc.takeScreenshot(Display.DEFAULT_DISPLAY, svc.mainExecutor, cb)
            } else {
                val w = svc.windows.firstOrNull { it.type == AccessibilityWindowInfo.TYPE_APPLICATION && it.isActive }
                    ?: svc.windows.firstOrNull { it.type == AccessibilityWindowInfo.TYPE_APPLICATION }
                if (w == null) { main.postDelayed({ step() }, 100); return }
                svc.takeScreenshotOfWindow(w.id, svc.mainExecutor, cb)
            }
        }
        step()
    }

    private fun overlayMarkerPresent(r: AccessibilityService.ScreenshotResult): String {
        val guard = ProjectionCaptureService.activeRenderer?.guard ?: return "n/a(no session)"
        val bmp = Bitmap.wrapHardwareBuffer(r.hardwareBuffer, r.colorSpace) ?: return "n/a"
        val sw = bmp.copy(Bitmap.Config.ARGB_8888, false)
        val p = sw.getPixel(guard.markerX + 1, guard.markerY + 1)
        sw.recycle(); bmp.recycle()
        val rr = p shr 16 and 255; val gg = p shr 8 and 255; val bb = p and 255
        val hit = guard.recentSnapshot.any { c ->
            kotlin.math.abs((c shr 16 and 255) - rr) <= 2 && kotlin.math.abs((c shr 8 and 255) - gg) <= 2 && kotlin.math.abs((c and 255) - bb) <= 2
        }
        return "$hit(px=$rr,$gg,$bb)"
    }

    companion object { const val TAG = "ClearSightProbe" }
}
