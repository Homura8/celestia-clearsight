package dev.celestia.clearsight.capture

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.view.accessibility.AccessibilityWindowInfo

/**
 * Tracks screen regions where the compensated overlay must be transparent because the captured
 * frame cannot contain what the user should see there:
 *  - single-app capture excludes system UI (status/navigation bars, notification shade),
 *    the input method (keyboard), other apps' windows (PiP, dialogs, bubbles) and toasts;
 *  - window screenshots likewise contain only the captured app window.
 * Any visible window that is not the captured app (and not ClearSight itself) becomes a hole.
 */
class WindowHoleTracker(private val svc: AccessibilityService) {
    private val packageCache = HashMap<Int, String?>()

    data class Snapshot(
        val holes: List<Rect>,
        /** True when the captured app has a visible application window. */
        val capturedVisible: Boolean,
        val activePackage: String?,
    )

    fun snapshot(capturedPackage: String?): Snapshot {
        val own = svc.packageName
        val holes = ArrayList<Rect>()
        var capturedVisible = false
        var activePkg: String? = null
        val windows = try { svc.windows } catch (_: Exception) { emptyList() }
        val live = HashSet<Int>()
        for (w in windows) {
            live += w.id
            val pkg = packageCache.getOrPut(w.id) { try { w.root?.packageName?.toString() } catch (_: Exception) { null } }
            if (w.type == AccessibilityWindowInfo.TYPE_APPLICATION && w.isActive) activePkg = pkg
            if (pkg == own) continue
            if (w.type == AccessibilityWindowInfo.TYPE_APPLICATION && capturedPackage != null && pkg == capturedPackage) {
                capturedVisible = true
                continue
            }
            val r = Rect(); w.getBoundsInScreen(r)
            if (!r.isEmpty) holes += r
        }
        packageCache.keys.retainAll(live)
        return Snapshot(holes, capturedVisible, activePkg)
    }
}
