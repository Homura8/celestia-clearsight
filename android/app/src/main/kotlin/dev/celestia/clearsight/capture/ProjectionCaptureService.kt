package dev.celestia.clearsight.capture

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import dev.celestia.clearsight.MainActivity
import dev.celestia.clearsight.R
import dev.celestia.clearsight.gpu.CaptureRenderer

/** Foreground service owning a user-consented MediaProjection session (Android 14+ contract). */
class ProjectionCaptureService : Service() {
    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var renderer: CaptureRenderer? = null
    private val main = Handler(Looper.getMainLooper())
    /** Set when ClearSight itself ends the projection (Stop action, recursion guard), so onStop is not reported as external. */
    private var stoppedByUs = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) { stoppedByUs = true; stopSelf(); return START_NOT_STICKY }
        val resultCode = intent?.getIntExtra(EXTRA_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        val data: Intent? = intent?.getParcelableExtra(EXTRA_DATA, Intent::class.java)
        startForeground(NOTIF_ID, buildNotification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        if (resultCode != Activity.RESULT_OK || data == null) { stopSelf(); return START_NOT_STICKY }
        val mpm = getSystemService(MediaProjectionManager::class.java)
        val mp = mpm.getMediaProjection(resultCode, data) ?: run { stopSelf(); return START_NOT_STICKY }
        projection = mp
        mp.registerCallback(object : MediaProjection.Callback() {
            override fun onStop() {
                Log.i(TAG, "projection stopped by system/user")
                // Ended outside ClearSight (Android's "Stop sharing" control, screen lock policy, or the shared app closing).
                if (!stoppedByUs && lastStopReason == null) lastStopReason = "Sharing ended outside ClearSight, so the app is shown unchanged. Start again to continue."
                stopSelf()
            }
            override fun onCapturedContentResize(width: Int, height: Int) {
                Log.i(TAG, "captured content resize ${width}x$height")
                renderer?.onContentResize(width, height)
            }
            override fun onCapturedContentVisibilityChanged(isVisible: Boolean) {
                Log.i(TAG, "captured content visible=$isVisible")
                renderer?.onContentVisibility(isVisible)
            }
        }, main)
        val metrics = resources.displayMetrics
        val dm = getSystemService(DisplayManager::class.java)
        val real = dm.getDisplay(android.view.Display.DEFAULT_DISPLAY)
        val mode = real.mode
        val w = mode.physicalWidth
        val h = mode.physicalHeight
        // Captured device pixels per dp (HyperOS may render apps below the panel's physical resolution).
        val logicalW = getSystemService(android.view.WindowManager::class.java).maximumWindowMetrics.bounds.width()
        val pxPerDp = metrics.density.toDouble() * w / logicalW.coerceAtLeast(1)
        if (dev.celestia.clearsight.settings.CompensationState.settings == null) dev.celestia.clearsight.settings.SettingsStore.publish(this)
        val r = CaptureRenderer(w, h, pxPerDp) {
            main.post {
                stoppedByUs = true
                lastStopReason = "Entire-screen sharing feeds ClearSight's own overlay back into the capture. Start again and choose \"A single app\"."
                android.widget.Toast.makeText(this, lastStopReason, android.widget.Toast.LENGTH_LONG).show()
                stopSelf()
            }
        }
        renderer = r
        activeRenderer = r
        r.start { inputSurface ->
            main.post {
                virtualDisplay = mp.createVirtualDisplay(
                    "ClearSightCapture", w, h, metrics.densityDpi,
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, inputSurface, null, main,
                )
                Log.i(TAG, "virtual display ${w}x$h created")
            }
        }
        OverlayBus.capturedPackage = null
        OverlayBus.requestOverlay(true)
        running = true
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        running = false
        OverlayBus.requestOverlay(false)
        virtualDisplay?.release(); virtualDisplay = null
        renderer?.release(); renderer = null; activeRenderer = null
        stoppedByUs = true
        projection?.stop(); projection = null
        super.onDestroy()
    }

    private fun buildNotification(): Notification {
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CHANNEL, "Live compensation", NotificationManager.IMPORTANCE_LOW))
        val stop = PendingIntent.getService(this, 1, Intent(this, ProjectionCaptureService::class.java).setAction(ACTION_STOP), PendingIntent.FLAG_IMMUTABLE)
        val open = PendingIntent.getActivity(this, 2, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_stat_clearsight)
            .setContentTitle(getString(R.string.app_name) + " live compensation")
            .setContentText("Processing stays on this device. Tap Stop to show the original app.")
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, "Stop", stop).build())
            .setOngoing(true)
            .build()
    }

    companion object {
        const val TAG = "ClearSightCapture"
        const val EXTRA_CODE = "code"
        const val EXTRA_DATA = "data"
        const val ACTION_STOP = "dev.celestia.clearsight.STOP"
        const val CHANNEL = "live"
        const val NOTIF_ID = 7
        @Volatile var running = false
        @Volatile var lastStopReason: String? = null
        @Volatile var activeRenderer: CaptureRenderer? = null

        fun start(ctx: Context, code: Int, data: Intent) {
            ctx.startForegroundService(Intent(ctx, ProjectionCaptureService::class.java).putExtra(EXTRA_CODE, code).putExtra(EXTRA_DATA, data))
        }
        fun stop(ctx: Context) { ctx.startService(Intent(ctx, ProjectionCaptureService::class.java).setAction(ACTION_STOP)) }
    }
}
