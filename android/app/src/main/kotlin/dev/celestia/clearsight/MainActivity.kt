package dev.celestia.clearsight

import android.content.Intent
import android.media.projection.MediaProjectionConfig
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import dev.celestia.clearsight.capture.ClearSightAccessibilityService
import dev.celestia.clearsight.capture.ProjectionCaptureService
import dev.celestia.clearsight.settings.SettingsStore
import dev.celestia.clearsight.ui.CelestiaTheme
import dev.celestia.clearsight.ui.LiveStatus
import dev.celestia.clearsight.ui.MainActions
import dev.celestia.clearsight.ui.MainScreen
import kotlinx.coroutines.delay

class MainActivity : ComponentActivity() {
    private val projectionLauncher = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { r ->
        val data = r.data
        if (r.resultCode == RESULT_OK && data != null) ProjectionCaptureService.start(this, r.resultCode, data)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        requestPermissions(arrayOf(android.Manifest.permission.POST_NOTIFICATIONS), 1)
        val initial = SettingsStore.publish(this)
        setContent {
            var profile by remember { mutableStateOf(initial) }
            var status by remember { mutableStateOf(readStatus()) }
            LaunchedEffect(Unit) { while (true) { status = readStatus(); delay(700) } }
            val actions = remember {
                MainActions(
                    onProfileChange = { p, commit ->
                        profile = p
                        if (commit) { SettingsStore.save(this, p); SettingsStore.publish(this, p) }
                    },
                    openAccessibilitySettings = { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) },
                    startLive = {
                        ProjectionCaptureService.lastStopReason = null
                        val mpm = getSystemService(MediaProjectionManager::class.java)
                        projectionLauncher.launch(mpm.createScreenCaptureIntent(MediaProjectionConfig.createConfigForUserChoice()))
                    },
                    stopLive = { ProjectionCaptureService.stop(this) },
                )
            }
            CelestiaTheme(highContrast = profile.highContrastUi) { MainScreen(profile, status, actions) }
        }
    }

    private fun readStatus() = LiveStatus(
        overlayReady = ClearSightAccessibilityService.instance != null,
        running = ProjectionCaptureService.running,
        lastStopReason = ProjectionCaptureService.lastStopReason,
    )
}
