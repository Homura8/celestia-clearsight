package dev.celestia.clearsight.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.celestia.clearsight.settings.CompensationMode
import dev.celestia.clearsight.settings.VisionInput
import dev.celestia.clearsight.settings.VisionProfile
import kotlin.math.abs
import kotlin.math.roundToInt

/** Live status the activity polls from the services. */
data class LiveStatus(val overlayReady: Boolean, val running: Boolean, val lastStopReason: String?)

class MainActions(
    val onProfileChange: (VisionProfile, commit: Boolean) -> Unit,
    val openAccessibilitySettings: () -> Unit,
    val startLive: () -> Unit,
    val stopLive: () -> Unit,
)

private enum class Tab(val label: String) { LIVE("Live"), VISION("Vision"), ABOUT("About") }

@Composable
fun MainScreen(profile: VisionProfile, status: LiveStatus, actions: MainActions) {
    var tab by rememberSaveable { mutableStateOf(Tab.LIVE) }
    SkyBackground {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
            Header(profile, actions)
            Column(
                Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 18.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                when (tab) {
                    Tab.LIVE -> LiveTab(profile, status, actions)
                    Tab.VISION -> VisionTab(profile, actions)
                    Tab.ABOUT -> AboutTab()
                }
                Spacer(Modifier.heightIn(min = 8.dp))
            }
            TabBar(tab) { tab = it }
        }
    }
}

@Composable
private fun Header(profile: VisionProfile, actions: MainActions) {
    val c = Celestia.colors
    Row(Modifier.fillMaxWidth().padding(start = 22.dp, end = 14.dp, top = 14.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text("ClearSight", style = MaterialTheme.typography.displaySmall, modifier = Modifier.semantics { heading() })
            Text("a gentler focus for the page", style = SerifAccent.copy(fontSize = 17.sp, color = c.accent))
        }
        Box(
            Modifier.clip(RoundedCornerShape(999.dp)).border(1.dp, c.borderSilk, RoundedCornerShape(999.dp))
                .background(if (profile.highContrastUi) c.accentStrong else c.surfaceSolid.copy(alpha = 0.6f))
                .selectable(selected = profile.highContrastUi, role = Role.Switch) { actions.onProfileChange(profile.copy(highContrastUi = !profile.highContrastUi), true) }
                .heightIn(min = 44.dp).padding(horizontal = 14.dp),
            contentAlignment = Alignment.Center,
        ) {
            Text("◐ Contrast", style = MaterialTheme.typography.labelMedium, color = if (profile.highContrastUi) c.onAccent else c.accentStrong)
        }
    }
}

@Composable
private fun TabBar(tab: Tab, onSelect: (Tab) -> Unit) {
    val c = Celestia.colors
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 18.dp, vertical = 10.dp)
            .clip(RoundedCornerShape(20.dp)).background(c.glassBg).border(1.dp, c.borderSilk, RoundedCornerShape(20.dp))
            .padding(6.dp).selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        for (t in Tab.entries) {
            val on = t == tab
            Box(
                Modifier.weight(1f).heightIn(min = 48.dp).clip(RoundedCornerShape(16.dp))
                    .background(if (on) c.accent.copy(alpha = 0.16f) else androidx.compose.ui.graphics.Color.Transparent)
                    .selectable(selected = on, role = Role.Tab) { onSelect(t) },
                contentAlignment = Alignment.Center,
            ) {
                Text(t.label, style = MaterialTheme.typography.labelLarge.copy(fontWeight = if (on) FontWeight.Bold else FontWeight.SemiBold),
                    color = if (on) c.accentStrong else c.textMuted)
            }
        }
    }
}

@Composable
private fun LiveTab(profile: VisionProfile, status: LiveStatus, actions: MainActions) {
    SilkCard {
        Eyebrow("Live compensation")
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            when {
                status.running && profile.enabled -> StatusPill("Live", Tone.OK)
                status.running -> StatusPill("Paused", Tone.WARN)
                status.overlayReady -> StatusPill("Ready", Tone.INFO)
                else -> StatusPill("Setup needed", Tone.WARN)
            }
        }
        Text(
            if (status.running) "ClearSight is sharpening the app you chose. Scroll freely: the app shows untouched while it moves, and the compensated view returns when it settles."
            else "Choose one app and ClearSight draws a compensated view of it on top. Touches pass straight through.",
            style = MaterialTheme.typography.bodyLarge,
        )
        if (!status.overlayReady) {
            Note("Step 1: turn on “ClearSight overlay” in Accessibility settings. It draws the compensated view and steps aside for the keyboard and system panels.", Tone.WARN)
            PrimaryPill("Open accessibility settings", actions.openAccessibilitySettings, Modifier.fillMaxWidth())
        } else if (status.running) {
            PrimaryPill("Stop", actions.stopLive, Modifier.fillMaxWidth())
        } else {
            PrimaryPill("Start live compensation", actions.startLive, Modifier.fillMaxWidth())
            Text("When Android asks, choose “A single app”. Entire-screen sharing would capture ClearSight’s own overlay, so it is stopped automatically.",
                style = MaterialTheme.typography.bodySmall)
        }
        status.lastStopReason?.let { Note(it, Tone.WARN) }
    }
    SilkCard {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("Compensation", style = MaterialTheme.typography.titleMedium)
                Text("Also toggled by the accessibility button while live.", style = MaterialTheme.typography.bodySmall)
            }
            val c = Celestia.colors
            Switch(checked = profile.enabled, onCheckedChange = { actions.onProfileChange(profile.copy(enabled = it), true) },
                colors = SwitchDefaults.colors(checkedTrackColor = c.accentStrong, checkedThumbColor = c.onAccent))
        }
        Text("Mode", style = MaterialTheme.typography.titleMedium)
        Segmented(listOf(CompensationMode.QUALITY to "Quality", CompensationMode.PERFORMANCE to "Performance"), profile.mode) {
            actions.onProfileChange(profile.copy(mode = it), true)
        }
        Text(
            if (profile.mode == CompensationMode.QUALITY) "Full-resolution Legibility solve. Appears about 0.7 s after content settles."
            else "Half-resolution solve, about 4× less GPU work. Appears about 0.3 s after content settles; predicted legibility is close to Quality.",
            style = MaterialTheme.typography.bodySmall,
        )
    }
    SilkCard {
        Eyebrow("Current profile")
        Text(profileSummary(profile), style = MaterialTheme.typography.bodyLarge)
        Text("Adjust it in Vision. Changes apply live.", style = MaterialTheme.typography.bodySmall)
    }
}

private fun blurDirection(d: Double) = when {
    abs(d) < 0.13 -> ""
    d > 0 -> "nearsighted"
    else -> "farsighted"
}

private fun blurWord(d: Double) = when {
    abs(d) < 0.13 -> "None"
    abs(d) <= 0.5 -> "Slight"
    abs(d) <= 1.0 -> "Mild"
    abs(d) <= 1.75 -> "Moderate"
    else -> "Strong"
}

private fun signed(d: Double) = (if (d >= 0) "+" else "−") + "%.2f".format(abs(d))

private fun profileSummary(p: VisionProfile): String {
    val r = p.residualAtDistance()
    val source = if (p.input == VisionInput.PRESCRIPTION) "From glasses ${signed(p.sphereD)} D, age ${p.ageYears.roundToInt()}: " else ""
    val blur = if (abs(r) < 0.13) "little blur" else "${blurWord(r).lowercase()} ${blurDirection(r)} blur (${signed(r)} D)"
    return source + blur.replaceFirstChar { it.uppercase() } + " at ${p.viewingDistanceCm.roundToInt()} cm, strength ${(p.strength * 100).roundToInt()}%" +
        if (p.cylinderD < -0.12) ", astigmatism ${signed(p.cylinderD)} D × ${p.axisDeg.roundToInt()}°" else ""
}

@Composable
private fun VisionTab(profile: VisionProfile, actions: MainActions) {
    var draft by remember(profile) { mutableStateOf(profile) }
    fun change(v: VisionProfile) { draft = v; actions.onProfileChange(v, false) }
    fun commit() = actions.onProfileChange(draft, true)
    SilkCard {
        Eyebrow("Your vision")
        Text("How do you see this screen?", style = MaterialTheme.typography.headlineSmall)
        Segmented(listOf(VisionInput.BLUR to "Describe the blur", VisionInput.PRESCRIPTION to "Glasses prescription"), draft.input) {
            change(draft.copy(input = it)); commit()
        }
        if (draft.input == VisionInput.BLUR) {
            Text("Which is closer to you?", style = MaterialTheme.typography.titleMedium)
            val near = draft.residualD >= 0
            Segmented(listOf(true to "Nearsighted", false to "Farsighted · reading"), near) { n ->
                val m = abs(draft.residualD).coerceAtLeast(0.25)
                change(draft.copy(residualD = if (n) m else -m)); commit()
            }
            Text(
                if (near) "Nearsighted (myopia): far things blur, and this screen blurs if it is beyond the distance you can see sharply."
                else "Farsighted or needing reading glasses (hyperopia, presbyopia): close text blurs because the eye cannot focus near enough.",
                style = MaterialTheme.typography.bodyMedium,
            )
            val mag = abs(draft.residualD)
            LabeledSlider(
                "Blur at this distance", "${blurWord(mag)} · ${signed(draft.residualD)} D", mag.toFloat(), 0f..3f, 11,
                { v -> val m = (v * 4).roundToInt() / 4.0; change(draft.copy(residualD = if (near) m else -m)) }, ::commit,
                help = "Stronger settings help more blur but look heavier to sharp eyes.",
            )
        } else {
            Text("Enter the sphere from your distance glasses or contacts. ClearSight models how this screen looks without them.",
                style = MaterialTheme.typography.bodyMedium)
            LabeledSlider(
                "Sphere", "${signed(draft.sphereD)} D", draft.sphereD.toFloat(), -10f..6f, 63,
                { change(draft.copy(sphereD = (it * 4).roundToInt() / 4.0)) }, ::commit,
                help = "Negative for nearsightedness (e.g. −3.00), positive for farsightedness.",
            )
            LabeledSlider(
                "Age", "${draft.ageYears.roundToInt()} years", draft.ageYears.toFloat(), 15f..85f, 69,
                { change(draft.copy(ageYears = it.roundToInt().toDouble())) }, ::commit,
                help = "Age sets how much your eyes can still refocus up close.",
            )
            val r = draft.residualAtDistance()
            Note(
                if (abs(r) < 0.13) "At ${draft.viewingDistanceCm.roundToInt()} cm without glasses your eyes can likely focus this screen. Little compensation will be applied."
                else "At ${draft.viewingDistanceCm.roundToInt()} cm without glasses: about ${signed(r)} D of ${blurDirection(r)} blur (${blurWord(r).lowercase()}).",
                if (abs(r) < 0.13) Tone.INFO else Tone.OK,
            )
        }
        LabeledSlider(
            "Strength", "${(draft.strength * 100).roundToInt()}%", draft.strength.toFloat(), 0f..1f, 19,
            { change(draft.copy(strength = (it * 20).roundToInt() / 20.0)) }, ::commit,
            help = "Lower keeps the page closer to the original; 0% is an exact pass-through.",
        )
        LabeledSlider(
            "Reading distance", "${draft.viewingDistanceCm.roundToInt()} cm", draft.viewingDistanceCm.toFloat(), 20f..70f, 49,
            { change(draft.copy(viewingDistanceCm = it.roundToInt().toDouble())) }, ::commit,
            help = "Nearsighted eyes often see a phone sharply when it is held close.",
        )
    }
    SilkCard {
        Eyebrow("Advanced")
        Text("Astigmatism", style = MaterialTheme.typography.titleLarge)
        LabeledSlider(
            "Cylinder", if (draft.cylinderD < -0.12) "${signed(draft.cylinderD)} D" else "None", (-draft.cylinderD).toFloat(), 0f..2f, 7,
            { change(draft.copy(cylinderD = -(it * 4).roundToInt() / 4.0)) }, ::commit,
            help = "Only if straight lines look sharper in one direction than another.",
        )
        if (draft.cylinderD < -0.12) LabeledSlider(
            "Axis", "${draft.axisDeg.roundToInt()}°", draft.axisDeg.toFloat(), 0f..180f, 35,
            { change(draft.copy(axisDeg = ((it / 5).roundToInt() * 5).toDouble())) }, ::commit,
        )
        QuietPill("Reset to default profile", { actions.onProfileChange(VisionProfile(mode = draft.mode, enabled = draft.enabled, highContrastUi = draft.highContrastUi), true) })
    }
    Note("These are experimental filter settings, not a prescription or a measurement of your eyes. ClearSight is not a medical device and does not replace glasses. A guided calibration and an on-screen size check arrive in a later build.")
}

@Composable
private fun AboutTab() {
    SilkCard {
        Eyebrow("How it works")
        Text("Compensation before blur", style = MaterialTheme.typography.headlineSmall)
        Text("ClearSight models how your eye blurs this screen, then pre-adjusts text in linear light so it reads clearer after that blur: darker, firmer strokes with a soft halo. It solves an optimisation on the phone’s GPU each time the page settles.",
            style = MaterialTheme.typography.bodyLarge)
    }
    SilkCard {
        Eyebrow("Private by design")
        Text("ClearSight has no internet permission. Captured frames never leave the GPU and your settings stay on this phone.", style = MaterialTheme.typography.bodyLarge)
    }
    SilkCard {
        Eyebrow("Good to know")
        Text("• Works best on light pages. On dark mode, dim text has little room to be sharpened.\n" +
            "• Apps that protect their content (banking, DRM video) appear unchanged.\n" +
            "• Share a single app. Entire-screen sharing is detected and stopped.\n" +
            "• Predicted legibility gains come from a computational observer, not from human testing.",
            style = MaterialTheme.typography.bodyMedium)
    }
    Note("Experimental accessibility research software. Not a medical device. Quicksand font © The Quicksand Project Authors, SIL Open Font License 1.1.")
}
