package dev.celestia.clearsight.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/**
 * The sky: three-stop pastel (or plum-indigo) wash with soft radial orbs. No blur filters
 * (Safari/ProMotion discipline from the web, and cheap on mobile GPUs).
 */
@Composable
fun SkyBackground(content: @Composable BoxScope.() -> Unit) {
    val c = Celestia.colors
    Box(
        Modifier.fillMaxSize()
            .background(Brush.linearGradient(listOf(c.bg1, c.bg2, c.bg3), start = Offset(0f, 0f), end = Offset(900f, 2600f)))
            .drawBehind {
                fun orb(color: Color, cx: Float, cy: Float, r: Float) = drawCircle(
                    Brush.radialGradient(listOf(color.copy(alpha = c.orbOpacity), color.copy(alpha = 0f)), center = Offset(cx, cy), radius = r),
                    radius = r, center = Offset(cx, cy),
                )
                orb(c.orbPink, size.width * 0.12f, size.height * 0.06f, size.width * 0.75f)
                orb(c.orbLav, size.width * 0.95f, size.height * 0.30f, size.width * 0.85f)
                orb(c.orbGold, size.width * 0.20f, size.height * 0.92f, size.width * 0.70f)
            },
        content = content,
    )
}

/** Luminous Silk Glass card: translucent tinted fill, silk rim, soft plum shadow. */
@Composable
fun SilkCard(modifier: Modifier = Modifier, padding: Dp = 20.dp, content: @Composable ColumnScope.() -> Unit) {
    val c = Celestia.colors
    val shape = RoundedCornerShape(24.dp)
    Column(
        modifier
            .fillMaxWidth()
            .shadow(14.dp, shape, ambientColor = c.glassShadow, spotColor = c.glassShadow)
            .clip(shape)
            .background(Brush.linearGradient(listOf(c.glassBg, lerpColor(c.glassBg, c.skyTint.copy(alpha = c.glassBg.alpha), 0.14f))))
            .border(BorderStroke(1.dp, c.borderSilk), shape)
            .padding(padding),
        verticalArrangement = Arrangement.spacedBy(12.dp),
        content = content,
    )
}

fun lerpColor(a: Color, b: Color, t: Float) = Color(
    a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t, a.blue + (b.blue - a.blue) * t, a.alpha + (b.alpha - a.alpha) * t,
)

@Composable
fun Eyebrow(text: String) {
    Text(text.uppercase(), style = MaterialTheme.typography.labelSmall, color = Celestia.colors.accent)
}

@Composable
fun PrimaryPill(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true) {
    val c = Celestia.colors
    Button(
        onClick = onClick, enabled = enabled, modifier = modifier.heightIn(min = 52.dp),
        shape = RoundedCornerShape(999.dp),
        colors = ButtonDefaults.buttonColors(containerColor = c.accentStrong, contentColor = c.onAccent),
    ) { Text(text, style = MaterialTheme.typography.labelLarge) }
}

@Composable
fun QuietPill(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    val c = Celestia.colors
    OutlinedButton(
        onClick = onClick, modifier = modifier.heightIn(min = 48.dp), shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, c.borderSilk),
        colors = ButtonDefaults.outlinedButtonColors(containerColor = c.surfaceSolid.copy(alpha = 0.6f), contentColor = c.accentStrong),
    ) { Text(text, style = MaterialTheme.typography.labelMedium) }
}

enum class Tone { OK, WARN, DANGER, INFO }

@Composable
fun StatusPill(text: String, tone: Tone) {
    val c = Celestia.colors
    val (fg, bg) = when (tone) {
        Tone.OK -> c.ok to c.okSoft
        Tone.WARN -> c.warn to c.warnSoft
        Tone.DANGER -> c.danger to c.dangerSoft
        Tone.INFO -> c.accent to c.accent.copy(alpha = 0.11f)
    }
    Row(
        Modifier.clip(RoundedCornerShape(999.dp)).background(bg).border(1.dp, fg.copy(alpha = 0.32f), RoundedCornerShape(999.dp))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Box(Modifier.size(8.dp).clip(CircleShape).background(fg))
        Text(text, style = MaterialTheme.typography.labelMedium, color = fg)
    }
}

/** A labelled slider with a live value readout and a 48 dp+ touch target. */
@Composable
fun LabeledSlider(
    label: String, valueText: String, value: Float, range: ClosedFloatingPointRange<Float>, steps: Int,
    onChange: (Float) -> Unit, onDone: () -> Unit, help: String? = null,
) {
    val c = Celestia.colors
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.Bottom) {
            Text(label, style = MaterialTheme.typography.titleMedium)
            Text(valueText, style = MaterialTheme.typography.labelLarge, color = c.accentStrong)
        }
        Slider(
            value = value, onValueChange = onChange, onValueChangeFinished = onDone, valueRange = range, steps = steps,
            modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp).semantics { stateDescription = valueText },
            colors = SliderDefaults.colors(thumbColor = c.accentStrong, activeTrackColor = c.accent, inactiveTrackColor = c.line,
                activeTickColor = c.onAccent.copy(alpha = 0.5f), inactiveTickColor = c.accent.copy(alpha = 0.35f)),
        )
        if (help != null) Text(help, style = MaterialTheme.typography.bodySmall)
    }
}

/** Single-choice segmented control (radio-group semantics). */
@Composable
fun <T> Segmented(options: List<Pair<T, String>>, selected: T, onSelect: (T) -> Unit) {
    val c = Celestia.colors
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(999.dp)).background(c.line.copy(alpha = 0.10f))
            .border(1.dp, c.line, RoundedCornerShape(999.dp)).padding(4.dp).selectableGroup(),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        for ((value, label) in options) {
            val on = value == selected
            Box(
                Modifier.weight(1f).heightIn(min = 44.dp).clip(RoundedCornerShape(999.dp))
                    .background(if (on) c.accentStrong else Color.Transparent)
                    .selectable(selected = on, role = Role.RadioButton, onClick = { onSelect(value) }),
                contentAlignment = Alignment.Center,
            ) {
                Text(label, style = MaterialTheme.typography.labelMedium.copy(fontWeight = if (on) FontWeight.Bold else FontWeight.SemiBold),
                    color = if (on) c.onAccent else c.textMain)
            }
        }
    }
}

@Composable
fun Note(text: String, tone: Tone = Tone.INFO) {
    val c = Celestia.colors
    val (fg, bg) = when (tone) {
        Tone.WARN -> c.warn to c.warnSoft
        Tone.DANGER -> c.danger to c.dangerSoft
        Tone.OK -> c.ok to c.okSoft
        Tone.INFO -> c.accent to c.accent.copy(alpha = 0.09f)
    }
    Text(
        text, style = MaterialTheme.typography.bodySmall, color = if (tone == Tone.INFO) c.textMuted else fg,
        modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(bg)
            .border(1.dp, fg.copy(alpha = 0.25f), RoundedCornerShape(16.dp)).padding(14.dp),
    )
}
