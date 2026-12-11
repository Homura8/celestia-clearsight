package dev.celestia.clearsight.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import androidx.compose.material3.Typography
import dev.celestia.clearsight.R

/**
 * Celestia Design Language v4.0, "Frosted Observatory · Luminous Silk Glass", mapped from the
 * canonical web tokens (src/styles/tokens.css): pastel light sky / plum-indigo dark sky, Silk Glass
 * surfaces, Quicksand (self-hosted, SIL OFL) with a warm serif italic accent, AAA-leaning ink, and a
 * first-class high-contrast variant.
 */
@Immutable
data class CelestiaColors(
    val bg1: Color, val bg2: Color, val bg3: Color,
    val textMain: Color, val textMuted: Color,
    val accent: Color, val accentStrong: Color,
    val orbPink: Color, val orbLav: Color, val orbGold: Color, val orbOpacity: Float,
    val skyTint: Color,
    val glassBg: Color, val glassRim: Color, val glassShadow: Color,
    val line: Color, val surfaceSolid: Color, val borderSilk: Color,
    val ok: Color, val okSoft: Color, val warn: Color, val warnSoft: Color, val danger: Color, val dangerSoft: Color,
    val onAccent: Color,
    val dark: Boolean,
)

private fun mix(a: Color, b: Color, t: Float) = Color(
    a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t, a.blue + (b.blue - a.blue) * t, a.alpha + (b.alpha - a.alpha) * t,
)

val LightSky = CelestiaColors(
    bg1 = Color(0xFFF9EEE8), bg2 = Color(0xFFF3EFF7), bg3 = Color(0xFFE9EEF8),
    textMain = Color(0xFF2A2138), textMuted = Color(0xFF4B405D),
    accent = Color(0xFF5B437A), accentStrong = Color(0xFF3E2C57),
    orbPink = Color(0xFFE9BCCD), orbLav = Color(0xFFC0B2E4), orbGold = Color(0xFFE7CDE1), orbOpacity = 0.40f,
    skyTint = Color(0xFFC6B4E0),
    glassBg = Color(255, 253, 255, (0.76f * 255).toInt()), glassRim = Color(255, 255, 255, (0.95f * 255).toInt()),
    glassShadow = Color(75, 52, 108, (0.08f * 255).toInt()),
    line = Color(82, 62, 110, (0.16f * 255).toInt()), surfaceSolid = Color(0xFFFBF9FD),
    borderSilk = mix(Color(255, 255, 255, 242), Color(0xFF5B437A), 0.22f),
    ok = Color(0xFF1B6B47), okSoft = Color(27, 107, 71, 28), warn = Color(0xFF8C4D0F), warnSoft = Color(180, 104, 24, 31),
    danger = Color(0xFFA42636), dangerSoft = Color(164, 38, 54, 28), onAccent = Color(0xFFFBF9FD), dark = false,
)

val DarkSky = CelestiaColors(
    bg1 = Color(0xFF252132), bg2 = Color(0xFF211E30), bg3 = Color(0xFF20273A),
    textMain = Color(0xFFF2EDF8), textMuted = Color(0xFFC9BFD7),
    accent = Color(0xFFCDB8E8), accentStrong = Color(0xFFE6D6F5),
    orbPink = Color(0xFF6A435E), orbLav = Color(0xFF534374), orbGold = Color(0xFF58455F), orbOpacity = 0.44f,
    skyTint = Color(0xFF9F94CA),
    glassBg = Color(44, 38, 60, (0.84f * 255).toInt()), glassRim = Color(237, 222, 255, (0.20f * 255).toInt()),
    glassShadow = Color(8, 4, 20, (0.28f * 255).toInt()),
    line = Color(220, 204, 242, (0.18f * 255).toInt()), surfaceSolid = Color(0xFF2F293D),
    borderSilk = mix(Color(237, 222, 255, 51), Color(0xFFCDB8E8), 0.22f),
    ok = Color(0xFF7BE0AB), okSoft = Color(123, 224, 171, 36), warn = Color(0xFFF6C478), warnSoft = Color(246, 196, 120, 36),
    danger = Color(0xFFF598A4), dangerSoft = Color(245, 152, 164, 38), onAccent = Color(0xFF211E30), dark = true,
)

private fun CelestiaColors.highContrast(): CelestiaColors = if (dark) copy(
    textMain = Color.White, textMuted = Color(0xFFEBE4F5), accent = Color(0xFFE5D2FF), accentStrong = Color(0xFFF6EEFF),
    glassBg = Color(0xFF171321), surfaceSolid = Color(0xFF171321), line = Color(240, 232, 255, 122),
    borderSilk = Color(0xFFD8C8F0), orbOpacity = 0.10f, ok = Color(0xFF92F5C0), warn = Color(0xFFFFD58E), danger = Color(0xFFFFB3BE),
) else copy(
    textMain = Color(0xFF120D1C), textMuted = Color(0xFF2D243D), accent = Color(0xFF3D245C), accentStrong = Color(0xFF23113B),
    glassBg = Color.White, surfaceSolid = Color.White, line = Color(26, 18, 42, 115), borderSilk = Color(0xFF2D243D),
    orbOpacity = 0.12f, ok = Color(0xFF0D5434), warn = Color(0xFF733A00), danger = Color(0xFF8F1122),
)

val Quicksand = FontFamily(
    Font(R.font.quicksand_400, FontWeight.Normal),
    Font(R.font.quicksand_500, FontWeight.Medium),
    Font(R.font.quicksand_600, FontWeight.SemiBold),
    Font(R.font.quicksand_700, FontWeight.Bold),
)

/** Warm editorial italic accent (--font-serif); the platform serif stands in for Iowan Old Style. */
val SerifAccent = TextStyle(fontFamily = FontFamily.Serif, fontStyle = FontStyle.Italic)

val LocalCelestia = staticCompositionLocalOf { LightSky }

object Celestia {
    val colors: CelestiaColors @Composable get() = LocalCelestia.current
}

private fun typography(c: CelestiaColors) = Typography(
    displaySmall = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Bold, fontSize = 34.sp, lineHeight = 40.sp, color = c.textMain),
    headlineSmall = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Bold, fontSize = 24.sp, lineHeight = 30.sp, color = c.textMain),
    titleLarge = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.SemiBold, fontSize = 20.sp, lineHeight = 26.sp, color = c.textMain),
    titleMedium = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.SemiBold, fontSize = 17.sp, lineHeight = 23.sp, color = c.textMain),
    bodyLarge = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Medium, fontSize = 16.sp, lineHeight = 24.sp, color = c.textMain),
    bodyMedium = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Medium, fontSize = 15.sp, lineHeight = 22.sp, color = c.textMuted),
    bodySmall = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Medium, fontSize = 14.sp, lineHeight = 20.sp, color = c.textMuted),
    labelLarge = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.Bold, fontSize = 16.sp, lineHeight = 20.sp),
    labelMedium = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.SemiBold, fontSize = 14.sp, lineHeight = 18.sp),
    labelSmall = TextStyle(fontFamily = Quicksand, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, lineHeight = 17.sp),
)

@Composable
fun CelestiaTheme(highContrast: Boolean = false, content: @Composable () -> Unit) {
    val base = if (isSystemInDarkTheme()) DarkSky else LightSky
    val c = if (highContrast) base.highContrast() else base
    val scheme = if (c.dark) darkColorScheme(
        primary = c.accent, onPrimary = c.onAccent, secondary = c.accentStrong, background = c.bg2, surface = c.surfaceSolid,
        onBackground = c.textMain, onSurface = c.textMain, onSurfaceVariant = c.textMuted, outline = c.line, error = c.danger,
    ) else lightColorScheme(
        primary = c.accent, onPrimary = c.onAccent, secondary = c.accentStrong, background = c.bg2, surface = c.surfaceSolid,
        onBackground = c.textMain, onSurface = c.textMain, onSurfaceVariant = c.textMuted, outline = c.line, error = c.danger,
    )
    CompositionLocalProvider(LocalCelestia provides c) {
        MaterialTheme(colorScheme = scheme, typography = typography(c), content = content)
    }
}
