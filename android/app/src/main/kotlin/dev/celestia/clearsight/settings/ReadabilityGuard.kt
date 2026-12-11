package dev.celestia.clearsight.settings

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.util.TypedValue
import dev.celestia.clearsight.engine.metrics.Readability
import java.util.concurrent.Executors

/**
 * Runs the readability guard ([Readability.evaluate]) for the current vision profile and the
 * phone's font size, off the main thread, latest request wins. Results are cached per input so
 * switching tabs or re-committing the same profile is instant.
 *
 * The observer runs at half the native pixel density (pixelScale = density / 2): the Android
 * scale study (scripts/effectiveness/android_scale.ts) found half-resolution Legibility within
 * 0.02 logMAR of native, and it keeps the check to a few seconds on the phone CPU.
 */
object ReadabilityGuard {
    /** Body text size assumed for apps and web pages (Chrome's default 16 CSS px = 16 dp at 100%). */
    const val BODY_TEXT_SP = 16.0

    sealed interface State {
        data object Idle : State
        data object Checking : State
        data class Ready(val result: Readability.Result, val bodyTextDp: Double, val fontScale: Double) : State
        data class Failed(val message: String) : State
    }

    private const val TAG = "ClearSightReadability"
    private val executor = Executors.newSingleThreadExecutor { r -> Thread(r, "readability").apply { priority = Thread.MIN_PRIORITY + 1 } }
    private val main = Handler(Looper.getMainLooper())
    @Volatile private var latestKey: String? = null
    @Volatile private var latestListener: ((State) -> Unit)? = null
    private val pending = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
    private val cache = LinkedHashMap<String, State.Ready>()

    /** Effective scale of [BODY_TEXT_SP] text at the current font size (Android 14+ scales large text non-linearly). */
    fun bodyTextDp(ctx: Context): Double {
        val m = ctx.resources.displayMetrics
        return TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, BODY_TEXT_SP.toFloat(), m).toDouble() / m.density
    }

    fun nominalFontScale(ctx: Context): Double = ctx.resources.configuration.fontScale.toDouble()

    fun check(ctx: Context, profile: VisionProfile, onState: (State) -> Unit) {
        val dpPpi = SettingsStore.dpPpi(ctx)
        val bodyDp = bodyTextDp(ctx)
        val fontScale = nominalFontScale(ctx)
        val density = ctx.resources.displayMetrics.density.toDouble()
        val key = listOf(profile.input, profile.residualD, profile.sphereD, profile.ageYears, profile.cylinderD, profile.axisDeg,
            profile.strength, profile.viewingDistanceCm, "%.3f".format(bodyDp), "%.2f".format(dpPpi)).joinToString("|")
        latestKey = key
        latestListener = onState
        synchronized(cache) { cache[key] }?.let { onState(it); return }
        onState(State.Checking)
        // The same input already queued or running (e.g. the activity was recreated): its result is delivered to the latest listener.
        if (!pending.add(key)) return
        executor.execute {
            if (latestKey != key) { pending.remove(key); return@execute }
            val state = try {
                val settings = profile.toSettings(dpPpi)
                // Font scale passed as the effective body-text ratio so the recommendation is in on-screen size.
                val r = Readability.evaluate(settings.config, settings.strength, maxOf(1.0, density / 2), BODY_TEXT_SP, bodyDp / BODY_TEXT_SP)
                Log.i(TAG, "verdict ${r.verdict} text %.2f orig %.2f comp %.2f focus %.2f rec ${r.recommendedFontScale} (%.0f ms)".format(
                    r.textLogMar, r.originalThreshold.logMar, r.compensatedThreshold.logMar, r.compensatedInFocusThreshold.logMar, r.computeMs))
                State.Ready(r, bodyDp, fontScale).also { synchronized(cache) { cache[key] = it; if (cache.size > 16) cache.remove(cache.keys.first()) } }
            } catch (t: Throwable) {
                Log.e(TAG, "readability check failed", t)
                State.Failed(t.message ?: t.javaClass.simpleName)
            }
            pending.remove(key)
            main.post { if (latestKey == key) latestListener?.invoke(state) }
        }
    }
}
