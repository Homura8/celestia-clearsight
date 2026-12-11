package dev.celestia.clearsight.gpu

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject

/**
 * Debug-only in-process GPU self-test: `adb shell am broadcast -n dev.celestia.clearsight/.gpu.GpuSelfTestReceiver
 * -a dev.celestia.clearsight.GPUTEST [--es bench WxH]`. Runs [GpuParityCheck] on a private EGL context
 * (and optionally a timing benchmark) without force-stopping the app, unlike instrumentation.
 */
class GpuSelfTestReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        val pending = goAsync()
        val bench = intent.getStringExtra("bench")
        Thread({
            val egl = EglCore()
            try {
                val fx = Json.parseToJsonElement(context.assets.open("legibility.json").bufferedReader().readText()).jsonObject
                GpuParityCheck(fx).runAll()
                Log.i(TAG, "GPU parity: PASS")
                if (bench != null) GpuBenchmark.run(bench)
            } catch (t: Throwable) {
                Log.e(TAG, "GPU self-test FAILED: ${t.message}", t)
            } finally {
                egl.release()
                pending.finish()
            }
        }, "clearsight-gpu-selftest").start()
    }

    companion object { const val TAG = GpuParityCheck.TAG }
}
