package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import android.os.SystemClock
import android.util.Log
import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.DesignContext
import dev.celestia.clearsight.engine.pipeline.FirPlan
import dev.celestia.clearsight.engine.pipeline.LuminanceAdmmPlan

/**
 * Timing of both Legibility tiers at a given processing size on the phone GPU (glFinish-bounded
 * wall time, median of runs). Scale arg "WxH@s": processing pixels and pixels-per-dp.
 */
object GpuBenchmark {
    fun run(spec: String) {
        val (dims, sc) = spec.split("@").let { it[0] to (it.getOrNull(1)?.toDouble() ?: 3.75) }
        val (w, h) = dims.split("x").map { it.toInt() }
        val cfg = OpticalConfig(
            eye = EyePrescription(0.0, 0.0, 0.0, null, 12.0), ageYears = 55.0,
            accommodationMode = AccommodationMode.COMFORTABLE, viewingDistanceCm = 35.0,
            displayPpi = 521.7689 / 3.75, displayLuminanceCdM2 = 250.0,
        )
        val t0 = SystemClock.elapsedRealtimeNanos()
        val ctx = DesignContext.create(cfg, sc)
        val admmPlan = Compensators.legibility.plan(ctx, 0.78) as LuminanceAdmmPlan
        val firPlan = Compensators.legibilityRealtime().plan(ctx, 0.78) as FirPlan
        Log.i(TAG, "bench $w x $h @ $sc: design (PSF ensemble) %.0f ms, psf %d, blur %.1f px, fir %d".format(
            (SystemClock.elapsedRealtimeNanos() - t0) / 1e6, ctx.psf.size, ctx.psf.residual.geometricBlurDiameterPx, firPlan.kernel.size))
        val src = LinearTexture(w, h)
        val pattern = FloatArray(w * h * 4) { i -> if (i % 4 == 3) 1f else if (((i / 4) % w / 7 + (i / 4) / w / 9) % 3 == 0) 0.02f else 0.9f }
        src.upload(pattern)
        val out = LinearTexture(w, h)
        fun time(label: String, runs: Int, block: () -> Unit) {
            block(); GLES31.glFinish()
            val ts = (0 until runs).map {
                val a = SystemClock.elapsedRealtimeNanos(); block(); GLES31.glFinish(); (SystemClock.elapsedRealtimeNanos() - a) / 1e6
            }.sorted()
            Log.i(TAG, "bench $label: median %.1f ms (min %.1f, max %.1f)".format(ts[ts.size / 2], ts.first(), ts.last()))
        }
        run {
            val probe = GpuLegibilityAdmm(w, h, admmPlan)
            val fw = probe.fftW; val fh = probe.fftH
            probe.release()
            val fft = GpuFft(maxOf(fw, fh))
            val buf = Ssbo(fw.toLong() * fh * 8)
            time("FFT row pass ${fw}x$fh", 10) { fft.pass(buf, fw, fh, rows = true, inverse = false) }
            time("FFT column pass ${fw}x$fh", 10) { fft.pass(buf, fw, fh, rows = false, inverse = false) }
            buf.release(); fft.release()
        }
        val tb = SystemClock.elapsedRealtimeNanos()
        val admm = GpuLegibilityAdmm(w, h, admmPlan)
        GLES31.glFinish()
        Log.i(TAG, "bench ADMM grid ${admm.fftW}x${admm.fftH}, coefficients %.0f ms".format((SystemClock.elapsedRealtimeNanos() - tb) / 1e6))
        time("ADMM 8 it", 5) { admm.run(src, out) }
        admm.release()
        val fir = GpuFir(firPlan.kernel)
        time("FIR ${firPlan.kernel.size}x${firPlan.kernel.size}", 10) { fir.run(src, out) }
        fir.release()
        src.release(); out.release()
    }

    private const val TAG = GpuParityCheck.TAG
}
