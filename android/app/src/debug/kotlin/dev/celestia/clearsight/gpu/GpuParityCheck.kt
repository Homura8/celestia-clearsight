package dev.celestia.clearsight.gpu

import android.util.Log
import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.DisplayPolarity
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.HigherOrderAberrations
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.PsfModelType
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.DesignContext
import dev.celestia.clearsight.engine.pipeline.FirPlan
import dev.celestia.clearsight.engine.pipeline.LuminanceAdmmPlan
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.abs

/**
 * On-device parity of the GLES 3.1 compute executors with the TypeScript reference engine (golden
 * fixtures from scripts/android/export_parity_fixtures.ts). The GPU runs in fp32 while the
 * reference is fp64, so tolerances are explicit and reported; grey content must stay exactly
 * achromatic on the GPU as well. Requires a current ES 3.1 context on the calling thread.
 * Used by the instrumented GpuParityTest and by the debug-only in-process self-test broadcast
 * (instrumentation force-stops the app, which also disables its accessibility service).
 */
class GpuParityCheck(private val fx: JsonObject) {
    class Failure(msg: String) : AssertionError(msg)
    private fun assertTrue(msg: String, ok: Boolean) { if (!ok) throw Failure(msg) }
    val report = ArrayList<String>()

    private val JsonElement.d get() = jsonPrimitive.double
    private val JsonElement.i get() = jsonPrimitive.int
    private val JsonElement.b get() = jsonPrimitive.boolean
    private fun JsonElement.floats() = jsonArray.map { it.jsonPrimitive.double.toFloat() }.toFloatArray()
    private fun JsonObject.opt(k: String) = this[k]?.takeIf { it !is JsonNull }

    private fun eye(o: JsonObject) = EyePrescription(o["sphereD"]!!.d, o["cylinderD"]!!.d, o["axisDeg"]!!.d, o.opt("addD")?.d, o["vertexDistanceMm"]!!.d)
    private fun config(o: JsonObject): OpticalConfig {
        val h = o["hoa"]!!.jsonObject
        return OpticalConfig(
            eye = eye(o["eye"]!!.jsonObject), otherEye = o.opt("otherEye")?.let { eye(it.jsonObject) },
            ageYears = o["ageYears"]!!.d, useManualAccommodationMax = o["useManualAccommodationMax"]!!.b,
            manualAccommodationMaxD = o["manualAccommodationMaxD"]!!.d,
            accommodationMode = AccommodationMode.of(o["accommodationMode"]!!.jsonPrimitive.content),
            manualAccommodationD = o["manualAccommodationD"]!!.d, viewingDistanceCm = o["viewingDistanceCm"]!!.d,
            displayPpi = o["displayPpi"]!!.d, displayLuminanceCdM2 = o["displayLuminanceCdM2"]!!.d,
            polarity = DisplayPolarity.of(o["polarity"]!!.jsonPrimitive.content),
            autoPupilFromLuminance = o["autoPupilFromLuminance"]!!.b, pupilDiameterMm = o["pupilDiameterMm"]!!.d,
            psfModel = PsfModelType.of(o["psfModel"]!!.jsonPrimitive.content),
            enableStilesCrawford = o["enableStilesCrawford"]!!.b,
            hoa = HigherOrderAberrations(h["c3m3"]!!.d, h["c3m1"]!!.d, h["c3p1"]!!.d, h["c3p3"]!!.d, h["c40"]!!.d, h["c4m2"]!!.d, h["c4p2"]!!.d),
        )
    }

    private fun image(): LinearImage = fx["image"]!!.jsonObject.let { LinearImage(it["width"]!!.i, it["height"]!!.i, it["r"]!!.floats(), it["g"]!!.floats(), it["b"]!!.floats()) }

    /** The case's source: the fixture image, or its inverse (light on dark) for dark-mode cases. */
    private fun imageFor(o: JsonObject): LinearImage {
        val img = image()
        if (o.opt("inverted")?.jsonPrimitive?.boolean != true) return img
        val inv = { a: FloatArray -> FloatArray(a.size) { 1f - a[it] } }
        return LinearImage(img.width, img.height, inv(img.r), inv(img.g), inv(img.b))
    }

    private fun toRgba(img: LinearImage) = FloatArray(img.width * img.height * 4).also { a ->
        for (i in 0 until img.width * img.height) { a[4 * i] = img.r[i]; a[4 * i + 1] = img.g[i]; a[4 * i + 2] = img.b[i]; a[4 * i + 3] = 1f }
    }

    private class Diff(val max: Double, val mean: Double)
    private fun diff(ref: JsonObject, rgba: FloatArray): Diff {
        var mx = 0.0; var sum = 0.0; var cnt = 0
        for ((c, key) in listOf("r", "g", "b").withIndex()) {
            val r = ref[key]!!.floats()
            for (i in r.indices) { val d = abs(r[i] - rgba[4 * i + c].toDouble()); mx = maxOf(mx, d); sum += d; cnt++ }
        }
        return Diff(mx, sum / cnt)
    }

    fun admmMatchesReferenceWithinFp32Tolerance() {
        val img = image()
        val src = LinearTexture(img.width, img.height)
        val out = LinearTexture(img.width, img.height)
        for (c in fx["cases"]!!.jsonArray) {
            val o = c.jsonObject
            src.upload(toRgba(imageFor(o)))
            val ctx = DesignContext.create(config(o["config"]!!.jsonObject), o["pixelScale"]!!.d, o["maxDisplayRadiance"]!!.d)
            val plan = Compensators.legibility.plan(ctx, o["strength"]!!.d) as LuminanceAdmmPlan
            val gpu = GpuLegibilityAdmm(img.width, img.height, plan)
            gpu.run(src, out, diagnostics = true)
            val d = diff(o["admm"]!!.jsonObject, out.read())
            val ref = o["admm"]!!.jsonObject
            report += ("ADMM ${o["id"]}: max |diff| %.2e mean %.2e  primal gpu %.4e ref %.4e  preClip gpu [%.4f, %.4f] ref [%.4f, %.4f]".format(
                d.max, d.mean, gpu.lastPrimalResidual, ref["primalResidual"]!!.d, gpu.lastPreClipMin, gpu.lastPreClipMax, ref["preClipMin"]!!.d, ref["preClipMax"]!!.d)).also { Log.i(TAG, it) }
            gpu.release()
            // fp32 GPU vs fp64 reference: measured ~5e-7 on Adreno 830; 1e-5 is ~1/400 of an 8-bit step.
            assertTrue("${o["id"]} ADMM max |diff| ${d.max}", d.max < 1e-5)
            assertTrue("${o["id"]} ADMM mean |diff| ${d.mean}", d.mean < 1e-6)
            assertTrue("${o["id"]} primal residual", abs(gpu.lastPrimalResidual - ref["primalResidual"]!!.d) < 1e-5)
        }
        src.release(); out.release()
    }

    fun realtimeFirMatchesReference() {
        val img = image()
        val src = LinearTexture(img.width, img.height)
        val out = LinearTexture(img.width, img.height)
        for (c in fx["cases"]!!.jsonArray) {
            val o = c.jsonObject
            src.upload(toRgba(imageFor(o)))
            val ctx = DesignContext.create(config(o["config"]!!.jsonObject), o["pixelScale"]!!.d, o["maxDisplayRadiance"]!!.d)
            val plan = Compensators.legibilityRealtime().plan(ctx, o["strength"]!!.d) as FirPlan
            val fir = GpuFir(plan.kernel)
            fir.run(src, out)
            val d = diff(o["realtime"]!!.jsonObject, out.read())
            report += ("RT ${o["id"]}: max |diff| %.2e mean %.2e".format(d.max, d.mean)).also { Log.i(TAG, it) }
            fir.release()
            assertTrue("${o["id"]} RT max |diff| ${d.max}", d.max < 1e-5)
        }
        src.release(); out.release()
    }

    fun greyContentStaysExactlyAchromaticOnGpu() {
        val img = image()
        val grey = LinearImage(img.width, img.height, img.g.copyOf(), img.g.copyOf(), img.g.copyOf())
        val src = LinearTexture(img.width, img.height).also { it.upload(toRgba(grey)) }
        val out = LinearTexture(img.width, img.height)
        val o = fx["cases"]!!.jsonArray[0].jsonObject
        val ctx = DesignContext.create(config(o["config"]!!.jsonObject), 1.0)
        val admm = GpuLegibilityAdmm(img.width, img.height, Compensators.legibility.plan(ctx, 0.78) as LuminanceAdmmPlan)
        val fir = GpuFir((Compensators.legibilityRealtime().plan(ctx, 0.78) as FirPlan).kernel)
        for ((name, run) in listOf<Pair<String, () -> Unit>>("admm" to { admm.run(src, out) }, "fir" to { fir.run(src, out) })) {
            run()
            val a = out.read()
            for (i in 0 until img.width * img.height) {
                assertTrue("$name R==G at $i", a[4 * i] == a[4 * i + 1])
                assertTrue("$name B==G at $i", a[4 * i + 2] == a[4 * i + 1])
            }
        }
        admm.release(); fir.release(); src.release(); out.release()
    }

    fun runAll() { admmMatchesReferenceWithinFp32Tolerance(); realtimeFirMatchesReference(); greyContentStaysExactlyAchromaticOnGpu() }

    companion object { const val TAG = "ClearSightGpuTest" }
}
