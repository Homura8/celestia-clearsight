package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.Fixtures.b
import dev.celestia.clearsight.engine.Fixtures.d
import dev.celestia.clearsight.engine.Fixtures.floats
import dev.celestia.clearsight.engine.Fixtures.i
import dev.celestia.clearsight.engine.Fixtures.obj
import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.algorithms.RetinalSimulation
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.CpuReference
import dev.celestia.clearsight.engine.pipeline.DesignContext
import dev.celestia.clearsight.engine.pipeline.FirPlan
import dev.celestia.clearsight.engine.pipeline.LuminanceAdmmPlan
import kotlinx.serialization.json.jsonArray
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * End-to-end parity of both Legibility tiers (through the Compensator/plan pipeline, i.e. the same
 * entry points the Android app uses) and of the retinal simulation with the TypeScript reference.
 */
class LegibilityParityTest {
    private val fx = Fixtures.load("legibility.json")
    private val image = fx["image"]!!.obj.let {
        LinearImage(it["width"]!!.i, it["height"]!!.i, it["r"]!!.floats(), it["g"]!!.floats(), it["b"]!!.floats())
    }

    private val inverted = LinearImage(image.width, image.height,
        FloatArray(image.r.size) { 1f - image.r[it] }, FloatArray(image.g.size) { 1f - image.g[it] }, FloatArray(image.b.size) { 1f - image.b[it] })

    private fun imageFor(o: kotlinx.serialization.json.JsonObject) = if (o["inverted"]?.b == true) inverted else image

    private fun assertImage(label: String, ref: kotlinx.serialization.json.JsonObject, img: LinearImage, tol: Double) {
        val dr = Fixtures.maxAbsDiff(ref["r"]!!.floats(), img.r)
        val dg = Fixtures.maxAbsDiff(ref["g"]!!.floats(), img.g)
        val db = Fixtures.maxAbsDiff(ref["b"]!!.floats(), img.b)
        assertTrue("$label max |diff| r=$dr g=$dg b=$db (tol $tol)", maxOf(dr, dg, db) <= tol)
    }

    @Test
    fun legibilityAdmmMatchesReference() {
        for (c in fx["cases"]!!.jsonArray) {
            val o = c.obj
            val id = o["id"]!!.toString()
            val ctx = DesignContext.create(Fixtures.config(o["config"]!!.obj), o["pixelScale"]!!.d, o["maxDisplayRadiance"]!!.d)
            assertEquals("$id maxKernel", o["maxKernel"]!!.i, ctx.maxKernel)
            val plan = Compensators.legibility.plan(ctx, o["strength"]!!.d) as LuminanceAdmmPlan
            val out = CpuReference.execute(imageFor(o), plan)
            val ref = o["admm"]!!.obj
            assertImage("$id ADMM", ref, out.image, 2e-6)
            assertEquals("$id iterations", ref["iterationsUsed"]!!.i, out.iterationsUsed)
            assertEquals("$id preClipMin", ref["preClipMin"]!!.d, out.preClipMin, 1e-9)
            assertEquals("$id preClipMax", ref["preClipMax"]!!.d, out.preClipMax, 1e-9)
            assertEquals("$id clipped", ref["clippedFraction"]!!.d, out.clippedFraction, 1e-12)
            assertEquals("$id primal", ref["primalResidual"]!!.d, out.primalResidual!!, 1e-9)
        }
    }

    @Test
    fun legibilityRealtimeKernelAndFilterMatchReference() {
        for (c in fx["cases"]!!.jsonArray) {
            val o = c.obj
            val id = o["id"]!!.toString()
            val ctx = DesignContext.create(Fixtures.config(o["config"]!!.obj), o["pixelScale"]!!.d, o["maxDisplayRadiance"]!!.d)
            val plan = Compensators.legibilityRealtime().plan(ctx, o["strength"]!!.d) as FirPlan
            val ref = o["realtime"]!!.obj
            assertEquals("$id fir size", ref["firSize"]!!.i, plan.kernel.size)
            val kd = Fixtures.maxAbsDiff(ref["kernel"]!!.floats(), plan.kernel.channels[0])
            assertTrue("$id kernel max |diff| $kd", kd < 1e-7)
            val aff = plan.kernel.resolveAffine()
            assertEquals("$id cLow", ref["affine"]!!.obj["cLow"]!!.d, aff.cLow, 1e-12)
            assertEquals("$id cSpan", ref["affine"]!!.obj["cSpan"]!!.d, aff.cSpan, 1e-12)
            val out = CpuReference.execute(imageFor(o), plan)
            assertImage("$id RT", ref, out.image, 2e-6)
            assertEquals("$id RT clipped", ref["clippedFraction"]!!.d, out.clippedFraction, 1e-12)
        }
    }

    @Test
    fun strengthZeroIsExactIdentity() {
        // The reference marks the strength-0 kernel as identity; the exact bypass happens in the dispatcher
        // (runLegibilityRealtime) because applyCompactKernel itself still applies the soft knee.
        assertTrue(fx["identity"]!!.obj["isIdentity"]!!.b)
        val o = fx["cases"]!!.jsonArray[0].obj
        val ctx = DesignContext.create(Fixtures.config(o["config"]!!.obj), 1.0)
        for (comp in Compensators.all) {
            val out = CpuReference.execute(image, comp.plan(ctx, 0.0))
            for (i in image.r.indices) {
                assertEquals("${comp.id} identity", image.r[i], out.image.r[i], 0f)
                assertEquals("${comp.id} identity", image.b[i], out.image.b[i], 0f)
            }
        }
        val k = (Compensators.legibilityRealtime().plan(ctx, 0.0) as FirPlan).kernel
        assertTrue(k.isIdentity)
    }

    @Test
    fun retinalSimulationMatchesReference() {
        for (c in fx["cases"]!!.jsonArray) {
            val o = c.obj
            val ctx = DesignContext.create(Fixtures.config(o["config"]!!.obj), o["pixelScale"]!!.d, o["maxDisplayRadiance"]!!.d)
            val sim = RetinalSimulation.simulate(imageFor(o), ctx.psf, o["maxDisplayRadiance"]!!.d)
            assertImage("${o["id"]} retinal", o["retinalUnmodified"]!!.obj, sim, 2e-6)
        }
    }

    @Test
    fun achromaticContentStaysExactlyAchromatic() {
        val n = image.width * image.height
        val grey = LinearImage(image.width, image.height, image.g.copyOf(), image.g.copyOf(), image.g.copyOf())
        val o = fx["cases"]!!.jsonArray[0].obj
        val ctx = DesignContext.create(Fixtures.config(o["config"]!!.obj), 1.0)
        for (comp in listOf(Compensators.legibility, Compensators.legibilityRealtime())) {
            val out = CpuReference.execute(grey, comp.plan(ctx, 0.78)).image
            for (i in 0 until n) {
                assertEquals("${comp.id} R==G", out.g[i], out.r[i], 0f)
                assertEquals("${comp.id} B==G", out.g[i], out.b[i], 0f)
            }
        }
    }
}
