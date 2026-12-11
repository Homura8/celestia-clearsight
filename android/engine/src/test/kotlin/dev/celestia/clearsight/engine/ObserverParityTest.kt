package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.Fixtures.d
import dev.celestia.clearsight.engine.Fixtures.doubles
import dev.celestia.clearsight.engine.Fixtures.i
import dev.celestia.clearsight.engine.Fixtures.obj
import dev.celestia.clearsight.engine.metrics.LetterAcuity
import dev.celestia.clearsight.engine.metrics.Readability
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/** Parity of the letter-acuity observer port with src/metrics/letterAcuity.ts + the effectiveness harness. */
class ObserverParityTest {
    private val fx = Fixtures.load("observer.json")

    @Test
    fun rngIsBitIdentical() {
        val rng = LetterAcuity.GaussianRng(fx["seed"]!!.i)
        fx["rngSamples"]!!.doubles().forEach { assertEquals(it, rng.next(), 1e-15) }
    }

    @Test
    fun chartMatches() {
        val ref = fx["chart"]!!.obj
        val chart = LetterAcuity.buildChart(7.3, 21)
        assertEquals(ref["width"]!!.i, chart.image.width)
        assertEquals(ref["cellSize"]!!.i, chart.cellSize)
        assertEquals(ref["sum"]!!.d, chart.image.r.sumOf { it.toDouble() }, 1e-3)
    }

    @Test
    fun noiseMatchesStudyCalibration() {
        val n = fx["noise"]!!.obj
        assertEquals(n["add"]!!.d, LetterAcuity.SHARP_NOISE.add, 0.0)
        assertEquals(n["mult"]!!.d, LetterAcuity.SHARP_NOISE.mult, 0.0)
    }

    @Test
    fun observerSignalsAndProportionCorrectMatch() {
        for (c in fx["cases"]!!.jsonArray.map { it.jsonObject }) {
            val ev = Readability.Evaluator(Fixtures.config(c["config"]!!.obj), c["strength"]!!.d, c["pixelScale"]!!.d, LetterAcuity.SHARP_NOISE, fx["trials"]!!.i)
            assertEquals(c["ppd"]!!.d, ev.ppd, 1e-9)
            for (s in c["sizes"]!!.jsonArray.map { it.jsonObject }) {
                val lm = s["logMar"]!!.d
                val sig = ev.signals(lm)!!
                fun energy(ws: List<DoubleArray>) = ws.sumOf { w -> w.sumOf { it * it } }
                fun rel(a: Double, b: Double) = abs(a - b) / maxOf(1e-12, abs(b))
                assertTrue("${c["id"]} $lm template energy", rel(energy(sig.templates), s["templateEnergy"]!!.d) < 1e-4)
                val refEnergy = s["viewEnergy"]!!.doubles()
                for (v in 0 until 3) assertTrue("${c["id"]} $lm view $v energy", rel(energy(sig.views[v]), refEnergy[v]) < 1e-4)
                val pc = ev.proportionsCorrect(lm)!!
                val refPc = s["pc"]!!.doubles()
                for (v in 0 until 3) assertEquals("${c["id"]} $lm view $v pc", refPc[v], pc[v], 0.01)
            }
        }
    }
}
