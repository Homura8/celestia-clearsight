package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.Fixtures.d
import dev.celestia.clearsight.engine.Fixtures.floats
import dev.celestia.clearsight.engine.Fixtures.i
import dev.celestia.clearsight.engine.Fixtures.b
import dev.celestia.clearsight.engine.Fixtures.obj
import dev.celestia.clearsight.engine.Fixtures.opt
import dev.celestia.clearsight.engine.Fixtures.s
import dev.celestia.clearsight.engine.Fixtures.doubles
import dev.celestia.clearsight.engine.optics.Psf
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Parity of the Kotlin optics port with the TypeScript reference engine: residual refraction,
 * wave-optics PSFs (all four PSF models, LCA, HOAs, Stiles-Crawford, HiDPI 3.75x grid, ensemble
 * offsets), reliability, MTF landmarks and feasibility regime.
 */
class OpticsParityTest {
    private val optics = Fixtures.load("optics.json")

    @Test
    fun residualRefractionAndPsfMatchReference() {
        assertTrue("fixture set is complete", optics.size >= 14)
        for ((id, el) in optics) {
            val o = el.obj
            val cfg = Fixtures.config(o["config"]!!.obj)
            val psf = Psf.generate(cfg, o["maxKernelSize"]!!.i, defocusOffsetD = o.opt("defocusOffsetD")?.d ?: 0.0)
            val ref = o["psf"]!!.obj
            val r = ref["residual"]!!.obj
            val tol = 1e-9
            assertEquals("$id residual m1", r["residualMeridian1D"]!!.d, psf.residual.residualMeridian1D, tol)
            assertEquals("$id residual m2", r["residualMeridian2D"]!!.d, psf.residual.residualMeridian2D, tol)
            assertEquals("$id accommodation", r["appliedAccommodationD"]!!.d, psf.residual.appliedAccommodationD, tol)
            assertEquals("$id M", r["M"]!!.d, psf.residual.residualVectors.mD, tol)
            assertEquals("$id J0", r["J0"]!!.d, psf.residual.residualVectors.j0D, tol)
            assertEquals("$id J45", r["J45"]!!.d, psf.residual.residualVectors.j45D, tol)
            assertEquals("$id blur px", r["geometricBlurDiameterPx"]!!.d, psf.residual.geometricBlurDiameterPx, 1e-7)
            assertEquals("$id ppd", r["pixelsPerDegree"]!!.d, psf.residual.pixelsPerDegree, 1e-9)
            assertEquals("$id pupil", ref["effectivePupilMm"]!!.d, psf.effectivePupilMm, 1e-9)

            assertEquals("$id size", ref["size"]!!.i, psf.size)
            assertEquals("$id required", ref["requiredKernelSize"]!!.i, psf.requiredKernelSize)
            assertEquals("$id grid", ref["pupilGridSize"]!!.i, psf.pupilGridSize)
            assertEquals("$id oversample", ref["oversampleFactor"]!!.i, psf.oversampleFactor)
            assertEquals("$id nyquist", ref["nyquistSafe"]!!.b, psf.nyquistSafe)
            assertEquals("$id reliability", ref["modelReliability"]!!.s, psf.modelReliability.id)
            assertEquals("$id strehl", ref["strehlRatio"]!!.d, psf.strehlRatio, 1e-9)
            assertEquals("$id phase step", ref["maxPhaseStepRad"]!!.d, psf.maxPhaseStepRad, 1e-9)
            assertEquals("$id captured", ref["capturedEnergyFraction"]!!.d, psf.capturedEnergyFraction, 1e-9)
            val lca = ref["lcaOffsetsD"]!!.doubles()
            for (c in 0 until 3) assertEquals("$id lca $c", lca[c], psf.lcaOffsetsD[c], 1e-12)

            val lum = ref["luminancePsf"]!!.floats()
            val diff = Fixtures.maxAbsDiff(lum, psf.luminancePsf)
            assertTrue("$id luminance PSF max |diff| $diff", diff < 1e-7)

            val mtf = ref["mtf"]!!.obj
            assertEquals("$id cutoff50", mtf["cutoff50Cpd"]!!.d, psf.mtf.cutoff50Cpd, 1e-9)
            assertEquals("$id first null", mtf.opt("firstNearNullCpd")?.d, psf.mtf.firstNearNullCpd)
            assertEquals("$id regime", ref["feasibility"]!!.obj["regime"]!!.s, psf.feasibility.regime.id)
            assertEquals("$id score", ref["feasibility"]!!.obj["score"]!!.i, psf.feasibility.score)
        }
    }
}
