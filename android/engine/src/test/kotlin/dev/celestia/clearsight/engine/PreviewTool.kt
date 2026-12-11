package dev.celestia.clearsight.engine

import dev.celestia.clearsight.engine.algorithms.LinearImage
import dev.celestia.clearsight.engine.algorithms.RetinalSimulation
import dev.celestia.clearsight.engine.optics.AccommodationMode
import dev.celestia.clearsight.engine.optics.Calibration
import dev.celestia.clearsight.engine.optics.EyePrescription
import dev.celestia.clearsight.engine.optics.OpticalConfig
import dev.celestia.clearsight.engine.optics.Psf
import dev.celestia.clearsight.engine.pipeline.Compensators
import dev.celestia.clearsight.engine.pipeline.CpuReference
import dev.celestia.clearsight.engine.pipeline.DesignContext
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import javax.imageio.ImageIO

/**
 * Developer tool (skipped unless -Dclearsight.preview=<png>[:x,y,w,h] is given): runs the CPU reference
 * Legibility solve on a phone screenshot crop for candidate profiles and writes the displayed image plus
 * simulated retinal images for a clear-sighted reader and for the design reader. Phone geometry:
 * 3.75 px/dp, 521.77 ppi, 35 cm.
 */
class PreviewTool {
    @Test
    fun render() {
        val spec = System.getProperty("clearsight.preview")
        assumeTrue("set -Dclearsight.preview to run", !spec.isNullOrBlank())
        val (path, rect) = spec!!.split(":").let { it[0] to it.getOrNull(1)?.split(",")?.map(String::toInt) }
        val img = ImageIO.read(File(path))
        val (x, y, w, h) = rect ?: listOf(0, 0, img.width, img.height)
        val argb = img.getRGB(x, y, w, h, null, 0, w)
        // -Dclearsight.invert=true approximates a light-mode page from a dark-mode screenshot.
        if (System.getProperty("clearsight.invert") == "true") for (i in argb.indices) argb[i] = (argb[i] and 0xff000000.toInt()) or (argb[i].inv() and 0xffffff)
        val src = LinearImage.fromArgb(argb, w, h)
        val outDir = File(path).parentFile
        val dpPpi = 521.7689 / 3.75
        val base = OpticalConfig(eye = EyePrescription(0.0, 0.0, 0.0, null, 12.0), ageYears = 40.0, viewingDistanceCm = 35.0, displayPpi = dpPpi, displayLuminanceCdM2 = 250.0, pupilDiameterMm = 3.0)
        // -Dclearsight.profiles=residualD:strength,... (default: the shipped default and the old example).
        val profiles = System.getProperty("clearsight.profiles")?.split(",")?.map { p ->
            val (m, st) = p.split(":").map(String::toDouble)
            Triple("m${m}-s$st", Calibration.configForResidual(base, m), st)
        } ?: listOf(
            Triple("old", base.copy(ageYears = 55.0, accommodationMode = AccommodationMode.COMFORTABLE, pupilDiameterMm = 3.2), 0.78),
            Triple("new", Calibration.configForResidual(base, 0.5), 0.5),
        )
        val clear = DesignContext.create(Calibration.configForResidual(base, 0.0), 3.75).psf
        fun save(name: String, im: LinearImage) {
            val bi = java.awt.image.BufferedImage(im.width, im.height, java.awt.image.BufferedImage.TYPE_INT_RGB)
            bi.setRGB(0, 0, im.width, im.height, im.toArgb(), 0, im.width)
            ImageIO.write(bi, "png", File(outDir, "preview-$name.png"))
        }
        save("source", src)
        save("source-seen-clear", RetinalSimulation.simulate(src, clear, 1.0))
        for ((name, cfg, strength) in profiles) {
            val ctx = DesignContext.create(cfg, 3.75)
            val t0 = System.nanoTime()
            val out = CpuReference.execute(src, Compensators.legibility.plan(ctx, strength))
            println("$name: residual ${"%.2f".format(ctx.psf.residual.residualVectors.mD)} D, blur ${"%.1f".format(ctx.psf.residual.geometricBlurDiameterPx)} px, " +
                "strength $strength, ${"%.0f".format((System.nanoTime() - t0) / 1e6)} ms")
            save("$name-displayed", out.image)
            save("$name-seen-clear", RetinalSimulation.simulate(out.image, clear, 1.0))
            save("$name-seen-design", RetinalSimulation.simulate(out.image, ctx.psf, 1.0))
            save("source-seen-design-$name", RetinalSimulation.simulate(src, ctx.psf, 1.0))
        }
    }
}
