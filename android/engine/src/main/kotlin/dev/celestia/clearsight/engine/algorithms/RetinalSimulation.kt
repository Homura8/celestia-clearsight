package dev.celestia.clearsight.engine.algorithms

import dev.celestia.clearsight.engine.optics.Fft
import dev.celestia.clearsight.engine.optics.PsfResult

/**
 * Port of simulateRetinalImage: clamp the displayed radiance to [0, H], then convolve each channel
 * with its own PSF using reflect-padded FFT. The same PSF must be used for every compared view.
 */
object RetinalSimulation {
    fun simulate(displayed: LinearImage, psf: PsfResult, maxDisplayRadiance: Double = 1.0): LinearImage {
        val w = displayed.width; val h = displayed.height
        val hi = maxOf(1.0, maxDisplayRadiance)
        val ws = PaddedWorkspace(w, h, psf.size)
        fun clamp(p: FloatArray) = FloatArray(p.size) { val v = p[it].toDouble(); (if (v < 0) 0.0 else if (v > hi) hi else v).toFloat() }
        val otfs = HashMap<FloatArray, Pair<DoubleArray, DoubleArray>>()
        fun conv(plane: FloatArray, k: FloatArray): FloatArray {
            val (kr, ki) = otfs.getOrPut(k) { PaddedWorkspace.kernelToOtf(k, psf.size, ws.fftW, ws.fftH) }
            val re = ws.reflectPad(plane); val im = DoubleArray(ws.total)
            Fft.fft2d(re, im, ws.fftW, ws.fftH, false)
            for (i in 0 until ws.total) {
                val a = re[i]; val b = im[i]; val c = kr[i]; val d = ki[i]
                re[i] = a * c - b * d; im[i] = a * d + b * c
            }
            Fft.fft2d(re, im, ws.fftW, ws.fftH, true)
            return ws.crop(re, true, hi)
        }
        return LinearImage(w, h, conv(clamp(displayed.r), psf.channels[0]), conv(clamp(displayed.g), psf.channels[1]), conv(clamp(displayed.b), psf.channels[2]))
    }
}
