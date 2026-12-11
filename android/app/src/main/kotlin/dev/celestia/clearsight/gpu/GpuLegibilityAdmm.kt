package dev.celestia.clearsight.gpu

import android.opengl.GLES31
import dev.celestia.clearsight.engine.algorithms.Legibility
import dev.celestia.clearsight.engine.algorithms.PaddedWorkspace
import dev.celestia.clearsight.engine.pipeline.LuminanceAdmmPlan
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * GLES 3.1 compute executor for Legibility v2 (bounded luminance ADMM), a step-for-step port of
 * LegibilityAdmm.run / runLegibilityAdmm on the same reflect-padded power-of-two grid:
 *
 *   per plan (control rate): ensemble OTFs -> E|K|^2, E[K] -> invDenom, P = w^2 conj(E[K])
 *   per frame:  T_hat = FFT(R target);  rhs = P T_hat
 *               repeat 8x:  X = IFFT((rhs + FFT(b(Z, U, W))) invDenom)
 *                           Z = Pi_C(X + U_Z)          (exact reflect-consistent box projection)
 *                           U_Z += X - Z;  W, U_W <- isotropic TV shrinkage
 *   finalize:   low-strength identity blend + achromatic chroma re-add, written to an RGBA32F texture.
 *
 * Everything stays on the GPU; no readback happens on the frame path (diagnostics are opt-in).
 * Arithmetic is fp32 (the reference is fp64); parity is checked by the on-device self-test.
 */
class GpuLegibilityAdmm(val width: Int, val height: Int, val plan: LuminanceAdmmPlan) {
    private val ws = PaddedWorkspace(width, height, plan.kernelSize)
    val fftW = ws.fftW
    val fftH = ws.fftH
    private val total = fftW * fftH
    private val n = width * height
    private val c = plan.coefficients
    private val fft = GpuFft(max(fftW, fftH))

    private val xb = Ssbo(total * 8L)        // spatial complex scratch / X iterate (real part)
    private val fq = Ssbo(total * 8L)        // transposed spectrum scratch
    private val rhs = Ssbo(total * 8L)
    private val pre = Ssbo(total * 8L)
    private val invDenom = Ssbo(total * 4L)
    private val uZ = Ssbo(total * 4L)
    private val wXY = Ssbo(total * 8L)
    private val uXY = Ssbo(total * 8L)
    private val zs = Ssbo(n * 4L)
    private val srcY = Ssbo(n * 4L)
    private val rx = Ssbo(fftW * 4L)
    private val ry = Ssbo(fftH * 4L)
    private val xOff = Ssbo((width + 1) * 4L)
    private val xIdx = Ssbo(fftW * 4L)
    private val yOff = Ssbo((height + 1) * 4L)
    private val yIdx = Ssbo(fftH * 4L)
    private var res2: Ssbo? = null

    private val pZeroV2 = GlUtil.computeProgram(GpuKernels.ZERO_VEC2)
    private val pZeroF = GlUtil.computeProgram(GpuKernels.ZERO_FLOAT)
    private val pMul = GlUtil.computeProgram(GpuKernels.COMPLEX_MUL_INPLACE)
    private val pPrepare = GlUtil.computeProgram(GpuKernels.LEGIBILITY_PREPARE)
    private val pBgGauss = if (c.liftAmp > 0) GlUtil.computeProgram(GpuKernels.BACKGROUND_GAUSS) else 0
    private val pBgLift = if (c.liftAmp > 0) GlUtil.computeProgram(GpuKernels.BACKGROUND_LIFT) else 0
    private val pProject = GlUtil.computeProgram(GpuKernels.PROJECT)
    private val pDual = GlUtil.computeProgram(GpuKernels.DUAL_TV)
    private val pFinal = GlUtil.computeProgram(GpuKernels.LEGIBILITY_FINALIZE)

    /** Optional diagnostics of the last run (only filled when [run] is called with diagnostics = true). */
    var lastPrimalResidual = Double.NaN; private set
    var lastPreClipMin = Double.NaN; private set
    var lastPreClipMax = Double.NaN; private set

    init {
        uploadReflectTables()
        buildCoefficients()
    }

    private fun groups(count: Int) = (count + GpuKernels.LOCAL - 1) / GpuKernels.LOCAL
    private fun u(p: Int, name: String) = GLES31.glGetUniformLocation(p, name)
    private fun barrier() = GLES31.glMemoryBarrier(GLES31.GL_SHADER_STORAGE_BARRIER_BIT)

    private fun uploadReflectTables() {
        val rxa = IntArray(fftW) { PaddedWorkspace.reflectIndex(it - ws.pad, width) }
        val rya = IntArray(fftH) { PaddedWorkspace.reflectIndex(it - ws.pad, height) }
        rx.upload(rxa); ry.upload(rya)
        fun csr(map: IntArray, len: Int, off: Ssbo, idx: Ssbo) {
            val counts = IntArray(len + 1)
            for (v in map) counts[v + 1]++
            for (i in 1..len) counts[i] += counts[i - 1]
            val fill = counts.copyOf()
            val list = IntArray(map.size)
            for ((padded, v) in map.withIndex()) list[fill[v]++] = padded
            off.upload(counts); idx.upload(list)
        }
        csr(rxa, width, xOff, xIdx); csr(rya, height, yOff, yIdx)
    }

    private fun zero(buf: Ssbo, count: Int, vec2: Boolean) {
        val p = if (vec2) pZeroV2 else pZeroF
        GLES31.glUseProgram(p); buf.bind(0)
        GLES31.glUniform1ui(u(p, "uCount"), count)
        GLES31.glDispatchCompute(groups(count), 1, 1)
        barrier()
    }

    /** Control-rate: ensemble spectra and Fourier coefficients (CSF weights evaluated on the GPU in fp32). */
    private fun buildCoefficients() {
        val h2 = Ssbo(total * 4L); val kbar = Ssbo(total * 8L)
        zero(h2, total, false); zero(kbar, total, true)
        val pScatter = GlUtil.computeProgram(GpuKernels.SCATTER_PSF)
        val pAcc = GlUtil.computeProgram(GpuKernels.ACCUMULATE_SPECTRA)
        val pCoef = GlUtil.computeProgram(GpuKernels.ADMM_COEFFS)
        val wSum = plan.ensemble.sumOf { max(0.0, it.weight) }
        for (m in plan.ensemble) {
            val p = max(0.0, m.weight) / max(1e-12, wSum)
            if (p <= 0) continue
            val k = m.psf.size
            val kb = Ssbo(k * k * 4L).also { it.upload(m.psf.luminancePsf) }
            zero(xb, total, true)
            GLES31.glUseProgram(pScatter); xb.bind(0); kb.bind(1)
            GLES31.glUniform1i(u(pScatter, "uK"), k); GLES31.glUniform1i(u(pScatter, "uW"), fftW); GLES31.glUniform1i(u(pScatter, "uH"), fftH)
            GLES31.glDispatchCompute(groups(k * k), 1, 1); barrier()
            fft.forward2d(xb, fq, fftW, fftH)
            GLES31.glUseProgram(pAcc); fq.bind(0); h2.bind(1); kbar.bind(2)
            GLES31.glUniform1ui(u(pAcc, "uCount"), total); GLES31.glUniform1f(u(pAcc, "uP"), p.toFloat())
            GLES31.glDispatchCompute(groups(total), 1, 1); barrier()
            kb.release()
        }
        val ppd = plan.centerPsf.residual.pixelsPerDegree
        val l = max(0.1, plan.options.luminanceCdM2)
        val a0 = 540 * (1 + 0.7 / l).pow(-0.2)
        val b = 0.3 * (1 + 100 / l).pow(0.15)
        val peak = maxOf(dev.celestia.clearsight.engine.optics.Csf.bartenCsf(2.0, l), dev.celestia.clearsight.engine.optics.Csf.bartenCsf(3.0, l),
            dev.celestia.clearsight.engine.optics.Csf.bartenCsf(4.0, l), 1e-6)
        GLES31.glUseProgram(pCoef); h2.bind(0); kbar.bind(1); invDenom.bind(2); pre.bind(3)
        GLES31.glUniform1ui(u(pCoef, "uW"), fftW); GLES31.glUniform1ui(u(pCoef, "uH"), fftH)
        GLES31.glUniform1f(u(pCoef, "uDfX"), (ppd / fftW).toFloat()); GLES31.glUniform1f(u(pCoef, "uDfY"), (ppd / fftH).toFloat())
        GLES31.glUniform1f(u(pCoef, "uA0"), a0.toFloat()); GLES31.glUniform1f(u(pCoef, "uB"), b.toFloat())
        GLES31.glUniform1f(u(pCoef, "uPeak"), peak.toFloat()); GLES31.glUniform1f(u(pCoef, "uFloor"), plan.options.csfFloor.toFloat())
        GLES31.glUniform1f(u(pCoef, "uX0"), 10f)
        GLES31.glUniform1f(u(pCoef, "uRhoZ"), c.rhoZ.toFloat()); GLES31.glUniform1f(u(pCoef, "uRhoW"), c.rhoW.toFloat())
        GLES31.glDispatchCompute(groups(total), 1, 1); barrier()
        GLES31.glFinish()
        h2.release(); kbar.release()
        listOf(pScatter, pAcc, pCoef).forEach { GLES31.glDeleteProgram(it) }
        GlUtil.checkError("ADMM coefficients")
    }

    /**
     * Run Legibility v2 on [src] (RGBA32F linear texture, row 0 = top) into [out] (RGBA32F, same size).
     * With diagnostics, reads back the pre-clip range of the first X iterate and the final primal residual.
     */
    fun run(src: LinearTexture, out: LinearTexture, diagnostics: Boolean = false) {
        begin(src, diagnostics)
        while (!iterate()) Unit
        finish(src, out)
    }

    private var iter = 0
    private var diagnostics = false
    /** Iterations still to run in the current solve (0 when idle or done). */
    val remainingIterations get() = c.iterations - iter

    /** Start a solve: source luminance, target, rhs = P FFT(R target), zeroed duals. */
    fun begin(src: LinearTexture, diagnostics: Boolean = false) {
        require(src.width == width && src.height == height)
        this.diagnostics = diagnostics
        iter = 0
        // Source luminance and target; Z starts at R(target) (interior representation).
        GLES31.glUseProgram(pPrepare)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0); GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, src.id)
        GLES31.glUniform1i(u(pPrepare, "uSrc"), 0)
        srcY.bind(1); zs.bind(2)
        GLES31.glUniform1i(u(pPrepare, "uImgW"), width); GLES31.glUniform1i(u(pPrepare, "uImgH"), height)
        GLES31.glUniform1f(u(pPrepare, "uLo"), c.lo.toFloat()); GLES31.glUniform1f(u(pPrepare, "uAlpha"), c.alpha.toFloat())
        GLES31.glDispatchCompute(groups(n), 1, 1); barrier()
        if (c.liftAmp > 0) addBackgroundLift()
        // rhs = P * FFT(R target)
        bindLoadInputs()
        fft.forward2d(xb, rhs, fftW, fftH, firstLoad = GpuFft.LOAD_REAL_PLANE) { p -> GLES31.glUniform1ui(u(p, "uImgW"), width) }
        GLES31.glUseProgram(pMul); rhs.bind(0); pre.bind(1)
        GLES31.glUniform1ui(u(pMul, "uCount"), total)
        GLES31.glDispatchCompute(groups(total), 1, 1); barrier()
        zero(uZ, total, false); zero(wXY, total, true); zero(uXY, total, true)
        if (diagnostics && res2 == null) res2 = Ssbo(total * 4L)
    }

    /** One ADMM iteration (X, Z and dual updates). Returns true when all iterations are done. */
    fun iterate(): Boolean {
        if (iter >= c.iterations) return true
        // X-update: forward FFT of b with the right-hand side assembled in the row-pass load.
        bindLoadInputs()
        fft.forward2d(xb, fq, fftW, fftH, firstLoad = GpuFft.LOAD_ADMM_B) { p ->
            GLES31.glUniform1ui(u(p, "uH"), fftH); GLES31.glUniform1ui(u(p, "uImgW"), width)
            GLES31.glUniform1f(u(p, "uRhoZ"), c.rhoZ.toFloat()); GLES31.glUniform1f(u(p, "uRhoW"), c.rhoW.toFloat())
        }
        bindLoadInputs()
        fft.inverse2d(fq, xb, fftW, fftH, firstLoad = GpuFft.LOAD_SOLVE)
        if (diagnostics && iter == 0) readPreClip()
        // Z-update: exact Euclidean projection onto reflect-consistent [0, H].
        GLES31.glUseProgram(pProject); xb.bind(0); uZ.bind(1); zs.bind(2); xOff.bind(3); xIdx.bind(4); yOff.bind(5); yIdx.bind(6)
        GLES31.glUniform1i(u(pProject, "uImgW"), width); GLES31.glUniform1i(u(pProject, "uImgH"), height)
        GLES31.glUniform1i(u(pProject, "uW"), fftW); GLES31.glUniform1f(u(pProject, "uMax"), c.maxVal.toFloat())
        GLES31.glDispatchCompute(groups(n), 1, 1); barrier()
        // Dual updates and TV shrinkage.
        val diag = diagnostics && iter == c.iterations - 1
        GLES31.glUseProgram(pDual); xb.bind(0); uZ.bind(1); zs.bind(2); wXY.bind(3); uXY.bind(4); rx.bind(5); ry.bind(6)
        (res2 ?: uZ).bind(7)
        GLES31.glUniform1ui(u(pDual, "uW"), fftW); GLES31.glUniform1ui(u(pDual, "uH"), fftH)
        GLES31.glUniform1i(u(pDual, "uImgW"), width); GLES31.glUniform1f(u(pDual, "uThresh"), c.tvThresh.toFloat())
        GLES31.glUniform1i(u(pDual, "uDiag"), if (diag) 1 else 0)
        GLES31.glDispatchCompute(groups(total), 1, 1); barrier()
        if (diag) lastPrimalResidual = sqrt(sum(res2!!, total) / (3.0 * total))
        iter++
        return iter >= c.iterations
    }

    /** Low-strength blend and achromatic recombination into [out]. [src] must be the texture given to [begin]. */
    fun finish(src: LinearTexture, out: LinearTexture) {
        require(out.width == width && out.height == height)
        GLES31.glUseProgram(pFinal)
        GLES31.glActiveTexture(GLES31.GL_TEXTURE0); GLES31.glBindTexture(GLES31.GL_TEXTURE_2D, src.id)
        GLES31.glUniform1i(u(pFinal, "uSrc"), 0)
        srcY.bind(1); zs.bind(2)
        GLES31.glBindImageTexture(3, out.id, 0, false, 0, GLES31.GL_WRITE_ONLY, GLES31.GL_RGBA32F)
        GLES31.glUniform1i(u(pFinal, "uImgW"), width); GLES31.glUniform1i(u(pFinal, "uImgH"), height)
        GLES31.glUniform1f(u(pFinal, "uStrength"), c.strength.toFloat())
        GLES31.glUniform1f(u(pFinal, "uChroma"), (c.alpha * c.strength + (1 - c.strength)).toFloat())
        GLES31.glUniform1f(u(pFinal, "uMax"), c.maxVal.toFloat())
        GLES31.glDispatchCompute(groups(n), 1, 1)
        GLES31.glMemoryBarrier(GLES31.GL_TEXTURE_FETCH_BARRIER_BIT or GLES31.GL_SHADER_IMAGE_ACCESS_BARRIER_BIT or GLES31.GL_FRAMEBUFFER_BARRIER_BIT)
    }

    /**
     * Polarity-aware target (port of LegibilityAdmm.backgroundLift): Gaussian local mean of R(srcY) via
     * the FFT (fq and xb are free before the first iteration), then zs += lift in the interior.
     */
    private fun addBackgroundLift() {
        bindLoadInputs(); srcY.bind(2)
        fft.forward2d(xb, fq, fftW, fftH, firstLoad = GpuFft.LOAD_REAL_PLANE) { p -> GLES31.glUniform1ui(u(p, "uImgW"), width) }
        GLES31.glUseProgram(pBgGauss); fq.bind(0)
        GLES31.glUniform1ui(u(pBgGauss, "uW"), fftW); GLES31.glUniform1ui(u(pBgGauss, "uH"), fftH)
        GLES31.glUniform1f(u(pBgGauss, "uSigma"), c.backgroundSigmaPx.toFloat())
        GLES31.glDispatchCompute(groups(total), 1, 1); barrier()
        fft.inverse2d(fq, xb, fftW, fftH)
        GLES31.glUseProgram(pBgLift); xb.bind(0); zs.bind(1)
        GLES31.glUniform1i(u(pBgLift, "uImgW"), width); GLES31.glUniform1i(u(pBgLift, "uImgH"), height)
        GLES31.glUniform1i(u(pBgLift, "uW"), fftW); GLES31.glUniform1i(u(pBgLift, "uPad"), ws.pad)
        GLES31.glUniform1f(u(pBgLift, "uAmp"), c.liftAmp.toFloat())
        GLES31.glUniform1f(u(pBgLift, "uEdgeLo"), Legibility.BACKGROUND_EDGE_LO.toFloat())
        GLES31.glUniform1f(u(pBgLift, "uEdgeHi"), Legibility.BACKGROUND_EDGE_HI.toFloat())
        GLES31.glDispatchCompute(groups(n), 1, 1); barrier()
    }

    private fun bindLoadInputs() {
        zs.bind(2); uZ.bind(3); wXY.bind(4); uXY.bind(5); rx.bind(6); ry.bind(7); rhs.bind(8); invDenom.bind(9)
    }

    private fun readPreClip() {
        val all = xb.readFloats(total * 2)
        var mn = Double.POSITIVE_INFINITY; var mx = Double.NEGATIVE_INFINITY
        for (y in 0 until height) { val off = (y + ws.pad) * fftW + ws.pad; for (x in 0 until width) { val v = all[2 * (off + x)].toDouble(); if (v < mn) mn = v; if (v > mx) mx = v } }
        lastPreClipMin = mn; lastPreClipMax = mx
    }

    private fun sum(buf: Ssbo, count: Int): Double { val a = buf.readFloats(count); var s = 0.0; for (v in a) s += v; return s }

    /** Debug/test: the solved luminance plane (interior Z). */
    fun readLuminance(): FloatArray = zs.readFloats(n)

    fun release() {
        listOf(xb, fq, rhs, pre, invDenom, uZ, wXY, uXY, zs, srcY, rx, ry, xOff, xIdx, yOff, yIdx).forEach { it.release() }
        res2?.release()
        listOf(pZeroV2, pZeroF, pMul, pPrepare, pProject, pDual, pFinal, pBgGauss, pBgLift).filter { it != 0 }.forEach { GLES31.glDeleteProgram(it) }
        fft.release()
    }

    companion object {
        /** Bytes of GPU memory the executor allocates (for budget checks before construction). */
        fun memoryBytes(width: Int, height: Int, kernelSize: Int): Long {
            val ws = PaddedWorkspace(width, height, kernelSize)
            val t = ws.fftW.toLong() * ws.fftH
            return t * (8 * 6 + 4 * 2) + width.toLong() * height * 8 + t * 12 /* transient spectra */
        }
    }
}
