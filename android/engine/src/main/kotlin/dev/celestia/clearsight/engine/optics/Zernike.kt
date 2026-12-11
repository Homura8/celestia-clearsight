package dev.celestia.clearsight.engine.optics

import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Port of src/optics/zernike.ts (OSA/ANSI Z80.28 orthonormal Zernike wavefronts, micrometres). */
object Zernike {
    fun powerVectorsToZernikeUm(v: PowerVectors, pupilDiameterMm: Double): ZernikeSecondOrder {
        val rMm = pupilDiameterMm * 0.5
        val r2 = rMm * rMm
        return ZernikeSecondOrder(
            c20Um = (v.mD * r2) / (4 * Math.sqrt(2.0) * sqrt(1.5)),
            c2p2Um = (v.j0D * r2) / (2 * sqrt(6.0)),
            c2m2Um = (v.j45D * r2) / (2 * sqrt(6.0)),
        )
    }

    fun evalWavefrontUm(rho: Double, theta: Double, so: ZernikeSecondOrder, hoa: HigherOrderAberrations): Double {
        val r2 = rho * rho
        val cos2t = cos(2 * theta)
        val sin2t = sin(2 * theta)
        var w = so.c20Um * 1.7320508075688772 * (2 * r2 - 1) +
            so.c2p2Um * 2.449489742783178 * r2 * cos2t +
            so.c2m2Um * 2.449489742783178 * r2 * sin2t
        if (hoa.c3m1 != 0.0 || hoa.c3p1 != 0.0) {
            val r3Term = 2.8284271247461903 * (3 * r2 * rho - 2 * rho)
            if (hoa.c3m1 != 0.0) w += hoa.c3m1 * r3Term * sin(theta)
            if (hoa.c3p1 != 0.0) w += hoa.c3p1 * r3Term * cos(theta)
        }
        if (hoa.c3m3 != 0.0 || hoa.c3p3 != 0.0) {
            val r3 = 2.8284271247461903 * r2 * rho
            if (hoa.c3m3 != 0.0) w += hoa.c3m3 * r3 * sin(3 * theta)
            if (hoa.c3p3 != 0.0) w += hoa.c3p3 * r3 * cos(3 * theta)
        }
        if (hoa.c40 != 0.0) {
            val r4 = r2 * r2
            w += hoa.c40 * 2.23606797749979 * (6 * r4 - 6 * r2 + 1)
        }
        if (hoa.c4m2 != 0.0 || hoa.c4p2 != 0.0) {
            val r4 = r2 * r2
            val rad42 = 3.1622776601683795 * (4 * r4 - 3 * r2)
            if (hoa.c4m2 != 0.0) w += hoa.c4m2 * rad42 * sin2t
            if (hoa.c4p2 != 0.0) w += hoa.c4p2 * rad42 * cos2t
        }
        return w
    }
}
