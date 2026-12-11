package dev.celestia.clearsight.engine.optics

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.tan

/** Port of src/optics/prescription.ts (vertex conversion, power vectors, accommodation, residual defocus). */
object Prescription {
    fun normalizeAxisDeg(axisDeg: Double): Double {
        val mod = ((axisDeg % 180) + 180) % 180
        return if (mod == 180.0) 0.0 else mod
    }

    fun spectacleToCornealPower(p: Double, vertexDistanceMm: Double): Double {
        val d = max(0.0, vertexDistanceMm) * 1e-3
        if (d == 0.0 || p == 0.0) return p
        val denom = 1 - d * p
        val safe = if (abs(denom) < 0.15) (if (denom == 0.0) 1.0 else sign(denom)) * 0.15 else denom
        return p / safe
    }

    fun meridiansToPowerVectors(alongAxis: Double, perpAxis: Double, axisDeg: Double): PowerVectors {
        val rad = normalizeAxisDeg(axisDeg) * Math.PI / 180
        val m = 0.5 * (alongAxis + perpAxis)
        val hd = 0.5 * (alongAxis - perpAxis)
        val j0 = hd * cos(2 * rad)
        val j45 = hd * sin(2 * rad)
        return PowerVectors(m, j0, j45, hypot3(m, j0, j45))
    }

    fun hofstetterAccommodationD(ageYears: Double): Double = max(0.0, 18.5 - 0.3 * max(5.0, min(95.0, ageYears)))

    fun computePixelsPerDegree(displayPpi: Double, viewingDistanceCm: Double): Double {
        val ppi = max(30.0, displayPpi)
        val distMm = max(100.0, viewingDistanceCm * 10)
        val mmPerDeg = 2 * distMm * tan(0.5 * Math.PI / 180)
        return ppi / 25.4 * mmPerDeg
    }

    fun resolveEffectivePupilMm(c: OpticalConfig): Double {
        if (!c.autoPupilFromLuminance) return max(1.5, min(8.5, c.pupilDiameterMm))
        val l = if (c.polarity == DisplayPolarity.NEGATIVE) max(5.0, c.displayLuminanceCdM2 * 0.18) else c.displayLuminanceCdM2
        return Csf.estimatePupilDiameterMm(l, c.ageYears)
    }

    fun computeResidualRefraction(config: OpticalConfig, eyeOverride: EyePrescription? = null): ResidualRefractiveState {
        val eye = eyeOverride ?: config.eye
        val axisDeg = normalizeAxisDeg(eye.axisDeg)
        val c1 = spectacleToCornealPower(eye.sphereD, eye.vertexDistanceMm)
        val c2 = spectacleToCornealPower(eye.sphereD + eye.cylinderD, eye.vertexDistanceMm)
        val cv = meridiansToPowerVectors(c1, c2, axisDeg)
        val demand = 1 / max(0.1, config.viewingDistanceCm * 1e-2)
        val add = eye.addD
        val maxAcc = when {
            config.useManualAccommodationMax -> max(0.0, config.manualAccommodationMaxD)
            add != null && add > 0 -> max(0.0, 2.5 - add)
            else -> hofstetterAccommodationD(config.ageYears)
        }
        val needed = cv.mD + demand
        val applied = when (config.accommodationMode) {
            AccommodationMode.OPTIMAL -> max(0.0, min(maxAcc, needed))
            AccommodationMode.COMFORTABLE -> max(0.0, min(0.55 * maxAcc, needed))
            AccommodationMode.VERTICAL_FOCUS -> {
                val horiz = cv.mD + cv.j0D * cos(0.0) + cv.j45D * sin(0.0)
                max(0.0, min(maxAcc, horiz + demand))
            }
            AccommodationMode.RELAXED -> 0.0
            AccommodationMode.MANUAL -> max(0.0, min(maxAcc, config.manualAccommodationD))
        }
        val strain = if (maxAcc > 1e-4) min(2.0, applied / maxAcc) else if (needed > 0) 1.0 else 0.0
        val r1 = -c1 + applied - demand
        val r2 = -c2 + applied - demand
        val rv = meridiansToPowerVectors(r1, r2, axisDeg)
        val farPoint = if (cv.mD < -0.05) -100 / cv.mD else null
        val nearPower = -cv.mD + maxAcc
        val nearPoint = if (nearPower > 0.05) 100 / nearPower else null
        val pupilM = resolveEffectivePupilMm(config) * 1e-3
        val radToArcmin = 180 / Math.PI * 60
        val b1 = pupilM * abs(r1) * radToArcmin
        val b2 = pupilM * abs(r2) * radToArcmin
        val ppd = computePixelsPerDegree(config.displayPpi, config.viewingDistanceCm)
        val arcminPerPx = 60 / ppd
        return ResidualRefractiveState(
            cornealMeridian1D = c1, cornealMeridian2D = c2, cornealVectors = cv,
            viewingDemandD = demand, maxAccommodationD = maxAcc, appliedAccommodationD = applied,
            accommodativeStrainRatio = strain, residualVectors = rv,
            residualMeridian1D = r1, residualMeridian2D = r2, axisDeg = axisDeg,
            farPointCm = farPoint, nearPointCm = nearPoint,
            geometricBlurDiameterArcmin = max(b1, b2), geometricBlurMinorArcmin = min(b1, b2),
            geometricBlurDiameterPx = max(b1, b2) / arcminPerPx,
            pixelsPerDegree = ppd, arcminPerPixel = arcminPerPx,
        )
    }

    /** Pure spherical defocus offset of a residual state (port of offsetResidualDefocus). */
    fun offsetResidualDefocus(r: ResidualRefractiveState, offsetD: Double, pupilMm: Double): ResidualRefractiveState {
        if (offsetD == 0.0) return r
        val m1 = r.residualMeridian1D + offsetD
        val m2 = r.residualMeridian2D + offsetD
        val mD = r.residualVectors.mD + offsetD
        val radToArcmin = 180 / Math.PI * 60
        val b1 = pupilMm * 1e-3 * abs(m1) * radToArcmin
        val b2 = pupilMm * 1e-3 * abs(m2) * radToArcmin
        val major = max(b1, b2)
        return r.copy(
            residualMeridian1D = m1, residualMeridian2D = m2,
            residualVectors = r.residualVectors.copy(mD = mD, blurStrengthD = hypot3(mD, r.residualVectors.j0D, r.residualVectors.j45D)),
            geometricBlurDiameterArcmin = major, geometricBlurMinorArcmin = min(b1, b2),
            geometricBlurDiameterPx = major / r.arcminPerPixel,
        )
    }

    /** Math.hypot(a, b, c) semantics of the JS reference. */
    fun hypot3(a: Double, b: Double, c: Double): Double = Math.sqrt(a * a + b * b + c * c)
}
