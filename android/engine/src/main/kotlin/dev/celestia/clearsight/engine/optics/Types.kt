package dev.celestia.clearsight.engine.optics

/**
 * Kotlin port of src/optics/types.ts (Celestia ClearSight reference engine).
 * Field names and semantics are kept identical so parity fixtures map 1:1.
 */
enum class AccommodationMode(val id: String) {
    OPTIMAL("optimal"), COMFORTABLE("comfortable"), VERTICAL_FOCUS("vertical-focus"), RELAXED("relaxed"), MANUAL("manual");
    companion object { fun of(id: String) = entries.first { it.id == id } }
}

enum class PsfModelType(val id: String) {
    WAVE_POLYCHROMATIC("wave-polychromatic"), WAVE_MONOCHROMATIC("wave-monochromatic"),
    GEOMETRIC_PILLBOX("geometric-pillbox"), GAUSSIAN_APPROX("gaussian-approx");
    companion object { fun of(id: String) = entries.first { it.id == id } }
}

enum class DisplayPolarity(val id: String) {
    POSITIVE("positive"), NEGATIVE("negative");
    companion object { fun of(id: String) = entries.first { it.id == id } }
}

data class EyePrescription(
    val sphereD: Double,
    val cylinderD: Double,
    val axisDeg: Double,
    val addD: Double? = null,
    val vertexDistanceMm: Double = 12.0,
)

data class HigherOrderAberrations(
    val c3m3: Double = 0.0,
    val c3m1: Double = 0.0,
    val c3p1: Double = 0.0,
    val c3p3: Double = 0.0,
    val c40: Double = 0.0,
    val c4m2: Double = 0.0,
    val c4p2: Double = 0.0,
) {
    val rms: Double get() = Math.sqrt(c3m3 * c3m3 + c3m1 * c3m1 + c3p1 * c3p1 + c3p3 * c3p3 + c40 * c40 + c4m2 * c4m2 + c4p2 * c4p2)
}

data class OpticalConfig(
    val eye: EyePrescription,
    val otherEye: EyePrescription? = null,
    val ageYears: Double,
    val useManualAccommodationMax: Boolean = false,
    val manualAccommodationMaxD: Double = 8.0,
    val accommodationMode: AccommodationMode = AccommodationMode.OPTIMAL,
    val manualAccommodationD: Double = 0.0,
    val viewingDistanceCm: Double,
    /** Calibrated physical pixels per inch of the 1x reference grid (dp on Android, CSS px on the web). */
    val displayPpi: Double,
    val displayLuminanceCdM2: Double = 180.0,
    val polarity: DisplayPolarity = DisplayPolarity.POSITIVE,
    val autoPupilFromLuminance: Boolean = false,
    val pupilDiameterMm: Double = 3.6,
    val psfModel: PsfModelType = PsfModelType.WAVE_POLYCHROMATIC,
    val enableStilesCrawford: Boolean = false,
    val hoa: HigherOrderAberrations = HigherOrderAberrations(),
)

data class PowerVectors(val mD: Double, val j0D: Double, val j45D: Double, val blurStrengthD: Double)

data class ResidualRefractiveState(
    val cornealMeridian1D: Double,
    val cornealMeridian2D: Double,
    val cornealVectors: PowerVectors,
    val viewingDemandD: Double,
    val maxAccommodationD: Double,
    val appliedAccommodationD: Double,
    val accommodativeStrainRatio: Double,
    val residualVectors: PowerVectors,
    val residualMeridian1D: Double,
    val residualMeridian2D: Double,
    val axisDeg: Double,
    val farPointCm: Double?,
    val nearPointCm: Double?,
    val geometricBlurDiameterArcmin: Double,
    val geometricBlurMinorArcmin: Double,
    val geometricBlurDiameterPx: Double,
    val pixelsPerDegree: Double,
    val arcminPerPixel: Double,
)

data class ZernikeSecondOrder(val c2m2Um: Double, val c20Um: Double, val c2p2Um: Double)

enum class OpticalModelReliability(val id: String) { RELIABLE("reliable"), DEGRADED("degraded"), UNRELIABLE("unreliable") }

enum class FeasibilityRegime(val id: String) {
    NEAR_CLEAR("near-clear"), FAVORABLE("favorable"), CHALLENGING("challenging"), BEYOND_2D_LIMIT("beyond-2d-limit")
}

data class FeasibilityAssessment(
    val regime: FeasibilityRegime,
    val score: Int,
    val summary: String,
    val keyLimiters: List<String>,
    val uncertaintyNote: String,
)

class MtfProfile(
    val frequenciesCpd: DoubleArray,
    val radialMtf: DoubleArray,
    val horizontalMtf: DoubleArray,
    val verticalMtf: DoubleArray,
    val firstNearNullCpd: Double?,
    val firstPhaseReversalCpd: Double?,
    val cutoff50Cpd: Double,
    val cutoff10Cpd: Double,
    val hasPhaseReversal: Boolean,
)

/** PSF bundle (port of PsfResult). Kernels are row-major size x size, each normalised to sum 1. */
class PsfResult(
    val size: Int,
    val requiredKernelSize: Int,
    val channels: Array<FloatArray>,
    val luminancePsf: FloatArray,
    val wavelengthsNm: DoubleArray,
    val lcaOffsetsD: DoubleArray,
    val strehlRatio: Double,
    val pupilGridSize: Int,
    val pupilDiameterSamples: Double,
    val oversampleFactor: Int,
    val maxPhaseStepRad: Double,
    val nyquistSafe: Boolean,
    val capturedEnergyFraction: Double,
    val channelCapturedEnergy: DoubleArray,
    val truncatedEnergyFraction: Double,
    val isTruncated: Boolean,
    val modelReliability: OpticalModelReliability,
    val reliabilityNotes: List<String>,
    val effectivePupilMm: Double,
    val residual: ResidualRefractiveState,
    val zernikeSecondOrder: ZernikeSecondOrder,
    val mtf: MtfProfile,
    val feasibility: FeasibilityAssessment,
)
