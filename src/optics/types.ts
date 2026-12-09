export type CylinderNotation = 'minus' | 'plus';

export type AccommodationMode =
  | 'optimal' // Places circle of least confusion on retina within [0, A_max]
  | 'comfortable' // Sustained reading comfort cap (50% of amplitude, models lag/strain)
  | 'vertical-focus' // Astigmatic heuristic: focuses vertical strokes when possible
  | 'relaxed' // Zero accommodation (A = 0)
  | 'manual'; // Explicit accommodation in diopters

export type PsfModelType =
  | 'wave-polychromatic' // Fourier wave optics + Thibos longitudinal chromatic aberration (R/G/B)
  | 'wave-monochromatic' // Fourier wave optics at 555 nm
  | 'geometric-pillbox' // Supersampled geometric blur disk/ellipse (no diffraction/LCA)
  | 'gaussian-approx'; // Matched-RMS Gaussian approximation (for educational comparison)

export type DisplayPolarity = 'positive' | 'negative'; // positive = light bg / dark text

export interface EyePrescription {
  sphereD: number; // Spectacle (or corneal if vertexDistanceMm=0) sphere power in D
  cylinderD: number; // Cylinder power in D (usually <= 0 in minus-cylinder convention)
  axisDeg: number; // Axis in degrees [0, 180)
  addD?: number; // Optional reading add in D
  vertexDistanceMm: number; // 12 mm typical for spectacles, 0 mm for contact lenses/corneal plane
}

export interface HigherOrderAberrations {
  // OSA/ANSI Z80.28 RMS coefficients in micrometers (at the active pupil diameter)
  c3m3: number; // Oblique trefoil Z(3, -3)
  c3m1: number; // Vertical coma Z(3, -1)
  c3p1: number; // Horizontal coma Z(3, +1)
  c3p3: number; // Vertical trefoil Z(3, +3)
  c40: number; // Primary spherical aberration Z(4, 0)
  c4m2: number; // Oblique secondary astigmatism Z(4, -2)
  c4p2: number; // Vertical secondary astigmatism Z(4, +2)
}

export interface OpticalConfig {
  eye: EyePrescription;
  otherEye?: EyePrescription; // Optional companion eye for binocular mismatch evaluation
  ageYears: number;
  useManualAccommodationMax: boolean;
  manualAccommodationMaxD: number;
  accommodationMode: AccommodationMode;
  manualAccommodationD: number;
  viewingDistanceCm: number; // Distance from eye to display in cm
  displayPpi: number; // Calibrated physical CSS pixels per inch (or physical pixels per inch)
  displayLuminanceCdM2: number; // Typical 120-300 cd/m^2 indoor display
  polarity: DisplayPolarity;
  autoPupilFromLuminance: boolean;
  pupilDiameterMm: number; // Active pupil diameter (2.0 - 8.0 mm)
  psfModel: PsfModelType;
  enableStilesCrawford: boolean; // Cone directional sensitivity apodization
  hoa: HigherOrderAberrations;
}

export interface PowerVectors {
  mD: number; // Spherical equivalent M (D)
  j0D: number; // 0/90 deg astigmatism J0 (D)
  j45D: number; // 45/135 deg astigmatism J45 (D)
  blurStrengthD: number; // B = sqrt(M^2 + J0^2 + J45^2) (D)
}

export interface ResidualRefractiveState {
  cornealMeridian1D: number; // Corneal-plane corrective power along axis
  cornealMeridian2D: number; // Corneal-plane corrective power along axis + 90 deg
  cornealVectors: PowerVectors; // Corneal corrective power vectors
  viewingDemandD: number; // 1 / z_d (D)
  maxAccommodationD: number; // Available accommodation amplitude (D)
  appliedAccommodationD: number; // Active accommodation used by eye (D)
  accommodativeStrainRatio: number; // applied / max (0..1+)
  residualVectors: PowerVectors; // Residual ocular power error (positive M = myopic excess power)
  residualMeridian1D: number; // Residual error along axis (D)
  residualMeridian2D: number; // Residual error along axis + 90 deg (D)
  axisDeg: number;
  farPointCm: number | null; // Unaccommodated spherical equivalent far point (cm) for myopes
  nearPointCm: number | null; // Closest clear focus point (cm)
  geometricBlurDiameterArcmin: number; // Max meridian geometric blur circle diameter (arcmin)
  geometricBlurMinorArcmin: number; // Min meridian geometric blur diameter (arcmin)
  geometricBlurDiameterPx: number; // Max meridian geometric blur diameter in pixels
  pixelsPerDegree: number; // Angular sampling of display (px/deg)
  arcminPerPixel: number; // 60 / PPD
}

export interface BinocularAnalysis {
  odState: ResidualRefractiveState;
  osState: ResidualRefractiveState;
  vectorDifferenceD: number; // Euclidean distance between residual (M, J0, J45) vectors
  sphericalDiffD: number;
  severity: 'matched' | 'mild' | 'moderate' | 'significant';
  advisory: string;
}

export interface ZernikeSecondOrder {
  c2m2Um: number; // Oblique astigmatism Z(2, -2) in micrometers
  c20Um: number; // Defocus Z(2, 0) in micrometers
  c2p2Um: number; // Vertical/horizontal astigmatism Z(2, +2) in micrometers
}

export interface MtfProfile {
  frequenciesCpd: Float64Array; // Spatial frequencies in cycles per degree
  radialMtf: Float64Array; // Azimuthally averaged MTF (green/luminance)
  horizontalMtf: Float64Array; // MTF along horizontal frequency axis (vertical bars)
  verticalMtf: Float64Array; // MTF along vertical frequency axis (horizontal bars)
  diffractionMtf: Float64Array; // Analytical diffraction-limited ceiling at 555 nm
  bartenThresholdModulation: Float64Array; // 1 / Barten CSF(u) detection threshold
  firstNearNullCpd: number | null; // First true complex OTF near-null (|OTF| < 0.035) in cpd
  firstPhaseReversalCpd: number | null; // First frequency where Re(OTF) < -0.015 (contrast reversal / phase > 90 deg)
  firstZeroCrossingCpd: number | null; // Primary null indicator (firstNearNullCpd when present)
  cutoff50Cpd: number; // Frequency where radial MTF drops below 0.5
  cutoff10Cpd: number; // Frequency where radial MTF drops below 0.1
  hasPhaseReversal: boolean; // True if real(OTF) goes negative (spurious resolution or >90 deg phase shift)
}

export interface FeasibilityAssessment {
  regime: 'near-clear' | 'favorable' | 'challenging' | 'beyond-2d-limit';
  score: number; // 0..100 heuristic model recoverability index (not a clinical prediction)
  summary: string;
  keyLimiters: string[];
  uncertaintyNote: string;
}

export type OpticalModelReliability = 'reliable' | 'degraded' | 'unreliable';

export interface PsfResult {
  size: number; // Kernel width/height (odd integer)
  requiredKernelSize: number; // Uncapped odd kernel size recommended to capture >=95% blur support
  channels: [Float32Array, Float32Array, Float32Array]; // R, G, B normalized PSFs (sum = 1 each)
  luminancePsf: Float32Array; // Photopic luminance PSF (0.2126 R + 0.7152 G + 0.0722 B)
  wavelengthsNm: [number, number, number];
  lcaOffsetsD: [number, number, number]; // Longitudinal chromatic defocus offsets applied (D)
  strehlRatio: number; // Green (555 nm) Strehl ratio relative to diffraction-limited aperture
  pupilGridSize: number; // Internal FFT size used for wave-optics calculation
  pupilDiameterSamples: number; // Aperture diameter across internal pupil FFT grid
  oversampleFactor: number;
  maxPhaseStepRad: number; // Measured max adjacent-sample wavefront phase step across pupil (incl. HOAs)
  nyquistSafe: boolean;
  capturedEnergyFraction: number; // Min across RGB channels of optical energy captured inside kernel before normalization
  channelCapturedEnergy: [number, number, number];
  truncatedEnergyFraction: number; // 1 - capturedEnergyFraction
  isTruncated: boolean; // True when >5% optical energy is discarded by kernel truncation
  modelReliability: OpticalModelReliability;
  reliabilityNotes: string[];
  effectivePupilMm: number;
  residual: ResidualRefractiveState;
  zernikeSecondOrder: ZernikeSecondOrder;
  mtf: MtfProfile;
  feasibility: FeasibilityAssessment;
}

export const DEFAULT_HOA: HigherOrderAberrations = {
  c3m3: 0,
  c3m1: 0,
  c3p1: 0,
  c3p3: 0,
  c40: 0,
  c4m2: 0,
  c4p2: 0,
};
