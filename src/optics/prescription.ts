import {
  BinocularAnalysis,
  CylinderNotation,
  DEFAULT_HOA,
  EyePrescription,
  OpticalConfig,
  PowerVectors,
  ResidualRefractiveState,
} from './types';
import { estimatePupilDiameterMm } from './csf';

/**
 * Normalize clinical astigmatism axis to [0, 180) degrees.
 */
export function normalizeAxisDeg(axisDeg: number): number {
  const mod = ((axisDeg % 180) + 180) % 180;
  return mod === 180 ? 0 : mod;
}

/**
 * Transpose a clinical spherocylindrical prescription between minus-cylinder
 * and plus-cylinder notation without changing optical power along any meridian.
 */
export function transposePrescription(
  rx: EyePrescription,
  targetNotation: CylinderNotation
): EyePrescription {
  const needsTranspose =
    (targetNotation === 'minus' && rx.cylinderD > 0) ||
    (targetNotation === 'plus' && rx.cylinderD < 0);
  if (!needsTranspose) {
    return { ...rx, axisDeg: normalizeAxisDeg(rx.axisDeg) };
  }
  return {
    ...rx,
    sphereD: rx.sphereD + rx.cylinderD,
    cylinderD: -rx.cylinderD,
    axisDeg: normalizeAxisDeg(rx.axisDeg + 90),
  };
}

/**
 * Vertex distance conversion from spectacle plane to corneal / entrance-pupil plane:
 *   F_c = F_s / (1 - d * F_s), where d is vertex distance in meters.
 * Guards against singular denominator for unphysical extreme positive powers.
 */
export function spectacleToCornealPower(spectaclePowerD: number, vertexDistanceMm: number): number {
  const dMeters = Math.max(0, vertexDistanceMm) * 1e-3;
  if (dMeters === 0 || spectaclePowerD === 0) return spectaclePowerD;
  const denom = 1 - dMeters * spectaclePowerD;
  const safeDenom = Math.abs(denom) < 0.15 ? Math.sign(denom || 1) * 0.15 : denom;
  return spectaclePowerD / safeDenom;
}

/**
 * Convert two orthogonal principal meridian powers (F1 along axis, F2 along axis+90 deg)
 * into Thibos (1997) power vectors (M, J0, J45) and blur strength B.
 * Works identically for both minus- and plus-cylinder clinical notations.
 */
export function meridiansToPowerVectors(
  powerAlongAxisD: number,
  powerPerpAxisD: number,
  axisDeg: number
): PowerVectors {
  const rad = (normalizeAxisDeg(axisDeg) * Math.PI) / 180;
  const mD = 0.5 * (powerAlongAxisD + powerPerpAxisD);
  const halfDiff = 0.5 * (powerAlongAxisD - powerPerpAxisD);
  const j0D = halfDiff * Math.cos(2 * rad);
  const j45D = halfDiff * Math.sin(2 * rad);
  const blurStrengthD = Math.hypot(mD, j0D, j45D);
  return { mD, j0D, j45D, blurStrengthD };
}

/**
 * Convert Thibos power vectors (M, J0, J45) back into minus-cylinder (S, C, axis).
 */
export function powerVectorsToMinusCylinder(v: PowerVectors): {
  sphereD: number;
  cylinderD: number;
  axisDeg: number;
} {
  const jMag = Math.hypot(v.j0D, v.j45D);
  const cylinderD = -2 * jMag;
  const sphereD = v.mD + jMag;
  const axisDeg = jMag < 1e-9 ? 0 : normalizeAxisDeg((0.5 * Math.atan2(v.j45D, v.j0D) * 180) / Math.PI);
  return { sphereD, cylinderD, axisDeg };
}

/**
 * Hofstetter (1950) empirical average amplitude of accommodation vs age (years).
 * A_avg(age) = max(0, 18.5 - 0.30 * age) in diopters.
 * Note: Individual accommodation varies substantially around population averages.
 */
export function hofstetterAccommodationD(ageYears: number): number {
  const clampedAge = Math.max(5, Math.min(95, ageYears));
  return Math.max(0, 18.5 - 0.3 * clampedAge);
}

/**
 * Exact display angular sampling in pixels per degree (PPD) at viewing distance z (cm)
 * and display pixel density (PPI).
 */
export function computePixelsPerDegree(displayPpi: number, viewingDistanceCm: number): number {
  const safePpi = Math.max(30, displayPpi);
  const safeDistMm = Math.max(100, viewingDistanceCm * 10);
  const pixelsPerMm = safePpi / 25.4;
  // 1 degree subtends 2 * d * tan(0.5 deg) mm on a flat display at perpendicular gaze
  const mmPerDegree = 2 * safeDistMm * Math.tan((0.5 * Math.PI) / 180);
  return pixelsPerMm * mmPerDegree;
}

/**
 * Resolve active pupil diameter (mm) from manual override or display luminance + polarity.
 */
export function resolveEffectivePupilMm(config: OpticalConfig): number {
  if (!config.autoPupilFromLuminance) {
    return Math.max(1.5, Math.min(8.5, config.pupilDiameterMm));
  }
  // Negative polarity (dark mode) lowers mean screen luminance markedly (~15-20% of positive polarity)
  const effectiveLuminance =
    config.polarity === 'negative'
      ? Math.max(5, config.displayLuminanceCdM2 * 0.18)
      : config.displayLuminanceCdM2;
  return estimatePupilDiameterMm(effectiveLuminance, config.ageYears);
}

/**
 * Compute unified residual refractive error at the corneal/entrance-pupil plane
 * given prescription, vertex distance, accommodation model, viewing distance, and display geometry.
 *
 * Sign convention for residual power error:
 *   Delta_P(theta) = -F_corneal(theta) + A - (1 / z_d)
 *   - Positive Delta_P: excess converging power (myopic blur — focuses in front of retina)
 *   - Negative Delta_P: insufficient converging power (hyperopic/presbyopic blur — focuses behind retina)
 */
export function computeResidualRefraction(
  config: OpticalConfig,
  eyeOverride?: EyePrescription
): ResidualRefractiveState {
  const eye = eyeOverride ?? config.eye;
  const axisDeg = normalizeAxisDeg(eye.axisDeg);

  // Convert both principal meridians to corneal plane independently
  const fSpec1 = eye.sphereD; // Along axis
  const fSpec2 = eye.sphereD + eye.cylinderD; // Perpendicular to axis
  const cornealMeridian1D = spectacleToCornealPower(fSpec1, eye.vertexDistanceMm);
  const cornealMeridian2D = spectacleToCornealPower(fSpec2, eye.vertexDistanceMm);
  const cornealVectors = meridiansToPowerVectors(cornealMeridian1D, cornealMeridian2D, axisDeg);

  const viewingDistanceM = Math.max(0.1, config.viewingDistanceCm * 1e-2);
  const viewingDemandD = 1 / viewingDistanceM;

  const maxAccommodationD = config.useManualAccommodationMax
    ? Math.max(0, config.manualAccommodationMaxD)
    : eye.addD && eye.addD > 0
      ? Math.max(0, 2.5 - eye.addD) // Clinical Add approximately equals 2.5 D reading demand minus usable accommodation
      : hofstetterAccommodationD(config.ageYears);

  // Optimal accommodation to place circle of least confusion on retina:
  // M_res = -M_c + A - viewingDemandD = 0  ==>  A_needed = M_c + viewingDemandD
  const neededForCircleOfLeastConfusion = cornealVectors.mD + viewingDemandD;

  let appliedAccommodationD = 0;
  switch (config.accommodationMode) {
    case 'optimal': {
      appliedAccommodationD = Math.max(0, Math.min(maxAccommodationD, neededForCircleOfLeastConfusion));
      break;
    }
    case 'comfortable': {
      // Sustained near work typically stays within ~50-60% of max amplitude (Hofstetter/Percival comfort rule)
      const comfortableMax = 0.55 * maxAccommodationD;
      appliedAccommodationD = Math.max(0, Math.min(comfortableMax, neededForCircleOfLeastConfusion));
      break;
    }
    case 'vertical-focus': {
      // Choose the meridian closest to horizontal power (sharp vertical strokes)
      const rad = (axisDeg * Math.PI) / 180;
      const horizPower =
        cornealVectors.mD + cornealVectors.j0D * Math.cos(0) + cornealVectors.j45D * Math.sin(0);
      // Horizontal rays focus vertical lines: need -horizPower + A - demand = 0
      const needed = horizPower + viewingDemandD;
      void rad;
      appliedAccommodationD = Math.max(0, Math.min(maxAccommodationD, needed));
      break;
    }
    case 'relaxed': {
      appliedAccommodationD = 0;
      break;
    }
    case 'manual': {
      appliedAccommodationD = Math.max(0, Math.min(maxAccommodationD, config.manualAccommodationD));
      break;
    }
  }

  const accommodativeStrainRatio =
    maxAccommodationD > 1e-4
      ? Math.min(2, appliedAccommodationD / maxAccommodationD)
      : neededForCircleOfLeastConfusion > 0
        ? 1
        : 0;

  const residualMeridian1D = -cornealMeridian1D + appliedAccommodationD - viewingDemandD;
  const residualMeridian2D = -cornealMeridian2D + appliedAccommodationD - viewingDemandD;
  const residualVectors = meridiansToPowerVectors(residualMeridian1D, residualMeridian2D, axisDeg);

  // Far point & near point (spherical equivalent)
  const farPointCm = cornealVectors.mD < -0.05 ? (-100 / cornealVectors.mD) : null;
  const nearPowerD = -cornealVectors.mD + maxAccommodationD;
  const nearPointCm = nearPowerD > 0.05 ? 100 / nearPowerD : null;

  // Geometric optics angular blur diameters along principal meridians:
  // theta_diam (rad) = D_pupil (m) * |Delta_P (D)|
  const pupilMm = resolveEffectivePupilMm(config);
  const pupilM = pupilMm * 1e-3;
  const radToArcmin = (180 / Math.PI) * 60;
  const blur1Arcmin = pupilM * Math.abs(residualMeridian1D) * radToArcmin;
  const blur2Arcmin = pupilM * Math.abs(residualMeridian2D) * radToArcmin;

  const geometricBlurDiameterArcmin = Math.max(blur1Arcmin, blur2Arcmin);
  const geometricBlurMinorArcmin = Math.min(blur1Arcmin, blur2Arcmin);

  const pixelsPerDegree = computePixelsPerDegree(config.displayPpi, config.viewingDistanceCm);
  const arcminPerPixel = 60 / pixelsPerDegree;
  const geometricBlurDiameterPx = geometricBlurDiameterArcmin / arcminPerPixel;

  return {
    cornealMeridian1D,
    cornealMeridian2D,
    cornealVectors,
    viewingDemandD,
    maxAccommodationD,
    appliedAccommodationD,
    accommodativeStrainRatio,
    residualVectors,
    residualMeridian1D,
    residualMeridian2D,
    axisDeg,
    farPointCm,
    nearPointCm,
    geometricBlurDiameterArcmin,
    geometricBlurMinorArcmin,
    geometricBlurDiameterPx,
    pixelsPerDegree,
    arcminPerPixel,
  };
}

/**
 * Evaluate binocular mismatch when left (OS) and right (OD) prescriptions differ.
 * Conventional 2D displays present one shared image to both eyes simultaneously.
 */
export function analyzeBinocularMismatch(
  config: OpticalConfig,
  odEye: EyePrescription,
  osEye: EyePrescription
): BinocularAnalysis {
  const odState = computeResidualRefraction(config, odEye);
  const osState = computeResidualRefraction(config, osEye);

  const dm = odState.residualVectors.mD - osState.residualVectors.mD;
  const dj0 = odState.residualVectors.j0D - osState.residualVectors.j0D;
  const dj45 = odState.residualVectors.j45D - osState.residualVectors.j45D;
  const vectorDifferenceD = Math.hypot(dm, dj0, dj45);
  const sphericalDiffD = Math.abs(dm);

  let severity: BinocularAnalysis['severity'] = 'matched';
  let advisory = 'Both eyes share nearly identical residual optical defocus at this viewing distance.';

  if (vectorDifferenceD >= 1.25) {
    severity = 'significant';
    advisory =
      'Large inter-ocular difference (≥1.25 D). A conventional 2D display cannot simultaneously optimize both eyes; compensating for one eye can introduce noticeable halos/artifacts in the other eye. Consider calibrating for the dominant eye or testing monocularly.';
  } else if (vectorDifferenceD >= 0.6) {
    severity = 'moderate';
    advisory =
      'Moderate inter-ocular mismatch (0.60–1.25 D). Pre-compensation tuned to one eye will partially misalign with the fellow eye; inspect both retinal simulations before choosing filter strength.';
  } else if (vectorDifferenceD >= 0.25) {
    severity = 'mild';
    advisory =
      'Mild inter-ocular difference (0.25–0.60 D). A shared moderate filter is typically tolerable, though perceptual comfort may favor slightly lower boost.';
  }

  return {
    odState,
    osState,
    vectorDifferenceD,
    sphericalDiffD,
    severity,
    advisory,
  };
}

export type ClinicalPresetId =
  | 'mild-myopia'
  | 'moderate-myopia'
  | 'presbyopia-56'
  | 'hyperopia-fatigue'
  | 'astigmatism-wtr'
  | 'combined-complex'
  | 'emmetrope-ref';

export interface ClinicalPreset {
  id: ClinicalPresetId;
  name: string;
  condition: 'Myopia' | 'Hyperopia' | 'Presbyopia' | 'Astigmatism' | 'Combined' | 'Reference';
  shortDescription: string;
  clinicalNote: string;
  configPatch: Partial<OpticalConfig>;
}

export const CLINICAL_PRESETS: ClinicalPreset[] = [
  {
    id: 'mild-myopia',
    name: 'Mild Myopia (−2.25 D at 70 cm)',
    condition: 'Myopia',
    shortDescription: 'Desktop distance beyond far point (44 cm), ~0.82 D residual blur.',
    clinicalNote:
      'Far point lies at ~44 cm; at 70 cm viewing distance the eye cannot negatively accommodate, leaving ~0.8 D myopic defocus — a regime where 2D pre-compensation is physically most favorable.',
    configPatch: {
      eye: { sphereD: -2.25, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      otherEye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      ageYears: 28,
      useManualAccommodationMax: false,
      accommodationMode: 'optimal',
      viewingDistanceCm: 70,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
  {
    id: 'moderate-myopia',
    name: 'Moderate Myopia (−3.50 D at 60 cm)',
    condition: 'Myopia',
    shortDescription: 'Noticeable desktop defocus (~1.69 D residual) approaching 2D MTF limits.',
    clinicalNote:
      'Demonstrates the contrast-vs-ringing trade-off and MTF zero crossings on ordinary displays once residual blur exceeds ~1.5 D.',
    configPatch: {
      eye: { sphereD: -3.5, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      otherEye: { sphereD: -3.25, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      ageYears: 29,
      useManualAccommodationMax: false,
      accommodationMode: 'optimal',
      viewingDistanceCm: 60,
      pupilDiameterMm: 4.2,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
  {
    id: 'presbyopia-56',
    name: 'Presbyopia (Age 56, Smartphone at 40 cm)',
    condition: 'Presbyopia',
    shortDescription: 'Emmetropic distance vision with ~1.5 D residual near defocus.',
    clinicalNote:
      'Near demand is 2.50 D while comfortable sustained accommodation is ~0.94 D, leaving ~1.56 D hyperopic-sign near defocus. Note how blue light focuses closer to the retina than red due to ocular LCA.',
    configPatch: {
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, addD: 0, vertexDistanceMm: 12 },
      otherEye: { sphereD: 0, cylinderD: 0, axisDeg: 0, addD: 0, vertexDistanceMm: 12 },
      ageYears: 56,
      useManualAccommodationMax: false,
      accommodationMode: 'comfortable',
      viewingDistanceCm: 40,
      pupilDiameterMm: 3.6,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
  {
    id: 'hyperopia-fatigue',
    name: 'Hyperopia (+2.00 D, Age 44 at 50 cm)',
    condition: 'Hyperopia',
    shortDescription: 'Distance + near demand exceeds comfortable accommodation.',
    clinicalNote:
      'Total focus demand is ~4.05 D (corneal +2.05 D + 2.00 D viewing demand). Sustained comfortable accommodation (~2.9 D) leaves ~1.14 D residual hyperopic blur.',
    configPatch: {
      eye: { sphereD: 2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      otherEye: { sphereD: 1.75, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      ageYears: 44,
      useManualAccommodationMax: false,
      accommodationMode: 'comfortable',
      viewingDistanceCm: 50,
      pupilDiameterMm: 3.8,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
  {
    id: 'astigmatism-wtr',
    name: 'Regular Astigmatism (0.00 / −1.75 × 180°)',
    condition: 'Astigmatism',
    shortDescription: 'Directional with-the-rule astigmatism creating asymmetric blur.',
    clinicalNote:
      'Horizontal and vertical meridians have different optical powers. Compare how isotropic Gaussian or unsharp mask fails to match directional OTF while personalized PSF compensates along the blurred meridian.',
    configPatch: {
      eye: { sphereD: 0, cylinderD: -1.75, axisDeg: 180, vertexDistanceMm: 12 },
      otherEye: { sphereD: 0, cylinderD: -1.5, axisDeg: 175, vertexDistanceMm: 12 },
      ageYears: 32,
      useManualAccommodationMax: false,
      accommodationMode: 'optimal',
      viewingDistanceCm: 55,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
  {
    id: 'combined-complex',
    name: 'Combined Myopic Astigmatism + Presbyopia',
    condition: 'Combined',
    shortDescription: '−1.25 / −1.50 × 45° oblique astigmatism + reduced accommodation + mild HOA.',
    clinicalNote:
      'Combines oblique astigmatism, spherical defocus, mild anisometropia between eyes, and typical physiological spherical aberration (+0.08 µm).',
    configPatch: {
      eye: { sphereD: -1.25, cylinderD: -1.5, axisDeg: 45, vertexDistanceMm: 12 },
      otherEye: { sphereD: -2.25, cylinderD: -0.75, axisDeg: 135, vertexDistanceMm: 12 },
      ageYears: 52,
      useManualAccommodationMax: false,
      accommodationMode: 'comfortable',
      viewingDistanceCm: 50,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA, c40: 0.08, c3m1: 0.04 },
    },
  },
  {
    id: 'emmetrope-ref',
    name: 'Emmetropic Reference (0.00 D)',
    condition: 'Reference',
    shortDescription: 'Diffraction-limited baseline with zero refractive error.',
    clinicalNote:
      'Control condition: verifies that ClearSight acts as a near-identity transform when optical defocus is zero.',
    configPatch: {
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      otherEye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      ageYears: 25,
      useManualAccommodationMax: false,
      accommodationMode: 'optimal',
      viewingDistanceCm: 55,
      pupilDiameterMm: 3.5,
      autoPupilFromLuminance: false,
      hoa: { ...DEFAULT_HOA },
    },
  },
];

export const DEFAULT_OPTICAL_CONFIG: OpticalConfig = {
  eye: { sphereD: -2.25, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
  otherEye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
  ageYears: 28,
  useManualAccommodationMax: false,
  manualAccommodationMaxD: 8.0,
  accommodationMode: 'optimal',
  manualAccommodationD: 0,
  viewingDistanceCm: 70,
  displayPpi: 110,
  displayLuminanceCdM2: 180,
  polarity: 'positive',
  autoPupilFromLuminance: false,
  pupilDiameterMm: 4.0,
  psfModel: 'wave-polychromatic',
  enableStilesCrawford: false,
  hoa: { ...DEFAULT_HOA },
};

/**
 * Apply an illustrative starting clinical preset cleanly onto an existing OpticalConfig,
 * preserving display geometry (PPI, polarity, luminance, PSF model) while replacing
 * eye prescription, fellow eye, accommodation overrides, and HOAs completely so no stale
 * optional fields (such as `addD` or `manualAccommodationD`) leak across presets.
 */
export function applyClinicalPreset(
  baseConfig: OpticalConfig,
  presetId: ClinicalPresetId
): OpticalConfig {
  const preset = CLINICAL_PRESETS.find((p) => p.id === presetId);
  if (!preset) return baseConfig;
  const patch = preset.configPatch;
  return {
    ...baseConfig,
    ...patch,
    eye: patch.eye ? { ...patch.eye } : { ...baseConfig.eye },
    otherEye: patch.otherEye ? { ...patch.otherEye } : undefined,
    useManualAccommodationMax: patch.useManualAccommodationMax ?? false,
    manualAccommodationMaxD:
      patch.manualAccommodationMaxD ?? DEFAULT_OPTICAL_CONFIG.manualAccommodationMaxD,
    manualAccommodationD: patch.manualAccommodationD ?? 0,
    hoa: patch.hoa ? { ...patch.hoa } : { ...DEFAULT_HOA },
  };
}

function eyesMatch(a: EyePrescription, b: EyePrescription, eps: number): boolean {
  if (Math.abs(a.sphereD - b.sphereD) > eps) return false;
  if (Math.abs(a.cylinderD - b.cylinderD) > eps) return false;
  if (Math.abs(b.cylinderD) > eps) {
    const a1 = normalizeAxisDeg(a.axisDeg);
    const a2 = normalizeAxisDeg(b.axisDeg);
    if (Math.abs(a1 - a2) > 0.5 && Math.abs(Math.abs(a1 - a2) - 180) > 0.5) return false;
  }
  if (Math.abs(a.vertexDistanceMm - b.vertexDistanceMm) > eps) return false;
  if (Math.abs((a.addD ?? 0) - (b.addD ?? 0)) > eps) return false;
  return true;
}

/**
 * Deterministically match an OpticalConfig against CLINICAL_PRESETS across all
 * observer/ocular parameters (including near `addD`, manual accommodation overrides,
 * fellow eye, pupil, and HOAs) so UI badges never claim a preset is active after the
 * user customises any optical parameter, calibrates, or restores a custom profile.
 */
export function matchClinicalPreset(config: OpticalConfig): ClinicalPreset | null {
  const eps = 1e-3;
  for (const preset of CLINICAL_PRESETS) {
    const patch = preset.configPatch;
    if (patch.eye && !eyesMatch(config.eye, patch.eye, eps)) continue;

    if (patch.otherEye) {
      if (!config.otherEye || !eyesMatch(config.otherEye, patch.otherEye, eps)) continue;
    } else if (config.otherEye) {
      continue;
    }

    if (patch.ageYears !== undefined && config.ageYears !== patch.ageYears) continue;

    const expectedUseManualMax = patch.useManualAccommodationMax ?? false;
    if (config.useManualAccommodationMax !== expectedUseManualMax) continue;
    if (expectedUseManualMax) {
      const expectedMaxD =
        patch.manualAccommodationMaxD ?? DEFAULT_OPTICAL_CONFIG.manualAccommodationMaxD;
      if (Math.abs(config.manualAccommodationMaxD - expectedMaxD) > eps) continue;
    }

    if (
      patch.accommodationMode !== undefined &&
      config.accommodationMode !== patch.accommodationMode
    ) {
      continue;
    }
    if (config.accommodationMode === 'manual') {
      const expectedManualAcc = patch.manualAccommodationD ?? 0;
      if (Math.abs(config.manualAccommodationD - expectedManualAcc) > eps) continue;
    }

    if (
      patch.viewingDistanceCm !== undefined &&
      config.viewingDistanceCm !== patch.viewingDistanceCm
    ) {
      continue;
    }
    if (
      patch.pupilDiameterMm !== undefined &&
      Math.abs(config.pupilDiameterMm - patch.pupilDiameterMm) > eps
    ) {
      continue;
    }
    if (
      patch.autoPupilFromLuminance !== undefined &&
      config.autoPupilFromLuminance !== patch.autoPupilFromLuminance
    ) {
      continue;
    }
    const pHoa = patch.hoa ?? DEFAULT_HOA;
    if (
      Math.abs(config.hoa.c3m3 - pHoa.c3m3) > eps ||
      Math.abs(config.hoa.c3m1 - pHoa.c3m1) > eps ||
      Math.abs(config.hoa.c3p1 - pHoa.c3p1) > eps ||
      Math.abs(config.hoa.c3p3 - pHoa.c3p3) > eps ||
      Math.abs(config.hoa.c40 - pHoa.c40) > eps ||
      Math.abs(config.hoa.c4m2 - pHoa.c4m2) > eps ||
      Math.abs(config.hoa.c4p2 - pHoa.c4p2) > eps
    ) {
      continue;
    }
    return preset;
  }
  return null;
}
