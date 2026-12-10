import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  DEFAULT_ALGORITHM_PARAMS,
} from '../algorithms/types';
import { DEFAULT_OPTICAL_CONFIG } from './prescription';
import {
  AccommodationMode,
  DEFAULT_HOA,
  DisplayPolarity,
  EyePrescription,
  HigherOrderAberrations,
  OpticalConfig,
  PsfModelType,
} from './types';

const VALID_ACCOMMODATION_MODES: ReadonlySet<AccommodationMode> = new Set([
  'optimal',
  'comfortable',
  'vertical-focus',
  'relaxed',
  'manual',
]);

const VALID_PSF_MODELS: ReadonlySet<PsfModelType> = new Set([
  'wave-polychromatic',
  'wave-monochromatic',
  'geometric-pillbox',
  'gaussian-approx',
]);

const VALID_POLARITIES: ReadonlySet<DisplayPolarity> = new Set(['positive', 'negative']);

const VALID_ALGORITHM_IDS: ReadonlySet<AlgorithmId> = new Set(
  ALGORITHM_CATALOG.map((a) => a.id)
);

function finiteClamp(val: unknown, fallback: number, min: number, max: number): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) return fallback;
  return Math.max(min, Math.min(max, val));
}

function sanitizeEye(raw: unknown, fallback: EyePrescription): EyePrescription {
  if (!raw || typeof raw !== 'object') return { ...fallback };
  const obj = raw as Record<string, unknown>;
  return {
    sphereD: finiteClamp(obj.sphereD, fallback.sphereD, -14, 12),
    cylinderD: finiteClamp(obj.cylinderD, fallback.cylinderD, -8, 8),
    axisDeg: ((finiteClamp(obj.axisDeg, fallback.axisDeg, -360, 360) % 180) + 180) % 180,
    addD: obj.addD !== undefined ? finiteClamp(obj.addD, fallback.addD ?? 0, 0, 4) : fallback.addD,
    vertexDistanceMm: finiteClamp(obj.vertexDistanceMm, fallback.vertexDistanceMm, 0, 22),
  };
}

function sanitizeHoa(raw: unknown): HigherOrderAberrations {
  if (!raw || typeof raw !== 'object') return { ...DEFAULT_HOA };
  const obj = raw as Record<string, unknown>;
  return {
    c3m3: finiteClamp(obj.c3m3, 0, -1.5, 1.5),
    c3m1: finiteClamp(obj.c3m1, 0, -1.5, 1.5),
    c3p1: finiteClamp(obj.c3p1, 0, -1.5, 1.5),
    c3p3: finiteClamp(obj.c3p3, 0, -1.5, 1.5),
    c40: finiteClamp(obj.c40, 0, -1.5, 1.5),
    c4m2: finiteClamp(obj.c4m2, 0, -1.5, 1.5),
    c4p2: finiteClamp(obj.c4p2, 0, -1.5, 1.5),
  };
}

export interface CalibrationDeviceMeta {
  dpr: number;
  screenW: number;
  screenH: number;
  calibratedPpi?: number;
  referenceEdgeMm?: number;
  calibratedAtIso?: string;
}

export interface StoredProfile {
  config: OpticalConfig;
  algorithmId: AlgorithmId;
  algoParams: AlgorithmParams;
  calibrationMeta?: CalibrationDeviceMeta;
}

/**
 * Strictly validate and sanitize untrusted JSON loaded from localStorage.
 * Rejects NaN, Infinity, invalid enums, and out-of-range optical/solver parameters.
 */
export function sanitizeStoredProfile(raw: unknown): StoredProfile {
  const defaults: StoredProfile = {
    config: {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { ...DEFAULT_OPTICAL_CONFIG.eye },
      otherEye: DEFAULT_OPTICAL_CONFIG.otherEye ? { ...DEFAULT_OPTICAL_CONFIG.otherEye } : undefined,
      hoa: { ...DEFAULT_HOA },
    },
    algorithmId: 'clearsight-legibility',
    algoParams: { ...DEFAULT_ALGORITHM_PARAMS },
  };

  if (!raw || typeof raw !== 'object') return defaults;
  const obj = raw as Record<string, unknown>;
  const rawCfg = (obj.config && typeof obj.config === 'object' ? obj.config : {}) as Record<
    string,
    unknown
  >;
  const rawParams = (
    obj.algoParams && typeof obj.algoParams === 'object' ? obj.algoParams : {}
  ) as Record<string, unknown>;

  const accommodationMode = VALID_ACCOMMODATION_MODES.has(
    rawCfg.accommodationMode as AccommodationMode
  )
    ? (rawCfg.accommodationMode as AccommodationMode)
    : defaults.config.accommodationMode;

  const psfModel = VALID_PSF_MODELS.has(rawCfg.psfModel as PsfModelType)
    ? (rawCfg.psfModel as PsfModelType)
    : defaults.config.psfModel;

  const polarity = VALID_POLARITIES.has(rawCfg.polarity as DisplayPolarity)
    ? (rawCfg.polarity as DisplayPolarity)
    : defaults.config.polarity;

  const algorithmId = VALID_ALGORITHM_IDS.has(obj.algorithmId as AlgorithmId)
    ? (obj.algorithmId as AlgorithmId)
    : defaults.algorithmId;

  const config: OpticalConfig = {
    eye: sanitizeEye(rawCfg.eye, defaults.config.eye),
    otherEye: rawCfg.otherEye
      ? sanitizeEye(rawCfg.otherEye, defaults.config.otherEye ?? defaults.config.eye)
      : defaults.config.otherEye,
    ageYears: Math.round(finiteClamp(rawCfg.ageYears, defaults.config.ageYears, 8, 95)),
    useManualAccommodationMax:
      typeof rawCfg.useManualAccommodationMax === 'boolean'
        ? rawCfg.useManualAccommodationMax
        : defaults.config.useManualAccommodationMax,
    manualAccommodationMaxD: finiteClamp(
      rawCfg.manualAccommodationMaxD,
      defaults.config.manualAccommodationMaxD,
      0,
      16
    ),
    accommodationMode,
    manualAccommodationD: finiteClamp(
      rawCfg.manualAccommodationD,
      defaults.config.manualAccommodationD,
      0,
      16
    ),
    viewingDistanceCm: Math.round(
      finiteClamp(rawCfg.viewingDistanceCm, defaults.config.viewingDistanceCm, 15, 250)
    ),
    displayPpi: Math.round(finiteClamp(rawCfg.displayPpi, defaults.config.displayPpi, 50, 400)),
    displayLuminanceCdM2: finiteClamp(
      rawCfg.displayLuminanceCdM2,
      defaults.config.displayLuminanceCdM2,
      10,
      1000
    ),
    polarity,
    autoPupilFromLuminance:
      typeof rawCfg.autoPupilFromLuminance === 'boolean'
        ? rawCfg.autoPupilFromLuminance
        : defaults.config.autoPupilFromLuminance,
    pupilDiameterMm: finiteClamp(rawCfg.pupilDiameterMm, defaults.config.pupilDiameterMm, 1.5, 8.5),
    psfModel,
    enableStilesCrawford:
      typeof rawCfg.enableStilesCrawford === 'boolean'
        ? rawCfg.enableStilesCrawford
        : defaults.config.enableStilesCrawford,
    hoa: sanitizeHoa(rawCfg.hoa),
  };

  const algoParams: AlgorithmParams = {
    strength: finiteClamp(rawParams.strength, DEFAULT_ALGORITHM_PARAMS.strength, 0, 1),
    contrastHeadroom: finiteClamp(
      rawParams.contrastHeadroom,
      DEFAULT_ALGORITHM_PARAMS.contrastHeadroom,
      0,
      0.3
    ),
    wienerReg: finiteClamp(rawParams.wienerReg, DEFAULT_ALGORITHM_PARAMS.wienerReg, 0.001, 0.5),
    tvWeight: finiteClamp(rawParams.tvWeight, DEFAULT_ALGORITHM_PARAMS.tvWeight, 0.0005, 0.1),
    admmIterations: Math.round(
      finiteClamp(rawParams.admmIterations, DEFAULT_ALGORITHM_PARAMS.admmIterations, 3, 40)
    ),
    jiBalance: finiteClamp(rawParams.jiBalance, DEFAULT_ALGORITHM_PARAMS.jiBalance, 0, 1),
    unsharpAmount: finiteClamp(
      rawParams.unsharpAmount,
      DEFAULT_ALGORITHM_PARAMS.unsharpAmount,
      0,
      4
    ),
    unsharpSigmaPx: finiteClamp(
      rawParams.unsharpSigmaPx,
      DEFAULT_ALGORITHM_PARAMS.unsharpSigmaPx,
      0.5,
      10
    ),
    highContrastGain: finiteClamp(
      rawParams.highContrastGain,
      DEFAULT_ALGORITHM_PARAMS.highContrastGain,
      1,
      3
    ),
  };

  let calibrationMeta: CalibrationDeviceMeta | undefined;
  if (obj.calibrationMeta && typeof obj.calibrationMeta === 'object') {
    const cm = obj.calibrationMeta as Record<string, unknown>;
    if (
      typeof cm.dpr === 'number' &&
      Number.isFinite(cm.dpr) &&
      cm.dpr > 0 &&
      typeof cm.screenW === 'number' &&
      Number.isFinite(cm.screenW) &&
      cm.screenW > 0 &&
      typeof cm.screenH === 'number' &&
      Number.isFinite(cm.screenH) &&
      cm.screenH > 0
    ) {
      calibrationMeta = {
        dpr: finiteClamp(cm.dpr, 1, 0.25, 8),
        screenW: Math.round(finiteClamp(cm.screenW, 1440, 200, 16384)),
        screenH: Math.round(finiteClamp(cm.screenH, 900, 200, 16384)),
        calibratedPpi:
          typeof cm.calibratedPpi === 'number' &&
          Number.isFinite(cm.calibratedPpi) &&
          cm.calibratedPpi > 0
            ? Math.round(finiteClamp(cm.calibratedPpi, 110, 50, 400))
            : undefined,
        referenceEdgeMm:
          typeof cm.referenceEdgeMm === 'number' &&
          Number.isFinite(cm.referenceEdgeMm) &&
          cm.referenceEdgeMm > 0
            ? finiteClamp(cm.referenceEdgeMm, 85.6, 40, 120)
            : undefined,
        calibratedAtIso:
          typeof cm.calibratedAtIso === 'string' ? cm.calibratedAtIso.slice(0, 40) : undefined,
      };
    }
  }

  return { config, algorithmId, algoParams, calibrationMeta };
}

/**
 * Deterministic fingerprint of optical configuration used to detect stale benchmark,
 * sensitivity, and readability results when optical settings change.
 */
export function computeOpticalFingerprint(config: OpticalConfig): string {
  return JSON.stringify({
    eye: config.eye,
    age: config.ageYears,
    accMode: config.accommodationMode,
    accMan: config.manualAccommodationD,
    accMaxMan: config.useManualAccommodationMax ? config.manualAccommodationMaxD : null,
    dist: config.viewingDistanceCm,
    ppi: config.displayPpi,
    lum: config.displayLuminanceCdM2,
    pol: config.polarity,
    autoP: config.autoPupilFromLuminance,
    pupil: config.pupilDiameterMm,
    psf: config.psfModel,
    sc: config.enableStilesCrawford,
    hoa: config.hoa,
  });
}

/**
 * Deterministic fingerprint of algorithm selection and solver parameters.
 */
export function computeParamsFingerprint(
  algorithmId: AlgorithmId,
  algoParams: AlgorithmParams
): string {
  return JSON.stringify({ algorithmId, algoParams });
}

/**
 * Combined optical + algorithm parameter fingerprint for full session/analysis consistency.
 */
export function computeFullSessionFingerprint(
  config: OpticalConfig,
  algorithmId: AlgorithmId,
  algoParams: AlgorithmParams
): string {
  return `${computeOpticalFingerprint(config)}|${computeParamsFingerprint(algorithmId, algoParams)}`;
}
