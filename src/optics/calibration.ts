import { ALGORITHM_CATALOG, AlgorithmId } from '../algorithms/types';
import { computeResidualRefraction, normalizeAxisDeg } from './prescription';
import { CalibrationDeviceMeta, computeOpticalFingerprint } from './profileValidation';
import { generatePsf } from './psf';
import { OpticalConfig, PsfResult } from './types';

/**
 * Construct an OpticalConfig (corneal plane, vertexDistanceMm = 0, accommodationMode = 'relaxed')
 * whose exact residual refractive state at `baseConfig.viewingDistanceCm` equals:
 *   - Residual spherical equivalent M_res = targetResidualMD
 *       (+D = myopic excess converging power; -D = hyperopic/presbyopic insufficient power)
 *   - Corneal cylinder C_c = targetCylinderD (<= 0 in minus-cylinder convention) at `axisDeg`
 *
 * Derivation:
 *   With A = 0 and vertex = 0:
 *     M_res = -M_c - demandD   ==>  M_c = -(M_res + demandD)
 *     M_c   = S_c + C_c / 2    ==>  S_c = -(M_res + demandD) - C_c / 2
 *
 * Used by perceptual self-calibration sweeps so preview tiles and the applied filter
 * share the EXACT same residual defocus state without silently shifting vertex distance
 * or age-dependent accommodation assumptions.
 */
export function buildCalibrationConfigForResidual(
  baseConfig: OpticalConfig,
  targetResidualMD: number,
  targetCylinderD: number = 0,
  axisDeg: number = 0
): OpticalConfig {
  const viewingDistanceM = Math.max(0.1, baseConfig.viewingDistanceCm * 1e-2);
  const demandD = 1 / viewingDistanceM;
  const safeCyl = Math.min(0, Math.max(-4, targetCylinderD));
  const safeAxis = normalizeAxisDeg(axisDeg);
  const targetMc = -(targetResidualMD + demandD);
  const cornealSphereD = targetMc - 0.5 * safeCyl;

  return {
    ...baseConfig,
    eye: {
      sphereD: Number(cornealSphereD.toFixed(4)),
      cylinderD: Number(safeCyl.toFixed(4)),
      axisDeg: safeAxis,
      vertexDistanceMm: 0,
    },
    accommodationMode: 'relaxed',
    manualAccommodationD: 0,
  };
}

/**
 * Verify the exact residual spherical equivalent produced by a calibration config.
 */
export function verifyCalibrationResidualMD(cfg: OpticalConfig): number {
  return computeResidualRefraction(cfg).residualVectors.mD;
}

/**
 * Resolve a PSF guaranteed to correspond to `config`.
 * Reuses `candidatePsf` ONLY when its recorded optical fingerprint strictly matches
 * `computeOpticalFingerprint(config)`; otherwise regenerates synchronously from `config`.
 * Prevents stale worker PSFs from being frozen into experimental snapshots during recomputation.
 */
export function resolveMatchingPsf(
  config: OpticalConfig,
  candidatePsf: PsfResult | null,
  candidatePsfFingerprint: string | null,
  maxKernelSize: number = 65
): PsfResult {
  const expectedFp = computeOpticalFingerprint(config);
  if (candidatePsf !== null && candidatePsfFingerprint === expectedFp) {
    return candidatePsf;
  }
  return generatePsf(config, { maxKernelSize });
}

/**
 * Determine the personalized algorithm used for both calibration sweep previews AND tile application
 * so every tile (including 0.00 D spherical defocus) renders and applies the exact same filter.
 */
export function resolveCalibrationAlgorithm(activeAlgorithmId: AlgorithmId): {
  algorithmId: AlgorithmId;
  isActiveAlreadyPersonalized: boolean;
} {
  const meta = ALGORITHM_CATALOG.find((a) => a.id === activeAlgorithmId);
  const isActiveAlreadyPersonalized = meta?.personalized === true;
  return {
    algorithmId: isActiveAlreadyPersonalized ? activeAlgorithmId : 'realtime-fir',
    isActiveAlreadyPersonalized,
  };
}

/**
 * Build the exact optical config and PSF for ANY calibration sweep tile — including 0.00 D
 * spherical defocus — without bypassing polychromatic LCA, HOAs, cylinder, or reliability checks.
 */
export function buildCalibrationPatchModel(
  baseConfig: OpticalConfig,
  targetResidualMD: number,
  targetCylinderD: number = 0,
  axisDeg: number = 0,
  maxKernelSize: number = 65
): { config: OpticalConfig; psf: PsfResult } {
  const config = buildCalibrationConfigForResidual(
    baseConfig,
    targetResidualMD,
    targetCylinderD,
    axisDeg
  );
  const psf = generatePsf(config, { maxKernelSize });
  return { config, psf };
}

/**
 * Unambiguous calibration tile label that never claims "Unmodified" when active compensation
 * (including cylinder, LCA, HOAs, or contrast headroom) is applied.
 */
export function formatCalibrationTileLabel(
  magD: number,
  residualSign: 1 | -1,
  activeTestCyl: number,
  activeAxis: number
): string {
  const signed = magD === 0 ? 0 : residualSign * magD;
  const mPart =
    magD === 0
      ? 'M_res = 0.00 D'
      : `M_res = ${signed >= 0 ? '+' : ''}${signed.toFixed(2)} D`;
  if (Math.abs(activeTestCyl) > 1e-6) {
    return `${mPart} • C = ${activeTestCyl.toFixed(2)} D × ${normalizeAxisDeg(activeAxis)}°`;
  }
  return mPart;
}

export type PhysicalCalibrationState =
  | 'calibrated'
  | 'uncalibrated'
  | 'legacy-unverified'
  | 'manual-override'
  | 'zoomed'
  | 'device-changed';

export interface PhysicalCalibrationEnv {
  dpr: number;
  screenW: number;
  screenH: number;
  visualViewportScale: number;
}

export interface PhysicalCalibrationStatus {
  state: PhysicalCalibrationState;
  isValidPhysicalScale: boolean;
  shortLabel: string;
  detail: string;
}

/**
 * Evaluate application-wide physical display scale validity across display density,
 * manual PPI overrides, browser zoom, and screen/DPR changes.
 */
export function evaluatePhysicalCalibrationStatus(
  displayPpi: number,
  calibrationMeta: CalibrationDeviceMeta | undefined,
  env: PhysicalCalibrationEnv
): PhysicalCalibrationStatus {
  if (Math.abs(env.visualViewportScale - 1) > 0.02) {
    return {
      state: 'zoomed',
      isValidPhysicalScale: false,
      shortLabel: `Zoom ${env.visualViewportScale.toFixed(2)}×`,
      detail: `Browser pinch or zoom (${env.visualViewportScale.toFixed(2)}×) alters physical pixel size. Reset zoom to 100% for accurate optical scale and angular logMAR measurements.`,
    };
  }

  if (!calibrationMeta) {
    return {
      state: 'uncalibrated',
      isValidPhysicalScale: false,
      shortLabel: 'Screen uncalibrated',
      detail: `Using default or unverified ${displayPpi} CSS PPI. Match a physical card in Tune to calibrate exact 1:1 optical scale and angular text size.`,
    };
  }

  if (
    Math.abs(calibrationMeta.dpr - env.dpr) > 0.05 ||
    calibrationMeta.screenW !== env.screenW ||
    calibrationMeta.screenH !== env.screenH
  ) {
    return {
      state: 'device-changed',
      isValidPhysicalScale: false,
      shortLabel: 'Display changed',
      detail: `Stored PPI was calibrated on a different screen or scale (${calibrationMeta.screenW}×${calibrationMeta.screenH}, DPR ${calibrationMeta.dpr.toFixed(2)}). Recalibrate on this display for accurate angular scale.`,
    };
  }

  if (
    calibrationMeta.calibratedPpi === undefined ||
    !Number.isFinite(calibrationMeta.calibratedPpi) ||
    calibrationMeta.calibratedPpi <= 0
  ) {
    return {
      state: 'legacy-unverified',
      isValidPhysicalScale: false,
      shortLabel: 'Recalibrate screen',
      detail:
        'Saved calibration predates PPI provenance verification and cannot confirm whether Display PPI was modified. Match a physical card in Tune to verify physical scale.',
    };
  }

  if (Math.abs(displayPpi - calibrationMeta.calibratedPpi) >= 1) {
    return {
      state: 'manual-override',
      isValidPhysicalScale: false,
      shortLabel: 'Manual PPI',
      detail: `Display PPI was manually changed to ${displayPpi} PPI (last card calibration was ${calibrationMeta.calibratedPpi} PPI). Physical angular measurements are unverified until recalibrated.`,
    };
  }

  return {
    state: 'calibrated',
    isValidPhysicalScale: true,
    shortLabel: `${displayPpi} PPI calibrated`,
    detail: `Display density (${displayPpi} CSS PPI) matches your card calibration on this screen at 100% zoom.`,
  };
}
