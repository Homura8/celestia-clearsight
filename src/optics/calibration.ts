import { computeResidualRefraction, normalizeAxisDeg } from './prescription';
import { OpticalConfig } from './types';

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
