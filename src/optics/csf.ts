/**
 * Human Contrast Sensitivity Function (Barten 1999 / 2003 simplified model)
 * and Pupil Diameter vs Luminance & Age model (Watson & Yellott 2012 / Stanley & Davies 1995).
 */

/**
 * Estimate binocular human pupil diameter (mm) from display luminance L (cd/m^2),
 * observer age (years), and adapting field area (deg^2, default ~400 deg^2 for desktop/phone).
 * Based on Watson & Yellott (2012) unified pupil formula combining Stanley-Davies & age senile miosis.
 */
export function estimatePupilDiameterMm(
  luminanceCdM2: number,
  ageYears: number = 30,
  fieldAreaDeg2: number = 400
): number {
  const L = Math.max(0.01, luminanceCdM2);
  const f = L * fieldAreaDeg2; // Corneal flux density (cd/m^2 * deg^2)
  // Stanley-Davies (1995) baseline at reference age 28.58
  const dSd = 7.75 - 5.75 * (Math.pow(f / 846, 0.41) / (Math.pow(f / 846, 0.41) + 2));
  // Watson & Yellott (2012) age slope adjustment (senile miosis)
  const age = Math.max(15, Math.min(85, ageYears));
  const ageSlope = 0.021323 - 0.0095623 * dSd;
  const d = dSd + (age - 28.58) * ageSlope;
  return Math.max(2.0, Math.min(8.0, d));
}

/**
 * Barten (2003) simplified Contrast Sensitivity Function S(u) for spatial frequency u (cpd),
 * display luminance L (cd/m^2), and angular target size X0 (degrees).
 *
 *   S(u) = a * u * exp(-b * u) * sqrt(1 + c * exp(b * u))
 * where:
 *   a = 540 * (1 + 0.7 / L)^(-0.2) / (1 + 12 / (X0 * (1 + u / 3)^2))
 *   b = 0.3 * (1 + 100 / L)^0.15
 *   c = 0.06
 *
 * Peak sensitivity occurs around 2-4 cpd (~100-350 at typical indoor display luminances),
 * rolling off below 1 cpd (lateral inhibition) and dropping steeply above 15-40 cpd.
 */
export function bartenCsf(
  spatialFreqCpd: number,
  luminanceCdM2: number = 180,
  fieldSizeDeg: number = 10
): number {
  if (spatialFreqCpd <= 0) return 0;
  const u = spatialFreqCpd;
  const L = Math.max(0.1, luminanceCdM2);
  const X0 = Math.max(1, fieldSizeDeg);

  const a =
    (540 * Math.pow(1 + 0.7 / L, -0.2)) /
    (1 + 12 / (X0 * Math.pow(1 + u / 3, 2)));
  const b = 0.3 * Math.pow(1 + 100 / L, 0.15);
  const c = 0.06;

  const expBu = Math.exp(b * u);
  // Guard overflow at very high spatial frequencies (> 80 cpd)
  if (!Number.isFinite(expBu) || b * u > 100) return 0;
  return a * u * Math.exp(-b * u) * Math.sqrt(1 + c * expBu);
}

/**
 * Normalized perceptual frequency weight W_CSF(u) in [floorWeight, 1]
 * derived from Barten CSF, normalized to its peak sensitivity.
 * Used in CSF-weighted pre-compensation and perceptual retinal fidelity metrics.
 */
export function normalizedCsfWeight(
  spatialFreqCpd: number,
  luminanceCdM2: number = 180,
  floorWeight: number = 0.08
): number {
  if (spatialFreqCpd <= 0) return 1.0; // Preserve DC luminance exactly
  // Compute peak around ~2.5-4 cpd
  const peak = Math.max(
    bartenCsf(2.0, luminanceCdM2),
    bartenCsf(3.0, luminanceCdM2),
    bartenCsf(4.0, luminanceCdM2),
    1e-6
  );
  const raw = bartenCsf(spatialFreqCpd, luminanceCdM2) / peak;
  return Math.max(floorWeight, Math.min(1.0, raw));
}
