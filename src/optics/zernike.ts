import { HigherOrderAberrations, PowerVectors, ZernikeSecondOrder } from './types';

/**
 * OSA / ANSI Z80.28 Orthonormal Zernike Polynomials over the unit disk (rho <= 1).
 *
 * Orthonormality condition:
 *   (1 / pi) * integral_0^{2pi} integral_0^1 Z_n^m(rho, theta) Z_{n'}^{m'}(rho, theta) rho d_rho d_theta
 *   = delta_{n, n'} delta_{m, m'}
 */

const FACTORIAL_CACHE: number[] = [1, 1];
function factorial(n: number): number {
  for (let i = FACTORIAL_CACHE.length; i <= n; i++) {
    FACTORIAL_CACHE[i] = FACTORIAL_CACHE[i - 1] * i;
  }
  return FACTORIAL_CACHE[n];
}

/**
 * Exact Zernike radial polynomial R_n^|m|(rho).
 */
export function zernikeRadial(n: number, absM: number, rho: number): number {
  if (n < 0 || absM > n || (n - absM) % 2 !== 0) return 0;
  let sum = 0;
  const kMax = (n - absM) / 2;
  for (let k = 0; k <= kMax; k++) {
    const sign = k % 2 === 0 ? 1 : -1;
    const coeff =
      (sign * factorial(n - k)) /
      (factorial(k) * factorial((n + absM) / 2 - k) * factorial((n - absM) / 2 - k));
    sum += coeff * Math.pow(rho, n - 2 * k);
  }
  return sum;
}

/**
 * Exact OSA/ANSI Z80.28 orthonormal Zernike polynomial Z_n^m(rho, theta).
 */
export function evalZernike(n: number, m: number, rho: number, theta: number): number {
  if (rho > 1) return 0;
  const absM = Math.abs(m);
  if (absM > n || (n - absM) % 2 !== 0) return 0;
  const radial = zernikeRadial(n, absM, rho);
  if (m === 0) {
    return Math.sqrt(n + 1) * radial;
  }
  const norm = Math.sqrt(2 * (n + 1));
  return m > 0 ? norm * radial * Math.cos(absM * theta) : norm * radial * Math.sin(absM * theta);
}

/**
 * Convert residual ocular power vectors (M, J0, J45 in Diopters) and pupil diameter (mm)
 * into OSA/ANSI Z80.28 second-order Zernike wavefront coefficients in micrometers.
 *
 * Derivation from wavefront OPD W(r, theta) = 0.5 * Delta_P(theta) * r^2
 * with r = rho * R (R = D / 2 in mm -> W in um directly since m^-1 * (1e-3 m)^2 = 1e-6 m = 1 um):
 *   W(rho, theta) = (R^2 / 2) * rho^2 * [M + J0 cos(2 theta) + J45 sin(2 theta)]
 * Expanding in orthonormal Zernike basis:
 *   Z_2^0  = sqrt(3) * (2 rho^2 - 1)       ==> C_2^0  = (M * R^2) / (4 * sqrt(3))
 *   Z_2^2  = sqrt(6) * rho^2 * cos(2theta) ==> C_2^2  = (J0 * R^2) / (2 * sqrt(6))
 *   Z_2^-2 = sqrt(6) * rho^2 * sin(2theta) ==> C_2^-2 = (J45 * R^2) / (2 * sqrt(6))
 */
export function powerVectorsToZernikeUm(
  residualVectors: PowerVectors,
  pupilDiameterMm: number
): ZernikeSecondOrder {
  const rMm = pupilDiameterMm * 0.5;
  const r2 = rMm * rMm;
  return {
    c20Um: (residualVectors.mD * r2) / (4 * Math.SQRT2 * Math.sqrt(1.5)), // 4 * sqrt(3)
    c2p2Um: (residualVectors.j0D * r2) / (2 * Math.sqrt(6)),
    c2m2Um: (residualVectors.j45D * r2) / (2 * Math.sqrt(6)),
  };
}

/**
 * Inverse conversion: OSA/ANSI second-order Zernike coefficients (um) -> power vectors (D).
 */
export function zernikeUmToPowerVectors(
  z: ZernikeSecondOrder,
  pupilDiameterMm: number
): PowerVectors {
  const rMm = Math.max(0.25, pupilDiameterMm * 0.5);
  const invR2 = 1 / (rMm * rMm);
  const mD = 4 * Math.sqrt(3) * z.c20Um * invR2;
  const j0D = 2 * Math.sqrt(6) * z.c2p2Um * invR2;
  const j45D = 2 * Math.sqrt(6) * z.c2m2Um * invR2;
  return { mD, j0D, j45D, blurStrengthD: Math.hypot(mD, j0D, j45D) };
}

/**
 * Fast closed-form evaluation of total wavefront OPD W(rho, theta) in micrometers
 * combining second-order refractive terms and 3rd/4th-order HOAs.
 */
export function evalWavefrontUm(
  rho: number,
  theta: number,
  secondOrder: ZernikeSecondOrder,
  hoa: HigherOrderAberrations
): number {
  const r2 = rho * rho;
  const cos2t = Math.cos(2 * theta);
  const sin2t = Math.sin(2 * theta);

  // Second-order terms (exact OSA/ANSI normalization)
  let w =
    secondOrder.c20Um * 1.7320508075688772 * (2 * r2 - 1) +
    secondOrder.c2p2Um * 2.449489742783178 * r2 * cos2t +
    secondOrder.c2m2Um * 2.449489742783178 * r2 * sin2t;

  // Third-order coma & trefoil (only compute trig when non-zero)
  if (hoa.c3m1 !== 0 || hoa.c3p1 !== 0) {
    const r3Term = 2.8284271247461903 * (3 * r2 * rho - 2 * rho); // sqrt(8)*(3rho^3 - 2rho)
    if (hoa.c3m1 !== 0) w += hoa.c3m1 * r3Term * Math.sin(theta);
    if (hoa.c3p1 !== 0) w += hoa.c3p1 * r3Term * Math.cos(theta);
  }
  if (hoa.c3m3 !== 0 || hoa.c3p3 !== 0) {
    const r3 = 2.8284271247461903 * r2 * rho; // sqrt(8)*rho^3
    if (hoa.c3m3 !== 0) w += hoa.c3m3 * r3 * Math.sin(3 * theta);
    if (hoa.c3p3 !== 0) w += hoa.c3p3 * r3 * Math.cos(3 * theta);
  }

  // Fourth-order spherical aberration & secondary astigmatism
  if (hoa.c40 !== 0) {
    const r4 = r2 * r2;
    w += hoa.c40 * 2.23606797749979 * (6 * r4 - 6 * r2 + 1); // sqrt(5)*(6rho^4 - 6rho^2 + 1)
  }
  if (hoa.c4m2 !== 0 || hoa.c4p2 !== 0) {
    const r4 = r2 * r2;
    const rad42 = 3.1622776601683795 * (4 * r4 - 3 * r2); // sqrt(10)*(4rho^4 - 3rho^2)
    if (hoa.c4m2 !== 0) w += hoa.c4m2 * rad42 * sin2t;
    if (hoa.c4p2 !== 0) w += hoa.c4p2 * rad42 * cos2t;
  }

  return w;
}
