/**
 * Color management, linear-light IEC 61966-2-1 sRGB EOTF/OETF,
 * Hunt-Pointer-Estevez LMS cone space transforms, and
 * Thibos et al. (1992) / Marimont & Wandell (1994) ocular longitudinal chromatic aberration (LCA).
 */

// Representative dominant wavelengths (nm) for standard sRGB LED/OLED primaries
// (Red ~612 nm, Green ~549 nm, Blue ~464 nm)
export const SRGB_PRIMARY_WAVELENGTHS_NM: [number, number, number] = [612, 549, 464];
export const PHOTOPIC_REFERENCE_WAVELENGTH_NM = 555;

/**
 * Exact IEC 61966-2-1 sRGB EOTF: display-encoded signal [0, 1] -> linear light [0, 1].
 */
export function srgbToLinear(c: number): number {
  const x = c < 0 ? 0 : c > 1 ? 1 : c;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

/**
 * Exact IEC 61966-2-1 sRGB inverse EOTF (OETF): linear light [0, 1] -> display-encoded [0, 1].
 */
export function linearToSrgb(l: number): number {
  const x = l < 0 ? 0 : l > 1 ? 1 : l;
  return x <= 0.0031308 ? 12.92 * x : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

/**
 * Unclamped extended IEC 61966-2-1 OETF for HDR extended-sRGB surfaces (l >= 0):
 * matches `linearToSrgb` identically on [0, 1] and extends smoothly for l > 1.0.
 */
export function linearToExtendedSrgb(l: number): number {
  if (l <= 0) return 0;
  return l <= 0.0031308 ? 12.92 * l : 1.055 * Math.pow(l, 1 / 2.4) - 0.055;
}

// Precomputed 8-bit LUT for fast RGBA canvas decoding
const SRGB_TO_LINEAR_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  SRGB_TO_LINEAR_LUT[i] = srgbToLinear(i / 255);
}

// Precomputed 4096-entry LUT for fast linear -> 8-bit sRGB encoding
const LINEAR_TO_SRGB_LUT_SIZE = 4096;
const LINEAR_TO_SRGB_U8_LUT = new Uint8ClampedArray(LINEAR_TO_SRGB_LUT_SIZE + 1);
for (let i = 0; i <= LINEAR_TO_SRGB_LUT_SIZE; i++) {
  LINEAR_TO_SRGB_U8_LUT[i] = Math.round(linearToSrgb(i / LINEAR_TO_SRGB_LUT_SIZE) * 255);
}

export function srgbU8ToLinear(v: number): number {
  return SRGB_TO_LINEAR_LUT[v & 255];
}

export function linearToSrgbU8(l: number): number {
  if (l <= 0) return 0;
  if (l >= 1) return 255;
  return LINEAR_TO_SRGB_U8_LUT[(l * LINEAR_TO_SRGB_LUT_SIZE + 0.5) | 0];
}

export interface LinearRgbImage {
  width: number;
  height: number;
  r: Float32Array;
  g: Float32Array;
  b: Float32Array;
}

export function rgbaToLinearRgb(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    r[i] = SRGB_TO_LINEAR_LUT[rgba[j]];
    g[i] = SRGB_TO_LINEAR_LUT[rgba[j + 1]];
    b[i] = SRGB_TO_LINEAR_LUT[rgba[j + 2]];
  }
  return { width, height, r, g, b };
}

export function linearRgbToRgba(img: LinearRgbImage, out?: Uint8ClampedArray): Uint8ClampedArray {
  const n = img.width * img.height;
  const rgba = out && out.length === n * 4 ? out : new Uint8ClampedArray(n * 4);
  const { r, g, b } = img;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    rgba[j] = linearToSrgbU8(r[i]);
    rgba[j + 1] = linearToSrgbU8(g[i]);
    rgba[j + 2] = linearToSrgbU8(b[i]);
    rgba[j + 3] = 255;
  }
  return rgba;
}

/**
 * Pack LinearRgbImage into interleaved RGBA Float32Array [r, g, b, 1.0] for HDR GPU presentation
 * (WebGPU rgba32float -> rgba16float extended swapchain or WebGL2 RGBA32F -> RGBA16F).
 */
export function linearRgbToFloat32Rgba(
  img: LinearRgbImage,
  maxRadiance?: number
): Float32Array {
  const n = img.width * img.height;
  const out = new Float32Array(n * 4);
  const { r, g, b } = img;
  const hi = maxRadiance !== undefined ? Math.max(1, maxRadiance) : Infinity;
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    const rv = r[i];
    const gv = g[i];
    const bv = b[i];
    out[j] = rv < 0 ? 0 : rv > hi ? hi : rv;
    out[j + 1] = gv < 0 ? 0 : gv > hi ? hi : gv;
    out[j + 2] = bv < 0 ? 0 : bv > hi ? hi : bv;
    out[j + 3] = 1.0;
  }
  return out;
}

/**
 * Summarize HDR luminance headroom utilization in linear display light (1.0 = SDR diffuse white).
 */
export function computeLinearHdrStats(img: LinearRgbImage): {
  peakRadiance: number;
  hdrPixelFraction: number;
} {
  const n = img.width * img.height;
  if (n === 0) return { peakRadiance: 0, hdrPixelFraction: 0 };
  const { r, g, b } = img;
  let peak = 0;
  let hdrPixels = 0;
  for (let i = 0; i < n; i++) {
    const m = Math.max(r[i], g[i], b[i]);
    if (m > peak) peak = m;
    if (m > 1.001) hdrPixels++;
  }
  return { peakRadiance: peak, hdrPixelFraction: hdrPixels / n };
}

/**
 * Linear sRGB (Rec. 709 / D65) to Photopic Luminance Y.
 */
export function linearRgbToLuminance(r: number, g: number, b: number): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/**
 * Linear sRGB (D65) -> Hunt-Pointer-Estevez (HPE) LMS cone responses (normalized so D65 white -> [1, 1, 1]).
 * Derived from IEC 61966-2-1 sRGB->XYZ (D65) composed with HPE XYZ->LMS, row-normalized to white.
 */
export function linearRgbToLms(r: number, g: number, b: number): [number, number, number] {
  const L = 0.31399022 * r + 0.63951294 * g + 0.04649755 * b;
  const M = 0.15537241 * r + 0.75789446 * g + 0.08670142 * b;
  const S = 0.01775239 * r + 0.10944209 * g + 0.87256922 * b;
  return [L, M, S];
}

export function lmsToLinearRgb(L: number, M: number, S: number): [number, number, number] {
  const r = 5.47221206 * L - 4.6419601 * M + 0.16963708 * S;
  const g = -1.1252419 * L + 2.29317094 * M - 0.1678952 * S;
  const b = 0.02980165 * L - 0.19318073 * M + 1.16364789 * S;
  return [r, g, b];
}

/**
 * Thibos et al. (1992) / Marimont & Wandell (1994) chromatic eye model.
 * Returns the corrective refractive state D(lambda) in diopters:
 *   D(lambda) = 1.7312 - 0.63346 / (lambda_um - 0.21410)
 * Negative for short wavelengths (blue is myopic relative to ~580 nm),
 * positive for long wavelengths (red is hyperopic relative to ~580 nm).
 */
export function thibosChromaticDefocusD(wavelengthNm: number): number {
  const lambdaUm = wavelengthNm * 1e-3;
  return 1.7312 - 0.63346 / (lambdaUm - 0.2141);
}

/**
 * Excess ocular power shift (D) due to Longitudinal Chromatic Aberration (LCA)
 * relative to an in-focus reference wavelength (default 555 nm photopic peak).
 *
 * Sign convention matches ResidualRefractiveState:
 *   +D = excess converging power (myopic shift; blue is positive ~ +0.71 D at 464 nm)
 *   -D = insufficient converging power (hyperopic shift; red is negative ~ -0.27 D at 612 nm)
 */
export function ocularLcaExcessPowerD(
  wavelengthNm: number,
  referenceWavelengthNm: number = PHOTOPIC_REFERENCE_WAVELENGTH_NM
): number {
  return -(thibosChromaticDefocusD(wavelengthNm) - thibosChromaticDefocusD(referenceWavelengthNm));
}
