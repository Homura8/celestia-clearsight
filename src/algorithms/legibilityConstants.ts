/**
 * Shared ClearSight Legibility design constants (both tiers). See docs/COMPENSATION_EFFECTIVENESS.md §9.
 */

/**
 * Share of the (1 − α) display headroom placed below black (lo = fraction · (1 − α)).
 * 0 keeps text at true display black (deep blacks); the study found no legibility cost (§9.3).
 */
export const LEGIBILITY_LOWER_HEADROOM_FRACTION = 0;

/**
 * Polarity-aware target (dark backgrounds). Light text on a dark background needs dark halos that a
 * true-black background cannot show, so the quality tier lifts *dark local backgrounds* by up to
 * this fraction of the freed range (1 − α): T = lift(x) + α·Y with
 *   lift(x) = LIFT · (1 − α) · (1 − smoothstep(EDGE_LO, EDGE_HI, B(x))),
 * where B is the local mean luminance (Gaussian, σ = SIGMA_PX × pixelScale, on the reflect-padded
 * FFT workspace). Light backgrounds (B ≥ EDGE_HI) get exactly zero lift, so light-mode output and
 * true-black text are unchanged. At strength 0.6 a black background rises to about #6A6A6A.
 * The Android observer study (scripts/effectiveness/android_polarity.ts) found 40% recovers almost all
 * of the dark-mode gain of a full mirror (100%) of the light-mode mapping.
 */
export const LEGIBILITY_DARK_BACKGROUND_LIFT = 0.4;
/** Background estimate scale at 1× (CSS px / dp): about one and a half lines of body text. */
export const LEGIBILITY_BACKGROUND_SIGMA_PX = 8;
/** Linear-luminance smoothstep edges of the local background: fully lifted below LO, untouched above HI. */
export const LEGIBILITY_BACKGROUND_EDGE_LO = 0.1;
export const LEGIBILITY_BACKGROUND_EDGE_HI = 0.4;
