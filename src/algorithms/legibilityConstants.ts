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
 * true-black text are unchanged. The amplitude is also capped for grey-text contrast
 * (LEGIBILITY_DARK_LIFT_MIN_CONTRAST); at strength 0.6 a pure black background rises to about #393939.
 * 20% rather than 40%: on the device 40% washed dark pages out and left grey (secondary) text at 3.4:1
 * screen contrast; 20% keeps about two-thirds of the predicted gain, and the cap keeps grey text at 5.2:1 or better
 * (scripts/effectiveness/android_darkmode.ts, docs/COMPENSATION_EFFECTIVENESS.md §14).
 */
export const LEGIBILITY_DARK_BACKGROUND_LIFT = 0.2;
/**
 * Contrast cap on the dark-page lift: the lift amplitude is limited so a reference secondary-text pair
 * (Material dark #9AA0A6 on #202124) keeps at least this contrast ratio in the solver target,
 * (L + α·Yt + F) / (L + α·Yb + F) ≥ MIN, with F = 1% display flare (the on-screen contrast measure of
 * scripts/effectiveness/android_darkmode.ts). Binds from strength ≈ 0.4 upward; see legibilityDarkLiftAmplitude.
 */
export const LEGIBILITY_DARK_LIFT_MIN_CONTRAST = 4.5;
/** Relative luminance of #9AA0A6 (reference secondary text) and #202124 (reference dark page). */
export const LEGIBILITY_DARK_LIFT_REF_TEXT_Y = 0.34764809944555625;
export const LEGIBILITY_DARK_LIFT_REF_BACKGROUND_Y = 0.015221639777857775;
export const LEGIBILITY_DARK_LIFT_FLARE = 0.01;
/** Background estimate scale at 1× (CSS px / dp): about one and a half lines of body text. */
export const LEGIBILITY_BACKGROUND_SIGMA_PX = 8;
/** Linear-luminance smoothstep edges of the local background: fully lifted below LO, untouched above HI. */
export const LEGIBILITY_BACKGROUND_EDGE_LO = 0.1;
export const LEGIBILITY_BACKGROUND_EDGE_HI = 0.4;
