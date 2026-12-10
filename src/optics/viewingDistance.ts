/**
 * Viewing-distance measurement without a camera: the blind-spot ("virtual chinrest") method.
 *
 * Li, Joo, Yeatman & Reinecke (2020), Sci. Rep. 10:904, doi:10.1038/s41598-019-57204-1.
 * With one eye closed, the user fixates a mark while a dot moves temporally away from it. The dot
 * vanishes when it ENTERS the optic-disc blind spot, at a roughly constant angle of ≈13.5° from
 * fixation (entry point, not the ≈15° blind-spot centre). With the physical screen scale known
 * (the app's card calibration), the on-screen offset s gives the eye–screen distance
 * d = s / tan(13.5°). Li et al. report ≈2.4 cm mean absolute error at 53 cm in the lab.
 *
 * This only estimates distance; it is not an eye test and makes no clinical claim. Everything stays
 * in the browser: no camera, no storage beyond the distance setting the user applies.
 */

/** Blind-spot entry angle from fixation (degrees), as used by Li et al. (2020). */
export const BLIND_SPOT_ENTRY_DEG = 13.5;

/** Distances outside this range are implausible for screen reading and are rejected. */
export const PLAUSIBLE_DISTANCE_CM: readonly [number, number] = [20, 150];

/** A measurement is accepted only if trials agree within this relative spread (max − min) / median. */
export const MAX_RELATIVE_SPREAD = 0.15;

export const MIN_ACCEPTED_TRIALS = 3;

/** Eye–screen distance (cm) for a blind-spot entry at `offsetCssPx` from fixation on a screen of `displayPpi` CSS px per inch. */
export function distanceFromBlindSpotOffset(offsetCssPx: number, displayPpi: number): number {
  if (!(offsetCssPx > 0) || !(displayPpi > 0)) return NaN;
  const offsetCm = (offsetCssPx / displayPpi) * 2.54;
  return offsetCm / Math.tan((BLIND_SPOT_ENTRY_DEG * Math.PI) / 180);
}

/** On-screen offset (CSS px) at which the blind spot is expected for an eye at `distanceCm`. */
export function blindSpotOffsetPx(distanceCm: number, displayPpi: number): number {
  return ((distanceCm * Math.tan((BLIND_SPOT_ENTRY_DEG * Math.PI) / 180)) / 2.54) * displayPpi;
}

export interface BlindSpotSummary {
  /** Median of the plausible trials (cm), rounded to 0.5 cm; NaN when not accepted. */
  distanceCm: number;
  trialsUsed: number;
  /** (max − min) / median over the plausible trials. */
  relativeSpread: number;
  accepted: boolean;
  reason?: 'too-few-trials' | 'inconsistent' | 'implausible';
}

/** Robust summary of repeated blind-spot trials (distances in cm). */
export function summarizeBlindSpotTrials(distancesCm: number[]): BlindSpotSummary {
  const [lo, hi] = PLAUSIBLE_DISTANCE_CM;
  const ok = distancesCm.filter((d) => Number.isFinite(d) && d >= lo && d <= hi).sort((a, b) => a - b);
  if (ok.length < MIN_ACCEPTED_TRIALS) {
    const anyFinite = distancesCm.some((d) => Number.isFinite(d));
    return {
      distanceCm: NaN,
      trialsUsed: ok.length,
      relativeSpread: NaN,
      accepted: false,
      reason: anyFinite && ok.length < distancesCm.filter(Number.isFinite).length ? 'implausible' : 'too-few-trials',
    };
  }
  const mid = ok.length >> 1;
  const median = ok.length % 2 ? ok[mid] : (ok[mid - 1] + ok[mid]) / 2;
  const relativeSpread = (ok[ok.length - 1] - ok[0]) / median;
  const accepted = relativeSpread <= MAX_RELATIVE_SPREAD;
  return {
    distanceCm: accepted ? Math.round(median * 2) / 2 : NaN,
    trialsUsed: ok.length,
    relativeSpread,
    accepted,
    reason: accepted ? undefined : 'inconsistent',
  };
}

/**
 * Change in optical vergence (dioptres) between two viewing distances. This is the defocus error the
 * filter sees when the setting is `settingCm` but the eye is at `actualCm`.
 */
export function vergenceErrorD(settingCm: number, actualCm: number): number {
  return 100 / actualCm - 100 / settingCm;
}
