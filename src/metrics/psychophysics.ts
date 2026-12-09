/**
 * Psychophysical randomization & 4AFC Landolt C statistical threshold estimation.
 *
 * Addresses chance-level false-positive inflation, censoring, display limits, and
 * arbitrary level spacing in 4-alternative forced choice (p_chance = 0.25):
 * - Uses unbiased Fisher-Yates shuffling for condition blinding/counterbalancing.
 * - Uses i.i.d. uniform direction draws per trial so exact binomial P(>=4/5 | p=0.25) = 1.5625%
 *   holds strictly without card-counting dependence within a 5-trial block.
 * - Handles arbitrary level spacing (including actual rendered logMAR when display-limited).
 * - Explicitly detects and flags censored runs: 'ceiling-all-pass', 'floor-all-fail', 'incomplete'
 *   instead of fabricating phantom thresholds or artificial standard errors.
 */

export function fisherYatesShuffle<T>(items: readonly T[], rng: () => number = Math.random): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = out[i];
    out[i] = out[j];
    out[j] = tmp;
  }
  return out;
}

/**
 * Draw `count` independent identically distributed (i.i.d.) uniform items from `choices`.
 * Unlike balanced-permutation blocks, i.i.d. draws guarantee exact Binomial(n, 1/M) guessing
 * probabilities without conditional information leakage across trials within a level.
 */
export function drawIidUniform<T>(
  choices: readonly T[],
  count: number,
  rng: () => number = Math.random
): T[] {
  const out: T[] = [];
  for (let i = 0; i < count; i++) {
    const idx = Math.min(choices.length - 1, Math.floor(rng() * choices.length));
    out.push(choices[idx]);
  }
  return out;
}

/**
 * Exact binomial tail probability P(X >= k | n, p).
 */
export function binomialTailProbability(n: number, k: number, p: number): number {
  let sum = 0;
  for (let x = Math.max(0, k); x <= n; x++) {
    let comb = 1;
    for (let i = 1; i <= x; i++) {
      comb = (comb * (n - i + 1)) / i;
    }
    sum += comb * Math.pow(p, x) * Math.pow(1 - p, n - x);
  }
  return sum;
}

export type ThresholdCensoringStatus =
  | 'none'
  | 'ceiling-all-pass'
  | 'floor-all-fail'
  | 'incomplete';

export interface FourAfcResponseInput {
  logMar: number; // Nominal level logMAR
  actualLogMar?: number; // Actual rendered angular logMAR (if different due to pixel density floor)
  displayLimited?: boolean;
  correct: boolean;
}

export interface FourAfcLevelStats {
  nominalLogMar: number;
  actualLogMar: number; // Mean actual rendered angular logMAR at this level (used for scoring)
  logMar: number; // Alias for actualLogMar (backwards-compatible)
  trials: number;
  correct: number;
  proportion: number;
  passedStrict: boolean; // >= strictPassCount (e.g. >= 4/5 => exact 1.5625% chance FP)
  displayLimited: boolean;
}

export interface FourAfcThresholdResult {
  levels: FourAfcLevelStats[];
  censoring: ThresholdCensoringStatus;
  displayLimited: boolean; // True if any tested level was pixel-density limited
  strictPassedLogMar: number | null; // Smallest contiguous actual logMAR passing >= 4/5, or null if floor-all-fail / incomplete
  spearmanKarberLogMar: number | null; // Isotonic Spearman-Karber 62.5% threshold (actual logMAR), or null if incomplete
  standardErrorLogMar: number | null; // Approximate Spearman-Karber SE over tested levels (null when censored)
  thresholdDisplayText: string; // Unambiguous human-readable summary (handles <= ceiling / > floor / incomplete)
  overallAccuracy: number;
  falsePositivePerLevelProb: number; // Exact binomial P(pass | i.i.d. guessing at p=0.25)
}

/**
 * Monotone non-increasing isotonic smoothing (Pool-Adjacent-Violators) for descending logMAR levels
 * (largest print first -> highest accuracy first, smallest print last -> lowest accuracy last).
 */
function isotonicNonIncreasing(values: number[], weights: number[]): number[] {
  const blocks: Array<{ sum: number; weight: number; count: number }> = [];
  for (let i = 0; i < values.length; i++) {
    blocks.push({ sum: values[i] * weights[i], weight: weights[i], count: 1 });
    while (blocks.length >= 2) {
      const last = blocks[blocks.length - 1];
      const prev = blocks[blocks.length - 2];
      if (prev.sum / prev.weight < last.sum / last.weight) {
        prev.sum += last.sum;
        prev.weight += last.weight;
        prev.count += last.count;
        blocks.pop();
      } else {
        break;
      }
    }
  }
  const out: number[] = [];
  for (const b of blocks) {
    const avg = b.sum / b.weight;
    for (let k = 0; k < b.count; k++) out.push(avg);
  }
  return out;
}

/**
 * Score a 4AFC Landolt C run across descending logMAR levels.
 * - Uses actual rendered `actualLogMar` when present so display-limited small stimuli never overstate acuity.
 * - Supports arbitrary (including non-uniform) spacing between levels in Spearman-Karber integration & SE.
 * - Explicitly flags ceiling-all-pass, floor-all-fail, incomplete, and display-limited runs.
 */
export function scoreLandolt4Afc(
  responses: readonly FourAfcResponseInput[],
  allLevelsDesc: readonly number[],
  trialsPerLevel: number = 5,
  strictPassCount: number = 4
): FourAfcThresholdResult {
  const levelsDesc = [...allLevelsDesc].sort((a, b) => b - a);
  const fpProb = binomialTailProbability(trialsPerLevel, strictPassCount, 0.25);

  const levels: FourAfcLevelStats[] = levelsDesc.map((lm) => {
    const sub = responses.filter((r) => Math.abs(r.logMar - lm) < 1e-6);
    const correct = sub.filter((r) => r.correct).length;
    const trials = sub.length;
    const actualLogMar =
      trials > 0
        ? sub.reduce((acc, r) => acc + (r.actualLogMar ?? r.logMar), 0) / trials
        : lm;
    const displayLimited = sub.some((r) => r.displayLimited === true);
    const proportion = trials > 0 ? correct / trials : 0.25;
    return {
      nominalLogMar: lm,
      actualLogMar: Number(actualLogMar.toFixed(4)),
      logMar: Number(actualLogMar.toFixed(4)),
      trials,
      correct,
      proportion,
      passedStrict: trials >= trialsPerLevel && correct >= strictPassCount,
      displayLimited,
    };
  });

  const testedLevels = levels.filter((l) => l.trials > 0);
  const totalCorrect = responses.filter((r) => r.correct).length;
  const overallAccuracy = responses.length > 0 ? totalCorrect / responses.length : 0;
  const anyDisplayLimited = testedLevels.some((l) => l.displayLimited);

  // Incomplete check: zero responses OR incomplete final tested level before reaching stopping rule
  const hasPartialLevel = testedLevels.some((l) => l.trials < trialsPerLevel);
  const reachedStopRule = (() => {
    if (testedLevels.length === 0) return false;
    if (testedLevels.length === levels.length && !hasPartialLevel) return true;
    let consecFails = 0;
    for (const lvl of testedLevels) {
      if (lvl.trials < trialsPerLevel) return false;
      if (lvl.correct <= 1) return true;
      if (lvl.passedStrict) consecFails = 0;
      else consecFails++;
      if (consecFails >= 2) return true;
    }
    return false;
  })();

  if (responses.length === 0 || hasPartialLevel || !reachedStopRule) {
    return {
      levels,
      censoring: 'incomplete',
      displayLimited: anyDisplayLimited,
      strictPassedLogMar: null,
      spearmanKarberLogMar: null,
      standardErrorLogMar: null,
      thresholdDisplayText: 'Incomplete run (stopped before threshold)',
      overallAccuracy,
      falsePositivePerLevelProb: fpProb,
    };
  }

  // Strict contiguous passed level (using actual rendered angular logMAR)
  let strictPassedLogMar: number | null = null;
  for (const lvl of levels) {
    if (lvl.passedStrict) {
      strictPassedLogMar = lvl.actualLogMar;
    } else {
      break;
    }
  }

  const allPassed = levels.every((l) => l.passedStrict);
  const largestFailed = !levels[0].passedStrict && levels[0].proportion <= 0.25 + 1e-9;
  const allFailedStrict = strictPassedLogMar === null;

  if (allPassed) {
    const smallestActual = levels[levels.length - 1].actualLogMar;
    return {
      levels,
      censoring: 'ceiling-all-pass',
      displayLimited: anyDisplayLimited,
      strictPassedLogMar: Number(smallestActual.toFixed(3)),
      spearmanKarberLogMar: Number(smallestActual.toFixed(3)),
      standardErrorLogMar: null, // Censored at test ceiling — cannot estimate unbiased SE
      thresholdDisplayText: `≤ ${smallestActual.toFixed(2)} logMAR (ceiling${anyDisplayLimited ? ', display-limited' : ''})`,
      overallAccuracy,
      falsePositivePerLevelProb: fpProb,
    };
  }

  if (largestFailed) {
    const largestActual = levels[0].actualLogMar;
    return {
      levels,
      censoring: 'floor-all-fail',
      displayLimited: anyDisplayLimited,
      strictPassedLogMar: null,
      spearmanKarberLogMar: Number(largestActual.toFixed(3)),
      standardErrorLogMar: null, // Censored at test floor — cannot estimate unbiased SE
      thresholdDisplayText: `> ${largestActual.toFixed(2)} logMAR (floor)`,
      overallAccuracy,
      falsePositivePerLevelProb: fpProb,
    };
  }

  // Spearman-Karber for 4AFC (chance gamma = 0.25) with exact arbitrary-spacing integration
  // Sort tested + unreached-below-stop levels by descending actualLogMar
  const activeLevels = levels.map((l) => ({
    x: l.actualLogMar,
    p: l.trials > 0 ? l.proportion : 0.25,
    n: l.trials,
  }));

  const rawProps = activeLevels.map((l) => l.p);
  const weights = activeLevels.map((l) => Math.max(1, l.n));
  const monoProps = isotonicNonIncreasing(rawProps, weights);
  const pStar = monoProps.map((p) => Math.max(0, Math.min(1, (p - 0.25) / 0.75)));

  const topStep =
    activeLevels.length >= 2
      ? Math.max(0.05, Math.abs(activeLevels[0].x - activeLevels[1].x))
      : 0.15;
  const botStep =
    activeLevels.length >= 2
      ? Math.max(
          0.05,
          Math.abs(activeLevels[activeLevels.length - 2].x - activeLevels[activeLevels.length - 1].x)
        )
      : 0.15;

  const xs = [
    activeLevels[0].x + topStep,
    ...activeLevels.map((l) => l.x),
    activeLevels[activeLevels.length - 1].x - botStep,
  ];
  const ps = [1.0, ...pStar, 0.0];

  let meanThreshold = 0;
  for (let i = 0; i < xs.length - 1; i++) {
    const dp = Math.max(0, ps[i] - ps[i + 1]);
    const midX = 0.5 * (xs[i] + xs[i + 1]);
    meanThreshold += midX * dp;
  }

  // Miller & Ulrich (2001) generalized Spearman-Karber variance over TESTED levels only,
  // using exact local interval width dx_i = 0.5 * (x_{i-1} - x_{i+1})!
  let variance = 0;
  for (let i = 0; i < activeLevels.length; i++) {
    if (activeLevels[i].n <= 0) continue; // Never fabricate variance for unreached levels!
    const xPrev = xs[i]; // one step larger than level i
    const xNext = xs[i + 2]; // one step smaller than level i
    const dxLocal = Math.max(0.01, 0.5 * Math.abs(xPrev - xNext));
    const p = Math.max(0.01, Math.min(0.99, monoProps[i]));
    variance += (dxLocal * dxLocal * p * (1 - p)) / (activeLevels[i].n * 0.75 * 0.75);
  }

  const se = Number(Math.sqrt(variance).toFixed(3));
  const sk = Number(meanThreshold.toFixed(3));
  const censoring: ThresholdCensoringStatus = allFailedStrict ? 'floor-all-fail' : 'none';
  const thresholdDisplayText =
    censoring === 'floor-all-fail'
      ? `> ${levels[0].actualLogMar.toFixed(2)} logMAR (est. ${sk.toFixed(2)}, floor)`
      : `${sk.toFixed(2)} ± ${se.toFixed(2)} logMAR${anyDisplayLimited ? ' (display-limited)' : ''}`;

  return {
    levels,
    censoring,
    displayLimited: anyDisplayLimited,
    strictPassedLogMar: strictPassedLogMar !== null ? Number(strictPassedLogMar.toFixed(3)) : null,
    spearmanKarberLogMar: sk,
    standardErrorLogMar: censoring === 'none' ? se : null,
    thresholdDisplayText,
    overallAccuracy,
    falsePositivePerLevelProb: fpProb,
  };
}
