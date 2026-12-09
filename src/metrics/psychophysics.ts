/**
 * Psychophysical randomization & 4AFC Landolt C statistical threshold estimation.
 *
 * Addresses chance-level false-positive inflation in 4-alternative forced choice (p_chance = 0.25):
 * - Uses unbiased Fisher-Yates shuffling (never Array.sort(() => Math.random() - 0.5)).
 * - Enforces 5 trials per logMAR level with >= 4/5 (80%) pass criterion:
 *     exact binomial false-positive probability = C(5,4)*(0.25)^4*(0.75) + (0.25)^5 = 1.5625%
 *     (compared to 15.625% for >= 2/3).
 * - Computes a Spearman-Karber 4AFC midpoint threshold (62.5% correct, halfway between 25% guessing
 *   and 100% ceiling) with Pool-Adjacent-Violators isotonic smoothing and standard error.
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

export interface FourAfcLevelStats {
  logMar: number;
  trials: number;
  correct: number;
  proportion: number;
  passedStrict: boolean; // >= 4/5 (p_chance = 1.56%)
}

export interface FourAfcThresholdResult {
  levels: FourAfcLevelStats[];
  strictPassedLogMar: number; // Smallest contiguous level passing >= 4/5 (no post-failure lucky jumps)
  spearmanKarberLogMar: number; // Isotonic Spearman-Karber 62.5% midpoint threshold estimate
  standardErrorLogMar: number; // Approximate Spearman-Karber SE
  overallAccuracy: number;
  falsePositivePerLevelProb: number; // Exact binomial P(pass | guessing at p=0.25)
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
 * Enforces contiguous passing (cannot skip over failed larger print levels via a lucky guess)
 * and computes Spearman-Karber 62.5%-correct threshold + SE.
 */
export function scoreLandolt4Afc(
  responses: Array<{ logMar: number; correct: boolean }>,
  allLevelsDesc: readonly number[],
  trialsPerLevel: number = 5,
  strictPassCount: number = 4
): FourAfcThresholdResult {
  const levelsDesc = [...allLevelsDesc].sort((a, b) => b - a);
  const step =
    levelsDesc.length >= 2 ? Math.abs(levelsDesc[0] - levelsDesc[1]) : 0.15;

  const levels: FourAfcLevelStats[] = levelsDesc.map((lm) => {
    const sub = responses.filter((r) => Math.abs(r.logMar - lm) < 1e-6);
    const correct = sub.filter((r) => r.correct).length;
    const trials = sub.length;
    const proportion = trials > 0 ? correct / trials : 0.25; // Unreached levels below stop rule assume chance
    return {
      logMar: lm,
      trials,
      correct,
      proportion,
      passedStrict: trials >= strictPassCount && correct >= strictPassCount,
    };
  });

  // Strict contiguous passed level: stop at first level where observer fails (< strictPassCount)
  let strictPassedLogMar = levelsDesc[0] + step;
  for (const lvl of levels) {
    if (lvl.passedStrict) {
      strictPassedLogMar = lvl.logMar;
    } else {
      break;
    }
  }

  // Spearman-Karber for 4AFC (chance gamma = 0.25):
  // Rescale psychometric function p*(x) = clamp((p(x) - 0.25) / 0.75, 0, 1)
  // Using isotonic-smoothed proportions from largest (x_0) to smallest (x_{K-1})
  const rawProps = levels.map((l) => l.proportion);
  const weights = levels.map((l) => Math.max(1, l.trials));
  const monoProps = isotonicNonIncreasing(rawProps, weights);
  const pStar = monoProps.map((p) => Math.max(0, Math.min(1, (p - 0.25) / 0.75)));

  // Pad boundaries: p*(x_0 + step) = 1.0 (ceiling), p*(x_{K-1} - step) = 0.0 (floor)
  const xs = [levelsDesc[0] + step, ...levelsDesc, levelsDesc[levelsDesc.length - 1] - step];
  const ps = [1.0, ...pStar, 0.0];

  let meanThreshold = 0;
  let variance = 0;
  for (let i = 0; i < xs.length - 1; i++) {
    const dp = Math.max(0, ps[i] - ps[i + 1]);
    const midX = 0.5 * (xs[i] + xs[i + 1]);
    meanThreshold += midX * dp;
  }
  for (let i = 0; i < levels.length; i++) {
    const p = Math.max(0.01, Math.min(0.99, monoProps[i]));
    const n = Math.max(1, levels[i].trials);
    variance += (step * step * p * (1 - p)) / (n * 0.75 * 0.75);
  }

  const totalCorrect = responses.filter((r) => r.correct).length;
  const overallAccuracy = responses.length > 0 ? totalCorrect / responses.length : 0;

  return {
    levels,
    strictPassedLogMar: Number(strictPassedLogMar.toFixed(3)),
    spearmanKarberLogMar: Number(meanThreshold.toFixed(3)),
    standardErrorLogMar: Number(Math.sqrt(variance).toFixed(3)),
    overallAccuracy,
    falsePositivePerLevelProb: binomialTailProbability(trialsPerLevel, strictPassCount, 0.25),
  };
}
