/**
 * Design search for maximum "readable distance" (move-closer test, see distance_sweep.ts).
 *
 *   npx tsx scripts/effectiveness/distance_search.ts <stage> <shard> <shards> [sphereD] [letterPx] [designCm]
 *
 * Writes one JSON line per configuration to stdout:
 *   { cfg, fixedCm, trackedCm, whiteLevel, blackLevel }
 */
import { DEFAULT_OPTICAL_CONFIG } from '../../src/optics';
import { calibrateNoise } from './harness';
import { legibilityDesign, sweepMethod, type SweepEye } from './distance_sweep';

const stage = process.argv[2] ?? 'coarse';
const shard = Number(process.argv[3] ?? 0);
const shards = Number(process.argv[4] ?? 1);
const e: SweepEye = {
  sphereD: Number(process.argv[5] ?? -2),
  ppi: 110,
  designCm: Number(process.argv[7] ?? 70),
  letterPx: Number(process.argv[6] ?? 9),
};

interface Cfg {
  alpha: number;
  lowFrac: number;
  spread: number;
  iterations: number;
  tv: number;
  csfFloor: number;
}

const grid: Cfg[] = [];
if (stage === 'tracked') {
  for (const alpha of [0.4, 0.55, 0.7])
    for (const lowFrac of [0, 0.2])
      for (const spread of [0, 0.125, 0.25])
        for (const tv of [0.001, 0.002]) grid.push({ alpha, lowFrac, spread, iterations: 8, tv, csfFloor: 0.12 });
} else if (stage === 'coarse') {
  for (const alpha of [0.25, 0.4, 0.55, 0.7, 0.85])
    for (const lowFrac of [0, 0.2, 0.4])
      for (const spread of [0, 0.25]) grid.push({ alpha, lowFrac, spread, iterations: 8, tv: 0.004, csfFloor: 0.12 });
} else {
  const alphas = (process.env.ALPHAS ?? '0.4,0.55').split(',').map(Number);
  const lows = (process.env.LOWS ?? '0').split(',').map(Number);
  for (const alpha of alphas)
    for (const lowFrac of lows)
      for (const spread of (process.env.SPREADS ?? '0,0.25').split(',').map(Number))
        for (const iterations of [8, 30])
          for (const tv of [0.001, 0.004])
            for (const csfFloor of [0.05, 0.12, 0.3]) grid.push({ alpha, lowFrac, spread, iterations, tv, csfFloor });
}

calibrateNoise({ ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false });
const distances: number[] = [];
const dFar = Number(process.env.DFAR ?? 100);
const dNear = Number(process.env.DNEAR ?? 60);
for (let d = dFar; d >= dNear; d -= 2.5) distances.push(d);

for (let i = shard; i < grid.length; i += shards) {
  const c = grid[i];
  const lo = c.lowFrac * (1 - c.alpha);
  const mk = (biasD = 0) =>
    legibilityDesign({ alpha: c.alpha, lowFrac: c.lowFrac, spread: c.spread, iterations: c.iterations, tv: c.tv, csfFloor: c.csfFloor, biasD });
  if (stage === 'tracked') {
    // Distance-matched design, scored with a +/-0.25 D design-blur error (prescription / distance error)
    const r0 = sweepMethod(e, mk(0), distances, 'tracked', 150).readableCm;
    const rm = sweepMethod(e, mk(-0.25), distances, 'tracked', 150).readableCm;
    const rp = sweepMethod(e, mk(0.25), distances, 'tracked', 150).readableCm;
    console.log(JSON.stringify({ eye: e, cfg: c, fixedCm: Math.min(r0, rm, rp), trackedCm: r0, minus025: rm, plus025: rp, blackLevel: lo, whiteLevel: lo + c.alpha }));
    continue;
  }
  const fixed = sweepMethod(e, mk(), distances, 'fixed', 150);
  const tracked = sweepMethod(e, mk(), distances, 'tracked', 150);
  console.log(
    JSON.stringify({ eye: e, cfg: c, fixedCm: fixed.readableCm, trackedCm: tracked.readableCm, blackLevel: lo, whiteLevel: lo + c.alpha })
  );
}
