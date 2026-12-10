/**
 * Review experiments (docs §12): does the shipped Legibility design leave practical gains on the table?
 *
 *   npx tsx scripts/effectiveness/review_experiments.ts alpha-hdr <condition-id>   # α × HDR headroom grid
 *   npx tsx scripts/effectiveness/review_experiments.ts distance                   # lean-in / distance robustness
 *
 * alpha-hdr runs the shipped dispatcher (clearsight-legibility, shipped ensemble and pixel scale) at
 * target contrasts α ∈ {0.40, 0.53 (shipped), 0.65, 0.80} with SDR (H = 1) and 2× HDR headroom (H = 2),
 * and reports sharp-observer acuity for the matched eye, ±0.5 D design error and in-focus viewing.
 * Condition ids come from CONDITIONS (tuning) or HELDOUT_CONDITIONS (held-out, held-out observer seed).
 * Results are simulated observer predictions, not human data.
 */
import { DEFAULT_ALGORITHM_PARAMS, legibilityContextEnsemble, runAlgorithm, runLegibilityAdmm } from '../../src/algorithms';
import { DEFAULT_OPTICAL_CONFIG, generatePsf, type OpticalConfig, type PsfResult } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, logMarGrid, OBSERVER_RUN, psfFor, thresholdFromSignals, type MethodFn } from './harness';
import { CONDITIONS, HELDOUT_CONDITIONS, HELDOUT_OBSERVER_SEED, REFERENCE_PUPIL_MM } from './run_study';
import { dispatcherDesign, psfAt, sweepMethod, type DesignFn, type SweepEye } from './distance_sweep';

function alphaHdr(id: string) {
  const heldout = HELDOUT_CONDITIONS.some((c) => c.id === id);
  const cond = [...CONDITIONS, ...HELDOUT_CONDITIONS].find((c) => c.id === id);
  if (!cond) throw new Error(`unknown condition ${id}`);
  if (heldout) OBSERVER_RUN.seed = HELDOUT_OBSERVER_SEED;
  const ps = cond.pixelScale ?? 1;
  const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: cond.pupilMm, autoPupilFromLuminance: false };
  calibrateNoise({ ...base, pupilDiameterMm: REFERENCE_PUPIL_MM });
  const disp: OpticalConfig = { ...base, displayPpi: cond.displayPpi, viewingDistanceCm: cond.viewingDistanceCm };
  const P = (dM: number) => psfFor(configForResidual(disp, cond.residualMD + dM, cond.cylD, cond.axisDeg), cond.maxKernel);
  const design = P(0);
  const focus = psfFor(configForResidual(disp, 0, 0, 0), cond.maxKernel);
  const designCfg = configForResidual(disp, cond.residualMD, cond.cylD, cond.axisDeg);
  const cache = new Map<number, PsfResult>();
  const psfAtD = (cfg: OpticalConfig, k: number, d: number) => {
    if (!cache.has(d)) cache.set(d, generatePsf(cfg, { maxKernelSize: k, defocusOffsetD: d }));
    return cache.get(d)!;
  };
  const ens = legibilityContextEnsemble('clearsight-legibility', designCfg, cond.maxKernel, design, psfAtD);
  const views = [
    { label: 'matched', psf: design },
    { label: '+0.5', psf: P(0.5) },
    { label: '-0.5', psf: P(-0.5) },
    { label: 'focus', psf: focus },
  ];
  const ppd = design.residual.pixelsPerDegree;
  const grid = logMarGrid(-0.1, 1.3, 0.05);
  const row = (name: string, fn: MethodFn, H: number) => {
    const sigs = computeSignals({ method: fn, designPsf: design, views, focusPsf: focus, ppd, luminance: 180, logMars: grid, maxDisplayRadiance: H });
    const t = (v: string) => thresholdFromSignals(sigs, v, 'sharp', ppd).logMar.toFixed(2);
    console.log(`${id} | ${name.padEnd(22)} | matched ${t('matched')} | +0.5 ${t('+0.5')} | -0.5 ${t('-0.5')} | focus ${t('focus')}`);
  };
  row('Original', (s) => s, 1);
  for (const H of [1, 2]) {
    for (const alpha of [0.4, 1 - 0.6 * DEFAULT_ALGORITHM_PARAMS.strength, 0.65, 0.8]) {
      const strength = (1 - alpha) / 0.6;
      const fn: MethodFn = (src, psf) =>
        runAlgorithm('clearsight-legibility', src, { psf, psfEnsemble: ens, luminanceCdM2: 180, pixelScale: ps, maxDisplayRadiance: H }, { ...DEFAULT_ALGORITHM_PARAMS, strength }).displayed;
      row(`α ${alpha.toFixed(2)} H ${H}`, fn, H);
    }
  }
}

function distance() {
  calibrateNoise({ ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: REFERENCE_PUPIL_MM, autoPupilFromLuminance: false });
  const eyes: SweepEye[] = [
    { sphereD: -2, ppi: 110, designCm: 70, letterPx: 9 },
    { sphereD: -3, ppi: 110, designCm: 45, letterPx: 12 },
    { sphereD: -1.5, ppi: 110, designCm: 60, letterPx: 7 },
  ];
  // Distance-ensemble design: the shipped ADMM settings, with ensemble members at several viewing
  // distances (each PSF in screen pixels includes the changed defocus AND angular pixel size).
  const distanceEnsemble = (factors: number[]): DesignFn => (src, psf, cfg) => {
    const members = factors.map((f) => ({ psf: psfAt({ sphereD: cfg.eye.sphereD, ppi: cfg.displayPpi, designCm: 0, letterPx: 0 }, Math.round(cfg.viewingDistanceCm * f)), weight: 1 }));
    return runLegibilityAdmm(src, psf, {
      targetContrast: 1 - 0.6 * DEFAULT_ALGORITHM_PARAMS.strength,
      lowerHeadroomFraction: 0,
      ensemble: members,
      luminanceCdM2: cfg.displayLuminanceCdM2,
      iterations: 8,
      tvWeight: 0.001,
    }).displayed;
  };
  for (const e of eyes) {
    const ds: number[] = [];
    for (let d = 110; d >= 25; d -= 2.5) ds.push(d);
    const run = (name: string, fn: DesignFn | null, mode: 'fixed' | 'tracked') => {
      const r = sweepMethod(e, fn, ds, mode);
      console.log(`${e.sphereD} D, ${e.letterPx} px, set ${e.designCm} cm | ${name.padEnd(34)} | readable from ${r.readableCm.toFixed(1)} cm`);
    };
    run('Original', null, 'fixed');
    run('Shipped Legibility, fixed', dispatcherDesign('clearsight-legibility'), 'fixed');
    run('Shipped Legibility, tracked', dispatcherDesign('clearsight-legibility'), 'tracked');
    run('Distance ensemble ×{0.85,1,1.2}, fixed', distanceEnsemble([0.85, 1, 1.2]), 'fixed');
    run('Distance ensemble ×{1,1.2,1.4}, fixed', distanceEnsemble([1, 1.2, 1.4]), 'fixed');
    run('Shipped, set 1.3× further, fixed', ((src, _psf, cfg) => {
      const far = { ...cfg, viewingDistanceCm: Math.round(cfg.viewingDistanceCm * 1.3) };
      return dispatcherDesign('clearsight-legibility')(src, psfAt({ sphereD: cfg.eye.sphereD, ppi: cfg.displayPpi, designCm: 0, letterPx: 0 }, far.viewingDistanceCm), far);
    }) as DesignFn, 'fixed');
  }
}

const mode = process.argv[2];
if (mode === 'alpha-hdr') alphaHdr(process.argv[3]);
else if (mode === 'distance') distance();
else console.error('usage: review_experiments.ts alpha-hdr <condition> | distance');
