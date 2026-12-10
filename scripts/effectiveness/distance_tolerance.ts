/**
 * Distance-error tolerance (docs §13.1): how far can the user's real eye position drift from the
 * distance setting before the simulated legibility gain is lost?
 *
 * A real uncorrected myopic eye (spectacle sphere S, accommodation model from the app) reads a display
 * whose filter was designed for the distance SETTING d_set, while the eye is actually at d_act = f·d_set.
 * At the actual position we measure the sharp-observer letter acuity (logMAR, angular at d_act) for:
 *   - Original (no filter),
 *   - fixed:   shipped filter designed for d_set (what the app does when the setting is stale),
 *   - tracked: shipped filter redesigned for d_act (perfect distance knowledge).
 * Retained gain = (orig − fixed) / (orig − tracked). Simulated observer predictions, not human data.
 *
 *   npx tsx scripts/effectiveness/distance_tolerance.ts <sphereD> <setCm> [ppi=110]
 */
import fs from 'node:fs';
import path from 'node:path';
import { DEFAULT_OPTICAL_CONFIG } from '../../src/optics';
import { calibrateNoise, computeSignals, logMarGrid, thresholdFromSignals, type MethodFn } from './harness';
import { dispatcherDesign, eyeConfig, psfAt, type SweepEye } from './distance_sweep';
import { REFERENCE_PUPIL_MM } from './run_study';

export const DISTANCE_FACTORS = [0.75, 0.85, 0.92, 1, 1.08, 1.15, 1.3];

function main() {
  const sphereD = Number(process.argv[2] ?? -3.5);
  const setCm = Number(process.argv[3] ?? 60);
  const ppi = Number(process.argv[4] ?? 110);
  calibrateNoise({ ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: REFERENCE_PUPIL_MM, autoPupilFromLuminance: false });
  const eye: SweepEye = { sphereD, ppi, designCm: setCm, letterPx: 0 };
  const grid = logMarGrid(-0.1, 1.3, 0.05);
  const rows: Record<string, number | string>[] = [];
  for (const f of DISTANCE_FACTORS) {
    const actCm = Math.round(setCm * f * 10) / 10;
    const act = psfAt(eye, actCm);
    const focus = psfAt(eye, actCm, true);
    const ppd = act.residual.pixelsPerDegree;
    const views = [{ label: 'actual', psf: act }];
    const acuity = (fn: MethodFn) =>
      thresholdFromSignals(
        computeSignals({ method: fn, designPsf: act, views, focusPsf: focus, ppd, luminance: 180, logMars: grid }),
        'actual',
        'sharp',
        ppd
      ).logMar;
    const at = (id: 'clearsight-legibility' | 'legibility-realtime', designCm: number): MethodFn => (src) =>
      dispatcherDesign(id)(src, psfAt(eye, designCm), eyeConfig(eye, designCm));
    const row = {
      sphereD,
      setCm,
      actCm,
      factor: f,
      vergenceErrorD: Math.round((100 / actCm - 100 / setCm) * 1000) / 1000,
      residualAtActualD: Math.round(act.residual.residualVectors.mD * 1000) / 1000,
      original: acuity((s) => s),
      admmFixed: acuity(at('clearsight-legibility', setCm)),
      admmTracked: acuity(at('clearsight-legibility', actCm)),
      rtFixed: acuity(at('legibility-realtime', setCm)),
      rtTracked: acuity(at('legibility-realtime', actCm)),
    };
    rows.push(row);
    console.log(
      `S ${sphereD} set ${setCm} act ${actCm} (ΔV ${row.vergenceErrorD.toFixed(2)} D, residual ${row.residualAtActualD.toFixed(2)} D) | ` +
        `orig ${row.original.toFixed(2)} | ADMM fixed ${row.admmFixed.toFixed(2)} tracked ${row.admmTracked.toFixed(2)} | ` +
        `RT fixed ${row.rtFixed.toFixed(2)} tracked ${row.rtTracked.toFixed(2)}`
    );
  }
  const dir = path.join(path.dirname(new URL(import.meta.url).pathname), 'results', 'distance');
  fs.mkdirSync(dir, { recursive: true });
  fs.writeFileSync(
    path.join(dir, `tolerance_S${sphereD}_set${setCm}_ppi${ppi}.json`),
    JSON.stringify({ generatedWith: { grid: 0.05, observer: 'sharp', referencePupilMm: REFERENCE_PUPIL_MM }, rows }, null, 1)
  );
}

if (import.meta.url === `file://${process.argv[1]}`) main();
