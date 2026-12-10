/** Calibrate observer noise and validate predicted acuity vs. defocus for unmodified viewing. */
import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, inFocusPsf, logMarGrid, psfFor, thresholdFromSignals } from './harness';

const t0 = performance.now();
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
const noise = calibrateNoise(base, -0.1);
console.log('noise', noise, `${((performance.now() - t0) / 1000).toFixed(1)}s`);
const hi: OpticalConfig = { ...base, displayPpi: 220, viewingDistanceCm: 60 };
const focus = inFocusPsf(hi, 129);
for (const d of [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, -0.5, -1.0]) {
  const psf = psfFor(configForResidual(hi, d), 129);
  const ppd = psf.residual.pixelsPerDegree;
  const sigs = computeSignals({ method: (s) => s, designPsf: psf, views: [{ label: 'v', psf }], focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.2, 1.2, 0.1) });
  const a = thresholdFromSignals(sigs, 'v', 'ideal', ppd);
  const b = thresholdFromSignals(sigs, 'v', 'sharp', ppd);
  console.log(`M=${d >= 0 ? '+' : ''}${d.toFixed(2)} D  ideal=${a.logMar.toFixed(2)}${a.censored !== 'none' ? '(' + a.censored + ')' : ''}  sharp=${b.logMar.toFixed(2)}${b.censored !== 'none' ? '(' + b.censored + ')' : ''}  psf=${psf.size}/${psf.requiredKernelSize} ${psf.modelReliability}  ${((performance.now() - t0) / 1000).toFixed(0)}s`);
}
