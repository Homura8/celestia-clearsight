import { DEFAULT_OPTICAL_CONFIG, type OpticalConfig } from '../../src/optics';
import { calibrateNoise, computeSignals, configForResidual, inFocusPsf, logMarGrid, psfFor, thresholdFromSignals } from './harness';
const base: OpticalConfig = { ...DEFAULT_OPTICAL_CONFIG, pupilDiameterMm: 3.5, autoPupilFromLuminance: false };
console.log(JSON.stringify(calibrateNoise(base)));
const hi: OpticalConfig = { ...base, displayPpi: 220, viewingDistanceCm: 60 };
for (const M of [0, 1.0]) {
  const psf = M === 0 ? inFocusPsf(hi, 129) : psfFor(configForResidual(hi, M), 129);
  const focus = inFocusPsf(hi, 129);
  const ppd = psf.residual.pixelsPerDegree;
  for (const c of [1.0, 0.5, 0.25, 0.1, 0.05]) {
    const sigs = computeSignals({ method: (s) => ({ ...s, r: s.r.map((v) => 1 - c * (1 - v)), g: s.g.map((v) => 1 - c * (1 - v)), b: s.b.map((v) => 1 - c * (1 - v)) }), designPsf: psf, views: [{ label: 'v', psf }], focusPsf: focus, ppd, luminance: 180, logMars: logMarGrid(-0.2, 1.3, 0.05) });
    const a = thresholdFromSignals(sigs, 'v', 'ideal', ppd);
    const b = thresholdFromSignals(sigs, 'v', 'sharp', ppd);
    console.log(`M=${M} contrast ${(c * 100).toFixed(0)}%  ideal=${a.logMar.toFixed(2)}  sharp=${b.logMar.toFixed(2)}`);
  }
}
