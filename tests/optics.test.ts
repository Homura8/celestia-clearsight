import { describe, expect, it } from 'vitest';
import {
  analyticalDiffractionMtf,
  analyticalGeometricFirstZeroCpd,
  analyzeBinocularMismatch,
  applyClinicalPreset,
  bartenCsf,
  buildCalibrationConfigForResidual,
  buildCalibrationPatchModel,
  CLINICAL_PRESETS,
  computePixelsPerDegree,
  computeResidualRefraction,
  DEFAULT_HOA,
  DEFAULT_OPTICAL_CONFIG,
  estimatePupilDiameterMm,
  evaluatePhysicalCalibrationStatus,
  evalWavefrontUm,
  evalZernike,
  fft1d,
  fft2d,
  formatCalibrationTileLabel,
  generatePsf,
  linearToSrgb,
  lmsToLinearRgb,
  linearRgbToLms,
  matchClinicalPreset,
  meridiansToPowerVectors,
  ocularLcaExcessPowerD,
  powerVectorsToMinusCylinder,
  powerVectorsToZernikeUm,
  resolveCalibrationAlgorithm,
  resolveEffectivePupilMm,
  resolveMatchingPsf,
  spectacleToCornealPower,
  srgbToLinear,
  transposePrescription,
  verifyCalibrationResidualMD,
  zernikeUmToPowerVectors,
  type OpticalConfig,
} from '../src/optics';
import {
  computeOpticalFingerprint,
  sanitizeStoredProfile,
} from '../src/optics/profileValidation';
import { ComputeWorkerClient, SupersededRequestError } from '../src/worker/client';

describe('FFT & Parseval mathematical identities', () => {
  it('matches direct O(N^2) DFT and satisfies Parseval theorem in 1D', () => {
    const N = 32;
    const origRe = new Float64Array(N);
    const origIm = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      origRe[i] = Math.sin(0.37 * i) + 0.5 * Math.cos(1.13 * i);
      origIm[i] = Math.cos(0.61 * i) * 0.3;
    }

    // Naive direct DFT reference
    const refRe = new Float64Array(N);
    const refIm = new Float64Array(N);
    for (let k = 0; k < N; k++) {
      let sr = 0;
      let si = 0;
      for (let n = 0; n < N; n++) {
        const ang = (-2 * Math.PI * k * n) / N;
        const c = Math.cos(ang);
        const s = Math.sin(ang);
        sr += origRe[n] * c - origIm[n] * s;
        si += origRe[n] * s + origIm[n] * c;
      }
      refRe[k] = sr;
      refIm[k] = si;
    }

    const re = new Float64Array(origRe);
    const im = new Float64Array(origIm);
    fft1d(re, im, false);

    let timeEnergy = 0;
    let freqEnergy = 0;
    for (let i = 0; i < N; i++) {
      expect(re[i]).toBeCloseTo(refRe[i], 10);
      expect(im[i]).toBeCloseTo(refIm[i], 10);
      timeEnergy += origRe[i] ** 2 + origIm[i] ** 2;
      freqEnergy += re[i] ** 2 + im[i] ** 2;
    }
    expect(freqEnergy / N).toBeCloseTo(timeEnergy, 10);

    // Exact inverse
    fft1d(re, im, true);
    for (let i = 0; i < N; i++) {
      expect(re[i]).toBeCloseTo(origRe[i], 10);
      expect(im[i]).toBeCloseTo(origIm[i], 10);
    }
  });

  it('satisfies 2D FFT round-trip and Parseval energy conservation', () => {
    const W = 16;
    const H = 32;
    const origRe = new Float64Array(W * H);
    const origIm = new Float64Array(W * H);
    let timeEnergy = 0;
    for (let i = 0; i < W * H; i++) {
      origRe[i] = Math.sin(i * 0.23) * Math.cos(i * 0.11);
      timeEnergy += origRe[i] ** 2;
    }

    const re = new Float64Array(origRe);
    const im = new Float64Array(origIm);
    fft2d(re, im, W, H, false);

    let freqEnergy = 0;
    for (let i = 0; i < W * H; i++) {
      freqEnergy += re[i] ** 2 + im[i] ** 2;
    }
    expect(freqEnergy / (W * H)).toBeCloseTo(timeEnergy, 10);

    fft2d(re, im, W, H, true);
    for (let i = 0; i < W * H; i++) {
      expect(re[i]).toBeCloseTo(origRe[i], 10);
      expect(im[i]).toBeCloseTo(0, 10);
    }
  });
});

describe('Linear-light sRGB & LMS color management', () => {
  it('round-trips IEC 61966-2-1 sRGB EOTF/OETF across [0, 1]', () => {
    for (let i = 0; i <= 100; i++) {
      const s = i / 100;
      const lin = srgbToLinear(s);
      const back = linearToSrgb(lin);
      expect(back).toBeCloseTo(s, 7);
    }
    // Mid-gray sRGB 0.5 is ~0.214 in linear light (gamma ~2.2 difference)
    expect(srgbToLinear(0.5)).toBeCloseTo(0.21404, 4);
  });

  it('round-trips linear RGB <-> HPE LMS and preserves D65 white', () => {
    const [lw, mw, sw] = linearRgbToLms(1, 1, 1);
    expect(lw).toBeCloseTo(1, 3);
    expect(mw).toBeCloseTo(1, 3);
    expect(sw).toBeCloseTo(1, 3);

    const [r, g, b] = [0.73, 0.28, 0.51];
    const [L, M, S] = linearRgbToLms(r, g, b);
    const [r2, g2, b2] = lmsToLinearRgb(L, M, S);
    expect(r2).toBeCloseTo(r, 3);
    expect(g2).toBeCloseTo(g, 3);
    expect(b2).toBeCloseTo(b, 3);
  });
});

describe('Clinical prescription, vertex distance, power vectors, and accommodation', () => {
  it('matches clinical vertex distance conversion standard values (12 mm)', () => {
    // Standard clinical reference: -6.00 D spectacle at 12 mm -> -6 / (1 - 0.012*(-6)) = -5.5970 D
    expect(spectacleToCornealPower(-6.0, 12)).toBeCloseTo(-5.597015, 5);
    // +6.00 D spectacle at 12 mm -> +6 / (1 - 0.012*6) = +6.4655 D
    expect(spectacleToCornealPower(6.0, 12)).toBeCloseTo(6.465517, 5);
    // Contact lens (0 mm vertex) unchanged
    expect(spectacleToCornealPower(-4.5, 0)).toBeCloseTo(-4.5, 10);
  });

  it('transposes minus <-> plus cylinder while preserving meridian power at every angle', () => {
    const minusRx = { sphereD: -1.5, cylinderD: -2.25, axisDeg: 35, vertexDistanceMm: 12 };
    const plusRx = transposePrescription(minusRx, 'plus');
    expect(plusRx.sphereD).toBeCloseTo(-3.75, 10);
    expect(plusRx.cylinderD).toBeCloseTo(2.25, 10);
    expect(plusRx.axisDeg).toBeCloseTo(125, 10);

    const vMinus = meridiansToPowerVectors(
      minusRx.sphereD,
      minusRx.sphereD + minusRx.cylinderD,
      minusRx.axisDeg
    );
    const vPlus = meridiansToPowerVectors(
      plusRx.sphereD,
      plusRx.sphereD + plusRx.cylinderD,
      plusRx.axisDeg
    );
    expect(vPlus.mD).toBeCloseTo(vMinus.mD, 10);
    expect(vPlus.j0D).toBeCloseTo(vMinus.j0D, 10);
    expect(vPlus.j45D).toBeCloseTo(vMinus.j45D, 10);

    const back = powerVectorsToMinusCylinder(vMinus);
    expect(back.sphereD).toBeCloseTo(minusRx.sphereD, 10);
    expect(back.cylinderD).toBeCloseTo(minusRx.cylinderD, 10);
    expect(back.axisDeg).toBeCloseTo(minusRx.axisDeg, 10);
  });

  it('computes exact residual defocus across myopia, hyperopia, presbyopia, and astigmatism', () => {
    const base: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      useManualAccommodationMax: true,
      manualAccommodationMaxD: 6.0,
      accommodationMode: 'optimal',
      autoPupilFromLuminance: false,
      pupilDiameterMm: 4.0,
    };

    // 1. Myopia -2.0 D at 50 cm (2 D demand) -> 0 D residual blur (at far point)
    const myoFarPoint = computeResidualRefraction({
      ...base,
      eye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 50,
    });
    expect(myoFarPoint.residualVectors.mD).toBeCloseTo(0, 6);
    expect(myoFarPoint.appliedAccommodationD).toBeCloseTo(0, 6);

    // Myopia -2.0 D at 100 cm (1 D demand) -> +1.0 D excess converging power (cannot negatively accommodate)
    const myoBeyond = computeResidualRefraction({
      ...base,
      eye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100,
    });
    expect(myoBeyond.residualVectors.mD).toBeCloseTo(1.0, 6);
    expect(myoBeyond.appliedAccommodationD).toBeCloseTo(0, 6);
    // Geometric blur diameter: D * |Delta P| = 0.004 m * 1.0 D = 0.004 rad = 13.751 arcmin
    expect(myoBeyond.geometricBlurDiameterArcmin).toBeCloseTo(
      0.004 * (180 / Math.PI) * 60,
      4
    );

    // 2. Presbyopia (0 D sphere, max accommodation 0.75 D) at 40 cm (2.5 D demand) -> -1.75 D residual
    const presby = computeResidualRefraction({
      ...base,
      manualAccommodationMaxD: 0.75,
      viewingDistanceCm: 40,
    });
    expect(presby.appliedAccommodationD).toBeCloseTo(0.75, 6);
    expect(presby.residualVectors.mD).toBeCloseTo(-1.75, 6);

    // 3. Hyperopia (+2.0 D sphere, max accommodation 1.0 D) at 50 cm (2.0 D demand) -> -3.0 D residual
    const hyper = computeResidualRefraction({
      ...base,
      eye: { sphereD: 2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      manualAccommodationMaxD: 1.0,
      viewingDistanceCm: 50,
    });
    expect(hyper.appliedAccommodationD).toBeCloseTo(1.0, 6);
    expect(hyper.residualVectors.mD).toBeCloseTo(-3.0, 6);

    // 4. Regular astigmatism (0 / -2.0 x 180 deg) relaxed at infinity (approximated at 100 m)
    const astig = computeResidualRefraction({
      ...base,
      eye: { sphereD: 0, cylinderD: -2.0, axisDeg: 180, vertexDistanceMm: 0 },
      accommodationMode: 'relaxed',
      viewingDistanceCm: 10000,
    });
    expect(astig.residualMeridian1D).toBeCloseTo(-0.01, 2); // ~0 D horizontal
    expect(astig.residualMeridian2D).toBeCloseTo(1.99, 2); // ~+2 D vertical
  });

  it('detects binocular anisometropia mismatch accurately', () => {
    const analysis = analyzeBinocularMismatch(
      DEFAULT_OPTICAL_CONFIG,
      { sphereD: -1.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      { sphereD: -3.25, cylinderD: -1.0, axisDeg: 90, vertexDistanceMm: 12 }
    );
    expect(analysis.severity).toBe('significant');
    expect(analysis.vectorDifferenceD).toBeGreaterThan(1.5);
  });
});

describe('OSA/ANSI Z80.28 Zernike polynomials & wavefront conversion', () => {
  it('satisfies orthonormality on the unit disk across 2nd, 3rd, and 4th order modes', () => {
    const modes: Array<[number, number]> = [
      [2, -2],
      [2, 0],
      [2, 2],
      [3, -1],
      [3, 1],
      [4, 0],
    ];
    // Numerical quadrature on polar grid
    const nR = 80;
    const nT = 120;
    const dr = 1 / nR;
    const dt = (2 * Math.PI) / nT;

    for (let a = 0; a < modes.length; a++) {
      for (let b = a; b < modes.length; b++) {
        const [n1, m1] = modes[a];
        const [n2, m2] = modes[b];
        let integral = 0;
        for (let ir = 0; ir < nR; ir++) {
          const rho = (ir + 0.5) * dr;
          for (let it = 0; it < nT; it++) {
            const theta = (it + 0.5) * dt;
            integral += evalZernike(n1, m1, rho, theta) * evalZernike(n2, m2, rho, theta) * rho;
          }
        }
        const normalized = (integral * dr * dt) / Math.PI;
        const expected = a === b ? 1 : 0;
        expect(normalized).toBeCloseTo(expected, 2);
      }
    }
  });

  it('matches exact spherocylindrical wavefront OPD W(r, theta) = 0.5 * P(theta) * r^2 up to piston', () => {
    const pupilMm = 5.0;
    const R = pupilMm * 0.5;
    // Residual power: M = 1.25 D, J0 = -0.6 D, J45 = 0.4 D
    const v = { mD: 1.25, j0D: -0.6, j45D: 0.4, blurStrengthD: Math.hypot(1.25, -0.6, 0.4) };
    const z = powerVectorsToZernikeUm(v, pupilMm);

    // Round-trip check
    const vBack = zernikeUmToPowerVectors(z, pupilMm);
    expect(vBack.mD).toBeCloseTo(v.mD, 12);
    expect(vBack.j0D).toBeCloseTo(v.j0D, 12);
    expect(vBack.j45D).toBeCloseTo(v.j45D, 12);

    // Compare W(rho, theta) - W(0, 0) against 0.5 * P(theta) * (rho * R)^2 at arbitrary points
    const wCenter = evalWavefrontUm(0, 0, z, DEFAULT_HOA);
    for (const rho of [0.25, 0.6, 1.0]) {
      for (const deg of [0, 30, 45, 90, 135]) {
        const theta = (deg * Math.PI) / 180;
        const pTheta = v.mD + v.j0D * Math.cos(2 * theta) + v.j45D * Math.sin(2 * theta);
        const expectedDeltaW = 0.5 * pTheta * (rho * R) ** 2;
        const actualDeltaW = evalWavefrontUm(rho, theta, z, DEFAULT_HOA) - wCenter;
        expect(actualDeltaW).toBeCloseTo(expectedDeltaW, 10);
      }
    }
  });
});

describe('Wave-optics PSF, analytical MTF, astigmatism orientation, LCA, and CSF', () => {
  it('conserves energy, stays non-negative, and matches diffraction-limited MTF at 0 D', () => {
    const emmetrope: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100,
      displayPpi: 300, // High PPD (~206 px/deg) to resolve fine diffraction MTF cleanly
      pupilDiameterMm: 2.5,
      autoPupilFromLuminance: false,
      accommodationMode: 'optimal',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA },
    };

    const res = generatePsf(emmetrope);
    expect(res.nyquistSafe).toBe(true);
    expect(res.strehlRatio).toBeGreaterThan(0.98);

    // Sum = 1 and strictly non-negative
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let i = 0; i < res.channels[c].length; i++) {
        expect(res.channels[c][i]).toBeGreaterThanOrEqual(0);
        s += res.channels[c][i];
      }
      expect(s).toBeCloseTo(1, 5);
    }

    // Compare numerical MTF to independent analytical diffraction-limited MTF across 10..60 cpd
    for (let i = 1; i < res.mtf.frequenciesCpd.length; i++) {
      const f = res.mtf.frequenciesCpd[i];
      if (f >= 8 && f <= 55) {
        const expected = analyticalDiffractionMtf(f, 2.5, 555);
        // Discrete pixel box integration introduces slight sinc attenuation (~<0.07) at high freq
        expect(Math.abs(res.mtf.radialMtf[i] - expected)).toBeLessThan(0.08);
      }
    }
  });

  it('matches Hopkins/Bessel geometric first OTF zero-crossing and exposes Gaussian model failure', () => {
    const defocusConfig: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -2.5, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100, // 1 D demand -> +1.5 D residual defocus
      displayPpi: 140,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      accommodationMode: 'optimal',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA },
    };

    const waveRes = generatePsf(defocusConfig);
    const gaussRes = generatePsf({ ...defocusConfig, psfModel: 'gaussian-approx' });

    // Analytical Hopkins first zero for D = 4 mm, Delta P = 1.5 D:
    // u_0 = (1.21967 / (0.004 * 1.5)) * (pi/180) = 3.548 cpd
    const expectedZero = analyticalGeometricFirstZeroCpd(4.0, 1.5)!;
    expect(expectedZero).toBeCloseTo(3.55, 1);

    expect(waveRes.mtf.hasPhaseReversal).toBe(true);
    expect(waveRes.mtf.firstZeroCrossingCpd).not.toBeNull();
    // Wave-optics first OTF null closely agrees with geometric Hopkins Bessel zero
    expect(Math.abs(waveRes.mtf.firstZeroCrossingCpd! - expectedZero)).toBeLessThan(0.9);

    // Gaussian blur NEVER has phase reversal / OTF zero crossings (fundamental limitation!)
    expect(gaussRes.mtf.hasPhaseReversal).toBe(false);
    expect(gaussRes.mtf.firstZeroCrossingCpd).toBeNull();
  });

  it('orients astigmatic Sturm focal lines accurately for 180 deg, 90 deg, and 45 deg axes', () => {
    const computePsfMoments = (psf: Float32Array, size: number) => {
      const half = (size - 1) / 2;
      let varX = 0;
      let varY = 0;
      let covXY = 0;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const w = psf[y * size + x];
          const dx = x - half;
          const dy = y - half; // screen downward y
          varX += w * dx * dx;
          varY += w * dy * dy;
          covXY += w * dx * dy;
        }
      }
      return { varX, varY, covXY };
    };

    const baseAstig: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: -2.0, axisDeg: 180, vertexDistanceMm: 0 },
      viewingDistanceCm: 400, // Near optical infinity (0.25 D demand)
      displayPpi: 100,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA },
    };

    // Axis 180 deg: horizontal focused (~0 D), vertical defocused (+2 D) -> vertical streak (varY >> varX)
    const wtr = generatePsf(baseAstig);
    const mWtr = computePsfMoments(wtr.luminancePsf, wtr.size);
    expect(mWtr.varY).toBeGreaterThan(mWtr.varX * 8);

    // Axis 90 deg: vertical focused (~0 D), horizontal defocused (+2 D) -> horizontal streak (varX >> varY)
    const atr = generatePsf({
      ...baseAstig,
      eye: { ...baseAstig.eye, axisDeg: 90 },
    });
    const mAtr = computePsfMoments(atr.luminancePsf, atr.size);
    expect(mAtr.varX).toBeGreaterThan(mAtr.varY * 8);

    // Axis 45 deg (bottom-left to top-right focused) -> defocused streak along 135 deg (top-left to bottom-right, covXY > 0)
    const obl = generatePsf({
      ...baseAstig,
      eye: { ...baseAstig.eye, axisDeg: 45 },
    });
    const mObl = computePsfMoments(obl.luminancePsf, obl.size);
    expect(mObl.covXY).toBeGreaterThan(0);
    expect(Math.abs(mObl.varX - mObl.varY) / (mObl.varX + mObl.varY)).toBeLessThan(0.15);
  });

  it('reproduces clinical Duochrome LCA ordering (myopia favors red, presbyopia/hyperopia favors blue)', () => {
    // Check LCA offsets directly: blue has positive excess power (myopic shift), red has negative (hyperopic shift)
    expect(ocularLcaExcessPowerD(464)).toBeGreaterThan(0.5);
    expect(ocularLcaExcessPowerD(612)).toBeLessThan(-0.2);

    const psfSecondMoment = (psf: Float32Array, size: number) => {
      const half = (size - 1) / 2;
      let r2 = 0;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          r2 += psf[y * size + x] * ((x - half) ** 2 + (y - half) ** 2);
        }
      }
      return r2;
    };

    // Myopic residual (+1.0 D): Red (-0.27 D shift -> +0.73 D) sharper than Blue (+0.71 D shift -> +1.71 D)
    const myopicPsf = generatePsf({
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100,
      accommodationMode: 'relaxed',
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      psfModel: 'wave-polychromatic',
    });
    const rSpreadMyo = psfSecondMoment(myopicPsf.channels[0], myopicPsf.size);
    const bSpreadMyo = psfSecondMoment(myopicPsf.channels[2], myopicPsf.size);
    expect(rSpreadMyo).toBeLessThan(bSpreadMyo);

    // Hyperopic/presbyopic residual (-1.0 D): Blue (+0.71 D shift -> -0.29 D) sharper than Red (-0.27 D -> -1.27 D)
    const hyperPsf = generatePsf({
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100, // 1 D demand, relaxed -> -1.0 D residual
      accommodationMode: 'relaxed',
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      psfModel: 'wave-polychromatic',
    });
    const rSpreadHyp = psfSecondMoment(hyperPsf.channels[0], hyperPsf.size);
    const bSpreadHyp = psfSecondMoment(hyperPsf.channels[2], hyperPsf.size);
    expect(bSpreadHyp).toBeLessThan(rSpreadHyp);
  });

  it('models Stiles-Crawford apodization, Barten CSF peak, and positive-polarity pupil constriction', () => {
    const base: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -2.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100,
      pupilDiameterMm: 6.0,
      autoPupilFromLuminance: false,
      psfModel: 'wave-monochromatic',
    };
    const noSc = generatePsf({ ...base, enableStilesCrawford: false });
    const withSc = generatePsf({ ...base, enableStilesCrawford: true });
    // Stiles-Crawford reduces effective outer pupil aperture -> higher cutoff50 / slightly narrower effective blur
    expect(withSc.mtf.cutoff50Cpd).toBeGreaterThanOrEqual(noSc.mtf.cutoff50Cpd * 0.99);

    // Positive polarity yields smaller pupil than negative polarity when auto-pupil is enabled
    const dLight = resolveEffectivePupilMm({
      ...DEFAULT_OPTICAL_CONFIG,
      autoPupilFromLuminance: true,
      polarity: 'positive',
      displayLuminanceCdM2: 200,
    });
    const dDark = resolveEffectivePupilMm({
      ...DEFAULT_OPTICAL_CONFIG,
      autoPupilFromLuminance: true,
      polarity: 'negative',
      displayLuminanceCdM2: 200,
    });
    expect(dLight).toBeLessThan(dDark);
    expect(estimatePupilDiameterMm(200, 65)).toBeLessThan(estimatePupilDiameterMm(200, 25));

    // Barten CSF peaks in ~1.5-6 cpd band
    const sLow = bartenCsf(0.3, 180);
    const sPeak = bartenCsf(3.0, 180);
    const sHigh = bartenCsf(30.0, 180);
    expect(sPeak).toBeGreaterThan(sLow * 2);
    expect(sPeak).toBeGreaterThan(sHigh * 5);

    // PPD sanity check: 110 PPI at 60 cm
    const ppd = computePixelsPerDegree(110, 60);
    expect(ppd).toBeCloseTo((110 / 25.4) * 2 * 600 * Math.tan((0.5 * Math.PI) / 180), 4);
  });
});

describe('PR #1 Scientific Remediation Regression Tests (Optics)', () => {
  it('maintains exact PSF centring (zero centroid drift & zero chromatic shift) under even-factor oversampling', () => {
    const cfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -1.75, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100, // +0.75 D residual -> blurDiamPx < 14 -> oversample = 2!
      displayPpi: 110,
      pupilDiameterMm: 4.0,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-polychromatic',
      hoa: { ...DEFAULT_HOA },
    };

    const res = generatePsf(cfg);
    expect(res.oversampleFactor).toBeGreaterThanOrEqual(2);
    const exactCenter = (res.size - 1) / 2;

    for (let c = 0; c < 3; c++) {
      const p = res.channels[c];
      let cx = 0;
      let cy = 0;
      for (let y = 0; y < res.size; y++) {
        for (let x = 0; x < res.size; x++) {
          const w = p[y * res.size + x];
          cx += w * x;
          cy += w * y;
        }
      }
      // Previously shifted by +0.25 px due to asymmetric Math.round on half-integers!
      expect(Math.abs(cx - exactCenter)).toBeLessThan(1e-6);
      expect(Math.abs(cy - exactCenter)).toBeLessThan(1e-6);
    }
  });

  it('quantifies severe PSF kernel truncation and marks model reliability as degraded/unreliable', () => {
    const severe: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -7.5, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 100, // +6.5 D residual defocus -> huge blur circle (~60 px)
      displayPpi: 120,
      pupilDiameterMm: 5.0,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA },
    };

    const truncated = generatePsf(severe, { maxKernelSize: 25 });
    expect(truncated.requiredKernelSize).toBeGreaterThan(25);
    expect(truncated.capturedEnergyFraction).toBeLessThan(0.8);
    expect(truncated.isTruncated).toBe(true);
    expect(truncated.modelReliability).toBe('unreliable');
    expect(truncated.reliabilityNotes.length).toBeGreaterThan(0);

    // Mild regime with adequate support should report reliable & >95% captured energy
    const mild = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 65 });
    expect(mild.capturedEnergyFraction).toBeGreaterThan(0.95);
    expect(mild.isTruncated).toBe(false);
    expect(mild.modelReliability).toBe('reliable');
  });

  it('detects HOA-induced wavefront Nyquist phase aliasing even when 2nd-order defocus is 0 D', () => {
    const extremeHoa: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 10000, // ~0 D 2nd-order residual
      displayPpi: 110,
      pupilDiameterMm: 6.5,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA, c40: 3.5, c3m1: 3.0 }, // Extreme HOAs create steep pupil phase slopes
    };

    const res = generatePsf(extremeHoa);
    expect(res.maxPhaseStepRad).toBeGreaterThan(Math.PI);
    expect(res.nyquistSafe).toBe(false);
    expect(res.modelReliability).toBe('unreliable');
  });

  it('distinguishes complex OTF near-nulls from pure asymmetric phase rotation (coma)', () => {
    const pureComa: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: 0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      viewingDistanceCm: 10000,
      displayPpi: 140,
      pupilDiameterMm: 4.5,
      autoPupilFromLuminance: false,
      accommodationMode: 'relaxed',
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA, c3m1: 0.45 }, // Asymmetric vertical coma -> complex OTF phase rotation
    };

    const comaRes = generatePsf(pureComa);
    // Coma causes Re(OTF) to go negative via phase rotation while |OTF| may stay above null threshold
    expect(comaRes.mtf.hasPhaseReversal).toBe(true);
    expect(comaRes.mtf.firstPhaseReversalCpd).not.toBeNull();
    // Contrast with symmetric defocus where true complex near-null exists
    const symDefocus = generatePsf({
      ...pureComa,
      eye: { sphereD: -1.5, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 0 },
      hoa: { ...DEFAULT_HOA },
    });
    expect(symDefocus.mtf.firstNearNullCpd).not.toBeNull();
  });

  it('produces exact claimed residual defocus for both myopic (+M) and hyperopic/presbyopic (-M) calibration patches', () => {
    for (const distCm of [40, 60, 80]) {
      const base = { ...DEFAULT_OPTICAL_CONFIG, viewingDistanceCm: distCm };
      for (const targetM of [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]) {
        const calNoCyl = buildCalibrationConfigForResidual(base, targetM, 0, 0);
        expect(verifyCalibrationResidualMD(calNoCyl)).toBeCloseTo(targetM, 3);
        expect(calNoCyl.eye.vertexDistanceMm).toBe(0);
        expect(calNoCyl.accommodationMode).toBe('relaxed');

        const calWithCyl = buildCalibrationConfigForResidual(base, targetM, -1.25, 35);
        expect(verifyCalibrationResidualMD(calWithCyl)).toBeCloseTo(targetM, 3);
        const state = computeResidualRefraction(calWithCyl);
        expect(Math.abs(state.residualMeridian1D - state.residualMeridian2D)).toBeCloseTo(1.25, 3);
      }
    }
  });

  it('sanitizes malformed or out-of-range stored profiles without NaN/Infinity leakage', () => {
    const dirty = {
      config: {
        eye: { sphereD: Number.NaN, cylinderD: -999, axisDeg: 725, vertexDistanceMm: -5 },
        ageYears: Infinity,
        accommodationMode: 'invalid-mode',
        viewingDistanceCm: -20,
        displayPpi: 5,
        pupilDiameterMm: 99,
        psfModel: 'bogus',
        polarity: 'purple',
        hoa: { c40: Number.NaN, c3m1: 50 },
      },
      algorithmId: 'nonexistent-algo',
      algoParams: { strength: -5, admmIterations: 9999, tvWeight: Number.NaN },
    };

    const clean = sanitizeStoredProfile(dirty);
    expect(Number.isFinite(clean.config.eye.sphereD)).toBe(true);
    expect(clean.config.eye.cylinderD).toBeGreaterThanOrEqual(-8);
    expect(clean.config.eye.axisDeg).toBeGreaterThanOrEqual(0);
    expect(clean.config.eye.axisDeg).toBeLessThan(180);
    expect(clean.config.viewingDistanceCm).toBeGreaterThanOrEqual(15);
    expect(clean.config.displayPpi).toBeGreaterThanOrEqual(50);
    expect(clean.config.pupilDiameterMm).toBeLessThanOrEqual(8.5);
    expect(clean.config.psfModel).toBe('wave-polychromatic');
    expect(clean.algorithmId).toBe('clearsight-legibility');
    expect(clean.algoParams.strength).toBe(0);
    expect(clean.algoParams.admmIterations).toBeLessThanOrEqual(40);
    expect(computeOpticalFingerprint(clean.config)).toBeTruthy();
  });

  it('never freezes a stale worker PSF belonging to an older optical configuration into a trial snapshot', () => {
    const cfgOld: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -1.75, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      viewingDistanceCm: 70,
      psfModel: 'wave-monochromatic',
    };
    const cfgNew: OpticalConfig = {
      ...cfgOld,
      eye: { sphereD: -6.0, cylinderD: 0, axisDeg: 0, vertexDistanceMm: 12 },
      viewingDistanceCm: 120,
      pupilDiameterMm: 7.5,
      autoPupilFromLuminance: false,
    };

    const oldFp = computeOpticalFingerprint(cfgOld);
    const oldPsf = generatePsf(cfgOld, { maxKernelSize: 65 });

    // Matching fingerprint reuses the cached worker PSF cleanly
    const matched = resolveMatchingPsf(cfgOld, oldPsf, oldFp, 65);
    expect(matched).toBe(oldPsf);

    // Stale worker PSF from cfgOld MUST NOT be reused for cfgNew
    const resolvedNew = resolveMatchingPsf(cfgNew, oldPsf, oldFp, 65);
    expect(resolvedNew).not.toBe(oldPsf);
    expect(resolvedNew.residual.residualVectors.mD).toBeCloseTo(
      computeResidualRefraction(cfgNew).residualVectors.mD,
      6
    );
    expect(resolvedNew.modelReliability).toBe('unreliable');
    expect(oldPsf.modelReliability).toBe('reliable');

    // Missing fingerprint also forces fresh generation matching cfgNew
    const resolvedNoFp = resolveMatchingPsf(cfgNew, oldPsf, null, 65);
    expect(resolvedNoFp).not.toBe(oldPsf);
    expect(resolvedNoFp.modelReliability).toBe('unreliable');
  });

  it('keeps 0.00 D calibration preview, application, reliability, and labels consistent with active HOAs and cylinder', () => {
    // 0.00 D spherical defocus with large HOAs MUST NOT hardcode reliable/100% captured energy
    const hoaBase: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      pupilDiameterMm: 7.5,
      autoPupilFromLuminance: false,
      psfModel: 'wave-monochromatic',
      hoa: { ...DEFAULT_HOA, c40: 1.4, c3m1: 1.2 },
    };
    const zeroWithHoa = buildCalibrationPatchModel(hoaBase, 0, 0, 0, 65);
    expect(verifyCalibrationResidualMD(zeroWithHoa.config)).toBeCloseTo(0, 4);
    expect(zeroWithHoa.psf.modelReliability).not.toBe('reliable');

    // 0.00 D spherical defocus with nonzero cylinder MUST actively model cylinder and label it accurately
    const zeroWithCyl = buildCalibrationPatchModel(DEFAULT_OPTICAL_CONFIG, 0, -1.25, 45, 65);
    expect(verifyCalibrationResidualMD(zeroWithCyl.config)).toBeCloseTo(0, 4);
    expect(zeroWithCyl.psf.residual.residualVectors.blurStrengthD).toBeGreaterThan(0.5);

    const lblCyl = formatCalibrationTileLabel(0, 1, -1.25, 45);
    expect(lblCyl).toContain('M_res = 0.00 D');
    expect(lblCyl).toContain('C = -1.25 D × 45°');
    expect(lblCyl.toLowerCase()).not.toContain('unmodified');

    // Pure 0.00 D tile is never mislabelled "Unmodified" while an active personalized filter is used
    const lblZero = formatCalibrationTileLabel(0, 1, 0, 0);
    expect(lblZero).toBe('M_res = 0.00 D');
    expect(lblZero.toLowerCase()).not.toContain('unmodified');

    // Active personalized vs non-personalized calibration algorithm resolution is uniform across all tiles
    expect(resolveCalibrationAlgorithm('csf-perceptual-admm')).toEqual({
      algorithmId: 'csf-perceptual-admm',
      isActiveAlreadyPersonalized: true,
    });
    expect(resolveCalibrationAlgorithm('unmodified')).toEqual({
      algorithmId: 'realtime-fir',
      isActiveAlreadyPersonalized: false,
    });
  });

  it('tracks application-wide physical calibration validity across uncalibrated, calibrated, manual-override, zoomed, and device-changed states', () => {
    const baseEnv = {
      dpr: 2,
      screenW: 1512,
      screenH: 982,
      visualViewportScale: 1,
    };

    const uncal = evaluatePhysicalCalibrationStatus(110, undefined, baseEnv);
    expect(uncal.state).toBe('uncalibrated');
    expect(uncal.isValidPhysicalScale).toBe(false);

    const meta = {
      dpr: 2,
      screenW: 1512,
      screenH: 982,
      calibratedPpi: 127,
      referenceEdgeMm: 85.6,
      calibratedAtIso: '2026-12-09T10:00:00.000Z',
    };

    const valid = evaluatePhysicalCalibrationStatus(127, meta, baseEnv);
    expect(valid.state).toBe('calibrated');
    expect(valid.isValidPhysicalScale).toBe(true);
    expect(valid.shortLabel).toContain('127 PPI');

    const manual = evaluatePhysicalCalibrationStatus(140, meta, baseEnv);
    expect(manual.state).toBe('manual-override');
    expect(manual.isValidPhysicalScale).toBe(false);

    const zoomed = evaluatePhysicalCalibrationStatus(127, meta, {
      ...baseEnv,
      visualViewportScale: 1.25,
    });
    expect(zoomed.state).toBe('zoomed');
    expect(zoomed.isValidPhysicalScale).toBe(false);

    const changedScreen = evaluatePhysicalCalibrationStatus(127, meta, {
      ...baseEnv,
      screenW: 1920,
      screenH: 1080,
    });
    expect(changedScreen.state).toBe('device-changed');
    expect(changedScreen.isValidPhysicalScale).toBe(false);

    const changedDpr = evaluatePhysicalCalibrationStatus(127, meta, {
      ...baseEnv,
      dpr: 1,
    });
    expect(changedDpr.state).toBe('device-changed');
    expect(changedDpr.isValidPhysicalScale).toBe(false);

    // Sanitizer preserves valid calibratedPpi/referenceEdgeMm and clamps/drops malformed values
    const cleanValid = sanitizeStoredProfile({ calibrationMeta: meta });
    expect(cleanValid.calibrationMeta?.calibratedPpi).toBe(127);
    expect(cleanValid.calibrationMeta?.referenceEdgeMm).toBe(85.6);

    const cleanDirty = sanitizeStoredProfile({
      calibrationMeta: {
        dpr: 2,
        screenW: 1440,
        screenH: 900,
        calibratedPpi: 9999,
        referenceEdgeMm: -10,
      },
    });
    expect(cleanDirty.calibrationMeta?.calibratedPpi).toBe(400);
    expect(cleanDirty.calibrationMeta?.referenceEdgeMm).toBeUndefined();

    // Legacy calibrationMeta without calibratedPpi MUST NOT report valid calibrated scale
    const legacyMeta = { dpr: 2, screenW: 1512, screenH: 982 };
    const legacyStatus = evaluatePhysicalCalibrationStatus(180, legacyMeta, baseEnv);
    expect(legacyStatus.state).toBe('legacy-unverified');
    expect(legacyStatus.isValidPhysicalScale).toBe(false);
  });

  it('applies and deterministically matches every clinical preset while unmatching edited or calibrated profiles', () => {
    for (const preset of CLINICAL_PRESETS) {
      const applied = applyClinicalPreset(DEFAULT_OPTICAL_CONFIG, preset.id);
      const matched = matchClinicalPreset(applied);
      expect(matched?.id).toBe(preset.id);

      // Editing sphere breaks preset match so UI never displays stale preset labels
      const editedSphere = {
        ...applied,
        eye: { ...applied.eye, sphereD: applied.eye.sphereD - 0.5 },
      };
      expect(matchClinicalPreset(editedSphere)).toBeNull();

      // Editing viewing distance breaks preset match
      const editedDist = { ...applied, viewingDistanceCm: applied.viewingDistanceCm + 10 };
      expect(matchClinicalPreset(editedDist)).toBeNull();
    }

    // Eye-tuned calibration profile (corneal plane, relaxed) must not match a spectacle preset
    const tuned = buildCalibrationConfigForResidual(DEFAULT_OPTICAL_CONFIG, 1.0, 0, 0);
    expect(matchClinicalPreset(tuned)).toBeNull();

    // Applying a preset onto a heavily customized config MUST NOT leak stale addD, manual
    // accommodation overrides, or custom fellow-eye parameters into the selected preset
    const dirtyBase: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      eye: { sphereD: -1.0, cylinderD: -0.5, axisDeg: 90, addD: 2.25, vertexDistanceMm: 12 },
      otherEye: { sphereD: -4.5, cylinderD: -1.0, axisDeg: 20, addD: 2.0, vertexDistanceMm: 12 },
      useManualAccommodationMax: true,
      manualAccommodationMaxD: 1.25,
      accommodationMode: 'manual',
      manualAccommodationD: 3.0,
      displayPpi: 144,
      polarity: 'negative',
    };
    const cleanApplied = applyClinicalPreset(dirtyBase, 'mild-myopia');
    expect(cleanApplied.eye.addD ?? 0).toBe(0);
    expect(cleanApplied.useManualAccommodationMax).toBe(false);
    expect(cleanApplied.manualAccommodationD).toBe(0);
    expect(cleanApplied.displayPpi).toBe(144);
    expect(cleanApplied.polarity).toBe('negative');
    expect(matchClinicalPreset(cleanApplied)?.id).toBe('mild-myopia');
    expect(computeResidualRefraction(cleanApplied).maxAccommodationD).toBeCloseTo(
      computeResidualRefraction(applyClinicalPreset(DEFAULT_OPTICAL_CONFIG, 'mild-myopia'))
        .maxAccommodationD,
      6
    );

    // Customizing addD, manual accommodation overrides, or fellow eye MUST unmatch the preset
    expect(
      matchClinicalPreset({
        ...cleanApplied,
        eye: { ...cleanApplied.eye, addD: 1.5 },
      })
    ).toBeNull();
    expect(
      matchClinicalPreset({
        ...cleanApplied,
        useManualAccommodationMax: true,
      })
    ).toBeNull();
    expect(
      matchClinicalPreset({
        ...cleanApplied,
        accommodationMode: 'manual',
        manualAccommodationD: 2.0,
      })
    ).toBeNull();
    expect(
      matchClinicalPreset({
        ...cleanApplied,
        otherEye: { ...cleanApplied.otherEye!, sphereD: -5.0 },
      })
    ).toBeNull();
  });

  it('coalesces rapid simulateRetinal calls with latest-wins scheduling and invalidates in-flight calls on cancel', async () => {
    const postedByWorker: Array<Array<{ type: string; requestId: number }>> = [];
    const instances: Array<{
      onmessage: ((ev: { data: unknown }) => void) | null;
      onerror: ((ev: unknown) => void) | null;
      postMessage: (msg: { type: string; requestId: number }) => void;
      terminate: () => void;
    }> = [];

    class MockWorker {
      public onmessage: ((ev: { data: unknown }) => void) | null = null;
      public onerror: ((ev: unknown) => void) | null = null;
      private readonly log: Array<{ type: string; requestId: number }> = [];
      constructor() {
        postedByWorker.push(this.log);
        instances.push(this);
      }
      postMessage(msg: { type: string; requestId: number }) {
        this.log.push({ type: msg.type, requestId: msg.requestId });
      }
      terminate() {
        // noop
      }
    }

    const originalWorker = globalThis.Worker;
    (globalThis as unknown as { Worker: typeof Worker }).Worker =
      MockWorker as unknown as typeof Worker;

    try {
      const client = new ComputeWorkerClient();
      const psf = generatePsf(DEFAULT_OPTICAL_CONFIG, { maxKernelSize: 25 });
      const rgba = new Uint8ClampedArray(16);

      // Fire 3 rapid simulateRetinal requests while #1 is still in flight
      const p1 = client.simulateRetinal({ rgba, width: 2, height: 2, psf });
      const p2 = client.simulateRetinal({ rgba, width: 2, height: 2, psf });
      const p3 = client.simulateRetinal({ rgba, width: 2, height: 2, psf });

      // #2 MUST be immediately superseded without ever being posted to previewWorker
      await expect(p2).rejects.toBeInstanceOf(SupersededRequestError);
      expect(postedByWorker[0].length).toBe(1);
      const req1Id = postedByWorker[0][0].requestId;

      // Finish #1 -> only #3 is flushed next (never #2)
      instances[0].onmessage?.({
        data: { type: 'simulate-retinal-result', requestId: req1Id, rgba: new Uint8ClampedArray(16) },
      });
      await expect(p1).resolves.toMatchObject({ type: 'simulate-retinal-result', requestId: req1Id });
      expect(postedByWorker[0].length).toBe(2);
      const req3Id = postedByWorker[0][1].requestId;

      // Queue #4 while #3 is in flight, then cancelSimulateRetinal() (e.g. user switched back to optical mode)
      const p4 = client.simulateRetinal({ rgba, width: 2, height: 2, psf });
      client.cancelSimulateRetinal();

      await expect(p3).rejects.toBeInstanceOf(SupersededRequestError);
      await expect(p4).rejects.toBeInstanceOf(SupersededRequestError);

      // Late completion of #3 from worker must be silently ignored and NOT flush cancelled #4
      instances[0].onmessage?.({
        data: { type: 'simulate-retinal-result', requestId: req3Id, rgba: new Uint8ClampedArray(16) },
      });
      expect(postedByWorker[0].length).toBe(2);

      client.dispose();
    } finally {
      (globalThis as unknown as { Worker: typeof Worker }).Worker = originalWorker;
    }
  });
});
