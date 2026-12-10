/**
 * Reproducible Multi-Stimulus Quantitative Benchmark for Celestia ClearSight
 *
 * Evaluates all 9 pre-compensation algorithms & baselines across 3 diverse stimulus archetypes:
 *   1. High-Contrast Text & Optotype Strokes
 *   2. Multi-Axis Resolution Bars (sensitive to astigmatism & OTF nulls)
 *   3. Continuous-Tone Natural Scene (gradients, color edges, texture — sensitive to ringing/clipping)
 * across 6 refractive profiles under identical Wave-Optics Polychromatic LCA PSF degradation.
 *
 * Run via: npm run benchmark
 *
 * NOTE: these are retinal pixel-fidelity metrics (PSNR/SSIM/CSF-RMSE vs. the sharp source). They do
 * not measure letter legibility; see `npm run study:effectiveness` and
 * docs/COMPENSATION_EFFECTIVENESS.md for the letter-acuity / legibility-reserve evaluation.
 */
import {
  ALGORITHM_CATALOG,
  buildLegibilityEnsemble,
  DEFAULT_ALGORITHM_PARAMS,
  runAlgorithm,
  simulateRetinalImage,
} from '../src/algorithms';
import { evaluateRetinalMetrics, RetinalQualityMetrics } from '../src/metrics/metrics';
import {
  CLINICAL_PRESETS,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  type LinearRgbImage,
  type OpticalConfig,
} from '../src/optics';

function createTextStimulus(width: number = 128, height: number = 128): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n).fill(0.94);
  const g = new Float32Array(n).fill(0.94);
  const b = new Float32Array(n).fill(0.94);

  const fillRect = (x0: number, y0: number, w: number, h: number, val: number) => {
    for (let y = Math.max(0, y0); y < Math.min(height, y0 + h); y++) {
      for (let x = Math.max(0, x0); x < Math.min(width, x0 + w); x++) {
        const i = y * width + x;
        r[i] = val;
        g[i] = val;
        b[i] = val;
      }
    }
  };

  for (let row = 0; row < 4; row++) {
    const oy = 10 + row * 28;
    const stroke = row < 2 ? 3 : 2;
    const h = row < 2 ? 18 : 13;
    const w = row < 2 ? 13 : 9;
    for (let col = 0; col < 5; col++) {
      const ox = 10 + col * 22;
      fillRect(ox, oy, stroke, h, 0.02);
      if (col % 3 !== 1) fillRect(ox, oy, w, stroke, 0.02);
      if (col <= 2) fillRect(ox, oy + Math.floor(h / 2) - 1, w - 2, stroke, 0.02);
      if (col === 0 || col >= 3) fillRect(ox, oy + h - stroke, w, stroke, 0.02);
      if (col === 1) fillRect(ox + w - stroke, oy, stroke, h, 0.02);
    }
  }
  return { width, height, r, g, b };
}

function createMultiAxisBarsStimulus(width: number = 128, height: number = 128): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n).fill(0.94);
  const g = new Float32Array(n).fill(0.94);
  const b = new Float32Array(n).fill(0.94);

  for (let y = 8; y < height - 8; y++) {
    for (let x = 8; x < width - 8; x++) {
      const i = y * width + x;
      let ink = false;
      if (x < 60 && y < 60) {
        // Vertical bars (pitch 6 px)
        ink = ((x - 8) % 6) < 2;
      } else if (x >= 68 && y < 60) {
        // Horizontal bars (pitch 6 px)
        ink = ((y - 8) % 6) < 2;
      } else if (x < 60 && y >= 68) {
        // 45-deg diagonal bars
        ink = ((x + y) % 8) < 3;
      } else if (x >= 68 && y >= 68) {
        // 135-deg diagonal bars
        ink = (((x - y) % 8) + 8) % 8 < 3;
      }
      if (ink) {
        r[i] = 0.03;
        g[i] = 0.03;
        b[i] = 0.03;
      }
    }
  }
  return { width, height, r, g, b };
}

function createContinuousToneStimulus(width: number = 128, height: number = 128): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);

  for (let y = 0; y < height; y++) {
    const ty = y / (height - 1);
    for (let x = 0; x < width; x++) {
      const tx = x / (width - 1);
      const i = y * width + x;
      // Smooth sky/skin-like radial gradient + subtle chirp texture + colored badge
      const dx = tx - 0.55;
      const dy = ty - 0.5;
      const dist = Math.hypot(dx, dy);
      if (dist < 0.24) {
        const shade = Math.max(0.08, 1 - dist / 0.28);
        r[i] = Math.min(0.95, 0.85 * shade + 0.08);
        g[i] = Math.min(0.95, 0.55 * shade + 0.06);
        b[i] = Math.min(0.95, 0.38 * shade + 0.05);
      } else if (x >= 12 && x <= 44 && y >= 18 && y <= 50) {
        r[i] = 0.08;
        g[i] = 0.34;
        b[i] = 0.78;
      } else {
        const chirp = 0.12 * Math.sin(tx * tx * 28 * Math.PI) * Math.cos(ty * 10 * Math.PI);
        r[i] = Math.max(0.04, Math.min(0.96, 0.25 + 0.55 * tx + chirp));
        g[i] = Math.max(0.04, Math.min(0.96, 0.32 + 0.45 * (1 - ty) + chirp));
        b[i] = Math.max(0.04, Math.min(0.96, 0.72 - 0.45 * tx + chirp));
      }
    }
  }
  return { width, height, r, g, b };
}

function averageMetrics(list: RetinalQualityMetrics[]): RetinalQualityMetrics {
  const k = list.length;
  const avg = (fn: (m: RetinalQualityMetrics) => number) =>
    list.reduce((acc, m) => acc + fn(m), 0) / k;
  return {
    psnrDb: avg((m) => m.psnrDb),
    ssim: avg((m) => m.ssim),
    csfWeightedError: avg((m) => m.csfWeightedError),
    csfFidelityScore: avg((m) => m.csfFidelityScore),
    edgeSharpnessRatio: avg((m) => m.edgeSharpnessRatio),
    contrastRetentionRatio: avg((m) => m.contrastRetentionRatio),
    ringingOvershootIndex: avg((m) => m.ringingOvershootIndex),
    clippedDisplayedFraction: avg((m) => m.clippedDisplayedFraction),
    computeTimeMs: avg((m) => m.computeTimeMs),
  };
}

function main() {
  const stimuli = [
    { name: 'Text&Digits', img: createTextStimulus(128, 128) },
    { name: 'MultiAxisBars', img: createMultiAxisBarsStimulus(128, 128) },
    { name: 'ContinuousTone', img: createContinuousToneStimulus(128, 128) },
  ];

  const presets = CLINICAL_PRESETS.filter((p) => p.id !== 'emmetrope-ref');
  const algos = ALGORITHM_CATALOG;

  console.log(
    '=== Celestia ClearSight Multi-Stimulus Optical Benchmark (Mean across 3 Archetypes: Text, Multi-Axis Bars, Continuous Tone | 128x128 Linear Light) ===\n'
  );

  for (const preset of presets) {
    const cfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      ...preset.configPatch,
      displayPpi: 110,
      psfModel: 'wave-polychromatic',
    };
    const psf = generatePsf(cfg, { maxKernelSize: 65 });
    const psfEnsemble = buildLegibilityEnsemble(cfg, 65, psf);
    const res = psf.residual;

    console.log(`--- ${preset.name} ---`);
    console.log(
      `Residual M=${res.residualVectors.mD.toFixed(2)} D, J0=${res.residualVectors.j0D.toFixed(2)} D, J45=${res.residualVectors.j45D.toFixed(2)} D | ` +
        `Blur=${res.geometricBlurDiameterArcmin.toFixed(1)}' (${res.geometricBlurDiameterPx.toFixed(1)} px) | ` +
        `PSF Energy=${(psf.capturedEnergyFraction * 100).toFixed(1)}% (${psf.modelReliability}) | ` +
        `1st OTF Null=${psf.mtf.firstNearNullCpd ? psf.mtf.firstNearNullCpd.toFixed(1) + ' cpd' : 'none'}`
    );
    if (psf.modelReliability !== 'reliable') {
      console.log(
        `  [MODEL ${psf.modelReliability.toUpperCase()} — ${
          psf.modelReliability === 'unreliable'
            ? 'EXCLUDED FROM VALID RANKING: '
            : 'CAUTION: '
        }${psf.reliabilityNotes.join(' ')}]`
      );
    }
    console.log(
      'Algorithm         | PSNR(dB) |  SSIM  | CSF-Fid | EdgeRec | Contrast | Ringing | Clip% | Time(ms)'
    );
    console.log(
      '------------------+----------+--------+---------+---------+----------+---------+-------+---------'
    );

    for (const meta of algos) {
      const perStim: RetinalQualityMetrics[] = [];
      for (const s of stimuli) {
        const out = runAlgorithm(
          meta.id,
          s.img,
          { psf, psfEnsemble, luminanceCdM2: cfg.displayLuminanceCdM2 },
          DEFAULT_ALGORITHM_PARAMS
        );
        const retinal = simulateRetinalImage(out.displayed, psf);
        perStim.push(
          evaluateRetinalMetrics(
            s.img,
            retinal,
            psf,
            cfg.displayLuminanceCdM2,
            out.clippedFraction,
            out.computeTimeMs
          )
        );
      }
      const m = averageMetrics(perStim);
      console.log(
        `${meta.shortName.padEnd(17)} | ${m.psnrDb.toFixed(2).padStart(8)} | ${m.ssim.toFixed(4).padStart(6)} | ` +
          `${m.csfFidelityScore.toFixed(4).padStart(7)} | ${(m.edgeSharpnessRatio * 100).toFixed(1).padStart(6)}% | ` +
          `${(m.contrastRetentionRatio * 100).toFixed(1).padStart(7)}% | ${(m.ringingOvershootIndex * 100).toFixed(2).padStart(6)}% | ` +
          `${(m.clippedDisplayedFraction * 100).toFixed(1).padStart(4)}% | ${m.computeTimeMs.toFixed(1).padStart(8)}`
      );
    }
    console.log('');
  }
}

main();
