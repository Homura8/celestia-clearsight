/**
 * Reproducible Quantitative Benchmark for Celestia ClearSight
 *
 * Evaluates all 9 pre-compensation algorithms & baselines across 5 refractive conditions
 * (Mild Myopia, Moderate Myopia, Presbyopia, Hyperopia, Regular Astigmatism, Combined)
 * under identical linear-light wave-optics polychromatic PSF degradation.
 *
 * Run via: npm run benchmark
 */
import {
  ALGORITHM_CATALOG,
  DEFAULT_ALGORITHM_PARAMS,
  runAlgorithm,
  simulateRetinalImage,
} from '../src/algorithms';
import { evaluateRetinalMetrics } from '../src/metrics/metrics';
import {
  CLINICAL_PRESETS,
  DEFAULT_OPTICAL_CONFIG,
  generatePsf,
  type LinearRgbImage,
  type OpticalConfig,
} from '../src/optics';

function createBenchmarkStimulus(width: number = 128, height: number = 128): LinearRgbImage {
  const n = width * height;
  const r = new Float32Array(n).fill(0.94);
  const g = new Float32Array(n).fill(0.94);
  const b = new Float32Array(n).fill(0.94);

  const fillRect = (x0: number, y0: number, w: number, h: number, rv: number, gv: number, bv: number) => {
    for (let y = Math.max(0, y0); y < Math.min(height, y0 + h); y++) {
      for (let x = Math.max(0, x0); x < Math.min(width, x0 + w); x++) {
        const i = y * width + x;
        r[i] = rv;
        g[i] = gv;
        b[i] = bv;
      }
    }
  };

  // Row 1: Crisp dark optotypes / letter-like strokes (vertical + horizontal + diagonal)
  for (let row = 0; row < 2; row++) {
    const oy = 10 + row * 28;
    const stroke = row === 0 ? 3 : 2;
    const h = row === 0 ? 20 : 14;
    const w = row === 0 ? 14 : 10;
    for (let col = 0; col < 5; col++) {
      const ox = 10 + col * 22;
      // Alternating E, H, F, C, L patterns
      fillRect(ox, oy, stroke, h, 0.02, 0.02, 0.02);
      if (col % 3 !== 1) fillRect(ox, oy, w, stroke, 0.02, 0.02, 0.02);
      if (col === 0 || col === 1 || col === 2) fillRect(ox, oy + Math.floor(h / 2) - 1, w - 2, stroke, 0.02, 0.02, 0.02);
      if (col === 0 || col === 3 || col === 4) fillRect(ox, oy + h - stroke, w, stroke, 0.02, 0.02, 0.02);
      if (col === 1) fillRect(ox + w - stroke, oy, stroke, h, 0.02, 0.02, 0.02);
    }
  }

  // Row 2: Multi-frequency vertical & horizontal resolution bars (tests astigmatism & OTF zeros)
  for (let i = 0; i < 8; i++) {
    fillRect(10 + i * 5, 70, 2, 22, 0.03, 0.03, 0.03);
    fillRect(58, 70 + i * 3, 28, 1, 0.03, 0.03, 0.03);
  }

  // Row 3: Colored UI pill & smooth photographic gradient (tests chromatic halos & ringing)
  fillRect(92, 70, 28, 22, 0.08, 0.32, 0.78);
  fillRect(97, 78, 18, 5, 0.96, 0.96, 0.96);

  for (let y = 98; y < 120; y++) {
    for (let x = 10; x < 118; x++) {
      const t = (x - 10) / 108;
      const i = y * width + x;
      const wave = 0.5 + 0.35 * Math.sin(t * 14 * Math.PI) * t;
      r[i] = Math.max(0.05, Math.min(0.95, 0.25 + 0.65 * t));
      g[i] = Math.max(0.05, Math.min(0.95, wave));
      b[i] = Math.max(0.05, Math.min(0.95, 0.85 - 0.65 * t));
    }
  }

  return { width, height, r, g, b };
}

function main() {
  const stim = createBenchmarkStimulus(128, 128);
  const presets = CLINICAL_PRESETS.filter((p) => p.id !== 'emmetrope-ref');
  const algos = ALGORITHM_CATALOG;

  console.log('=== Celestia ClearSight Reproducible Optical Benchmark (128x128 Linear Light, Wave Polychromatic PSF) ===\n');

  for (const preset of presets) {
    const cfg: OpticalConfig = {
      ...DEFAULT_OPTICAL_CONFIG,
      ...preset.configPatch,
      displayPpi: 110,
      psfModel: 'wave-polychromatic',
    };
    const psf = generatePsf(cfg, { maxKernelSize: 45 });
    const res = psf.residual;

    console.log(`--- ${preset.name} ---`);
    console.log(
      `Residual M=${res.residualVectors.mD.toFixed(2)} D, J0=${res.residualVectors.j0D.toFixed(2)} D, J45=${res.residualVectors.j45D.toFixed(2)} D | ` +
        `Blur=${res.geometricBlurDiameterArcmin.toFixed(1)} arcmin (${res.geometricBlurDiameterPx.toFixed(1)} px) | ` +
        `1st OTF null=${psf.mtf.firstZeroCrossingCpd ? psf.mtf.firstZeroCrossingCpd.toFixed(1) + ' cpd' : 'none'} | ` +
        `Feasibility=${psf.feasibility.regime} (${psf.feasibility.score}/100)`
    );
    console.log(
      'Algorithm         | PSNR(dB) |  SSIM  | CSF-Fid | EdgeRec | Contrast | Ringing | Clip% | Time(ms)'
    );
    console.log(
      '------------------+----------+--------+---------+---------+----------+---------+-------+---------'
    );

    for (const meta of algos) {
      const out = runAlgorithm(
        meta.id,
        stim,
        { psf, luminanceCdM2: cfg.displayLuminanceCdM2 },
        DEFAULT_ALGORITHM_PARAMS
      );
      const retinal = simulateRetinalImage(out.displayed, psf);
      const m = evaluateRetinalMetrics(
        stim,
        retinal,
        psf,
        cfg.displayLuminanceCdM2,
        out.clippedFraction,
        out.computeTimeMs
      );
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
