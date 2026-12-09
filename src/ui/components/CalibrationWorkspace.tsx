import React, { useEffect, useRef, useState } from 'react';
import {
  DEFAULT_ALGORITHM_PARAMS,
  runRealtimeFirPrecompensation,
} from '../../algorithms';
import {
  computePixelsPerDegree,
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  rgbaToLinearRgb,
} from '../../optics';
import { CheckCircle2, Crosshair, Ruler, SlidersHorizontal } from 'lucide-react';

interface CalibrationWorkspaceProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
}

const CARD_WIDTH_MM = 85.6; // ISO/IEC 7810 ID-1 standard credit/ID card width

export const CalibrationWorkspace: React.FC<CalibrationWorkspaceProps> = ({
  config,
  onChangeConfig,
}) => {
  // Credit card width in CSS pixels -> exact CSS PPI = cardPx / (85.6 / 25.4)
  const [cardWidthPx, setCardWidthPx] = useState<number>(() =>
    Math.round((config.displayPpi * CARD_WIDTH_MM) / 25.4)
  );
  const [selectedClockDeg, setSelectedClockDeg] = useState<number | null>(null);
  const [duochromeChoice, setDuochromeChoice] = useState<'red' | 'green' | 'equal' | null>(null);
  const [selectedSweepD, setSelectedSweepD] = useState<number | null>(null);
  const [appliedBanner, setAppliedBanner] = useState<string | null>(null);

  const sweepCanvasRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const candidateDiopters = [0.0, 0.5, 1.0, 1.5, 2.0];

  const derivedPpi = Math.max(72, Math.min(280, Math.round((cardWidthPx * 25.4) / CARD_WIDTH_MM)));
  const derivedPpd = computePixelsPerDegree(derivedPpi, config.viewingDistanceCm);

  const applyPpi = () => {
    onChangeConfig({ ...config, displayPpi: derivedPpi });
    setAppliedBanner(`Saved calibrated screen density: ${derivedPpi} PPI (${derivedPpd.toFixed(1)} px/deg at ${config.viewingDistanceCm} cm).`);
  };

  // Render live 5-patch perceptual pre-compensation sweep for direct uncorrected viewing
  useEffect(() => {
    const w = 220;
    const h = 92;
    const baseCanvas = document.createElement('canvas');
    baseCanvas.width = w;
    baseCanvas.height = h;
    const ctx = baseCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const isDark = config.polarity === 'negative';
    ctx.fillStyle = isDark ? '#10141b' : '#f8fafc';
    ctx.fillRect(0, 0, w, h);
    ctx.fillStyle = isDark ? '#f3f6fb' : '#0f172a';
    ctx.textBaseline = 'top';
    ctx.font = '600 13px system-ui, sans-serif';
    ctx.fillText('Readability Check 08:45', 12, 12);
    ctx.font = '400 11px system-ui, sans-serif';
    ctx.fillText('Dose: 12.5 mg • Ref #3869', 12, 34);
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillText('N C K Z O   6/9 ≠ 8/9', 12, 56);

    const srcRgba = ctx.getImageData(0, 0, w, h).data;
    const linearSrc = rgbaToLinearRgb(srcRgba, w, h);

    // Direction: red sharper => myopic (excess power, negative spectacle S);
    // green sharper => hyperopic/presbyopic (insufficient power, positive defocus demand)
    const sign = duochromeChoice === 'green' ? 1 : -1;
    const estCyl = selectedClockDeg !== null ? -1.0 : 0;
    const estAxis = selectedClockDeg ?? 0;

    candidateDiopters.forEach((magD, idx) => {
      const targetCanvas = sweepCanvasRefs.current[idx];
      if (!targetCanvas) return;
      targetCanvas.width = w;
      targetCanvas.height = h;
      const tctx = targetCanvas.getContext('2d');
      if (!tctx) return;

      if (magD === 0 && estCyl === 0) {
        tctx.drawImage(baseCanvas, 0, 0);
        return;
      }

      // Build a synthetic OpticalConfig whose residual defocus equals magD (with sign)
      const demandD = 100 / Math.max(15, config.viewingDistanceCm);
      const syntheticSphere = sign < 0 ? -(demandD + magD) : Math.max(0, magD);
      const testCfg: OpticalConfig = {
        ...config,
        eye: {
          sphereD: syntheticSphere,
          cylinderD: estCyl,
          axisDeg: estAxis,
          vertexDistanceMm: 0,
        },
        accommodationMode: 'relaxed',
        psfModel: 'wave-polychromatic',
      };
      const psf = generatePsf(testCfg, { maxKernelSize: 27 });
      const res = runRealtimeFirPrecompensation(
        linearSrc,
        psf,
        { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85 },
        config.displayLuminanceCdM2
      );
      const outRgba = linearRgbToRgba(res.displayed);
      tctx.putImageData(new ImageData(new Uint8ClampedArray(outRgba), w, h), 0, 0);
    });
  }, [config, duochromeChoice, selectedClockDeg]);

  const applySelfCalibration = (magD: number) => {
    setSelectedSweepD(magD);
    const demandD = 100 / Math.max(15, config.viewingDistanceCm);
    const isHyperOrPresby = duochromeChoice === 'green';
    const estCyl = selectedClockDeg !== null ? -1.0 : 0;
    const estAxis = selectedClockDeg ?? 0;

    if (isHyperOrPresby) {
      // Configure presbyopic/hyperopic profile matching selected residual defocus
      onChangeConfig({
        ...config,
        eye: {
          sphereD: Number(magD.toFixed(2)),
          cylinderD: estCyl,
          axisDeg: estAxis,
          vertexDistanceMm: 12,
        },
        accommodationMode: 'comfortable',
      });
      setAppliedBanner(
        `Applied perceptual calibration: ~${magD.toFixed(2)} D hyperopic/near defocus` +
          (estCyl !== 0 ? ` + ${estCyl.toFixed(2)} D × ${estAxis}°` : '') +
          '. Fine-tune in the Optical Lab.'
      );
    } else {
      const approxSpectacleSphere = Number((-(demandD + magD)).toFixed(2));
      onChangeConfig({
        ...config,
        eye: {
          sphereD: approxSpectacleSphere,
          cylinderD: estCyl,
          axisDeg: estAxis,
          vertexDistanceMm: 12,
        },
        accommodationMode: 'optimal',
      });
      setAppliedBanner(
        `Applied perceptual calibration: ~${magD.toFixed(2)} D residual myopic defocus (approx. ${approxSpectacleSphere.toFixed(2)} D at ${config.viewingDistanceCm} cm)` +
          (estCyl !== 0 ? ` + ${estCyl.toFixed(2)} D × ${estAxis}°` : '') +
          '.'
      );
    }
  };

  return (
    <div className="workspace">
      {appliedBanner && (
        <div className="callout-ok">
          <CheckCircle2 size={16} />
          <span>{appliedBanner}</span>
        </div>
      )}

      {/* Section 1: Physical Screen Calibration */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>
              <Ruler size={16} /> 1. Physical Screen Density Calibration (PPI & PPD)
            </h3>
            <p className="sub-caption">
              Hold a standard credit/ID card (85.60 mm wide, ISO/IEC 7810 ID-1) directly against
              the outline below and adjust the slider until the edges match physically. Accurate
              calibration is required for true angular PSF blur and logMAR acuity sizing.
            </p>
          </div>
          <button type="button" className="btn-primary" onClick={applyPpi}>
            Apply {derivedPpi} PPI
          </button>
        </div>

        <div className="cal-card-stage">
          <div
            className="credit-card-box"
            style={{
              width: `${cardWidthPx}px`,
              height: `${Math.round(cardWidthPx * (53.98 / 85.6))}px`,
            }}
          >
            <div className="card-chip" />
            <div className="card-meta">
              <strong>ISO/IEC 7810 ID-1 Reference</strong>
              <span className="mono">85.60 mm × 53.98 mm</span>
              <span className="mono">
                {cardWidthPx} CSS px → {derivedPpi} PPI • {derivedPpd.toFixed(1)} px/deg @{' '}
                {config.viewingDistanceCm} cm
              </span>
            </div>
          </div>

          <label className="control-row cal-slider">
            <div className="control-label">
              <span>Adjust Card Width to Match Physical Card</span>
              <span className="mono">{cardWidthPx} px</span>
            </div>
            <input
              type="range"
              min={220}
              max={640}
              step={1}
              value={cardWidthPx}
              onChange={(e) => setCardWidthPx(parseInt(e.target.value, 10))}
            />
          </label>
        </div>
      </section>

      {/* Section 2: Perceptual Self-Calibration Wizard */}
      <div className="diag-grid">
        {/* Step A: Astigmatism Clock Dial */}
        <section className="card">
          <div className="card-header">
            <div>
              <h3>
                <Crosshair size={16} /> 2A. Astigmatism Clock-Dial Screening
              </h3>
              <p className="sub-caption">
                Viewing without glasses (one eye at a time), click any line pair that looks
                noticeably darker or sharper than the others. This is an experimental screening aid,
                not a clinical refraction.
              </p>
            </div>
          </div>

          <div className="clock-dial-wrap">
            <svg viewBox="-120 -120 240 240" className="clock-svg" role="img" aria-label="Astigmatism clock dial">
              <circle cx={0} cy={0} r={104} fill="none" stroke="var(--border)" strokeWidth={1.5} />
              {Array.from({ length: 12 }, (_, idx) => {
                const deg = idx * 15;
                const rad = (deg * Math.PI) / 180;
                // Screen math: 0 deg = horizontal right, 90 deg = vertical up
                const x1 = Math.cos(rad) * 26;
                const y1 = -Math.sin(rad) * 26;
                const x2 = Math.cos(rad) * 94;
                const y2 = -Math.sin(rad) * 94;
                const active = selectedClockDeg === deg;
                return (
                  <g
                    key={deg}
                    className={active ? 'clock-spoke active' : 'clock-spoke'}
                    onClick={() => setSelectedClockDeg(deg)}
                  >
                    <line x1={-x2} y1={-y2} x2={-x1} y2={-y1} strokeWidth={active ? 4.5 : 2.6} />
                    <line x1={x1} y1={y1} x2={x2} y2={y2} strokeWidth={active ? 4.5 : 2.6} />
                    <text
                      x={Math.cos(rad) * 109}
                      y={-Math.sin(rad) * 109 + 3}
                      textAnchor="middle"
                      className="clock-label"
                    >
                      {deg}°
                    </text>
                  </g>
                );
              })}
              <circle cx={0} cy={0} r={6} fill="var(--accent)" />
            </svg>

            <div className="clock-actions">
              <button
                type="button"
                className={selectedClockDeg === null ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
                onClick={() => setSelectedClockDeg(null)}
              >
                All Lines Equal (No Axis Bias)
              </button>
              <span className="sub-caption">
                {selectedClockDeg !== null
                  ? `Selected sharpest spoke: ${selectedClockDeg}° (suggests orthogonal blur near ${(selectedClockDeg + 90) % 180}°)`
                  : 'Spherical / uniform defocus selected.'}
              </span>
            </div>
          </div>
        </section>

        {/* Step B: Duochrome Red-Green Check */}
        <section className="card">
          <div className="card-header">
            <div>
              <h3>
                <SlidersHorizontal size={16} /> 2B. Duochrome (Red–Green) Focus Direction
              </h3>
              <p className="sub-caption">
                Because of the human eye&apos;s longitudinal chromatic aberration (Thibos 1992), red
                light focuses slightly behind green/blue. Which side looks crisper at{' '}
                <strong>{config.viewingDistanceCm} cm</strong> without glasses?
              </p>
            </div>
          </div>

          <div className="duochrome-box">
            <button
              type="button"
              className={`duochrome-half duochrome-red ${duochromeChoice === 'red' ? 'selected' : ''}`}
              onClick={() => setDuochromeChoice('red')}
            >
              <span className="duochrome-letters">E 8 H 3</span>
              <span className="duochrome-sub">Red side sharper → Myopic / over-focused</span>
            </button>
            <button
              type="button"
              className={`duochrome-half duochrome-green ${duochromeChoice === 'green' ? 'selected' : ''}`}
              onClick={() => setDuochromeChoice('green')}
            >
              <span className="duochrome-letters">O 5 N 9</span>
              <span className="duochrome-sub">Green side sharper → Hyperopic / Presbyopic</span>
            </button>
          </div>
          <div className="duochrome-footer">
            <button
              type="button"
              className={duochromeChoice === 'equal' ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
              onClick={() => setDuochromeChoice('equal')}
            >
              Both Sides Equally Sharp / Blurry
            </button>
            <span className="sub-caption">
              Note: Consumer displays vary in spectral bandwidth; use this only as an approximate directional cue.
            </span>
          </div>
        </section>
      </div>

      {/* Section 3: Live Perceptual Diopter Sweep */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>3. Direct Uncorrected Visual Sweep (Choose What Reads Sharpest)</h3>
            <p className="sub-caption">
              Remove your glasses, sit at <strong>{config.viewingDistanceCm} cm</strong>, and click
              the card below that genuinely looks clearest and most comfortable to read.
            </p>
          </div>
        </div>

        <div className="sweep-grid">
          {candidateDiopters.map((d, idx) => (
            <button
              key={d}
              type="button"
              className={`sweep-card ${selectedSweepD === d ? 'selected' : ''}`}
              onClick={() => applySelfCalibration(d)}
            >
              <div className="sweep-card-head">
                <strong>{d === 0 ? 'Unmodified (0.00 D)' : `~${d.toFixed(2)} D Pre-Comp`}</strong>
                {selectedSweepD === d && <span className="badge badge-ok">Selected</span>}
              </div>
              <canvas
                ref={(el) => {
                  sweepCanvasRefs.current[idx] = el;
                }}
              />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
