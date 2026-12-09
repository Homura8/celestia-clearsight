import React, { useEffect, useRef, useState } from 'react';
import {
  DEFAULT_ALGORITHM_PARAMS,
  runRealtimeFirPrecompensation,
} from '../../algorithms';
import {
  buildCalibrationConfigForResidual,
  computePixelsPerDegree,
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  rgbaToLinearRgb,
  verifyCalibrationResidualMD,
} from '../../optics';
import { CheckCircle2, Crosshair, Ruler, SlidersHorizontal } from 'lucide-react';

interface CalibrationWorkspaceProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
}

const CARD_WIDTH_MM = 85.6; // ISO/IEC 7810 ID-1 standard credit/ID card width
const SWEEP_W = 220;
const SWEEP_H = 92;

export const CalibrationWorkspace: React.FC<CalibrationWorkspaceProps> = ({
  config,
  onChangeConfig,
}) => {
  const [cardWidthPx, setCardWidthPx] = useState<number>(() =>
    Math.round((config.displayPpi * CARD_WIDTH_MM) / 25.4)
  );
  const [selectedClockDeg, setSelectedClockDeg] = useState<number | null>(null);
  // Explicit user-selected experimental test cylinder (never invented silently on spoke click!)
  const [testCylinderD, setTestCylinderD] = useState<number>(0);
  const [duochromeChoice, setDuochromeChoice] = useState<'red' | 'green' | 'equal' | null>(null);
  const [selectedSweepD, setSelectedSweepD] = useState<number | null>(null);
  const [appliedBanner, setAppliedBanner] = useState<string | null>(null);

  const sweepCanvasRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const candidateDiopters = [0.0, 0.5, 1.0, 1.5, 2.0];

  const derivedPpi = Math.max(72, Math.min(320, Math.round((cardWidthPx * 25.4) / CARD_WIDTH_MM)));
  const derivedPpd = computePixelsPerDegree(derivedPpi, config.viewingDistanceCm);

  const applyPpi = () => {
    onChangeConfig({ ...config, displayPpi: derivedPpi });
    setAppliedBanner(
      `Saved calibrated display density: ${derivedPpi} CSS PPI (${derivedPpd.toFixed(1)} px/deg at ${config.viewingDistanceCm} cm).`
    );
  };

  // Sign convention for ResidualRefractiveState:
  // +M_res = myopic excess converging power (red sharper on duochrome)
  // -M_res = hyperopic / presbyopic insufficient converging power (green sharper on duochrome)
  const residualSign = duochromeChoice === 'green' ? -1 : 1;
  const activeTestCyl = selectedClockDeg !== null ? testCylinderD : 0;
  const activeAxis = selectedClockDeg ?? 0;

  // Render live 5-patch perceptual pre-compensation sweep at exact 1:1 CSS pixels
  useEffect(() => {
    const baseCanvas = document.createElement('canvas');
    baseCanvas.width = SWEEP_W;
    baseCanvas.height = SWEEP_H;
    const ctx = baseCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    const isDark = config.polarity === 'negative';
    ctx.fillStyle = isDark ? '#10141b' : '#f8fafc';
    ctx.fillRect(0, 0, SWEEP_W, SWEEP_H);
    ctx.fillStyle = isDark ? '#f3f6fb' : '#0f172a';
    ctx.textBaseline = 'top';
    ctx.font = '600 13px system-ui, sans-serif';
    ctx.fillText('Readability Check 08:45', 12, 12);
    ctx.font = '400 11px system-ui, sans-serif';
    ctx.fillText('Dose: 12.5 mg • Ref #3869', 12, 34);
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillText('N C K Z O   6/9 ≠ 8/9', 12, 56);

    const srcRgba = ctx.getImageData(0, 0, SWEEP_W, SWEEP_H).data;
    const linearSrc = rgbaToLinearRgb(srcRgba, SWEEP_W, SWEEP_H);

    candidateDiopters.forEach((magD, idx) => {
      const targetCanvas = sweepCanvasRefs.current[idx];
      if (!targetCanvas) return;
      targetCanvas.width = SWEEP_W;
      targetCanvas.height = SWEEP_H;
      const tctx = targetCanvas.getContext('2d');
      if (!tctx) return;

      if (magD === 0 && activeTestCyl === 0) {
        tctx.drawImage(baseCanvas, 0, 0);
        return;
      }

      // Build exact corneal/relaxed OpticalConfig whose verified residual M_res == residualSign * magD
      const targetResidualMD = residualSign * magD;
      const testCfg = buildCalibrationConfigForResidual(
        { ...config, psfModel: 'wave-polychromatic' },
        targetResidualMD,
        activeTestCyl,
        activeAxis
      );
      const psf = generatePsf(testCfg, { maxKernelSize: 35 });
      const res = runRealtimeFirPrecompensation(
        linearSrc,
        psf,
        { ...DEFAULT_ALGORITHM_PARAMS, strength: 0.85 },
        config.displayLuminanceCdM2
      );
      const outRgba = linearRgbToRgba(res.displayed);
      tctx.putImageData(new ImageData(new Uint8ClampedArray(outRgba), SWEEP_W, SWEEP_H), 0, 0);
    });
  }, [config, residualSign, activeTestCyl, activeAxis]);

  const applySelfCalibration = (magD: number) => {
    setSelectedSweepD(magD);
    const targetResidualMD = residualSign * magD;
    // Apply the EXACT same corneal/relaxed optical state that rendered the chosen sweep patch
    // so vertex-distance and age-accommodation assumptions do not silently alter the chosen blur!
    const nextConfig = buildCalibrationConfigForResidual(
      config,
      targetResidualMD,
      activeTestCyl,
      activeAxis
    );
    const verifiedM = verifyCalibrationResidualMD(nextConfig);
    onChangeConfig(nextConfig);
    setAppliedBanner(
      `Applied experimental perceptual filter state: M_res = ${verifiedM >= 0 ? '+' : ''}${verifiedM.toFixed(2)} D` +
        (activeTestCyl !== 0 ? `, C = ${activeTestCyl.toFixed(2)} D × ${activeAxis}°` : '') +
        ` at ${config.viewingDistanceCm} cm (corneal plane, relaxed model — experimental filter tuning only, NOT a clinical glasses prescription).`
    );
  };

  return (
    <div className="workspace">
      <div className="callout-warn">
        <strong>Experimental Perceptual Calibration Only:</strong> These tools calibrate display
        angular scale and let you tune an experimental residual-defocus filter for your current
        viewing distance. They do <strong>not</strong> measure a clinical refraction or replace an
        optometrist&apos;s eye examination.
      </div>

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
              <Ruler size={16} /> 1. Physical Screen Density Calibration (CSS PPI &amp; PPD)
            </h3>
            <p className="sub-caption">
              Hold a standard credit/ID card (85.60 mm wide, ISO/IEC 7810 ID-1) directly against
              the outline below and adjust the slider until the edges match physically. Accurate
              CSS-pixel density is required for 1:1 calibrated PSF blur and angular logMAR sizing.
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
              <span className="mono">{cardWidthPx} CSS px</span>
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

      {/* Section 2: Perceptual Orientation & Focus Direction Cues */}
      <div className="diag-grid">
        {/* Step A: Astigmatism Clock Dial */}
        <section className="card">
          <div className="card-header">
            <div>
              <h3>
                <Crosshair size={16} /> 2A. Orientation Preference Cue (Clock-Dial)
              </h3>
              <p className="sub-caption">
                Viewing without glasses (one eye at a time), click any line pair that looks
                noticeably darker or sharper. Selecting a spoke sets only the candidate orientation
                axis—choose a test cylinder strength explicitly below if desired.
              </p>
            </div>
          </div>

          <div className="clock-dial-wrap">
            <svg viewBox="-120 -120 240 240" className="clock-svg" role="img" aria-label="Astigmatism clock dial">
              <circle cx={0} cy={0} r={104} fill="none" stroke="var(--border)" strokeWidth={1.5} />
              {Array.from({ length: 12 }, (_, idx) => {
                const deg = idx * 15;
                const rad = (deg * Math.PI) / 180;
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
                onClick={() => {
                  setSelectedClockDeg(null);
                  setTestCylinderD(0);
                }}
              >
                All Lines Equal (Spherical / 0.00 D Cyl)
              </button>
              {selectedClockDeg !== null && (
                <label className="control-row" style={{ width: '100%', maxWidth: 280 }}>
                  <div className="control-label">
                    <span>Experimental Test Cylinder (Axis {selectedClockDeg}°)</span>
                    <span className="mono">{testCylinderD.toFixed(2)} D</span>
                  </div>
                  <input
                    type="range"
                    min={-2.0}
                    max={0}
                    step={0.25}
                    value={testCylinderD}
                    onChange={(e) => setTestCylinderD(parseFloat(e.target.value))}
                  />
                  <span className="sub-caption">
                    Keep at 0.00 D unless you want to test directional compensation along{' '}
                    {(selectedClockDeg + 90) % 180}°.
                  </span>
                </label>
              )}
            </div>
          </div>
        </section>

        {/* Step B: Duochrome Red-Green Check */}
        <section className="card">
          <div className="card-header">
            <div>
              <h3>
                <SlidersHorizontal size={16} /> 2B. Duochrome (Red–Green) Focus Direction Cue
              </h3>
              <p className="sub-caption">
                Due to ocular longitudinal chromatic aberration (Thibos 1992), red light focuses
                behind green/blue. Which background makes the letters look crisper at{' '}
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
              <span className="duochrome-sub">Red sharper → Myopic (+M_res)</span>
            </button>
            <button
              type="button"
              className={`duochrome-half duochrome-green ${duochromeChoice === 'green' ? 'selected' : ''}`}
              onClick={() => setDuochromeChoice('green')}
            >
              <span className="duochrome-letters">O 5 N 9</span>
              <span className="duochrome-sub">Green sharper → Hyperopic/Presbyopic (−M_res)</span>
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
              Display subpixel spectra vary across monitors and phones; treat this only as an
              approximate directional sign cue.
            </span>
          </div>
        </section>
      </div>

      {/* Section 3: Live Perceptual Residual-Defocus Sweep (Strict 1:1 CSS Pixels) */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>3. Direct Uncorrected Residual-Defocus Sweep (1:1 Calibrated Scale)</h3>
            <p className="sub-caption">
              Each tile is pre-compensated for the exact stated residual defocus at{' '}
              <strong>{config.viewingDistanceCm} cm</strong> and rendered at strict 1:1 CSS pixels (
              {SWEEP_W}×{SWEEP_H} px, zero CSS stretching). Clicking a tile applies that exact
              residual filter state.
            </p>
          </div>
        </div>

        <div className="sweep-grid-physical">
          {candidateDiopters.map((d, idx) => {
            const signed = residualSign * d;
            return (
              <button
                key={d}
                type="button"
                className={`sweep-card-physical ${selectedSweepD === d ? 'selected' : ''}`}
                onClick={() => applySelfCalibration(d)}
              >
                <div className="sweep-card-head">
                  <strong>
                    {d === 0
                      ? 'Unmodified (0.00 D)'
                      : `M_res = ${signed >= 0 ? '+' : ''}${signed.toFixed(2)} D`}
                  </strong>
                  {selectedSweepD === d && <span className="badge badge-ok">Applied</span>}
                </div>
                <canvas
                  ref={(el) => {
                    sweepCanvasRefs.current[idx] = el;
                  }}
                  style={{ width: `${SWEEP_W}px`, height: `${SWEEP_H}px` }}
                />
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
};
