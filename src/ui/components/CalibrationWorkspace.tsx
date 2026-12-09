import React, { useEffect, useRef, useState } from 'react';
import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  runAlgorithm,
} from '../../algorithms';
import {
  buildCalibrationConfigForResidual,
  computePixelsPerDegree,
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  OpticalModelReliability,
  rgbaToLinearRgb,
  verifyCalibrationResidualMD,
} from '../../optics';
import { CalibrationDeviceMeta } from '../../optics/profileValidation';
import { AlertTriangle, CheckCircle2, Crosshair, Ruler, SlidersHorizontal } from 'lucide-react';

interface CalibrationWorkspaceProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
  algorithmId: AlgorithmId;
  onChangeAlgorithm: (id: AlgorithmId) => void;
  algoParams: AlgorithmParams;
  calibrationMeta?: CalibrationDeviceMeta;
  onSaveCalibrationMeta: (meta: CalibrationDeviceMeta) => void;
}

const CARD_LONG_MM = 85.6; // ISO/IEC 7810 ID-1 standard credit/ID card long edge
const CARD_SHORT_MM = 53.98; // ISO/IEC 7810 ID-1 standard credit/ID card short edge (fits narrow phones)
const SWEEP_W = 220;
const SWEEP_H = 92;
const MIN_PPI = 60;
const MAX_PPI = 320;

interface PatchDiagnostics {
  reliability: OpticalModelReliability;
  capturedPct: number;
  nyquistSafe: boolean;
}

export const CalibrationWorkspace: React.FC<CalibrationWorkspaceProps> = ({
  config,
  onChangeConfig,
  algorithmId,
  onChangeAlgorithm,
  algoParams,
  calibrationMeta,
  onSaveCalibrationMeta,
}) => {
  const [viewportWidth, setViewportWidth] = useState<number>(() =>
    typeof window !== 'undefined' ? window.innerWidth : 1024
  );
  const [browserZoomScale, setBrowserZoomScale] = useState<number>(() =>
    typeof window !== 'undefined' && window.visualViewport ? window.visualViewport.scale : 1
  );
  const [cardEdgeMode, setCardEdgeMode] = useState<'long' | 'short'>(() =>
    typeof window !== 'undefined' && window.innerWidth < 480 ? 'short' : 'long'
  );

  const refMm = cardEdgeMode === 'long' ? CARD_LONG_MM : CARD_SHORT_MM;
  const minBarPx = Math.round((MIN_PPI * refMm) / 25.4);
  const maxBarPx = Math.round((MAX_PPI * refMm) / 25.4);

  const [barWidthPx, setBarWidthPx] = useState<number>(() =>
    Math.max(minBarPx, Math.min(maxBarPx, Math.round((config.displayPpi * refMm) / 25.4)))
  );

  // Keep barWidthPx synchronized when switching between 85.60 mm and 53.98 mm edge modes
  const handleSwitchEdgeMode = (nextMode: 'long' | 'short') => {
    const curPpi = Math.max(MIN_PPI, Math.min(MAX_PPI, Math.round((barWidthPx * 25.4) / refMm)));
    const nextMm = nextMode === 'long' ? CARD_LONG_MM : CARD_SHORT_MM;
    const nextMin = Math.round((MIN_PPI * nextMm) / 25.4);
    const nextMax = Math.round((MAX_PPI * nextMm) / 25.4);
    setCardEdgeMode(nextMode);
    setBarWidthPx(Math.max(nextMin, Math.min(nextMax, Math.round((curPpi * nextMm) / 25.4))));
  };

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onResize = () => {
      setViewportWidth(window.innerWidth);
      if (window.visualViewport) setBrowserZoomScale(window.visualViewport.scale);
    };
    window.addEventListener('resize', onResize);
    window.visualViewport?.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.visualViewport?.removeEventListener('resize', onResize);
    };
  }, []);

  const [selectedClockDeg, setSelectedClockDeg] = useState<number | null>(null);
  // Explicit user-selected experimental test cylinder (never invented silently on spoke click!)
  const [testCylinderD, setTestCylinderD] = useState<number>(0);
  const [duochromeChoice, setDuochromeChoice] = useState<'red' | 'green' | 'equal' | null>(null);
  const [selectedSweepD, setSelectedSweepD] = useState<number | null>(null);
  const [appliedBanner, setAppliedBanner] = useState<string | null>(null);
  const [patchDiags, setPatchDiags] = useState<Record<number, PatchDiagnostics>>({});

  const sweepCanvasRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const candidateDiopters = [0.0, 0.5, 1.0, 1.5, 2.0];

  const derivedPpi = Math.max(MIN_PPI, Math.min(MAX_PPI, Math.round((barWidthPx * 25.4) / refMm)));
  const derivedPpd = computePixelsPerDegree(derivedPpi, config.viewingDistanceCm);

  const cardExceedsViewport = barWidthPx > viewportWidth - 48;
  const zoomWarning = Math.abs(browserZoomScale - 1) > 0.02;
  const deviceChangedWarning =
    calibrationMeta !== undefined &&
    typeof window !== 'undefined' &&
    (Math.abs(calibrationMeta.dpr - (window.devicePixelRatio || 1)) > 0.05 ||
      calibrationMeta.screenW !== window.screen.width ||
      calibrationMeta.screenH !== window.screen.height);

  const applyPpi = () => {
    onChangeConfig({ ...config, displayPpi: derivedPpi });
    if (typeof window !== 'undefined') {
      onSaveCalibrationMeta({
        dpr: window.devicePixelRatio || 1,
        screenW: window.screen.width,
        screenH: window.screen.height,
        calibratedAtIso: new Date().toISOString(),
      });
    }
    setAppliedBanner(
      `Saved calibrated display density: ${derivedPpi} CSS PPI (${derivedPpd.toFixed(1)} px/deg at ${config.viewingDistanceCm} cm) using ${refMm.toFixed(2)} mm reference.`
    );
  };

  // Match preview algorithm to the user's active personalized algorithm so clicking a patch
  // reproduces the EXACT perceptual result in the Optical Lab!
  const activeMeta = ALGORITHM_CATALOG.find((a) => a.id === algorithmId);
  const isPersonalizedActive = activeMeta?.personalized === true;
  const effectivePreviewAlgId: AlgorithmId = isPersonalizedActive ? algorithmId : 'realtime-fir';
  const effectivePreviewAlgName =
    ALGORITHM_CATALOG.find((a) => a.id === effectivePreviewAlgId)?.shortName ?? effectivePreviewAlgId;

  // Sign convention for ResidualRefractiveState:
  // +M_res = myopic excess converging power (red sharper on duochrome)
  // -M_res = hyperopic / presbyopic insufficient converging power (green sharper on duochrome)
  const residualSign = duochromeChoice === 'green' ? -1 : 1;
  const activeTestCyl = selectedClockDeg !== null ? testCylinderD : 0;
  const activeAxis = selectedClockDeg ?? 0;

  // Render live 5-patch perceptual pre-compensation sweep at exact 1:1 CSS pixels using
  // the EXACT active PSF model, kernel cap (65), algorithm, and parameters!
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
    const nextDiags: Record<number, PatchDiagnostics> = {};

    candidateDiopters.forEach((magD, idx) => {
      const targetCanvas = sweepCanvasRefs.current[idx];
      if (!targetCanvas) return;
      targetCanvas.width = SWEEP_W;
      targetCanvas.height = SWEEP_H;
      const tctx = targetCanvas.getContext('2d');
      if (!tctx) return;

      if (magD === 0 && activeTestCyl === 0) {
        tctx.drawImage(baseCanvas, 0, 0);
        nextDiags[magD] = { reliability: 'reliable', capturedPct: 100, nyquistSafe: true };
        return;
      }

      // Build exact corneal/relaxed OpticalConfig preserving the user's active psfModel!
      const targetResidualMD = residualSign * magD;
      const testCfg = buildCalibrationConfigForResidual(
        config,
        targetResidualMD,
        activeTestCyl,
        activeAxis
      );
      const psf = generatePsf(testCfg, { maxKernelSize: 65 });
      nextDiags[magD] = {
        reliability: psf.modelReliability,
        capturedPct: psf.capturedEnergyFraction * 100,
        nyquistSafe: psf.nyquistSafe,
      };
      const res = runAlgorithm(
        effectivePreviewAlgId,
        linearSrc,
        { psf, luminanceCdM2: config.displayLuminanceCdM2 },
        algoParams
      );
      const outRgba = linearRgbToRgba(res.displayed);
      tctx.putImageData(new ImageData(new Uint8ClampedArray(outRgba), SWEEP_W, SWEEP_H), 0, 0);
    });

    setPatchDiags(nextDiags);
  }, [config, residualSign, activeTestCyl, activeAxis, effectivePreviewAlgId, algoParams]);

  const applySelfCalibration = (magD: number) => {
    setSelectedSweepD(magD);
    const targetResidualMD = residualSign * magD;
    // Apply the EXACT same optical config AND algorithm that rendered the selected sweep patch!
    const nextConfig = buildCalibrationConfigForResidual(
      config,
      targetResidualMD,
      activeTestCyl,
      activeAxis
    );
    const verifiedM = verifyCalibrationResidualMD(nextConfig);
    onChangeConfig(nextConfig);
    if (!isPersonalizedActive && (magD !== 0 || activeTestCyl !== 0)) {
      onChangeAlgorithm(effectivePreviewAlgId);
    }
    const diag = patchDiags[magD];
    const relNote =
      diag && diag.reliability !== 'reliable'
        ? ` [Warning: PSF model is ${diag.reliability} at this defocus (${diag.capturedPct.toFixed(0)}% energy captured).]`
        : '';
    setAppliedBanner(
      `Applied matching perceptual filter (${effectivePreviewAlgName}, ${config.psfModel}, strength ${Math.round(algoParams.strength * 100)}%): ` +
        `M_res = ${verifiedM >= 0 ? '+' : ''}${verifiedM.toFixed(2)} D` +
        (activeTestCyl !== 0 ? `, C = ${activeTestCyl.toFixed(2)} D × ${activeAxis}°` : '') +
        ` at ${config.viewingDistanceCm} cm (corneal plane, relaxed model — experimental filter tuning only, NOT a clinical prescription).${relNote}`
    );
  };

  const cardHeightPx =
    cardEdgeMode === 'long'
      ? Math.round(barWidthPx * (CARD_SHORT_MM / CARD_LONG_MM))
      : Math.round(barWidthPx * (CARD_LONG_MM / CARD_SHORT_MM));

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
              Hold a standard ISO/IEC 7810 ID-1 credit/ID card (85.60 mm × 53.98 mm) against the
              outline below and adjust until edges match physically. On narrow smartphone screens,
              use <strong>Short Edge (53.98 mm)</strong> so the reference fits inside your screen.
            </p>
          </div>
          <div className="btn-group">
            <div className="segmented-xs" role="group" aria-label="Credit card orientation">
              <button
                type="button"
                className={cardEdgeMode === 'long' ? 'active' : ''}
                onClick={() => handleSwitchEdgeMode('long')}
              >
                Long Edge (85.6 mm)
              </button>
              <button
                type="button"
                className={cardEdgeMode === 'short' ? 'active' : ''}
                onClick={() => handleSwitchEdgeMode('short')}
              >
                Short Edge (54.0 mm)
              </button>
            </div>
            <button type="button" className="btn-primary" onClick={applyPpi}>
              Apply {derivedPpi} PPI
            </button>
          </div>
        </div>

        {(zoomWarning || deviceChangedWarning || cardExceedsViewport) && (
          <div className="callout-warn" style={{ marginBottom: 10 }}>
            <AlertTriangle size={15} />
            <div>
              {zoomWarning && (
                <div>
                  <strong>Browser pinch/zoom detected ({browserZoomScale.toFixed(2)}×):</strong>{' '}
                  Reset browser zoom to 100% before calibrating or running angular tests.
                </div>
              )}
              {deviceChangedWarning && (
                <div>
                  <strong>Display geometry changed since last calibration:</strong> Stored PPI was
                  calibrated on a different screen/DPR ({calibrationMeta?.screenW}×
                  {calibrationMeta?.screenH}, DPR {calibrationMeta?.dpr.toFixed(2)}). Please
                  re-calibrate on this screen.
                </div>
              )}
              {cardExceedsViewport && (
                <div>
                  <strong>Reference exceeds viewport width ({viewportWidth} CSS px):</strong>{' '}
                  {cardEdgeMode === 'long'
                    ? 'Switch to Short Edge (54.0 mm) above so the card fits physically on this screen.'
                    : 'Use landscape orientation or a wider screen for this PPI range.'}
                </div>
              )}
            </div>
          </div>
        )}

        <div className="cal-card-stage">
          <div className="physical-canvas-frame">
            <div
              className="credit-card-box"
              style={{
                width: `${barWidthPx}px`,
                height: `${Math.min(340, cardHeightPx)}px`,
                flexShrink: 0,
                maxWidth: 'none',
              }}
            >
              <div className="card-chip" />
              <div className="card-meta">
                <strong>
                  ISO/IEC 7810 ID-1 ({cardEdgeMode === 'long' ? 'Horizontal 85.60 mm' : 'Vertical Short Edge 53.98 mm'})
                </strong>
                <span className="mono">
                  Matched width = {refMm.toFixed(2)} mm ({barWidthPx} CSS px)
                </span>
                <span className="mono">
                  {derivedPpi} CSS PPI • {derivedPpd.toFixed(1)} px/deg @ {config.viewingDistanceCm} cm
                </span>
              </div>
            </div>
          </div>

          <label className="control-row cal-slider">
            <div className="control-label">
              <span>Adjust Width to Match Physical {refMm.toFixed(2)} mm Edge</span>
              <span className="mono">
                {barWidthPx} CSS px ({derivedPpi} PPI)
              </span>
            </div>
            <input
              type="range"
              min={minBarPx}
              max={maxBarPx}
              step={1}
              value={barWidthPx}
              onChange={(e) => setBarWidthPx(parseInt(e.target.value, 10))}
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

      {/* Section 3: Live Perceptual Residual-Defocus Sweep (Exact Active Filter & Strict 1:1 CSS Pixels) */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>3. Direct Uncorrected Residual-Defocus Sweep (1:1 Calibrated Scale)</h3>
            <p className="sub-caption">
              Each tile is rendered with your exact active filter pipeline (
              <strong>{effectivePreviewAlgName}</strong>, <span className="mono">{config.psfModel}</span>,
              strength <span className="mono">{Math.round(algoParams.strength * 100)}%</span>, 65 px
              max PSF support) at strict 1:1 CSS pixels ({SWEEP_W}×{SWEEP_H} px). Clicking a tile
              applies that identical filter state.
              {!isPersonalizedActive &&
                ' (Active algorithm is a non-personalized baseline; selecting a non-zero tile switches to RT-FIR to match the preview.)'}
            </p>
          </div>
        </div>

        <div className="sweep-grid-physical">
          {candidateDiopters.map((d, idx) => {
            const signed = residualSign * d;
            const diag = patchDiags[d];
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
                  <div className="btn-group">
                    {diag && diag.reliability !== 'reliable' && (
                      <span
                        className={diag.reliability === 'unreliable' ? 'badge badge-danger' : 'badge badge-warn'}
                        title={`PSF energy captured: ${diag.capturedPct.toFixed(1)}%`}
                      >
                        {diag.reliability}
                      </span>
                    )}
                    {selectedSweepD === d && <span className="badge badge-ok">Applied</span>}
                  </div>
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
