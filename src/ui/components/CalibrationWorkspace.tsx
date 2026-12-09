import React, { useEffect, useRef, useState } from 'react';
import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  runAlgorithm,
} from '../../algorithms';
import {
  buildCalibrationConfigForResidual,
  buildCalibrationPatchModel,
  computePixelsPerDegree,
  formatCalibrationTileLabel,
  linearRgbToRgba,
  OpticalConfig,
  OpticalModelReliability,
  PhysicalCalibrationStatus,
  resolveCalibrationAlgorithm,
  rgbaToLinearRgb,
  verifyCalibrationResidualMD,
} from '../../optics';
import { CalibrationDeviceMeta } from '../../optics/profileValidation';
import { ComputeWorkerClient, SupersededRequestError } from '../../worker/client';
import { AlertTriangle, CheckCircle2, Crosshair, Ruler, SlidersHorizontal } from 'lucide-react';

interface CalibrationWorkspaceProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
  algorithmId: AlgorithmId;
  onChangeAlgorithm: (id: AlgorithmId) => void;
  algoParams: AlgorithmParams;
  calibrationMeta?: CalibrationDeviceMeta;
  calibrationStatus: PhysicalCalibrationStatus;
  onSaveCalibrationMeta: (meta: CalibrationDeviceMeta) => void;
  workerClient: ComputeWorkerClient | null;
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
  calibrationStatus,
  onSaveCalibrationMeta,
  workerClient,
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
  const [isUpdatingSweep, setIsUpdatingSweep] = useState<boolean>(Boolean(workerClient));

  const sweepCanvasRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const sweepSeqRef = useRef(0);
  const candidateDiopters = [0.0, 0.5, 1.0, 1.5, 2.0];

  const derivedPpi = Math.max(MIN_PPI, Math.min(MAX_PPI, Math.round((barWidthPx * 25.4) / refMm)));
  const derivedPpd = computePixelsPerDegree(derivedPpi, config.viewingDistanceCm);

  const cardExceedsViewport = barWidthPx > viewportWidth - 48;
  const zoomWarning = calibrationStatus.state === 'zoomed' || Math.abs(browserZoomScale - 1) > 0.02;
  const deviceChangedWarning = calibrationStatus.state === 'device-changed';
  const manualOverrideWarning = calibrationStatus.state === 'manual-override';

  const applyPpi = () => {
    onChangeConfig({ ...config, displayPpi: derivedPpi });
    if (typeof window !== 'undefined') {
      onSaveCalibrationMeta({
        dpr: window.devicePixelRatio || 1,
        screenW: window.screen.width,
        screenH: window.screen.height,
        calibratedPpi: derivedPpi,
        referenceEdgeMm: refMm,
        calibratedAtIso: new Date().toISOString(),
      });
    }
    setAppliedBanner(
      `Saved calibrated display density: ${derivedPpi} CSS PPI (${derivedPpd.toFixed(1)} px/deg at ${config.viewingDistanceCm} cm) using ${refMm.toFixed(2)} mm reference.`
    );
  };

  // Match preview algorithm to the user's active personalized algorithm so clicking ANY patch
  // (including 0.00 D spherical defocus) reproduces the EXACT perceptual result in the Optical Lab!
  const {
    algorithmId: effectivePreviewAlgId,
    isActiveAlreadyPersonalized: isPersonalizedActive,
  } = resolveCalibrationAlgorithm(algorithmId);
  const effectivePreviewAlgName =
    ALGORITHM_CATALOG.find((a) => a.id === effectivePreviewAlgId)?.shortName ?? effectivePreviewAlgId;

  // Sign convention for ResidualRefractiveState:
  // +M_res = myopic excess converging power (red sharper on duochrome)
  // -M_res = hyperopic / presbyopic insufficient converging power (green sharper on duochrome)
  const residualSign = duochromeChoice === 'green' ? -1 : 1;
  const activeTestCyl = selectedClockDeg !== null ? testCylinderD : 0;
  const activeAxis = selectedClockDeg ?? 0;

  // Render live 5-patch perceptual pre-compensation sweep off the main thread via Web Worker
  // using the EXACT active PSF model, kernel cap (65), algorithm, and parameters!
  useEffect(() => {
    const seq = ++sweepSeqRef.current;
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

    const paintSinglePatch = (
      idx: number,
      p: {
        magD: number;
        rgba: Uint8ClampedArray;
        reliability: OpticalModelReliability;
        capturedPct: number;
        nyquistSafe: boolean;
      }
    ) => {
      const targetCanvas = sweepCanvasRefs.current[idx];
      if (targetCanvas) {
        targetCanvas.width = SWEEP_W;
        targetCanvas.height = SWEEP_H;
        const tctx = targetCanvas.getContext('2d');
        tctx?.putImageData(new ImageData(new Uint8ClampedArray(p.rgba), SWEEP_W, SWEEP_H), 0, 0);
      }
      setPatchDiags((prev) => ({
        ...prev,
        [p.magD]: {
          reliability: p.reliability,
          capturedPct: p.capturedPct,
          nyquistSafe: p.nyquistSafe,
        },
      }));
    };

    const paintPatches = (
      patches: Array<{
        magD: number;
        rgba: Uint8ClampedArray;
        reliability: OpticalModelReliability;
        capturedPct: number;
        nyquistSafe: boolean;
      }>
    ) => {
      const nextDiags: Record<number, PatchDiagnostics> = {};
      patches.forEach((p, idx) => {
        nextDiags[p.magD] = {
          reliability: p.reliability,
          capturedPct: p.capturedPct,
          nyquistSafe: p.nyquistSafe,
        };
        const targetCanvas = sweepCanvasRefs.current[idx];
        if (!targetCanvas) return;
        targetCanvas.width = SWEEP_W;
        targetCanvas.height = SWEEP_H;
        const tctx = targetCanvas.getContext('2d');
        tctx?.putImageData(new ImageData(new Uint8ClampedArray(p.rgba), SWEEP_W, SWEEP_H), 0, 0);
      });
      setPatchDiags(nextDiags);
    };

    if (workerClient) {
      setIsUpdatingSweep(true);
      const timer = window.setTimeout(async () => {
        try {
          const resp = await workerClient.calibrationSweep(
            {
              rgba: srcRgba,
              width: SWEEP_W,
              height: SWEEP_H,
              config,
              algorithmId: effectivePreviewAlgId,
              params: algoParams,
              candidateDiopters,
              residualSign,
              activeTestCyl,
              activeAxis,
            },
            (idx, patch) => {
              if (seq === sweepSeqRef.current) {
                paintSinglePatch(idx, patch);
              }
            }
          );
          if (seq === sweepSeqRef.current) {
            paintPatches(resp.patches);
            setIsUpdatingSweep(false);
          }
        } catch (err) {
          if (err instanceof SupersededRequestError) return;
          if (seq === sweepSeqRef.current) {
            setIsUpdatingSweep(false);
          }
        }
      }, 45);
      return () => window.clearTimeout(timer);
    }

    // Synchronous fallback only when workerClient is unavailable
    const linearSrc = rgbaToLinearRgb(srcRgba, SWEEP_W, SWEEP_H);
    const syncPatches = candidateDiopters.map((magD) => {
      const targetResidualMD = magD === 0 ? 0 : residualSign * magD;
      const { psf } = buildCalibrationPatchModel(
        config,
        targetResidualMD,
        activeTestCyl,
        activeAxis,
        65
      );
      const res = runAlgorithm(
        effectivePreviewAlgId,
        linearSrc,
        { psf, luminanceCdM2: config.displayLuminanceCdM2 },
        algoParams
      );
      return {
        magD,
        rgba: linearRgbToRgba(res.displayed),
        reliability: psf.modelReliability,
        capturedPct: psf.capturedEnergyFraction * 100,
        nyquistSafe: psf.nyquistSafe,
      };
    });
    paintPatches(syncPatches);
    return undefined;
  }, [
    config,
    residualSign,
    activeTestCyl,
    activeAxis,
    effectivePreviewAlgId,
    algoParams,
    workerClient,
  ]);

  const applySelfCalibration = (magD: number) => {
    setSelectedSweepD(magD);
    const targetResidualMD = magD === 0 ? 0 : residualSign * magD;
    // Apply the EXACT same optical config AND algorithm that rendered the selected sweep patch!
    const nextConfig = buildCalibrationConfigForResidual(
      config,
      targetResidualMD,
      activeTestCyl,
      activeAxis
    );
    const verifiedM = verifyCalibrationResidualMD(nextConfig);
    onChangeConfig(nextConfig);
    if (!isPersonalizedActive) {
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
        <div>
          <strong>Experimental Perceptual Calibration Only:</strong> These tools calibrate display
          angular scale and let you tune an experimental residual-defocus filter for your current
          viewing distance. They do <strong>not</strong> measure a clinical refraction or replace an
          optometrist&apos;s eye examination.
        </div>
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

        {(zoomWarning || deviceChangedWarning || manualOverrideWarning || cardExceedsViewport) && (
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
              {manualOverrideWarning && (
                <div>
                  <strong>Manual PPI override active:</strong> {calibrationStatus.detail}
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
                    role="button"
                    tabIndex={0}
                    aria-label={`${deg}° meridian`}
                    data-axis-deg={deg}
                    className={active ? 'clock-spoke active' : 'clock-spoke'}
                    onClick={() => setSelectedClockDeg(deg)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedClockDeg(deg);
                      }
                    }}
                  >
                    <line x1={-x2} y1={-y2} x2={-x1} y2={-y1} stroke="transparent" strokeWidth={14} />
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="transparent" strokeWidth={14} />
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
                ' (Active algorithm is a non-personalized baseline; selecting any tile switches to RT-FIR to match the preview.)'}
            </p>
          </div>
          {isUpdatingSweep && (
            <span className="badge badge-muted">Updating tiles off-thread…</span>
          )}
        </div>

        <div
          className={`sweep-grid-physical ${isUpdatingSweep ? 'preview-stale' : ''}`}
          data-sweep-state={isUpdatingSweep ? 'updating' : 'ready'}
        >
          {candidateDiopters.map((d, idx) => {
            const diag = patchDiags[d];
            const tileLabel = formatCalibrationTileLabel(d, residualSign, activeTestCyl, activeAxis);
            return (
              <button
                key={d}
                type="button"
                className={`sweep-card-physical ${selectedSweepD === d ? 'selected' : ''}`}
                onClick={() => applySelfCalibration(d)}
              >
                <div className="sweep-card-head">
                  <strong>{tileLabel}</strong>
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
                <div className="canvas-bezel">
                  <canvas
                    ref={(el) => {
                      sweepCanvasRefs.current[idx] = el;
                    }}
                    width={SWEEP_W}
                    height={SWEEP_H}
                    className="physical-canvas-exact"
                    style={{ width: `${SWEEP_W}px`, height: `${SWEEP_H}px` }}
                  />
                </div>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
};
