import React, { useEffect, useRef, useState } from 'react';
import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  legibilityContextEnsemble,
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
import type { EffectiveHdrState } from '../../gpu/hdrDisplay';
import { CalibrationDeviceMeta } from '../../optics/profileValidation';
import { ComputeWorkerClient, SupersededRequestError } from '../../worker/client';
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  RotateCcw,
  Ruler,
  SlidersHorizontal,
} from 'lucide-react';

interface CalibrationWorkspaceProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
  algorithmId: AlgorithmId;
  onChangeAlgorithm: (id: AlgorithmId) => void;
  algoParams: AlgorithmParams;
  calibrationMeta?: CalibrationDeviceMeta;
  calibrationStatus: PhysicalCalibrationStatus;
  onSaveCalibrationMeta: (meta: CalibrationDeviceMeta) => void;
  effectiveHdrState?: EffectiveHdrState;
  workerClient: ComputeWorkerClient | null;
}

const CARD_LONG_MM = 85.6; // ISO/IEC 7810 ID-1 standard credit/ID card long edge
const CARD_SHORT_MM = 53.98; // ISO/IEC 7810 ID-1 standard credit/ID card short edge (fits narrow phones)
// 192 + 2*32 (65 px max PSF half-width) = 256 exact power-of-2 FFT width (2x faster with identical optics!)
const SWEEP_W = 192;
const SWEEP_H = 92;
const MIN_PPI = 60;
const MAX_PPI = 320;
const CANDIDATE_DIOPTERS = [0.0, 0.5, 1.0, 1.5, 2.0] as const;

interface PatchDiagnostics {
  reliability: OpticalModelReliability;
  capturedPct: number;
  nyquistSafe: boolean;
}

interface RenderedTileSnapshot {
  magD: number;
  residualSign: 1 | -1;
  activeTestCyl: number;
  activeAxis: number;
  config: OpticalConfig;
  algorithmId: AlgorithmId;
  algorithmName: string;
  isPersonalizedActive: boolean;
  algoParams: AlgorithmParams;
  diag: PatchDiagnostics;
}

function clearSweepCanvas(canvas: HTMLCanvasElement | null, isDark: boolean) {
  if (!canvas) return;
  canvas.width = SWEEP_W;
  canvas.height = SWEEP_H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.fillStyle = isDark ? '#181426' : '#f4eff8';
  ctx.fillRect(0, 0, SWEEP_W, SWEEP_H);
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
  effectiveHdrState,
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
  const [tileReadyMask, setTileReadyMask] = useState<boolean[]>(() =>
    CANDIDATE_DIOPTERS.map(() => false)
  );
  const [sweepStatus, setSweepStatus] = useState<'updating' | 'ready' | 'error'>(() =>
    workerClient ? 'updating' : 'ready'
  );
  const [sweepError, setSweepError] = useState<string | null>(null);
  const [sweepRetryNonce, setSweepRetryNonce] = useState<number>(0);

  const sweepCanvasRefs = useRef<Array<HTMLCanvasElement | null>>([]);
  const renderedTilesRef = useRef<Array<RenderedTileSnapshot | null>>(
    CANDIDATE_DIOPTERS.map(() => null)
  );
  const sweepSeqRef = useRef(0);

  const derivedPpi = Math.max(MIN_PPI, Math.min(MAX_PPI, Math.round((barWidthPx * 25.4) / refMm)));
  const derivedPpd = computePixelsPerDegree(derivedPpi, config.viewingDistanceCm);

  const cardExceedsViewport = barWidthPx > viewportWidth - 48;
  const zoomWarning = calibrationStatus.state === 'zoomed' || Math.abs(browserZoomScale - 1) > 0.02;
  const deviceChangedWarning = calibrationStatus.state === 'device-changed';
  const manualOverrideWarning = calibrationStatus.state === 'manual-override';
  const legacyWarning = calibrationStatus.state === 'legacy-unverified';
  const canApplyPpi = !zoomWarning && !cardExceedsViewport;

  const applyPpi = () => {
    if (!canApplyPpi) return;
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
  const residualSign: 1 | -1 = duochromeChoice === 'green' ? -1 : 1;
  const activeTestCyl = selectedClockDeg !== null ? testCylinderD : 0;
  const activeAxis = selectedClockDeg ?? 0;
  // Optical axis has zero effect when test cylinder is 0 D; avoid restarting a full 5-tile sweep
  // when a user clicks a clock-dial meridian before adding nonzero cylinder!
  const effectiveSweepAxis = Math.abs(activeTestCyl) > 1e-6 ? activeAxis : 0;

  // Render live 5-patch perceptual pre-compensation sweep off the main thread via Web Worker
  // using the EXACT active PSF model, kernel cap (65), algorithm, and parameters.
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
    ctx.fillText('Readability Check', 10, 12);
    ctx.font = '400 11px system-ui, sans-serif';
    ctx.fillText('Dose: 12.5 mg • #3869', 10, 34);
    ctx.font = '700 11px ui-monospace, monospace';
    ctx.fillText('N C K Z O  6/9 ≠ 8/9', 10, 56);

    const srcRgba = ctx.getImageData(0, 0, SWEEP_W, SWEEP_H).data;

    // Immediately invalidate stale tile previews & disable selection until matching pixels render!
    renderedTilesRef.current = CANDIDATE_DIOPTERS.map(() => null);
    setTileReadyMask(CANDIDATE_DIOPTERS.map(() => false));
    setPatchDiags({});
    setSweepError(null);
    sweepCanvasRefs.current.forEach((c) => clearSweepCanvas(c, isDark));

    const snapshotConfig: OpticalConfig = {
      ...config,
      eye: { ...config.eye },
      otherEye: config.otherEye ? { ...config.otherEye } : undefined,
      hoa: { ...config.hoa },
    };
    const snapshotParams: AlgorithmParams = { ...algoParams };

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
      const diag: PatchDiagnostics = {
        reliability: p.reliability,
        capturedPct: p.capturedPct,
        nyquistSafe: p.nyquistSafe,
      };
      renderedTilesRef.current[idx] = {
        magD: p.magD,
        residualSign,
        activeTestCyl,
        activeAxis: effectiveSweepAxis,
        config: snapshotConfig,
        algorithmId: effectivePreviewAlgId,
        algorithmName: effectivePreviewAlgName,
        isPersonalizedActive,
        algoParams: snapshotParams,
        diag,
      };
      setPatchDiags((prev) => ({ ...prev, [p.magD]: diag }));
      setTileReadyMask((prev) => prev.map((ready, i) => (i === idx ? true : ready)));
    };

    if (workerClient) {
      setSweepStatus('updating');
      let dispatched = false;
      const timer = window.setTimeout(async () => {
        dispatched = true;
        try {
          const resp = await workerClient.calibrationSweep(
            {
              rgba: srcRgba,
              width: SWEEP_W,
              height: SWEEP_H,
              config: snapshotConfig,
              algorithmId: effectivePreviewAlgId,
              params: snapshotParams,
              candidateDiopters: [...CANDIDATE_DIOPTERS],
              residualSign,
              activeTestCyl,
              activeAxis: effectiveSweepAxis,
            },
            (idx, patch) => {
              if (seq === sweepSeqRef.current) {
                paintSinglePatch(idx, patch);
              }
            }
          );
          if (seq === sweepSeqRef.current) {
            resp.patches.forEach((p, idx) => paintSinglePatch(idx, p));
            setSweepStatus('ready');
          }
        } catch (err) {
          if (err instanceof SupersededRequestError) return;
          if (seq === sweepSeqRef.current) {
            setSweepStatus('error');
            setSweepError(
              err instanceof Error
                ? err.message
                : 'Failed to render calibration tiles in background worker.'
            );
          }
        }
      }, 45);
      return () => {
        window.clearTimeout(timer);
        if (dispatched) {
          workerClient.cancelAnalysisJobs();
        }
      };
    }

    // Synchronous fallback only when workerClient is unavailable
    const linearSrc = rgbaToLinearRgb(srcRgba, SWEEP_W, SWEEP_H);
    CANDIDATE_DIOPTERS.forEach((magD, idx) => {
      const targetResidualMD = magD === 0 ? 0 : residualSign * magD;
      const { config: patchConfig, psf } = buildCalibrationPatchModel(
        snapshotConfig,
        targetResidualMD,
        activeTestCyl,
        effectiveSweepAxis,
        65
      );
      // Same context as the worker's calibration-sweep path (incl. the Legibility design ensemble)
      const res = runAlgorithm(
        effectivePreviewAlgId,
        linearSrc,
        {
          psf,
          luminanceCdM2: snapshotConfig.displayLuminanceCdM2,
          psfEnsemble: legibilityContextEnsemble(effectivePreviewAlgId, patchConfig, 65, psf),
        },
        snapshotParams
      );
      paintSinglePatch(idx, {
        magD,
        rgba: linearRgbToRgba(res.displayed),
        reliability: psf.modelReliability,
        capturedPct: psf.capturedEnergyFraction * 100,
        nyquistSafe: psf.nyquistSafe,
      });
    });
    setSweepStatus('ready');
    return undefined;
  }, [
    config,
    residualSign,
    activeTestCyl,
    effectiveSweepAxis,
    effectivePreviewAlgId,
    effectivePreviewAlgName,
    isPersonalizedActive,
    algoParams,
    workerClient,
    sweepRetryNonce,
  ]);

  const applySelfCalibration = (idx: number) => {
    const tileSnap = renderedTilesRef.current[idx];
    if (!tileReadyMask[idx] || !tileSnap) return;

    setSelectedSweepD(tileSnap.magD);
    const targetResidualMD = tileSnap.magD === 0 ? 0 : tileSnap.residualSign * tileSnap.magD;
    // Apply the EXACT optical config & algorithm snapshot that rendered the evaluated tile!
    const nextConfig = buildCalibrationConfigForResidual(
      tileSnap.config,
      targetResidualMD,
      tileSnap.activeTestCyl,
      tileSnap.activeAxis
    );
    const verifiedM = verifyCalibrationResidualMD(nextConfig);
    onChangeConfig(nextConfig);
    if (!tileSnap.isPersonalizedActive) {
      onChangeAlgorithm(tileSnap.algorithmId);
    }
    const relNote =
      tileSnap.diag.reliability !== 'reliable'
        ? ` [Warning: PSF model is ${tileSnap.diag.reliability} at this defocus (${tileSnap.diag.capturedPct.toFixed(0)}% energy captured).]`
        : '';
    setAppliedBanner(
      `Applied matching perceptual filter (${tileSnap.algorithmName}, ${tileSnap.config.psfModel}, strength ${Math.round(tileSnap.algoParams.strength * 100)}%): ` +
        `M_res = ${verifiedM >= 0 ? '+' : ''}${verifiedM.toFixed(2)} D` +
        (tileSnap.activeTestCyl !== 0
          ? `, C = ${tileSnap.activeTestCyl.toFixed(2)} D × ${tileSnap.activeAxis}°`
          : '') +
        ` at ${tileSnap.config.viewingDistanceCm} cm (corneal plane, relaxed model — experimental filter tuning only, NOT a clinical prescription).${relNote}`
    );
  };

  const cardHeightPx =
    cardEdgeMode === 'long'
      ? Math.round(barWidthPx * (CARD_SHORT_MM / CARD_LONG_MM))
      : Math.round(barWidthPx * (CARD_LONG_MM / CARD_SHORT_MM));

  const readyCount = tileReadyMask.filter(Boolean).length;

  return (
    <div className="workspace">
      <div className="callout-warn">
        <div>
          <strong>Experimental Filter Tuning Only:</strong> These steps match your screen’s real-world
          size and let you pick the sharpest experimental filter for your viewing distance. They do{' '}
          <strong>not</strong> measure a clinical prescription or replace an optometrist’s eye exam.
        </div>
      </div>

      {appliedBanner && (
        <div className="callout-ok" role="status">
          <CheckCircle2 size={16} />
          <span>{appliedBanner}</span>
        </div>
      )}

      {effectiveHdrState && effectiveHdrState.effectiveMaxRadiance > 1.001 && (
        <div className="callout-info" role="status">
          <AlertTriangle size={15} />
          <span>
            <strong>Standardized SDR Calibration Tiles (1.0×):</strong> Preview HDR headroom is
            currently set to <span className="mono">{effectiveHdrState.shortLabel}</span>, while
            perceptual calibration tiles below run in standardized SDR{' '}
            <span className="mono">[0, 1]</span> linear light so candidate defocus comparisons stay
            uniform across devices.
          </span>
        </div>
      )}

      {/* Section 1: Physical Screen Calibration */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>
              <Ruler size={16} /> 1. Match Your Screen Size with Any Card
            </h3>
            <p className="sub-caption">
              Hold any standard bank or ID card (85.60 × 53.98 mm) up to the outline below and move
              the slider until the edges match. This calibrates real-world pixel density (CSS PPI &amp;
              px/deg). On phones, choose <strong>Short Edge (54.0 mm)</strong> so both edges fit on screen.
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
            <button
              type="button"
              className="btn-primary"
              disabled={!canApplyPpi}
              title={
                !canApplyPpi
                  ? 'Reset browser zoom to 100% and ensure the card outline fits inside your screen before saving calibration.'
                  : undefined
              }
              onClick={applyPpi}
            >
              Apply {derivedPpi} PPI
            </button>
          </div>
        </div>

        {(zoomWarning ||
          deviceChangedWarning ||
          manualOverrideWarning ||
          legacyWarning ||
          cardExceedsViewport) && (
          <div className="callout-warn" style={{ marginBottom: 10 }}>
            <AlertTriangle size={15} />
            <div>
              {zoomWarning && (
                <div>
                  <strong>Browser pinch/zoom detected ({browserZoomScale.toFixed(2)}×):</strong>{' '}
                  Reset browser zoom to 100% before saving calibration or running angular tests.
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
              {legacyWarning && (
                <div>
                  <strong>Saved calibration needs verification:</strong> {calibrationStatus.detail}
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
                    ? 'Switch to Short Edge (54.0 mm) above so both card edges fit physically on this screen before saving.'
                    : 'Use landscape orientation or a wider screen so both edges fit before saving.'}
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
                <Crosshair size={16} /> 2A. Check for Directional Blur (Optional Clock-Dial)
              </h3>
              <p className="sub-caption">
                Looking without glasses (one eye at a time), tap any line pair that looks darker or
                sharper than the rest. Choosing a spoke sets only the angle—use the slider below if
                you want to test directional compensation.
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
                All Lines Equal (No Directional Blur / 0.00 D)
              </button>
              {selectedClockDeg !== null && (
                <label className="control-row" style={{ width: '100%', maxWidth: 290 }}>
                  <div className="control-label">
                    <span>Test Directional Strength (Axis {selectedClockDeg}°)</span>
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
                    Keep at 0.00 D unless you want to test astigmatic compensation along{' '}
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
                <SlidersHorizontal size={16} /> 2B. Red vs. Green Clarity Check (Optional)
              </h3>
              <p className="sub-caption">
                Natural eye optics focus red and green light at slightly different depths. Which
                coloured box makes the black letters look crisper at{' '}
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
              <span className="duochrome-sub">Red sharper → Nearsighted (+M_res)</span>
            </button>
            <button
              type="button"
              className={`duochrome-half duochrome-green ${duochromeChoice === 'green' ? 'selected' : ''}`}
              onClick={() => setDuochromeChoice('green')}
            >
              <span className="duochrome-letters">O 5 N 9</span>
              <span className="duochrome-sub">Green sharper → Near / Reading (−M_res)</span>
            </button>
          </div>
          <div className="duochrome-footer">
            <button
              type="button"
              className={duochromeChoice === 'equal' ? 'btn-primary btn-sm' : 'btn-secondary btn-sm'}
              onClick={() => setDuochromeChoice('equal')}
            >
              Both Sides Look Equally Sharp / Blurry
            </button>
            <span className="sub-caption">
              Screen colour spectra vary across devices; treat this only as a gentle directional cue
              (Thibos 1992).
            </span>
          </div>
        </section>
      </div>

      {/* Section 3: Live Perceptual Residual-Defocus Sweep (Exact Active Filter & Strict 1:1 CSS Pixels) */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3>3. Pick the Clearest Text Tile Without Glasses (1:1 Scale)</h3>
            <p className="sub-caption">
              Compare these 5 tiles at <strong>{config.viewingDistanceCm} cm</strong> and tap the
              sharpest one. Every tile is rendered off-thread with your exact active filter (
              <strong>{effectivePreviewAlgName}</strong>,{' '}
              <span className="mono">{config.psfModel}</span>, strength{' '}
              <span className="mono">{Math.round(algoParams.strength * 100)}%</span>, 65 px PSF
              support) at strict 1:1 CSS pixels ({SWEEP_W}×{SWEEP_H} px). Tiles unlock as soon as
              their matching preview finishes.
              {!isPersonalizedActive &&
                ' (Active method is a non-personalized baseline; selecting a tile switches to RT-FIR to match the preview.)'}
            </p>
          </div>
          {sweepStatus === 'updating' && (
            <span className="badge badge-muted" role="status">
              Updating tiles ({readyCount}/{CANDIDATE_DIOPTERS.length})…
            </span>
          )}
        </div>

        {sweepStatus === 'error' && sweepError && (
          <div className="callout-danger" role="alert" style={{ marginBottom: 12 }}>
            <AlertTriangle size={16} />
            <div>
              <strong>Calibration preview failed:</strong> {sweepError}. Unrendered tiles remain
              locked so stale settings cannot be applied.
            </div>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => setSweepRetryNonce((n) => n + 1)}
            >
              <RotateCcw size={14} /> Retry
            </button>
          </div>
        )}

        <div
          className={`sweep-grid-physical ${sweepStatus === 'updating' ? 'is-updating' : ''}`}
          data-sweep-state={sweepStatus}
        >
          {CANDIDATE_DIOPTERS.map((d, idx) => {
            const diag = patchDiags[d];
            const isReady = tileReadyMask[idx];
            const tileLabel = formatCalibrationTileLabel(d, residualSign, activeTestCyl, activeAxis);
            return (
              <button
                key={d}
                type="button"
                disabled={!isReady}
                data-tile-ready={isReady ? 'true' : 'false'}
                className={`sweep-card-physical ${selectedSweepD === d && isReady ? 'selected' : ''} ${!isReady ? 'is-pending' : ''}`}
                onClick={() => applySelfCalibration(idx)}
              >
                <div className="sweep-card-head">
                  <strong>{tileLabel}</strong>
                  <div className="btn-group">
                    {!isReady && (
                      <span className="badge badge-muted">
                        {sweepStatus === 'error' ? 'Unavailable' : 'Rendering…'}
                      </span>
                    )}
                    {isReady && diag && diag.reliability !== 'reliable' && (
                      <span
                        className={
                          diag.reliability === 'unreliable'
                            ? 'badge badge-danger'
                            : 'badge badge-warn'
                        }
                        title={`PSF energy captured: ${diag.capturedPct.toFixed(1)}%`}
                      >
                        {diag.reliability}
                      </span>
                    )}
                    {isReady && selectedSweepD === d && <span className="badge badge-ok">Applied</span>}
                  </div>
                </div>
                <div className="canvas-bezel">
                  <canvas
                    ref={(el) => {
                      sweepCanvasRefs.current[idx] = el;
                    }}
                    width={SWEEP_W}
                    height={SWEEP_H}
                    className={`physical-canvas-exact ${!isReady ? 'preview-stale' : ''}`}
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
