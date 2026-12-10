import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlgorithmId,
  AlgorithmParams,
  ALGORITHM_CATALOG,
  buildLegibilityRealtimeKernel,
  legibilityContextEnsemble,
  designCompactInverseKernel,
  resolveLegibilityFirSize,
  resolveScaledFirSize,
} from '../../algorithms';
import { WebGl2PrecompRenderer, WebGlRenderStats } from '../../gpu/webglFilter';
import type {
  EffectiveHdrState,
  HdrBackend,
  HdrDisplayCapabilities,
} from '../../gpu/hdrDisplay';
import { HdrCanvas } from './HdrCanvas';
import {
  BrowserParityReport,
  runBrowserParityVerification,
} from '../../gpu/verifyWebglParity';
import {
  runWebGpuParityVerification,
  WebGpuParityReport,
} from '../../gpu/webgpuOpticalEngine';
import { OpticalConfig, PhysicalCalibrationStatus, PsfResult } from '../../optics';
import {
  renderStimulusToCanvas,
  STIMULUS_CATALOG,
  StimulusId,
  TypographicBaselineMode,
} from '../../stimuli/generators';
import type { SingleProcessResponse } from '../../worker/computeWorker';
import { AlertTriangle, Upload, Cpu, Eye, SplitSquareHorizontal, Layers } from 'lucide-react';

interface LabWorkspaceProps {
  config: OpticalConfig;
  algorithmId: AlgorithmId;
  algoParams: AlgorithmParams;
  stimulusId: StimulusId;
  onChangeStimulus: (id: StimulusId) => void;
  customText: string;
  onChangeCustomText: (txt: string) => void;
  uploadedImage: HTMLImageElement | null;
  onUploadImage: (img: HTMLImageElement | null) => void;
  sourceCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  renderScale?: number;
  hdrCaps?: HdrDisplayCapabilities;
  hdrEnabled?: boolean;
  onToggleHdr?: (enabled: boolean) => void;
  hdrHeadroomCap?: number;
  onChangeHdrHeadroomCap?: (headroom: number) => void;
  hdrSimulateOnSdr?: boolean;
  onToggleHdrSimulateOnSdr?: (sim: boolean) => void;
  effectiveHdrState?: EffectiveHdrState;
  onDetectScreenHeadroom?: () => void;
  onHdrPresentationFallback?: (
    failedBackend: HdrBackend,
    nextBackend: HdrBackend,
    reason: string
  ) => void;
  result: SingleProcessResponse | null;
  psf: PsfResult | null;
  isComputing: boolean;
  previewStale?: boolean;
  calibrationStatus?: PhysicalCalibrationStatus;
  onOpenCalibration?: () => void;
  simulateOtherEye: boolean;
  onToggleOtherEye: (v: boolean) => void;
}

type ViewLayout = 'retinal-quad' | 'direct-uncorrected' | 'split-swipe' | 'webgl-live';

const isLegibilityAlgorithm = (id: AlgorithmId) => id === 'clearsight-legibility' || id === 'legibility-realtime';

function paintRgbaToCanvas(
  canvas: HTMLCanvasElement | null,
  rgba: Uint8ClampedArray | null | undefined,
  width: number,
  height: number
) {
  if (!canvas || !rgba || width <= 0 || height <= 0) return;
  if (rgba.length !== width * height * 4) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);
}

export const LabWorkspace: React.FC<LabWorkspaceProps> = ({
  config,
  algorithmId,
  algoParams,
  stimulusId,
  onChangeStimulus,
  customText,
  onChangeCustomText,
  uploadedImage,
  onUploadImage,
  sourceCanvasRef,
  renderScale = 1,
  hdrCaps,
  hdrEnabled = true,
  onToggleHdr,
  hdrHeadroomCap = 2.0,
  onChangeHdrHeadroomCap,
  hdrSimulateOnSdr = false,
  onToggleHdrSimulateOnSdr,
  effectiveHdrState,
  onDetectScreenHeadroom,
  onHdrPresentationFallback,
  result,
  psf,
  isComputing,
  previewStale,
  calibrationStatus,
  onOpenCalibration,
  simulateOtherEye,
  onToggleOtherEye,
}) => {
  const [viewLayout, setViewLayout] = useState<ViewLayout>('retinal-quad');
  const [splitPos, setSplitPos] = useState(50);
  const [splitTarget, setSplitTarget] = useState<'retinal' | 'displayed'>('retinal');
  const [typoCompare, setTypoCompare] = useState<TypographicBaselineMode>('bold-tracked');
  const [physicalScaleLock, setPhysicalScaleLock] = useState(true);
  const [renderedCssScale, setRenderedCssScale] = useState(1.0);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [webglBlend, setWebglBlend] = useState(1.0);
  const [webglStats, setWebglStats] = useState<WebGlRenderStats | null>(null);
  const [webgl1080Stats, setWebgl1080Stats] = useState<WebGlRenderStats | null>(null);
  const [parityReport, setParityReport] = useState<BrowserParityReport | null>(null);
  const [webGpuParityReport, setWebGpuParityReport] = useState<WebGpuParityReport | null>(null);

  const origCopyRef = useRef<HTMLCanvasElement | null>(null);
  const displayedRef = useRef<HTMLCanvasElement | null>(null);
  const unmodRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const compRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const splitLeftRef = useRef<HTMLCanvasElement | null>(null);
  const splitRightRef = useRef<HTMLCanvasElement | null>(null);
  const otherEyeRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const typoBaselineRef = useRef<HTMLCanvasElement | null>(null);
  const webglCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webglRendererRef = useRef<WebGl2PrecompRenderer | null>(null);
  const [liveKernelLabel, setLiveKernelLabel] = useState<string | null>(null);

  const canvasW = 448;
  const canvasH = 336;
  const backingW = Math.round(canvasW * renderScale);
  const backingH = Math.round(canvasH * renderScale);
  const effectiveMaxDisplayRadiance = effectiveHdrState?.effectiveMaxRadiance ?? 1.0;
  const useHdrOut = Boolean(effectiveHdrState?.usesHdrPresentation);
  const activePreviewPsf = result?.previewPsf ?? psf;

  // Paint worker outputs onto visible canvases whenever result, viewLayout, or splitTarget changes
  // (HDR-presented canvases are driven exclusively by <HdrCanvas /> to avoid conflicting 2D/GPU contexts)
  useEffect(() => {
    if (!result) return;
    const srcCanvas = sourceCanvasRef.current;
    const resW = result.width;
    const resH = result.height;
    if (srcCanvas && origCopyRef.current) {
      if (
        origCopyRef.current.width !== srcCanvas.width ||
        origCopyRef.current.height !== srcCanvas.height
      ) {
        origCopyRef.current.width = srcCanvas.width;
        origCopyRef.current.height = srcCanvas.height;
      }
      const ctx = origCopyRef.current.getContext('2d');
      ctx?.drawImage(srcCanvas, 0, 0);
    }
    const useHdrRetinal = Boolean(useHdrOut && result.compensatedRetinalLinearRgba);
    if (!useHdrOut) {
      paintRgbaToCanvas(displayedRef.current, result.displayedRgba, resW, resH);
    }
    paintRgbaToCanvas(unmodRetinalRef.current, result.unmodifiedRetinalRgba, resW, resH);
    if (!useHdrRetinal) {
      paintRgbaToCanvas(compRetinalRef.current, result.compensatedRetinalRgba, resW, resH);
    }
    if (viewLayout === 'split-swipe') {
      if (splitTarget === 'retinal') {
        paintRgbaToCanvas(splitLeftRef.current, result.unmodifiedRetinalRgba, resW, resH);
        if (!useHdrRetinal) {
          paintRgbaToCanvas(splitRightRef.current, result.compensatedRetinalRgba, resW, resH);
        }
      } else {
        if (srcCanvas && splitLeftRef.current) {
          if (
            splitLeftRef.current.width !== srcCanvas.width ||
            splitLeftRef.current.height !== srcCanvas.height
          ) {
            splitLeftRef.current.width = srcCanvas.width;
            splitLeftRef.current.height = srcCanvas.height;
          }
          splitLeftRef.current.getContext('2d')?.drawImage(srcCanvas, 0, 0);
        }
        if (!useHdrOut) {
          paintRgbaToCanvas(splitRightRef.current, result.displayedRgba, resW, resH);
        }
      }
    }
    if (result.otherEyeRetinalRgba) {
      paintRgbaToCanvas(otherEyeRetinalRef.current, result.otherEyeRetinalRgba, resW, resH);
    }
  }, [result, viewLayout, splitTarget, sourceCanvasRef, useHdrOut]);

  // Render typographic accessibility baseline for Direct Real-Eye comparison
  useEffect(() => {
    if (viewLayout !== 'direct-uncorrected' || !typoBaselineRef.current || !psf) return;
    renderStimulusToCanvas(typoBaselineRef.current, {
      stimulusId,
      width: canvasW,
      height: canvasH,
      renderScale,
      polarity: config.polarity,
      pixelsPerDegree: psf.residual.pixelsPerDegree,
      typographyMode: typoCompare,
      customText,
      uploadedImage,
    });
  }, [viewLayout, stimulusId, config.polarity, psf, typoCompare, customText, uploadedImage, renderScale]);

  // Track actual rendered content-box CSS scale vs backing pixel width on displayed canvas
  useEffect(() => {
    const el = displayedRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const measure = () => {
      const contentW = el.clientWidth || el.getBoundingClientRect().width;
      if (contentW > 0) {
        setRenderedCssScale(contentW / canvasW);
      }
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [viewLayout, physicalScaleLock, result]);

  // Real-Time WebGL2 GPU shader preview & frame latency telemetry
  // Legibility-RT design ensemble for the live shader (generated once per optical config); built by
  // the same helper as every other execution path, so it is the real-time tier's ±0.25 D ensemble
  const liveEnsemble = useMemo(() => {
    if (viewLayout !== 'webgl-live' || !isLegibilityAlgorithm(algorithmId) || !activePreviewPsf) {
      return null;
    }
    // Ensemble members must share the scale of the PSF they surround (worker preview PSF or CSS-scale fallback)
    const psfScale = result?.previewPsf ? Math.max(1, result.renderScale ?? 1) : 1;
    const previewConfig =
      psfScale > 1 ? { ...config, displayPpi: config.displayPpi * psfScale } : config;
    return legibilityContextEnsemble('legibility-realtime', previewConfig, activePreviewPsf.size, activePreviewPsf) ?? null;
  }, [viewLayout, algorithmId, activePreviewPsf, config, result]);

  useEffect(() => {
    if (viewLayout !== 'webgl-live') {
      webglRendererRef.current?.dispose();
      webglRendererRef.current = null;
      setWebgl1080Stats(null);
      return;
    }
    const canvas = webglCanvasRef.current;
    const srcCanvas = sourceCanvasRef.current;
    const activePsf = result?.previewPsf ?? psf;
    if (!canvas || !srcCanvas || !activePsf) return;

    if (!webglRendererRef.current) {
      webglRendererRef.current = new WebGl2PrecompRenderer(canvas);
    }
    // Live shader runs the Legibility real-time kernel (the single-pass GPU tier of the Legibility design)
    // whenever either Legibility tier is selected, otherwise the per-channel RT-FIR kernel.
    const useLegibilityKernel = isLegibilityAlgorithm(algorithmId) && liveEnsemble !== null;
    const firSize = useLegibilityKernel ? resolveLegibilityFirSize(activePsf) : resolveScaledFirSize(15, renderScale);
    const kernel = useLegibilityKernel
      ? buildLegibilityRealtimeKernel(
          activePsf,
          algoParams.strength,
          config.displayLuminanceCdM2,
          liveEnsemble ?? undefined,
          effectiveMaxDisplayRadiance,
          renderScale,
          firSize
        )
      : designCompactInverseKernel(
          activePsf,
          algoParams,
          config.displayLuminanceCdM2,
          firSize,
          effectiveMaxDisplayRadiance,
          renderScale
        );
    const stats = webglRendererRef.current.render(srcCanvas, kernel, webglBlend, 24);
    setWebglStats(stats);
    setLiveKernelLabel(
      useLegibilityKernel
        ? `Legibility-RT ${kernel.size}×${kernel.size} (luminance-only, ±0.25 D robust)`
        : `RT-FIR ${kernel.size}×${kernel.size} (per-channel CSF-regularised)`
    );
  }, [
    viewLayout,
    psf,
    algoParams,
    config.displayLuminanceCdM2,
    webglBlend,
    result,
    sourceCanvasRef,
    effectiveMaxDisplayRadiance,
    renderScale,
    algorithmId,
    liveEnsemble,
  ]);

  const run1080pStressMicrobenchmark = () => {
    const srcCanvas = sourceCanvasRef.current;
    if (!srcCanvas || !psf) return;
    const offSrc = document.createElement('canvas');
    offSrc.width = 1920;
    offSrc.height = 1080;
    const octx = offSrc.getContext('2d');
    octx?.drawImage(srcCanvas, 0, 0, 1920, 1080);

    const offGl = document.createElement('canvas');
    offGl.width = 1920;
    offGl.height = 1080;
    const bench = new WebGl2PrecompRenderer(offGl);
    const kernel = designCompactInverseKernel(psf, algoParams, config.displayLuminanceCdM2, 15);
    const stats = bench.render(offSrc, kernel, webglBlend, 10);
    bench.dispose();
    setWebgl1080Stats(stats);
  };

  useEffect(() => {
    return () => {
      webglRendererRef.current?.dispose();
    };
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    if (!file.type.startsWith('image/')) {
      setUploadError('Unsupported file type. Please choose a local PNG, JPG, or WebP image.');
      return;
    }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      if (img.naturalWidth === 0 || img.naturalHeight === 0) {
        setUploadError('The selected image has zero dimensions and could not be decoded.');
        return;
      }
      onUploadImage(img);
      onChangeStimulus('uploaded-image');
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setUploadError('Failed to decode the selected image file.');
    };
    img.src = url;
    e.target.value = '';
  };

  const activeAlgName = ALGORITHM_CATALOG.find((a) => a.id === algorithmId)?.shortName ?? algorithmId;
  // A 'reading' preview (from the consumer views) carries no fidelity metrics; hide them until the
  // Lab's own 'full' preview arrives instead of showing NaN.
  const hasFullMetrics = result?.metricsDetail !== 'reading';
  const um = hasFullMetrics ? result?.unmodifiedMetrics : undefined;
  const cm = hasFullMetrics ? result?.compensatedMetrics : undefined;

  const deltaFmt = (val: number, unit = '', scale = 1, invert = false) => {
    const d = val * scale;
    const good = invert ? d <= 0 : d >= 0;
    const sign = d >= 0 ? '+' : '';
    return (
      <span className={good ? 'delta-pos' : 'delta-neg'}>
        ({sign}
        {d.toFixed(scale === 100 ? 1 : 2)}
        {unit})
      </span>
    );
  };

  return (
    <div className="workspace">
      {/* Top Stimulus & View Toolbar */}
      <div className="toolbar-card">
        <div className="toolbar-row">
          <div className="stimulus-pills" role="tablist" aria-label="Test stimuli">
            {STIMULUS_CATALOG.map((s) => (
              <button
                key={s.id}
                type="button"
                className={stimulusId === s.id ? 'pill active' : 'pill'}
                onClick={() => onChangeStimulus(s.id)}
                title={s.description}
              >
                {s.shortLabel}
              </button>
            ))}
          </div>

          <label className="btn-secondary btn-sm upload-btn">
            <Upload size={14} /> Local Image
            <input type="file" accept="image/*" hidden onChange={handleFileUpload} />
          </label>
        </div>

        {stimulusId === 'custom-text' && (
          <div className="custom-text-bar">
            <textarea
              rows={2}
              value={customText}
              onChange={(e) => onChangeCustomText(e.target.value)}
              placeholder="Type custom text, dosages, equations, or numbers (processed 100% locally)..."
            />
          </div>
        )}

        {uploadError && (
          <div className="callout-warn" style={{ marginTop: 8 }}>
            <span>{uploadError}</span>
          </div>
        )}

        <div className="toolbar-row toolbar-sub">
          <div className="segmented" role="group" aria-label="Inspection view mode">
            <button
              type="button"
              className={viewLayout === 'retinal-quad' ? 'active' : ''}
              onClick={() => setViewLayout('retinal-quad')}
            >
              <Layers size={14} /> Retinal Simulation (4-Up)
            </button>
            <button
              type="button"
              className={viewLayout === 'direct-uncorrected' ? 'active' : ''}
              onClick={() => setViewLayout('direct-uncorrected')}
            >
              <Eye size={14} /> Direct Real-Eye View
            </button>
            <button
              type="button"
              className={viewLayout === 'split-swipe' ? 'active' : ''}
              onClick={() => setViewLayout('split-swipe')}
            >
              <SplitSquareHorizontal size={14} /> Split Curtain
            </button>
            <button
              type="button"
              className={viewLayout === 'webgl-live' ? 'active' : ''}
              onClick={() => setViewLayout('webgl-live')}
            >
              <Cpu size={14} /> Live WebGL2 GPU
            </button>
          </div>

          <div className="toolbar-status">
            {isComputing ? (
              <span className="status-computing">Computing linear-light optics…</span>
            ) : (
              cm && (
                <span className="mono status-ready">
                  {activeAlgName} • {cm.computeTimeMs.toFixed(0)} ms
                  {result && result.iterationsUsed > 1 ? ` (${result.iterationsUsed} iters)` : ''}
                  {result?.computeBackend === 'webgpu' ? ' · WebGPU' : ' · CPU'}
                  {result?.computeFallbackReason ? ` (${result.computeFallbackReason})` : ''}
                </span>
              )
            )}
          </div>
        </div>

        {hdrCaps && effectiveHdrState && (
          <div className="toolbar-row toolbar-sub lab-hdr-bar">
            <div className="btn-group">
              <span className="mono" style={{ fontSize: '0.8125rem' }}>
                <strong>Luminance Headroom:</strong> {effectiveHdrState.shortLabel}
                {effectiveHdrState.usesHdrPresentation ? ` (${hdrCaps.backend})` : ''}
              </span>
              {hdrCaps.canPresentHdr && onToggleHdr && (
                <button
                  type="button"
                  className="btn-ghost btn-xs"
                  onClick={() => onToggleHdr(!hdrEnabled)}
                >
                  {hdrEnabled ? 'Switch to SDR (1×)' : 'Enable HDR'}
                </button>
              )}
              {!hdrCaps.canPresentHdr && onToggleHdrSimulateOnSdr && (
                <label className="checkbox-inline" style={{ fontSize: '0.8125rem' }}>
                  <input
                    type="checkbox"
                    checked={hdrSimulateOnSdr}
                    onChange={(e) => onToggleHdrSimulateOnSdr(e.target.checked)}
                  />
                  <span>Simulate HDR headroom in retinal model</span>
                </label>
              )}
              {effectiveMaxDisplayRadiance > 1.001 && onChangeHdrHeadroomCap && (
                <label className="inline-range" style={{ fontSize: '0.8125rem' }}>
                  <span>Cap: {hdrHeadroomCap.toFixed(1)}×</span>
                  <input
                    type="range"
                    min={1.5}
                    max={8.0}
                    step={0.5}
                    value={hdrHeadroomCap}
                    onChange={(e) => onChangeHdrHeadroomCap(parseFloat(e.target.value))}
                  />
                </label>
              )}
              {hdrCaps.canPresentHdr &&
                hdrCaps.canRequestScreenDetails &&
                !hdrCaps.detectedHeadroom &&
                onDetectScreenHeadroom && (
                  <button
                    type="button"
                    className="btn-ghost btn-xs"
                    onClick={onDetectScreenHeadroom}
                  >
                    Detect OS headroom
                  </button>
                )}
            </div>
            {result && effectiveMaxDisplayRadiance > 1.001 && (
              <span className="badge badge-ok mono">
                Disp peak {result.peakRadiance.toFixed(2)}× SDR •{' '}
                {(result.hdrPixelFraction * 100).toFixed(1)}% px &gt; 1.0
                {cm?.retinalPeakRadiance && cm.retinalPeakRadiance > 1.01
                  ? ` • Retinal peak ${cm.retinalPeakRadiance.toFixed(2)}×`
                  : ''}
              </span>
            )}
          </div>
        )}
      </div>

      {/* Optical Model Reliability Banner using the actual active HiDPI preview PSF */}
      {activePreviewPsf && activePreviewPsf.modelReliability !== 'reliable' && (
        <div
          className={
            activePreviewPsf.modelReliability === 'unreliable' ? 'callout-danger' : 'callout-warn'
          }
          role="alert"
        >
          <AlertTriangle size={16} />
          <div>
            <strong>
              Optical Model {activePreviewPsf.modelReliability === 'unreliable' ? 'UNRELIABLE' : 'Degraded'} (
              {(activePreviewPsf.capturedEnergyFraction * 100).toFixed(1)}% PSF energy captured
              {renderScale > 1 ? ` at ${renderScale}× HiDPI` : ''}
              {!activePreviewPsf.nyquistSafe
                ? `, phase step ${activePreviewPsf.maxPhaseStepRad.toFixed(2)} rad ≥ π`
                : ''}
              ):
            </strong>{' '}
            {activePreviewPsf.reliabilityNotes.join(' ')}{' '}
            Simulated retinal projections, compensation filters, and KPI scores below are{' '}
            <strong>
              {activePreviewPsf.modelReliability === 'unreliable'
                ? 'not physically valid for ranking or quantitative interpretation'
                : 'subject to boundary/kernel approximation error'}
            </strong>
            .
          </div>
        </div>
      )}

      {previewStale && (
        <div className="inline-alert">
          <AlertTriangle size={14} />
          <span>Updating preview and metrics for your latest optical/algorithm settings…</span>
        </div>
      )}

      {/* Main Visual Stage */}
      <div className={previewStale ? 'preview-stale' : undefined}>
      {viewLayout === 'retinal-quad' && (
        <>
          <div className="quad-grid">
            <figure className="canvas-card">
              <figcaption>
                <strong>1. Original Content (Ground Truth)</strong>
                <span className="tag">Ideal Emmetropic Reference</span>
              </figcaption>
              <canvas ref={origCopyRef} width={backingW} height={backingH} />
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>2. Unmodified → Simulated Retinal View</strong>
                <span className="tag tag-muted">Identical Optical PSF</span>
              </figcaption>
              <canvas ref={unmodRetinalRef} width={backingW} height={backingH} />
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>3. Displayed Signal ({activeAlgName})</strong>
                <span className="tag tag-info">
                  {effectiveMaxDisplayRadiance > 1.001
                    ? `Physical [0, ${effectiveMaxDisplayRadiance.toFixed(1)}×] HDR`
                    : 'Physical [0, 1] Linear Output'}
                </span>
              </figcaption>
              <HdrCanvas
                outerCanvasRef={displayedRef}
                width={backingW}
                height={backingH}
                renderScale={renderScale}
                useHdrPresentation={useHdrOut}
                hdrBackend={hdrCaps?.backend ?? 'sdr-2d'}
                webgl2HdrFallbackAvailable={hdrCaps?.webgl2HdrFallbackAvailable ?? false}
                onPresentationFallback={onHdrPresentationFallback}
                linearRgba={result?.displayedLinearRgba}
                srgbRgba={result?.displayedRgba}
                frameWidth={result?.width ?? backingW}
                frameHeight={result?.height ?? backingH}
              />
            </figure>

            <figure className="canvas-card canvas-card-accent">
              <figcaption>
                <strong>4. Compensated → Simulated Retinal View</strong>
                <span className="tag tag-ok">
                  {cm?.retinalPeakRadiance && cm.retinalPeakRadiance > 1.02
                    ? `Same PSF · Peak ${cm.retinalPeakRadiance.toFixed(2)}×`
                    : 'Same Optical PSF Applied'}
                </span>
              </figcaption>
              {useHdrOut && result?.compensatedRetinalLinearRgba ? (
                <HdrCanvas
                  outerCanvasRef={compRetinalRef}
                  width={backingW}
                  height={backingH}
                  renderScale={renderScale}
                  useHdrPresentation={true}
                  hdrBackend={hdrCaps?.backend ?? 'sdr-2d'}
                  webgl2HdrFallbackAvailable={hdrCaps?.webgl2HdrFallbackAvailable ?? false}
                  onPresentationFallback={onHdrPresentationFallback}
                  linearRgba={result.compensatedRetinalLinearRgba}
                  srgbRgba={result.compensatedRetinalRgba}
                  frameWidth={result.width}
                  frameHeight={result.height}
                />
              ) : (
                <canvas ref={compRetinalRef} width={backingW} height={backingH} />
              )}
            </figure>
          </div>

          {config.otherEye && (
            <div className="binocular-strip">
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={simulateOtherEye}
                  onChange={(e) => onToggleOtherEye(e.target.checked)}
                />
                <span>
                  Also simulate <strong>Fellow Eye</strong> viewing this exact same displayed filter
                  ({config.otherEye.sphereD.toFixed(2)} / {config.otherEye.cylinderD.toFixed(2)} D)
                </span>
              </label>
              {simulateOtherEye && result?.otherEyeRetinalRgba && (
                <figure className="canvas-card fellow-card">
                  <figcaption>
                    <strong>Fellow Eye Simulated Retinal View (Shared 2D Display)</strong>
                    <span className="tag tag-warn">Binocular Mismatch Check</span>
                  </figcaption>
                  <canvas ref={otherEyeRetinalRef} width={backingW} height={backingH} />
                </figure>
              )}
            </div>
          )}
        </>
      )}

      {viewLayout === 'direct-uncorrected' && (
        <div className="direct-view-section">
          <div className="callout-info">
            <div>
              <strong>Direct Real-Eye Viewing Protocol:</strong> Remove your corrective eyewear and
              position your eyes at your configured viewing distance (
              <span className="mono">{config.viewingDistanceCm} cm</span>). Keep{' '}
              <strong>1:1 Physical Scale</strong> enabled so display pixel density matches the modeled
              PSF angular pitch ({psf ? `${psf.residual.pixelsPerDegree.toFixed(1)} px/deg` : '—'}).
            </div>
          </div>

          <div className="direct-toolbar">
            <div className="btn-group">
              <span>Accessibility baseline:</span>
              <div className="segmented-xs">
                <button
                  type="button"
                  className={typoCompare === 'bold-tracked' ? 'active' : ''}
                  onClick={() => setTypoCompare('bold-tracked')}
                >
                  Bold + Wider Tracking
                </button>
                <button
                  type="button"
                  className={typoCompare === 'magnified-135' ? 'active' : ''}
                  onClick={() => setTypoCompare('magnified-135')}
                >
                  1.32× Magnified Text
                </button>
              </div>
            </div>

            <div className="btn-group">
              <label className="checkbox-inline">
                <input
                  type="checkbox"
                  checked={physicalScaleLock}
                  onChange={(e) => setPhysicalScaleLock(e.target.checked)}
                />
                <span>Lock 1:1 CSS Pixels ({canvasW}×{canvasH})</span>
              </label>
              <span
                className={
                  Math.abs(renderedCssScale - 1) < 0.01 ? 'badge badge-ok mono' : 'badge badge-warn mono'
                }
              >
                CSS scale: {renderedCssScale.toFixed(2)}×
                {Math.abs(renderedCssScale - 1) < 0.01 ? ' (1:1 exact)' : ' (scaled!)'}
              </span>
              {calibrationStatus && !calibrationStatus.isValidPhysicalScale && onOpenCalibration && (
                <button type="button" className="btn-ghost btn-xs" onClick={onOpenCalibration}>
                  {calibrationStatus.shortLabel} — Calibrate →
                </button>
              )}
            </div>
          </div>

          <div className={physicalScaleLock ? 'physical-trio-grid' : 'trio-grid'}>
            <figure className="canvas-card">
              <figcaption>
                <strong>Unmodified Display</strong>
                <span className="tag tag-muted">Baseline</span>
              </figcaption>
              <div className={physicalScaleLock ? 'physical-canvas-frame' : undefined}>
                <div className={physicalScaleLock ? 'canvas-bezel' : undefined}>
                  <canvas
                    ref={origCopyRef}
                    width={backingW}
                    height={backingH}
                    data-render-scale={renderScale}
                    className={physicalScaleLock ? 'physical-canvas-exact' : undefined}
                    style={physicalScaleLock ? { width: `${canvasW}px`, height: `${canvasH}px` } : undefined}
                  />
                </div>
              </div>
            </figure>

            <figure className="canvas-card canvas-card-accent">
              <figcaption>
                <strong>ClearSight Displayed ({activeAlgName})</strong>
                <span className="tag tag-info">Zero Layout Reflow</span>
              </figcaption>
              <div className={physicalScaleLock ? 'physical-canvas-frame' : undefined}>
                <div className={physicalScaleLock ? 'canvas-bezel canvas-bezel-accent' : undefined}>
                  <HdrCanvas
                    outerCanvasRef={displayedRef}
                    width={backingW}
                    height={backingH}
                    cssWidth={physicalScaleLock ? canvasW : undefined}
                    cssHeight={physicalScaleLock ? canvasH : undefined}
                    renderScale={renderScale}
                    useHdrPresentation={useHdrOut}
                    hdrBackend={hdrCaps?.backend ?? 'sdr-2d'}
                    webgl2HdrFallbackAvailable={hdrCaps?.webgl2HdrFallbackAvailable ?? false}
                    onPresentationFallback={onHdrPresentationFallback}
                    linearRgba={result?.displayedLinearRgba}
                    srgbRgba={result?.displayedRgba}
                    frameWidth={result?.width ?? backingW}
                    frameHeight={result?.height ?? backingH}
                    className={physicalScaleLock ? 'physical-canvas-exact' : undefined}
                  />
                </div>
              </div>
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>
                  Accessibility Baseline (
                  {typoCompare === 'bold-tracked' ? 'Bold + Tracking' : '1.32× Magnified'})
                </strong>
                <span className="tag tag-ok">Non-Optical Baseline</span>
              </figcaption>
              <div className={physicalScaleLock ? 'physical-canvas-frame' : undefined}>
                <div className={physicalScaleLock ? 'canvas-bezel' : undefined}>
                  <canvas
                    ref={typoBaselineRef}
                    width={backingW}
                    height={backingH}
                    data-render-scale={renderScale}
                    className={physicalScaleLock ? 'physical-canvas-exact' : undefined}
                    style={physicalScaleLock ? { width: `${canvasW}px`, height: `${canvasH}px` } : undefined}
                  />
                </div>
              </div>
            </figure>
          </div>
        </div>
      )}

      {viewLayout === 'split-swipe' && (
        <div className="split-section">
          <div className="split-controls">
            <div className="segmented-xs">
              <button
                type="button"
                className={splitTarget === 'retinal' ? 'active' : ''}
                onClick={() => setSplitTarget('retinal')}
              >
                Compare Simulated Retinal Views
              </button>
              <button
                type="button"
                className={splitTarget === 'displayed' ? 'active' : ''}
                onClick={() => setSplitTarget('displayed')}
              >
                Compare Direct Displayed Signals
              </button>
            </div>
            <label className="split-slider-label">
              <span>Divider: {splitPos}%</span>
              <input
                type="range"
                min={5}
                max={95}
                value={splitPos}
                onChange={(e) => setSplitPos(parseInt(e.target.value, 10))}
              />
            </label>
          </div>

          <div className="physical-canvas-frame">
            <div className="split-stage" style={{ width: `${canvasW}px`, height: `${canvasH}px` }}>
              {/* Base layer: Left (Unmodified) */}
              <canvas
                ref={splitLeftRef}
                width={backingW}
                height={backingH}
                data-render-scale={renderScale}
                className="split-canvas"
                data-split-layer="left"
                data-split-target={splitTarget}
              />
              {/* Top layer clipped from left to right: Right (Compensated) */}
              {useHdrOut &&
              ((splitTarget === 'displayed' && result?.displayedLinearRgba) ||
                (splitTarget === 'retinal' && result?.compensatedRetinalLinearRgba)) ? (
                <HdrCanvas
                  outerCanvasRef={splitRightRef}
                  width={backingW}
                  height={backingH}
                  cssWidth={canvasW}
                  cssHeight={canvasH}
                  renderScale={renderScale}
                  useHdrPresentation={true}
                  hdrBackend={hdrCaps?.backend ?? 'sdr-2d'}
                  webgl2HdrFallbackAvailable={hdrCaps?.webgl2HdrFallbackAvailable ?? false}
                  onPresentationFallback={onHdrPresentationFallback}
                  linearRgba={
                    splitTarget === 'displayed'
                      ? result?.displayedLinearRgba
                      : result?.compensatedRetinalLinearRgba
                  }
                  srgbRgba={
                    splitTarget === 'displayed'
                      ? result?.displayedRgba
                      : result?.compensatedRetinalRgba
                  }
                  frameWidth={result?.width ?? backingW}
                  frameHeight={result?.height ?? backingH}
                  className="split-canvas split-overlay"
                  data-split-layer="right"
                  data-split-target={splitTarget}
                  style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
                />
              ) : (
                <canvas
                  ref={splitRightRef}
                  width={backingW}
                  height={backingH}
                  data-render-scale={renderScale}
                  className="split-canvas split-overlay"
                  data-split-layer="right"
                  data-split-target={splitTarget}
                  style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
                />
              )}
              <div className="split-divider" style={{ left: `${splitPos}%` }}>
                <span className="split-label split-left">
                  {splitTarget === 'retinal' ? 'Unmodified Retinal' : 'Original Displayed'}
                </span>
                <span className="split-label split-right">
                  {splitTarget === 'retinal'
                    ? `${activeAlgName} Retinal`
                    : `${activeAlgName} Displayed`}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {viewLayout === 'webgl-live' && (
        <div className="webgl-section">
          <div className="callout-info">
            <div>
              <strong>WebGL2 Shader Microbenchmark Prototype (Not End-to-End Mobile Timing):</strong>{' '}
              Executes a single-pass linear-light 15–29-tap spatial <strong>convolution</strong> shader on
              your host GPU (Legibility-RT kernel when a Legibility tier is selected, otherwise RT-FIR). Reported timings isolate browser texture-upload + fragment draw only and
              do <em>not</em> include Android MediaProjection capture, compositor sync, or mobile
              thermal/memory overhead. Compact 15×15 kernels work best when blur diameter ≤ 15 px.
            </div>
          </div>
          {liveKernelLabel && (
            <p className="webgl-live-kernel" aria-live="polite">
              Live kernel: {liveKernelLabel}
            </p>
          )}

          <div className="webgl-controls">
            <label className="control-inline">
              <span>Live Filter Blend: {Math.round(webglBlend * 100)}%</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={webglBlend}
                onChange={(e) => setWebglBlend(parseFloat(e.target.value))}
              />
            </label>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={run1080pStressMicrobenchmark}
            >
              Run 1920×1080 Draw Microbenchmark
            </button>
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => {
                setParityReport(runBrowserParityVerification());
                void runWebGpuParityVerification()
                  .then(setWebGpuParityReport)
                  .catch((err: unknown) => {
                    setWebGpuParityReport({
                      supported: false,
                      adapterLabel: `Error: ${err instanceof Error ? err.message : String(err)}`,
                      rows: [],
                      allPassed: false,
                    });
                  });
              }}
            >
              Run GPU &amp; Canvas Parity Self-Test
            </button>
          </div>

          {parityReport && (
            <div className={parityReport.allPassed ? 'callout-ok' : 'callout-danger'}>
              <div>
                <strong>
                  Browser GPU &amp; Canvas Parity Self-Test:{' '}
                  {parityReport.allPassed ? 'ALL PASSED' : 'FAILED'}
                </strong>{' '}
                <span className="mono">
                  (GPU: {parityReport.rendererInfo})
                </span>
                <div className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                  Strength=0 max err: {parityReport.zeroStrengthMaxByteErr}/255 • Blend=0 max err:{' '}
                  {parityReport.zeroBlendMaxByteErr}/255 • Asymmetric Coma GPU vs CPU max err:{' '}
                  {parityReport.asymmetricComaMaxByteErr}/255 (mean{' '}
                  {parityReport.asymmetricComaMeanByteErr.toFixed(3)}, centroid Δ=
                  {parityReport.asymmetricComaCentroidDiffPx.toFixed(4)} px) • WebGL2 HDR row-map:{' '}
                  {parityReport.webgl2HdrRowMappingSupported
                    ? `${parityReport.webgl2HdrRowMappingPassed ? 'PASS' : 'FAIL'} (max err ${parityReport.webgl2HdrRowMappingMaxErr.toExponential(1)})`
                    : 'N/A'}{' '}
                  • MNREAD 390px viewport canvas width: {parityReport.mnreadNarrowCanvasWidth}px
                  (scroll=
                  {String(parityReport.mnreadRequiresHorizontalScroll)}, clipped=
                  {String(parityReport.mnreadClippedAtHardCeiling)}, rightInkOk=
                  {String(parityReport.mnreadRightmostInkBeforeMargin)}) • Landolt C low-PPD
                  displayLimited={String(parityReport.landoltDisplayLimitedDetected)} (actual{' '}
                  {parityReport.landoltActualLogMarWhenClamped.toFixed(2)} logMAR)
                </div>
                {webGpuParityReport && (
                  <div className="mono" style={{ fontSize: 11.5, marginTop: 6 }}>
                    <strong>
                      WebGPU Compute vs. CPU Reference ({webGpuParityReport.adapterLabel}):{' '}
                      {!webGpuParityReport.supported
                        ? 'Not available in this browser (CPU worker active)'
                        : webGpuParityReport.allPassed
                          ? 'ALL PASSED'
                          : 'MISMATCH'}
                    </strong>
                    {webGpuParityReport.supported &&
                      webGpuParityReport.rows.map((r) => (
                        <div key={r.label}>
                          • {r.label}: disp err {r.maxDisplayedByteErr}/255, ret err{' '}
                          {r.maxRetinalByteErr}/255, SSIM Δ {r.maxMetricSsimErr.toFixed(4)}, diag{' '}
                          {r.diagnosticsMatch ? 'OK' : 'DIFF'}
                          {r.hdrMaxRadiance > 1
                            ? `, lin err ${r.maxLinearHdrErr.toExponential(2)}`
                            : ''}{' '}
                          ({r.gpuMs.toFixed(1)} ms GPU vs {r.cpuMs.toFixed(1)} ms CPU)
                        </div>
                      ))}
                  </div>
                )}
              </div>
            </div>
          )}

          {webglStats && (
            <div className="gpu-badges">
              <span className="badge badge-ok mono">
                {webglStats.supported
                  ? `${backingW}×${backingH} Draw: ${webglStats.gpuFrameTimeMs < 0.1 ? '<0.10' : webglStats.gpuFrameTimeMs.toFixed(2)} ms • Upload+Draw: ${webglStats.uploadAndDrawMs.toFixed(2)} ms`
                  : 'WebGL2 Unavailable'}
              </span>
              {webgl1080Stats && webgl1080Stats.supported && (
                <span className="badge badge-warn mono">
                  1920×1080 Draw: {webgl1080Stats.gpuFrameTimeMs.toFixed(2)} ms • Upload+Draw:{' '}
                  {webgl1080Stats.uploadAndDrawMs.toFixed(2)} ms
                </span>
              )}
              <span className="badge badge-muted">{webglStats.rendererInfo}</span>
            </div>
          )}

          <figure className="canvas-card webgl-card">
            <figcaption>
              <strong>
                Live WebGL2 Linear-Light Output ({canvasW}×{canvasH} CSS px
                {renderScale > 1 ? ` · ${backingW}×${backingH} ${renderScale}× HiDPI` : ', 1:1 CSS px'})
              </strong>
              <span className="tag tag-ok">15×15 RGB FIR Convolution Shader</span>
            </figcaption>
            <div className="physical-canvas-frame">
              <div className="canvas-bezel canvas-bezel-accent">
                <canvas
                  ref={webglCanvasRef}
                  width={backingW}
                  height={backingH}
                  data-render-scale={renderScale}
                  className={`physical-canvas-exact ${
                    effectiveMaxDisplayRadiance > 1.001 && hdrCaps?.canPresentHdr
                      ? 'hdr-canvas-surface'
                      : ''
                  }`}
                  style={{ width: `${canvasW}px`, height: `${canvasH}px` }}
                />
              </div>
            </div>
          </figure>
        </div>
      )}

      {/* Honest Simulated Retinal Metrics Strip */}
      {um && cm && result && (
        <section className="metrics-strip">
          <div className="metrics-strip-header">
            <h3>
              Simulated Retinal &amp; Physicality Metrics{' '}
              {activePreviewPsf && activePreviewPsf.modelReliability !== 'reliable' && (
                <span
                  className={
                    activePreviewPsf.modelReliability === 'unreliable'
                      ? 'badge badge-danger'
                      : 'badge badge-warn'
                  }
                >
                  Model {activePreviewPsf.modelReliability} (
                  {(activePreviewPsf.capturedEnergyFraction * 100).toFixed(0)}% PSF)
                </span>
              )}
            </h3>
            <span className="metrics-caveat">
              Model-predicted retinal projection (not a substitute for uncorrected human reading tests — use the Readability Lab tab to test real eyes)
            </span>
            {isLegibilityAlgorithm(algorithmId) && (
              <span className="metrics-caveat">
                Legibility lowers contrast on purpose, so PSNR, SSIM and CSF fidelity (which score
                similarity to the original image) understate it. They are not legibility measures;
                its design is judged with the simulated letter-acuity observer.
              </span>
            )}
          </div>
          <div className="kpi-grid">
            <div className="kpi-card">
              <span className="kpi-label">Retinal SSIM</span>
              <strong className="mono">{cm.ssim.toFixed(3)}</strong>
              <span className="kpi-sub">
                vs {um.ssim.toFixed(3)} {deltaFmt(cm.ssim - um.ssim)}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Barten CSF Fidelity</span>
              <strong className="mono">{cm.csfFidelityScore.toFixed(3)}</strong>
              <span className="kpi-sub">
                vs {um.csfFidelityScore.toFixed(3)}{' '}
                {deltaFmt(cm.csfFidelityScore - um.csfFidelityScore)}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Edge Sharpness Recovery</span>
              <strong className="mono">{(cm.edgeSharpnessRatio * 100).toFixed(1)}%</strong>
              <span className="kpi-sub">
                vs {(um.edgeSharpnessRatio * 100).toFixed(1)}%{' '}
                {deltaFmt(cm.edgeSharpnessRatio - um.edgeSharpnessRatio, '%', 100)}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Contrast Retention</span>
              <strong className="mono">{(cm.contrastRetentionRatio * 100).toFixed(1)}%</strong>
              <span className="kpi-sub">
                vs {(um.contrastRetentionRatio * 100).toFixed(1)}%{' '}
                {deltaFmt(cm.contrastRetentionRatio - um.contrastRetentionRatio, '%', 100)}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Ringing Overshoot</span>
              <strong className="mono">{(cm.ringingOvershootIndex * 100).toFixed(2)}%</strong>
              <span className="kpi-sub">
                vs {(um.ringingOvershootIndex * 100).toFixed(2)}%{' '}
                {deltaFmt(cm.ringingOvershootIndex - um.ringingOvershootIndex, '%', 100, true)}
              </span>
            </div>
            <div className="kpi-card">
              <span className="kpi-label">Dynamic Range & Clip</span>
              <strong className="mono">
                [{result.preClipMin.toFixed(2)}, {result.preClipMax.toFixed(2)}]
              </strong>
              <span className="kpi-sub">
                Clipped: {(cm.clippedDisplayedFraction * 100).toFixed(1)}%
              </span>
            </div>
          </div>
        </section>
      )}
      </div>
    </div>
  );
};
