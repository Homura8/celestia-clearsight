import React, { useEffect, useRef, useState } from 'react';
import {
  AlgorithmId,
  AlgorithmParams,
  ALGORITHM_CATALOG,
  designCompactInverseKernel,
} from '../../algorithms';
import { WebGl2PrecompRenderer, WebGlRenderStats } from '../../gpu/webglFilter';
import { OpticalConfig, PsfResult } from '../../optics';
import {
  renderStimulusToCanvas,
  STIMULUS_CATALOG,
  StimulusId,
  TypographicBaselineMode,
} from '../../stimuli/generators';
import type { SingleProcessResponse } from '../../worker/computeWorker';
import { Upload, Cpu, Eye, SplitSquareHorizontal, Layers } from 'lucide-react';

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
  result: SingleProcessResponse | null;
  psf: PsfResult | null;
  isComputing: boolean;
  simulateOtherEye: boolean;
  onToggleOtherEye: (v: boolean) => void;
}

type ViewLayout = 'retinal-quad' | 'direct-uncorrected' | 'split-swipe' | 'webgl-live';

function paintRgbaToCanvas(
  canvas: HTMLCanvasElement | null,
  rgba: Uint8ClampedArray | null | undefined,
  width: number,
  height: number
) {
  if (!canvas || !rgba) return;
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
  result,
  psf,
  isComputing,
  simulateOtherEye,
  onToggleOtherEye,
}) => {
  const [viewLayout, setViewLayout] = useState<ViewLayout>('retinal-quad');
  const [splitPos, setSplitPos] = useState(50);
  const [splitTarget, setSplitTarget] = useState<'retinal' | 'displayed'>('retinal');
  const [typoCompare, setTypoCompare] = useState<TypographicBaselineMode>('bold-tracked');
  const [webglBlend, setWebglBlend] = useState(1.0);
  const [webglStats, setWebglStats] = useState<WebGlRenderStats | null>(null);

  const origCopyRef = useRef<HTMLCanvasElement | null>(null);
  const displayedRef = useRef<HTMLCanvasElement | null>(null);
  const unmodRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const compRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const otherEyeRetinalRef = useRef<HTMLCanvasElement | null>(null);
  const typoBaselineRef = useRef<HTMLCanvasElement | null>(null);
  const webglCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const webglRendererRef = useRef<WebGl2PrecompRenderer | null>(null);

  const canvasW = 448;
  const canvasH = 336;

  // Paint worker outputs onto visible canvases whenever result or viewLayout changes
  useEffect(() => {
    if (!result) return;
    const srcCanvas = sourceCanvasRef.current;
    if (srcCanvas && origCopyRef.current) {
      origCopyRef.current.width = canvasW;
      origCopyRef.current.height = canvasH;
      const ctx = origCopyRef.current.getContext('2d');
      ctx?.drawImage(srcCanvas, 0, 0);
    }
    paintRgbaToCanvas(displayedRef.current, result.displayedRgba, canvasW, canvasH);
    paintRgbaToCanvas(unmodRetinalRef.current, result.unmodifiedRetinalRgba, canvasW, canvasH);
    paintRgbaToCanvas(compRetinalRef.current, result.compensatedRetinalRgba, canvasW, canvasH);
    if (result.otherEyeRetinalRgba) {
      paintRgbaToCanvas(otherEyeRetinalRef.current, result.otherEyeRetinalRgba, canvasW, canvasH);
    }
  }, [result, viewLayout, sourceCanvasRef]);

  // Render typographic accessibility baseline for Direct Real-Eye comparison
  useEffect(() => {
    if (viewLayout !== 'direct-uncorrected' || !typoBaselineRef.current || !psf) return;
    renderStimulusToCanvas(typoBaselineRef.current, {
      stimulusId,
      width: canvasW,
      height: canvasH,
      polarity: config.polarity,
      pixelsPerDegree: psf.residual.pixelsPerDegree,
      typographyMode: typoCompare,
      customText,
      uploadedImage,
    });
  }, [viewLayout, stimulusId, config.polarity, psf, typoCompare, customText, uploadedImage]);

  // Real-Time WebGL2 GPU shader preview & frame latency telemetry
  useEffect(() => {
    if (viewLayout !== 'webgl-live') {
      webglRendererRef.current?.dispose();
      webglRendererRef.current = null;
      return;
    }
    const canvas = webglCanvasRef.current;
    const srcCanvas = sourceCanvasRef.current;
    if (!canvas || !srcCanvas || !psf) return;

    if (!webglRendererRef.current) {
      webglRendererRef.current = new WebGl2PrecompRenderer(canvas);
    }
    const kernel = designCompactInverseKernel(psf, algoParams, config.displayLuminanceCdM2, 15);
    const stats = webglRendererRef.current.render(srcCanvas, kernel, webglBlend, 32);
    setWebglStats(stats);
  }, [viewLayout, psf, algoParams, config.displayLuminanceCdM2, webglBlend, result, sourceCanvasRef]);

  useEffect(() => {
    return () => {
      webglRendererRef.current?.dispose();
    };
  }, []);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      onUploadImage(img);
      onChangeStimulus('uploaded-image');
      URL.revokeObjectURL(url);
    };
    img.src = url;
  };

  const activeAlgName = ALGORITHM_CATALOG.find((a) => a.id === algorithmId)?.shortName ?? algorithmId;
  const um = result?.unmodifiedMetrics;
  const cm = result?.compensatedMetrics;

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
                </span>
              )
            )}
          </div>
        </div>
      </div>

      {/* Main Visual Stage */}
      {viewLayout === 'retinal-quad' && (
        <>
          <div className="quad-grid">
            <figure className="canvas-card">
              <figcaption>
                <strong>1. Original Content (Ground Truth)</strong>
                <span className="tag">Ideal Emmetropic Reference</span>
              </figcaption>
              <canvas ref={origCopyRef} width={canvasW} height={canvasH} />
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>2. Unmodified → Simulated Retinal View</strong>
                <span className="tag tag-muted">Identical Optical PSF</span>
              </figcaption>
              <canvas ref={unmodRetinalRef} width={canvasW} height={canvasH} />
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>3. Displayed Signal ({activeAlgName})</strong>
                <span className="tag tag-info">Physical [0, 1] Linear Output</span>
              </figcaption>
              <canvas ref={displayedRef} width={canvasW} height={canvasH} />
            </figure>

            <figure className="canvas-card canvas-card-accent">
              <figcaption>
                <strong>4. Compensated → Simulated Retinal View</strong>
                <span className="tag tag-ok">Same Optical PSF Applied</span>
              </figcaption>
              <canvas ref={compRetinalRef} width={canvasW} height={canvasH} />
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
                  <canvas ref={otherEyeRetinalRef} width={canvasW} height={canvasH} />
                </figure>
              )}
            </div>
          )}
        </>
      )}

      {viewLayout === 'direct-uncorrected' && (
        <div className="direct-view-section">
          <div className="callout-info">
            <strong>Direct Real-Eye Viewing Protocol:</strong> Remove your corrective eyewear and
            position your eyes at your configured viewing distance (
            <span className="mono">{config.viewingDistanceCm} cm</span>). Compare what genuinely
            reads easiest: unmodified content, optical pre-compensation (same layout size), or a
            conventional typographic accessibility adaptation.
          </div>

          <div className="direct-toolbar">
            <span>Compare against accessibility baseline:</span>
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

          <div className="trio-grid">
            <figure className="canvas-card">
              <figcaption>
                <strong>Unmodified Display</strong>
                <span className="tag tag-muted">Baseline</span>
              </figcaption>
              <canvas ref={origCopyRef} width={canvasW} height={canvasH} />
            </figure>

            <figure className="canvas-card canvas-card-accent">
              <figcaption>
                <strong>ClearSight Displayed ({activeAlgName})</strong>
                <span className="tag tag-info">Zero Layout Reflow</span>
              </figcaption>
              <canvas ref={displayedRef} width={canvasW} height={canvasH} />
            </figure>

            <figure className="canvas-card">
              <figcaption>
                <strong>
                  Accessibility Baseline (
                  {typoCompare === 'bold-tracked' ? 'Bold + Tracking' : '1.32× Magnified'})
                </strong>
                <span className="tag tag-ok">Non-Optical Baseline</span>
              </figcaption>
              <canvas ref={typoBaselineRef} width={canvasW} height={canvasH} />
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

          <div className="split-stage" style={{ aspectRatio: `${canvasW} / ${canvasH}` }}>
            {/* Base layer: Left (Unmodified) */}
            <canvas
              ref={splitTarget === 'retinal' ? unmodRetinalRef : origCopyRef}
              width={canvasW}
              height={canvasH}
              className="split-canvas"
            />
            {/* Top layer clipped from left to right: Right (Compensated) */}
            <canvas
              ref={splitTarget === 'retinal' ? compRetinalRef : displayedRef}
              width={canvasW}
              height={canvasH}
              className="split-canvas split-overlay"
              style={{ clipPath: `inset(0 0 0 ${splitPos}%)` }}
            />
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
      )}

      {viewLayout === 'webgl-live' && (
        <div className="webgl-section">
          <div className="callout-info">
            <strong>Mobile GPU Portability Prototype (WebGL2 Single-Pass Linear-Light Shader):</strong>{' '}
            Executes a personalized 15×15 CSF-regularized spatial inverse kernel directly on your GPU
            — mirroring the shader pipeline intended for Android OpenGL ES / Vulkan / AGSL{' '}
            <code>RenderEffect</code>. Note that compact 15×15 spatial kernels work best when the
            blur diameter is ≤15 px (mild-to-moderate blur); larger blur diameters require multi-scale
            or FFT solvers.
          </div>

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
            {webglStats && (
              <div className="gpu-badges">
                <span className="badge badge-ok mono">
                  {webglStats.supported
                    ? webglStats.gpuFrameTimeMs < 0.1
                      ? 'GPU: < 0.10 ms/frame (60+ fps capable)'
                      : `GPU: ${webglStats.gpuFrameTimeMs.toFixed(2)} ms/frame (~${Math.round(webglStats.estimatedFps)} fps)`
                    : 'WebGL2 Unavailable'}
                </span>
                <span className="badge badge-muted">{webglStats.rendererInfo}</span>
              </div>
            )}
          </div>

          <figure className="canvas-card webgl-card">
            <figcaption>
              <strong>Live WebGL2 Linear-Light Output ({canvasW}×{canvasH})</strong>
              <span className="tag tag-ok">Single-Pass 15×15 RGB FIR Shader</span>
            </figcaption>
            <canvas ref={webglCanvasRef} width={canvasW} height={canvasH} />
          </figure>
        </div>
      )}

      {/* Honest Simulated Retinal Metrics Strip */}
      {um && cm && result && (
        <section className="metrics-strip">
          <div className="metrics-strip-header">
            <h3>Simulated Retinal & Physicality Metrics</h3>
            <span className="metrics-caveat">
              Model-predicted retinal projection (not a substitute for uncorrected human reading tests — use the Readability Lab tab to test real eyes)
            </span>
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
  );
};
