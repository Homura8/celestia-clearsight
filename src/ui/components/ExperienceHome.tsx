import React, { useEffect, useRef, useState } from 'react';
import { AlgorithmId, AlgorithmParams } from '../../algorithms';
import {
  CLINICAL_PRESETS,
  OpticalConfig,
  PhysicalCalibrationStatus,
  PsfResult,
} from '../../optics';
import {
  renderStimulusToCanvas,
  StimulusId,
  TypographicBaselineMode,
} from '../../stimuli/generators';
import type { SingleProcessResponse } from '../../worker/computeWorker';
import {
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  CheckCircle2,
  Eye,
  FlaskConical,
  Ruler,
  SlidersHorizontal,
  SplitSquareHorizontal,
} from 'lucide-react';
import { PrimaryRoute } from './CelestiaNav';

export type LabSubTab = 'compare' | 'diagnostics' | 'science';

interface ExperienceHomeProps {
  config: OpticalConfig;
  onChangeConfig: (next: OpticalConfig) => void;
  algorithmId: AlgorithmId;
  onChangeAlgorithm: (id: AlgorithmId) => void;
  algoParams: AlgorithmParams;
  onChangeAlgoParams: (next: AlgorithmParams) => void;
  stimulusId: StimulusId;
  onChangeStimulus: (id: StimulusId) => void;
  customText: string;
  onChangeCustomText: (txt: string) => void;
  sourceCanvasRef: React.RefObject<HTMLCanvasElement | null>;
  result: SingleProcessResponse | null;
  psf: PsfResult | null;
  isComputing: boolean;
  previewStale: boolean;
  calibrationStatus: PhysicalCalibrationStatus;
  onNavigate: (route: PrimaryRoute, labTab?: LabSubTab) => void;
}

const PLAIN_PROFILES: Array<{
  presetId: string;
  title: string;
  feel: string;
  summary: string;
}> = [
  {
    presetId: 'mild-myopia',
    title: 'Soft at arm’s length',
    feel: 'Laptop or monitor text looks slightly hazy without glasses',
    summary: 'Mild nearsightedness (−2.25 D at 70 cm)',
  },
  {
    presetId: 'presbyopia-phone',
    title: 'Blurry phone up close',
    feel: 'Small print on a phone feels out of focus until held farther away',
    summary: 'Presbyopia (age 56 at 40 cm)',
  },
  {
    presetId: 'regular-astigmatism',
    title: 'Directional letter smear',
    feel: 'Horizontal or vertical edges double slightly in one direction',
    summary: 'Regular astigmatism (−1.75 D × 180° at 55 cm)',
  },
  {
    presetId: 'hyperopia-near',
    title: 'Strained near reading',
    feel: 'Close reading requires effort and loses crispness quickly',
    summary: 'Farsightedness (+2.00 D at 50 cm)',
  },
  {
    presetId: 'combined-complex',
    title: 'Combined focus & axis blur',
    feel: 'Both soft focus and tilted directional blur together',
    summary: 'Astigmatism + presbyopia (45 cm)',
  },
];

const CANVAS_W = 448;
const CANVAS_H = 336;

function paintRgba(
  canvas: HTMLCanvasElement | null,
  rgba: Uint8ClampedArray | null | undefined
) {
  if (!canvas || !rgba) return;
  if (canvas.width !== CANVAS_W || canvas.height !== CANVAS_H) {
    canvas.width = CANVAS_W;
    canvas.height = CANVAS_H;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), CANVAS_W, CANVAS_H), 0, 0);
}

export const ExperienceHome: React.FC<ExperienceHomeProps> = ({
  config,
  onChangeConfig,
  algorithmId,
  onChangeAlgorithm,
  algoParams,
  onChangeAlgoParams,
  stimulusId,
  onChangeStimulus,
  customText,
  onChangeCustomText,
  sourceCanvasRef,
  result,
  psf,
  isComputing,
  previewStale,
  calibrationStatus,
  onNavigate,
}) => {
  const [setupMode, setSetupMode] = useState<'feel' | 'prescription' | 'baselines'>('feel');
  const [selectedPresetId, setSelectedPresetId] = useState<string>('mild-myopia');
  const [stageMode, setStageMode] = useState<'direct' | 'curtain'>('direct');
  const [curtainPos, setCurtainPos] = useState<number>(50);
  const [baselineMode, setBaselineMode] = useState<'clearsight' | TypographicBaselineMode>('clearsight');

  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const compCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baselineCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const curtainLeftRef = useRef<HTMLCanvasElement | null>(null);
  const curtainRightRef = useRef<HTMLCanvasElement | null>(null);

  // Paint live worker outputs onto Experience canvases
  useEffect(() => {
    if (!result) return;
    const srcCanvas = sourceCanvasRef.current;
    if (stageMode === 'direct') {
      if (srcCanvas && origCanvasRef.current) {
        origCanvasRef.current.width = CANVAS_W;
        origCanvasRef.current.height = CANVAS_H;
        origCanvasRef.current.getContext('2d')?.drawImage(srcCanvas, 0, 0);
      }
      if (baselineMode === 'clearsight') {
        paintRgba(compCanvasRef.current, result.displayedRgba);
      }
    } else {
      paintRgba(curtainLeftRef.current, result.unmodifiedRetinalRgba);
      paintRgba(curtainRightRef.current, result.compensatedRetinalRgba);
    }
  }, [result, stageMode, baselineMode, sourceCanvasRef]);

  // Render honest non-optical typographic baseline when selected in Direct View
  useEffect(() => {
    if (stageMode !== 'direct' || baselineMode === 'clearsight' || !baselineCanvasRef.current || !psf) {
      return;
    }
    renderStimulusToCanvas(baselineCanvasRef.current, {
      stimulusId,
      width: CANVAS_W,
      height: CANVAS_H,
      polarity: config.polarity,
      pixelsPerDegree: psf.residual.pixelsPerDegree,
      typographyMode: baselineMode,
      customText,
    });
  }, [stageMode, baselineMode, stimulusId, config.polarity, psf, customText]);

  const applyPlainPreset = (presetId: string) => {
    const preset = CLINICAL_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;
    setSelectedPresetId(presetId);
    onChangeConfig({
      ...config,
      ...preset.configPatch,
      eye: preset.configPatch.eye ? { ...preset.configPatch.eye } : config.eye,
      otherEye: preset.configPatch.otherEye ? { ...preset.configPatch.otherEye } : undefined,
      hoa: preset.configPatch.hoa ? { ...preset.configPatch.hoa } : config.hoa,
    });
    if (algorithmId === 'unmodified') {
      onChangeAlgorithm('csf-perceptual-admm');
    }
  };

  const scrollToStudio = () => {
    const el = document.getElementById('focus-studio');
    el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const res = psf?.residual;
  const activeProfileLabel =
    setupMode === 'feel'
      ? (PLAIN_PROFILES.find((p) => p.presetId === selectedPresetId)?.title ?? 'Custom profile')
      : `${config.eye.sphereD >= 0 ? '+' : ''}${config.eye.sphereD.toFixed(2)} D` +
        (config.eye.cylinderD !== 0
          ? ` / ${config.eye.cylinderD.toFixed(2)} × ${Math.round(config.eye.axisDeg)}°`
          : '');

  return (
    <div className="home-flow">
      {/* BEAT 1 — LUMINOUS OPTICAL HERO */}
      <section className="hero-section" aria-labelledby="hero-heading">
        {/* Bespoke ClearSight Optical Wavefront Aperture Motif (subtle, calm, paused on reduced-motion) */}
        <svg
          className="optical-aperture-motif"
          viewBox="0 0 600 600"
          aria-hidden="true"
          focusable="false"
        >
          <defs>
            <radialGradient id="focalGlow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="var(--sky-tint)" stopOpacity="0.32" />
              <stop offset="48%" stopColor="var(--orb-lav)" stopOpacity="0.12" />
              <stop offset="100%" stopColor="var(--sky-tint)" stopOpacity="0" />
            </radialGradient>
          </defs>
          <circle cx="300" cy="300" r="240" fill="url(#focalGlow)" />
          <circle cx="300" cy="300" r="228" fill="none" stroke="var(--line)" strokeWidth="1" />
          <circle
            cx="300"
            cy="300"
            r="164"
            fill="none"
            stroke="var(--line)"
            strokeWidth="1"
            strokeDasharray="4 6"
          />
          <ellipse
            cx="300"
            cy="300"
            rx="212"
            ry="118"
            transform="rotate(-22 300 300)"
            fill="none"
            stroke="var(--accent)"
            strokeOpacity="0.22"
            strokeWidth="1"
          />
          <circle
            cx="300"
            cy="300"
            r="84"
            fill="none"
            stroke="var(--accent)"
            strokeOpacity="0.34"
            strokeWidth="1.25"
          />
          <line
            x1="44"
            y1="300"
            x2="556"
            y2="300"
            stroke="var(--line)"
            strokeWidth="1"
          />
          <line
            x1="300"
            y1="52"
            x2="300"
            y2="548"
            stroke="var(--line)"
            strokeWidth="1"
          />
          <circle cx="300" cy="300" r="5" fill="var(--accent)" fillOpacity="0.65" />
          <circle cx="464" cy="300" r="3.5" fill="var(--surface-solid)" stroke="var(--accent)" strokeWidth="1.5" />
        </svg>

        <div className="hero-inner">
          <div className="hero-copy">
            <p className="hero-kicker">
              <span aria-hidden="true">✦</span> experimental accessibility · 100% local in your browser
            </p>

            <h1 id="hero-heading" className="hero-title">
              clearer text,
              <br />
              <em>shaped for your eyes.</em>
            </h1>

            <p className="hero-subtitle">
              Personalised optical pre-compensation for nearsightedness, farsightedness, presbyopia,
              and astigmatism—tested directly on your ordinary screen, without extra hardware.
            </p>

            <div className="hero-actions">
              <button type="button" className="primary-pill" onClick={scrollToStudio}>
                <span>Try it without glasses</span>
                <ArrowDown size={16} aria-hidden="true" />
              </button>
              <button
                type="button"
                className="hero-cta silk-glass"
                onClick={() => onNavigate('lab', 'compare')}
              >
                <span>Open Optical Lab</span>
                <ArrowRight size={16} aria-hidden="true" />
              </button>
            </div>

            <p className="hero-honest-note">
              Experimental computational vision research prototype—not a medical device, refraction
              exam, or replacement for prescribed eyewear.
            </p>
          </div>
        </div>
      </section>

      {/* BEAT 2 — INTERACTIVE FOCUS STUDIO */}
      <section id="focus-studio" className="celestia-section" aria-labelledby="studio-heading">
        <div className="section-head">
          <div>
            <p className="eyebrow">✦ Focus Studio</p>
            <h2 id="studio-heading" className="section-title">
              personalise <em>in seconds.</em>
            </h2>
          </div>
          <p className="section-aside">
            Start from how text feels—even if you don’t know your prescription—or enter your glasses
            numbers directly.
          </p>
        </div>

        <div className="studio-shell silk-glass">
          {/* Left: Approachable Personalisation Controls */}
          <div className="studio-controls">
            <div className="studio-tabs" role="tablist" aria-label="How would you like to start?">
              <button
                type="button"
                role="tab"
                aria-selected={setupMode === 'feel'}
                className={`studio-tab ${setupMode === 'feel' ? 'active' : ''}`}
                onClick={() => setSetupMode('feel')}
              >
                By how text looks
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={setupMode === 'prescription'}
                className={`studio-tab ${setupMode === 'prescription' ? 'active' : ''}`}
                onClick={() => setSetupMode('prescription')}
              >
                Enter prescription
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={setupMode === 'baselines'}
                className={`studio-tab ${setupMode === 'baselines' ? 'active' : ''}`}
                onClick={() => setSetupMode('baselines')}
              >
                Compare basics
              </button>
            </div>

            {setupMode === 'feel' && (
              <div className="feel-list" role="radiogroup" aria-label="Common viewing situations">
                {PLAIN_PROFILES.map((item) => {
                  const selected = selectedPresetId === item.presetId;
                  return (
                    <button
                      key={item.presetId}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      className={`feel-card ${selected ? 'active' : ''}`}
                      onClick={() => applyPlainPreset(item.presetId)}
                    >
                      <div className="feel-card-head">
                        <strong>{item.title}</strong>
                        <span className="feel-meta">{item.summary}</span>
                      </div>
                      <p>{item.feel}</p>
                    </button>
                  );
                })}
              </div>
            )}

            {setupMode === 'prescription' && (
              <div className="rx-simple-panel">
                <p className="panel-hint">
                  Enter values from your glasses prescription (dominant eye). Numbers never leave
                  your browser.
                </p>

                <label className="studio-slider">
                  <div className="studio-slider-row">
                    <span>Sphere (S) — near/farsightedness</span>
                    <strong className="tabular">
                      {config.eye.sphereD >= 0 ? '+' : ''}
                      {config.eye.sphereD.toFixed(2)} D
                    </strong>
                  </div>
                  <input
                    type="range"
                    min={-6}
                    max={4}
                    step={0.25}
                    value={config.eye.sphereD}
                    onChange={(e) =>
                      onChangeConfig({
                        ...config,
                        eye: { ...config.eye, sphereD: parseFloat(e.target.value) },
                      })
                    }
                  />
                </label>

                <label className="studio-slider">
                  <div className="studio-slider-row">
                    <span>Cylinder (C) — astigmatism</span>
                    <strong className="tabular">{config.eye.cylinderD.toFixed(2)} D</strong>
                  </div>
                  <input
                    type="range"
                    min={-4}
                    max={0}
                    step={0.25}
                    value={config.eye.cylinderD}
                    onChange={(e) =>
                      onChangeConfig({
                        ...config,
                        eye: { ...config.eye, cylinderD: parseFloat(e.target.value) },
                      })
                    }
                  />
                </label>

                {config.eye.cylinderD !== 0 && (
                  <label className="studio-slider">
                    <div className="studio-slider-row">
                      <span>Astigmatism Axis</span>
                      <strong className="tabular">{Math.round(config.eye.axisDeg)}°</strong>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={180}
                      step={5}
                      value={config.eye.axisDeg}
                      onChange={(e) =>
                        onChangeConfig({
                          ...config,
                          eye: { ...config.eye, axisDeg: parseFloat(e.target.value) },
                        })
                      }
                    />
                  </label>
                )}

                <button
                  type="button"
                  className="quiet-link-btn"
                  onClick={() => onNavigate('lab', 'compare')}
                >
                  Need fellow eye, vertex distance, or higher-order aberrations? Open Optical Lab →
                </button>
              </div>
            )}

            {setupMode === 'baselines' && (
              <div className="baselines-panel">
                <p className="panel-hint">
                  Optical pre-compensation isn’t always better than simpler adaptations. Compare it
                  fairly against conventional readability methods right here:
                </p>
                <div className="baseline-choices" role="radiogroup" aria-label="Comparison method">
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'clearsight' && algorithmId !== 'unsharp-mask'}
                    className={`feel-card ${baselineMode === 'clearsight' && algorithmId !== 'unsharp-mask' ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('clearsight');
                      onChangeAlgorithm('csf-perceptual-admm');
                      setStageMode('direct');
                    }}
                  >
                    <strong>ClearSight Optical Pre-Compensation</strong>
                    <p>Personalised wavefront inversion (zero text reflow or layout enlargement).</p>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'bold-tracked'}
                    className={`feel-card ${baselineMode === 'bold-tracked' ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('bold-tracked');
                      setStageMode('direct');
                    }}
                  >
                    <strong>Bold + Wider Letter Spacing</strong>
                    <p>Thicker strokes and airier spacing at the same font size.</p>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'magnified-135'}
                    className={`feel-card ${baselineMode === 'magnified-135' ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('magnified-135');
                      setStageMode('direct');
                    }}
                  >
                    <strong>1.32× Larger Text</strong>
                    <p>Often the most effective choice when residual blur exceeds 1.5–2 D.</p>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'clearsight' && algorithmId === 'unsharp-mask'}
                    className={`feel-card ${baselineMode === 'clearsight' && algorithmId === 'unsharp-mask' ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('clearsight');
                      onChangeAlgorithm('unsharp-mask');
                      setStageMode('direct');
                    }}
                  >
                    <strong>Generic Unsharp Mask</strong>
                    <p>Standard non-personalised sharpening to test whether eye modelling helps.</p>
                  </button>
                </div>
              </div>
            )}

            {/* Shared Everyday Controls */}
            <div className="studio-common-controls">
              <label className="studio-slider">
                <div className="studio-slider-row">
                  <span>Filter strength</span>
                  <strong className="tabular">
                    {Math.round(algoParams.strength * 100)}%
                    {algoParams.strength === 0 ? ' (off)' : ''}
                  </strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={algoParams.strength}
                  onChange={(e) =>
                    onChangeAlgoParams({ ...algoParams, strength: parseFloat(e.target.value) })
                  }
                />
              </label>

              <label className="studio-slider">
                <div className="studio-slider-row">
                  <span>Viewing distance</span>
                  <strong className="tabular">{config.viewingDistanceCm} cm</strong>
                </div>
                <input
                  type="range"
                  min={25}
                  max={110}
                  step={5}
                  value={config.viewingDistanceCm}
                  onChange={(e) =>
                    onChangeConfig({
                      ...config,
                      viewingDistanceCm: parseInt(e.target.value, 10),
                    })
                  }
                />
              </label>

              <div className="studio-polarity-row">
                <span>Sample surface:</span>
                <div className="segmented-pill" role="group" aria-label="Sample text polarity">
                  <button
                    type="button"
                    className={config.polarity === 'positive' ? 'active' : ''}
                    onClick={() => onChangeConfig({ ...config, polarity: 'positive' })}
                  >
                    Bright paper
                  </button>
                  <button
                    type="button"
                    className={config.polarity === 'negative' ? 'active' : ''}
                    onClick={() => onChangeConfig({ ...config, polarity: 'negative' })}
                  >
                    Dark card
                  </button>
                </div>
              </div>

              <div className="studio-tune-nudge">
                <button
                  type="button"
                  className="quiet-action-pill"
                  onClick={() => onNavigate('tune')}
                >
                  <Ruler size={15} aria-hidden="true" />
                  <span>Tune by eye &amp; calibrate screen scale</span>
                  <ArrowRight size={14} aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>

          {/* Right: Live 1:1 Interactive Preview Stage */}
          <div className="studio-stage">
            <div className="stage-topbar">
              <div className="segmented-pill" role="group" aria-label="Preview view mode">
                <button
                  type="button"
                  className={stageMode === 'direct' ? 'active' : ''}
                  onClick={() => setStageMode('direct')}
                >
                  <Eye size={14} aria-hidden="true" /> See with your own eyes (1:1)
                </button>
                <button
                  type="button"
                  className={stageMode === 'curtain' ? 'active' : ''}
                  onClick={() => setStageMode('curtain')}
                >
                  <SplitSquareHorizontal size={14} aria-hidden="true" /> Simulated eye curtain
                </button>
              </div>

              <div className="sample-pills" role="group" aria-label="Sample content">
                {(
                  [
                    { id: 'reading-safety', label: 'Reading & doses' },
                    { id: 'mobile-ui', label: 'Phone UI' },
                    { id: 'custom-text', label: 'Your text' },
                  ] as const
                ).map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`sample-chip ${stimulusId === s.id ? 'active' : ''}`}
                    onClick={() => onChangeStimulus(s.id)}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            {stimulusId === 'custom-text' && (
              <div className="studio-custom-text">
                <label className="visually-hidden" htmlFor="homeCustomText">
                  Type or paste your own text locally
                </label>
                <textarea
                  id="homeCustomText"
                  rows={2}
                  value={customText}
                  onChange={(e) => onChangeCustomText(e.target.value)}
                  placeholder="Type a message, recipe, or medication dosage to test locally..."
                />
              </div>
            )}

            {/* Honest Reliability Notice when blur exceeds physical 2D limits */}
            {psf && psf.modelReliability !== 'reliable' && (
              <div
                className={psf.modelReliability === 'unreliable' ? 'callout-danger' : 'callout-warn'}
                role="alert"
              >
                <AlertTriangle size={16} aria-hidden="true" />
                <span>
                  <strong>
                    Optical model {psf.modelReliability} ({(psf.capturedEnergyFraction * 100).toFixed(0)}% PSF captured):
                  </strong>{' '}
                  At this blur level, flat 2D screens hit fundamental optical limits—try larger text
                  or moving closer.
                </span>
              </div>
            )}

            <div className={`stage-canvas-area ${previewStale ? 'preview-stale' : ''}`}>
              {stageMode === 'direct' ? (
                <div className="home-direct-pair">
                  <figure className="stage-figure">
                    <figcaption>
                      <strong>Unmodified</strong>
                      <span className="quiet-tag">1:1 CSS pixels</span>
                    </figcaption>
                    <div className="physical-canvas-frame">
                      <div className="canvas-bezel">
                        <canvas
                          ref={origCanvasRef}
                          width={CANVAS_W}
                          height={CANVAS_H}
                          className="physical-canvas-exact"
                          style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                        />
                      </div>
                    </div>
                  </figure>

                  <figure className="stage-figure stage-figure-accent">
                    <figcaption>
                      <strong>
                        {baselineMode === 'clearsight'
                          ? algorithmId === 'unsharp-mask'
                            ? 'Generic Unsharp Mask'
                            : 'ClearSight Pre-Compensated'
                          : baselineMode === 'bold-tracked'
                            ? 'Bold + Wider Spacing'
                            : '1.32× Larger Text'}
                      </strong>
                      <span className="quiet-tag quiet-tag-accent">
                        {isComputing ? 'Updating…' : activeProfileLabel}
                      </span>
                    </figcaption>
                    <div className="physical-canvas-frame">
                      <div className="canvas-bezel canvas-bezel-accent">
                        {baselineMode === 'clearsight' ? (
                          <canvas
                            ref={compCanvasRef}
                            width={CANVAS_W}
                            height={CANVAS_H}
                            className="physical-canvas-exact"
                            style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                          />
                        ) : (
                          <canvas
                            ref={baselineCanvasRef}
                            width={CANVAS_W}
                            height={CANVAS_H}
                            className="physical-canvas-exact"
                            style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                          />
                        )}
                      </div>
                    </div>
                  </figure>
                </div>
              ) : (
                <div className="home-curtain-wrap">
                  <p className="curtain-caveat">
                    <strong>Simulated retinal projection</strong> (both sides pass through the
                    identical modeled ocular PSF—useful for intuition, not proof of real human
                    reading).
                  </p>
                  <div className="split-stage" style={{ aspectRatio: `${CANVAS_W} / ${CANVAS_H}` }}>
                    <canvas
                      ref={curtainLeftRef}
                      width={CANVAS_W}
                      height={CANVAS_H}
                      className="split-canvas"
                    />
                    <canvas
                      ref={curtainRightRef}
                      width={CANVAS_W}
                      height={CANVAS_H}
                      className="split-canvas split-overlay"
                      style={{ clipPath: `inset(0 0 0 ${curtainPos}%)` }}
                    />
                    <div className="split-divider" style={{ left: `${curtainPos}%` }}>
                      <span className="split-label split-left">Unmodified eye view</span>
                      <span className="split-label split-right">ClearSight eye view</span>
                    </div>
                  </div>
                  <label className="studio-slider" style={{ maxWidth: 420, margin: '10px auto 0' }}>
                    <div className="studio-slider-row">
                      <span>Slide to compare</span>
                      <strong className="tabular">{curtainPos}%</strong>
                    </div>
                    <input
                      type="range"
                      min={5}
                      max={95}
                      value={curtainPos}
                      onChange={(e) => setCurtainPos(parseInt(e.target.value, 10))}
                    />
                  </label>
                </div>
              )}
            </div>

            {/* Quiet Physical & Optical Footing */}
            <div className="stage-footbar">
              <span className="stage-foot-item">
                {calibrationStatus.isValidPhysicalScale ? (
                  <>
                    <CheckCircle2 size={14} aria-hidden="true" />
                    <span>
                      {calibrationStatus.shortLabel}
                      {res ? ` · ${res.pixelsPerDegree.toFixed(0)} px/deg` : ''}
                    </span>
                  </>
                ) : (
                  <>
                    <AlertTriangle size={14} aria-hidden="true" />
                    <span>{calibrationStatus.shortLabel}</span>
                    <button
                      type="button"
                      className="inline-link-btn"
                      onClick={() => onNavigate('tune')}
                    >
                      Calibrate →
                    </button>
                  </>
                )}
              </span>

              {res && (
                <span className="stage-foot-item tabular">
                  Residual blur ≈ {res.residualVectors.blurStrengthD.toFixed(2)} D (
                  {res.geometricBlurDiameterPx.toFixed(1)} px)
                </span>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* BEAT 3 — PROGRESSIVE SCIENTIFIC CLARITY */}
      <section className="celestia-section" aria-labelledby="principles-heading">
        <div className="section-head">
          <div>
            <p className="eyebrow">✦ Grounded Optics</p>
            <h2 id="principles-heading" className="section-title">
              how it works, <em>and where physics stops.</em>
            </h2>
          </div>
          <p className="section-aside">
            Honest wavefront physics without black-box claims—open any tool below to inspect the
            exact equations, kernels, and tests.
          </p>
        </div>

        <div className="gallery-grid-3">
          <button
            type="button"
            className="editorial-card silk-glass"
            onClick={() => onNavigate('lab', 'diagnostics')}
          >
            <div className="editorial-card-top">
              <span className="editorial-icon" aria-hidden="true">
                <SlidersHorizontal size={18} />
              </span>
              <span className="editorial-arrow" aria-hidden="true">
                ↗
              </span>
            </div>
            <h3>Wavefront optics, not generic sharpening</h3>
            <p>
              Models vertex distance, astigmatism axis, pupil diameter, and colour dispersion to
              pre-shape text specifically for how your eye spreads light.
            </p>
            <span className="editorial-link">Inspect PSF &amp; MTF curves</span>
          </button>

          <button
            type="button"
            className="editorial-card silk-glass"
            onClick={() => onNavigate('lab', 'science')}
          >
            <div className="editorial-card-top">
              <span className="editorial-icon" aria-hidden="true">
                <FlaskConical size={18} />
              </span>
              <span className="editorial-arrow" aria-hidden="true">
                ↗
              </span>
            </div>
            <h3>Honest limits of flat displays</h3>
            <p>
              Screens cannot emit negative light. Beyond roughly 1.5–2 D of residual defocus, optical
              nulls erase fine detail—so larger or bolder text wins.
            </p>
            <span className="editorial-link">Read physical limits &amp; benchmarks</span>
          </button>

          <button
            type="button"
            className="editorial-card silk-glass"
            onClick={() => onNavigate('read')}
          >
            <div className="editorial-card-top">
              <span className="editorial-icon" aria-hidden="true">
                <Eye size={18} />
              </span>
              <span className="editorial-arrow" aria-hidden="true">
                ↗
              </span>
            </div>
            <h3>Measure real reading, not just simulations</h3>
            <p>
              Test blinded letter recognition and timed 60-character reading speed without glasses to
              check whether pre-compensation truly helps your eyes.
            </p>
            <span className="editorial-link">Open Uncorrected Read Test</span>
          </button>
        </div>

        <div className="orbit-row" aria-label="Direct links to scientific workspaces">
          <span className="orbit-label">Inside the Optical Lab</span>
          <div className="orbit-links">
            <button type="button" onClick={() => onNavigate('lab', 'compare')}>
              4-Panel Compare &amp; WebGL2 ↗
            </button>
            <button type="button" onClick={() => onNavigate('lab', 'diagnostics')}>
              9-Algorithm Benchmark ↗
            </button>
            <button type="button" onClick={() => onNavigate('tune')}>
              Screen &amp; Eye Calibration ↗
            </button>
            <button type="button" onClick={() => onNavigate('read')}>
              Landolt C &amp; MNREAD Lab ↗
            </button>
            <button type="button" onClick={() => onNavigate('lab', 'science')}>
              Equations &amp; Android Plan ↗
            </button>
          </div>
        </div>
      </section>
    </div>
  );
};
