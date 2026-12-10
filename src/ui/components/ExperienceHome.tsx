import React, { useEffect, useRef, useState } from 'react';
import { ALGORITHM_CATALOG, AlgorithmId, AlgorithmParams, simulateRetinalImage } from '../../algorithms';
import {
  applyClinicalPreset,
  ClinicalPresetId,
  linearRgbToRgba,
  matchClinicalPreset,
  OpticalConfig,
  PhysicalCalibrationStatus,
  PsfResult,
  rgbaToLinearRgb,
} from '../../optics';
import {
  renderStimulusToCanvas,
  StimulusId,
  TypographicBaselineMode,
} from '../../stimuli/generators';
import type { SingleProcessResponse } from '../../worker/computeWorker';
import { DistanceCheck, isDistanceCheckEnabled } from './DistanceCheck';
import { ComputeWorkerClient, SupersededRequestError } from '../../worker/client';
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
import { HdrCanvas } from './HdrCanvas';
import type {
  EffectiveHdrState,
  HdrBackend,
  HdrDisplayCapabilities,
} from '../../gpu/hdrDisplay';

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
  renderScale: number;
  hdrCaps: HdrDisplayCapabilities;
  hdrEnabled: boolean;
  onToggleHdr: (enabled: boolean) => void;
  hdrHeadroomCap: number;
  onChangeHdrHeadroomCap: (headroom: number) => void;
  effectiveHdrState: EffectiveHdrState;
  onDetectScreenHeadroom: () => void;
  onHdrPresentationFallback?: (
    failedBackend: HdrBackend,
    nextBackend: HdrBackend,
    reason: string
  ) => void;
  result: SingleProcessResponse | null;
  psf: PsfResult | null;
  isComputing: boolean;
  previewStale: boolean;
  calibrationStatus: PhysicalCalibrationStatus;
  workerClient: ComputeWorkerClient | null;
  highContrast: boolean;
  onToggleHighContrast: () => void;
  onNavigate: (route: PrimaryRoute, labTab?: LabSubTab) => void;
}

export const PLAIN_PROFILES: Array<{
  presetId: ClinicalPresetId;
  title: string;
  feel: string;
  summary: string;
}> = [
  {
    presetId: 'mild-myopia',
    title: 'Soft at arm’s length',
    feel: 'Laptop or monitor text looks slightly hazy without glasses',
    summary: 'Example · Mild nearsightedness (−2.00 D at 70 cm)',
  },
  {
    presetId: 'presbyopia-56',
    title: 'Blurry phone up close',
    feel: 'Small print on a phone feels out of focus until held farther away',
    summary: 'Example · Early presbyopia (age 52 at 40 cm)',
  },
  {
    presetId: 'astigmatism-wtr',
    title: 'Directional letter smear',
    feel: 'Horizontal or vertical edges double slightly in one direction',
    summary: 'Example · Mild astigmatism (−1.25 D × 180° at 55 cm)',
  },
  {
    presetId: 'hyperopia-fatigue',
    title: 'Strained near reading',
    feel: 'Close reading requires effort and loses crispness quickly',
    summary: 'Example · Mild farsightedness (+1.50 D at 50 cm)',
  },
  {
    presetId: 'combined-complex',
    title: 'Combined focus & axis blur',
    feel: 'Both soft focus and tilted directional blur together',
    summary: 'Example · Mild astigmatism + presbyopia (50 cm)',
  },
];

const CANVAS_W = 448;
const CANVAS_H = 336;

type SetupMode = 'feel' | 'prescription' | 'baselines';
type DirectFocusView = 'both' | 'compensated' | 'unmodified';

function paintRgba(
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
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

/** Window width (CSS px) at which the Focus Studio can show both 1:1 previews side by side (see styles.css). */
export const STUDIO_SIDE_BY_SIDE_MIN_WIDTH = 1400;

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
  renderScale,
  hdrCaps,
  hdrEnabled,
  onToggleHdr,
  hdrHeadroomCap,
  onChangeHdrHeadroomCap,
  effectiveHdrState,
  onDetectScreenHeadroom,
  onHdrPresentationFallback,
  result,
  psf,
  isComputing,
  previewStale,
  calibrationStatus,
  workerClient,
  highContrast,
  onToggleHighContrast,
  onNavigate,
}) => {
  const [setupMode, setSetupMode] = useState<SetupMode>('feel');
  const [distanceCheckEnabled] = useState(() => isDistanceCheckEnabled());
  const [distanceCheckOpen, setDistanceCheckOpen] = useState(false);
  const [stageMode, setStageMode] = useState<'direct' | 'curtain'>('direct');
  const [curtainPos, setCurtainPos] = useState<number>(50);
  const [baselineMode, setBaselineMode] = useState<'clearsight' | TypographicBaselineMode>('clearsight');
  // Show both 1:1 previews only when the window is wide enough to place them side by side; otherwise show
  // the filtered sample with a 1-tap Filtered/Original toggle in the same spot (an in-place A/B is also the
  // fairer comparison: same position, same viewing distance) so preview and controls fit on one screen.
  const [directFocusView, setDirectFocusView] = useState<DirectFocusView>(() =>
    typeof window !== 'undefined' && window.innerWidth < STUDIO_SIDE_BY_SIDE_MIN_WIDTH ? 'compensated' : 'both'
  );
  const [isSimulatingBaselineCurtain, setIsSimulatingBaselineCurtain] = useState(false);

  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const baselineCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const curtainLeftRef = useRef<HTMLCanvasElement | null>(null);
  const curtainRightRef = useRef<HTMLCanvasElement | null>(null);
  const baselineCurtainSeqRef = useRef(0);

  // Derive active preset & algorithm metadata strictly from shared props (never stale local state)
  const matchedPreset = matchClinicalPreset(config);
  const matchedPlainProfile = matchedPreset
    ? PLAIN_PROFILES.find((p) => p.presetId === matchedPreset.id) ?? null
    : null;
  const activeAlgMeta = ALGORITHM_CATALOG.find((a) => a.id === algorithmId);
  const isPersonalizedAlg = activeAlgMeta?.personalized === true;
  const isEyeTunedProfile =
    !matchedPreset &&
    Math.abs(config.eye.vertexDistanceMm) < 1e-6 &&
    config.accommodationMode === 'relaxed';

  const effectiveMaxDisplayRadiance = effectiveHdrState.effectiveMaxRadiance;
  const activePreviewPsf = result?.previewPsf ?? psf;
  const res = psf?.residual;
  const rxSummary =
    `${config.eye.sphereD >= 0 ? '+' : ''}${config.eye.sphereD.toFixed(2)} D` +
    (Math.abs(config.eye.cylinderD) > 1e-6
      ? ` / ${config.eye.cylinderD.toFixed(2)} × ${Math.round(config.eye.axisDeg)}°`
      : '');

  const activeProfileBadge = matchedPlainProfile
    ? `Example preset · ${matchedPlainProfile.title}`
    : matchedPreset
      ? `Lab preset · ${matchedPreset.name}`
      : isEyeTunedProfile && res
        ? `Tuned by eye · M_res ${res.residualVectors.mD >= 0 ? '+' : ''}${res.residualVectors.mD.toFixed(2)} D @ ${config.viewingDistanceCm} cm`
        : `Personalised · ${rxSummary} @ ${config.viewingDistanceCm} cm`;

  const strengthApplies = baselineMode === 'clearsight' && algorithmId !== 'unmodified';

  // Single canonical heading + curtain label derived from actual active mode & algorithm
  const comparisonHeading =
    baselineMode === 'bold-tracked'
      ? 'Bold + Wider Letter Spacing'
      : baselineMode === 'magnified-135'
        ? '1.32× Larger Text'
        : algorithmId === 'unmodified'
          ? 'Unmodified (No Filter Active)'
          : algoParams.strength === 0
            ? `${activeAlgMeta?.shortName ?? 'Optical Filter'} (0% — Identity Off)`
            : algorithmId === 'unsharp-mask'
              ? 'Generic Unsharp Mask'
              : activeAlgMeta?.name ?? 'ClearSight Pre-Compensated';

  const comparisonCurtainLabel =
    baselineMode === 'bold-tracked'
      ? 'Bold + Wider (eye view)'
      : baselineMode === 'magnified-135'
        ? '1.32× Larger (eye view)'
        : algorithmId === 'unmodified'
          ? 'Unmodified (no filter)'
          : algoParams.strength === 0
            ? 'Identity (0% strength)'
            : `${activeAlgMeta?.shortName ?? 'ClearSight'} (eye view)`;

  const backingW = Math.round(CANVAS_W * renderScale);
  const backingH = Math.round(CANVAS_H * renderScale);

  const comparisonTagText =
    baselineMode === 'bold-tracked'
      ? renderScale > 1
        ? `Typographic baseline · ${renderScale}× HiDPI`
        : 'Typographic baseline · 1:1 CSS px'
      : baselineMode === 'magnified-135'
        ? renderScale > 1
          ? `Magnified baseline · ${renderScale}× HiDPI`
          : 'Magnified baseline · 1:1 CSS px'
        : isComputing
          ? `${activeProfileBadge} · Updating…`
          : activeProfileBadge;

  // Paint Unmodified Direct View canvas immediately (never wait blank for worker response)
  useEffect(() => {
    if (
      stageMode !== 'direct' ||
      (directFocusView !== 'both' && directFocusView !== 'unmodified') ||
      !origCanvasRef.current
    ) {
      return;
    }
    const srcCanvas = sourceCanvasRef.current;
    if (result && srcCanvas && srcCanvas.width === backingW && srcCanvas.height === backingH) {
      if (
        origCanvasRef.current.width !== srcCanvas.width ||
        origCanvasRef.current.height !== srcCanvas.height
      ) {
        origCanvasRef.current.width = srcCanvas.width;
        origCanvasRef.current.height = srcCanvas.height;
      }
      origCanvasRef.current.getContext('2d')?.drawImage(srcCanvas, 0, 0);
      return;
    }
    renderStimulusToCanvas(origCanvasRef.current, {
      stimulusId,
      width: CANVAS_W,
      height: CANVAS_H,
      renderScale,
      polarity: config.polarity,
      pixelsPerDegree:
        psf?.residual.pixelsPerDegree ??
        (config.displayPpi * config.viewingDistanceCm) / (2.54 * 57.2957795),
      customText,
    });
  }, [
    result,
    stageMode,
    directFocusView,
    sourceCanvasRef,
    backingW,
    backingH,
    stimulusId,
    renderScale,
    config.polarity,
    config.displayPpi,
    config.viewingDistanceCm,
    psf,
    customText,
  ]);

  // Paint live worker outputs onto Optical Curtain canvases (HDR-presented canvases are painted by <HdrCanvas />)
  useEffect(() => {
    if (!result) return;
    if (stageMode !== 'direct') {
      paintRgba(curtainLeftRef.current, result.unmodifiedRetinalRgba, result.width, result.height);
      const useHdrRetinal = Boolean(
        baselineMode === 'clearsight' &&
          effectiveHdrState.usesHdrPresentation &&
          result.compensatedRetinalLinearRgba
      );
      if (baselineMode === 'clearsight' && !useHdrRetinal) {
        paintRgba(curtainRightRef.current, result.compensatedRetinalRgba, result.width, result.height);
      }
    }
  }, [result, stageMode, baselineMode, effectiveHdrState.usesHdrPresentation]);

  // Render non-optical typographic baseline in Direct View AND simulate it through the identical
  // ocular PSF when the user views Simulated Eye Curtain with Bold or 1.32× Larger Text active.
  useEffect(() => {
    // Always invalidate any in-flight typographic curtain simulation on every state transition
    // (including switching back to optical compensation or Direct View) so stale pixels can never
    // overwrite the active curtain canvas beneath an updated algorithm label.
    const seq = ++baselineCurtainSeqRef.current;
    let cancelled = false;

    if (baselineMode === 'clearsight' || !psf) {
      workerClient?.cancelSimulateRetinal();
      setIsSimulatingBaselineCurtain(false);
      return () => {
        cancelled = true;
        baselineCurtainSeqRef.current++;
      };
    }

    if (stageMode === 'direct') {
      workerClient?.cancelSimulateRetinal();
      if (
        (directFocusView === 'both' || directFocusView === 'compensated') &&
        baselineCanvasRef.current
      ) {
        renderStimulusToCanvas(baselineCanvasRef.current, {
          stimulusId,
          width: CANVAS_W,
          height: CANVAS_H,
          renderScale,
          polarity: config.polarity,
          pixelsPerDegree: psf.residual.pixelsPerDegree,
          typographyMode: baselineMode,
          customText,
        });
      }
      setIsSimulatingBaselineCurtain(false);
      return () => {
        cancelled = true;
        baselineCurtainSeqRef.current++;
      };
    }

    // stageMode === 'curtain' with typographic baseline: pass exact HiDPI baseline pixels through identical PSF!
    const curtainPsf = result?.previewPsf ?? psf;
    const curtainScale = result?.renderScale ?? 1;
    const offscreen = document.createElement('canvas');
    renderStimulusToCanvas(offscreen, {
      stimulusId,
      width: CANVAS_W,
      height: CANVAS_H,
      renderScale: curtainScale,
      polarity: config.polarity,
      pixelsPerDegree: psf.residual.pixelsPerDegree,
      typographyMode: baselineMode,
      customText,
    });
    const offW = offscreen.width;
    const offH = offscreen.height;
    const ctx = offscreen.getContext('2d', { willReadFrequently: true });
    if (!ctx) return undefined;
    const rawRgba = ctx.getImageData(0, 0, offW, offH).data;

    if (workerClient) {
      setIsSimulatingBaselineCurtain(true);
      workerClient
        .simulateRetinal({
          rgba: rawRgba,
          width: offW,
          height: offH,
          psf: curtainPsf,
        })
        .then((resp) => {
          if (cancelled || seq !== baselineCurtainSeqRef.current) return;
          paintRgba(curtainRightRef.current, resp.rgba, offW, offH);
          setIsSimulatingBaselineCurtain(false);
        })
        .catch((err) => {
          if (
            cancelled ||
            seq !== baselineCurtainSeqRef.current ||
            err instanceof SupersededRequestError
          ) {
            return;
          }
          const retinal = simulateRetinalImage(rgbaToLinearRgb(rawRgba, offW, offH), curtainPsf);
          paintRgba(curtainRightRef.current, linearRgbToRgba(retinal), offW, offH);
          setIsSimulatingBaselineCurtain(false);
        });
      return () => {
        cancelled = true;
        baselineCurtainSeqRef.current++;
        workerClient.cancelSimulateRetinal();
      };
    }

    const retinal = simulateRetinalImage(rgbaToLinearRgb(rawRgba, offW, offH), curtainPsf);
    paintRgba(curtainRightRef.current, linearRgbToRgba(retinal), offW, offH);
    return () => {
      cancelled = true;
      baselineCurtainSeqRef.current++;
    };
  }, [
    stageMode,
    baselineMode,
    directFocusView,
    stimulusId,
    config.polarity,
    psf,
    result?.previewPsf,
    result?.renderScale,
    renderScale,
    customText,
    workerClient,
  ]);

  const applyPlainPreset = (presetId: ClinicalPresetId) => {
    const nextConfig = applyClinicalPreset(config, presetId);
    onChangeConfig(nextConfig);
    setBaselineMode('clearsight');
    if (!isPersonalizedAlg) {
      onChangeAlgorithm('clearsight-legibility');
    }
  };

  const scrollToStudio = () => {
    const el = document.getElementById('focus-studio');
    el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const handleSetupTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const order: SetupMode[] = ['feel', 'prescription', 'baselines'];
    const idx = order.indexOf(setupMode);
    let nextIdx = idx;
    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % order.length;
    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + order.length) % order.length;
    else if (e.key === 'Home') nextIdx = 0;
    else if (e.key === 'End') nextIdx = order.length - 1;
    else return;
    e.preventDefault();
    setSetupMode(order[nextIdx]);
    const target = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[nextIdx];
    target?.focus();
  };

  const showOrigFigure = directFocusView === 'both' || directFocusView === 'unmodified';
  const showCompFigure = directFocusView === 'both' || directFocusView === 'compensated';

  return (
    <div className="home-flow">
      {/* BEAT 1 — LUMINOUS OPTICAL HERO */}
      <section className="hero-section" aria-labelledby="hero-heading">
        {/* Bespoke ClearSight Optical Wavefront Aperture Motif */}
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
          <line x1="44" y1="300" x2="556" y2="300" stroke="var(--line)" strokeWidth="1" />
          <line x1="300" y1="52" x2="300" y2="548" stroke="var(--line)" strokeWidth="1" />
          <circle cx="300" cy="300" r="5" fill="var(--accent)" fillOpacity="0.65" />
          <circle
            cx="464"
            cy="300"
            r="3.5"
            fill="var(--surface-solid)"
            stroke="var(--accent)"
            strokeWidth="1.5"
          />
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
              <button
                type="button"
                className={`hero-a11y-pill ${highContrast ? 'is-active' : ''}`}
                aria-pressed={highContrast}
                onClick={onToggleHighContrast}
              >
                <span aria-hidden="true">◐</span>
                <span>{highContrast ? 'High contrast on' : 'High contrast'}</span>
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
      <section id="focus-studio" className="celestia-section studio-section" aria-labelledby="studio-heading">
        <div className="section-head">
          <div>
            <p className="eyebrow">✦ Focus Studio</p>
            <h2 id="studio-heading" className="section-title">
              personalise <em>in seconds.</em>
            </h2>
          </div>
          <p className="section-aside">
            Start from an illustrative example—even if you don’t know your prescription—or enter
            your glasses numbers directly.
          </p>
        </div>

        <div className="studio-shell silk-glass">
          {/* Controls Column (ordered below live preview on mobile for low-scroll iteration) */}
          <div className="studio-controls">
            <div
              className="studio-tabs"
              role="tablist"
              aria-label="How would you like to start?"
              onKeyDown={handleSetupTabKeyDown}
            >
              <button
                type="button"
                role="tab"
                id="studio-tab-feel"
                aria-controls="studio-panel-feel"
                aria-selected={setupMode === 'feel'}
                tabIndex={setupMode === 'feel' ? 0 : -1}
                className={`studio-tab ${setupMode === 'feel' ? 'active' : ''}`}
                onClick={() => setSetupMode('feel')}
              >
                By how text looks
              </button>
              <button
                type="button"
                role="tab"
                id="studio-tab-prescription"
                aria-controls="studio-panel-prescription"
                aria-selected={setupMode === 'prescription'}
                tabIndex={setupMode === 'prescription' ? 0 : -1}
                className={`studio-tab ${setupMode === 'prescription' ? 'active' : ''}`}
                onClick={() => setSetupMode('prescription')}
              >
                Enter prescription
              </button>
              <button
                type="button"
                role="tab"
                id="studio-tab-baselines"
                aria-controls="studio-panel-baselines"
                aria-selected={setupMode === 'baselines'}
                tabIndex={setupMode === 'baselines' ? 0 : -1}
                className={`studio-tab ${setupMode === 'baselines' ? 'active' : ''}`}
                onClick={() => setSetupMode('baselines')}
              >
                Compare basics
              </button>
            </div>

            {setupMode === 'feel' && (
              <div
                id="studio-panel-feel"
                role="tabpanel"
                aria-labelledby="studio-tab-feel"
                className="feel-panel"
              >
                <p className="panel-hint">
                  <strong>Illustrative starting examples</strong> (not an eye measurement). Tap the
                  closest match, then refine strength, distance, or{' '}
                  <button
                    type="button"
                    className="inline-link-btn"
                    onClick={() => onNavigate('tune')}
                  >
                    Tune by eye
                  </button>
                  .
                </p>

                {!matchedPlainProfile && (
                  <div className="active-custom-pill" role="status">
                    <span>
                      Active: <strong>{activeProfileBadge}</strong>
                    </span>
                  </div>
                )}

                <div className="feel-list" role="radiogroup" aria-label="Illustrative starting blur examples">
                  {PLAIN_PROFILES.map((item) => {
                    const isSelected = matchedPlainProfile?.presetId === item.presetId;
                    return (
                      <button
                        key={item.presetId}
                        type="button"
                        role="radio"
                        aria-checked={isSelected}
                        data-preset-id={item.presetId}
                        className={`feel-card ${isSelected ? 'active' : ''}`}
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
              </div>
            )}

            {setupMode === 'prescription' && (
              <div
                id="studio-panel-prescription"
                role="tabpanel"
                aria-labelledby="studio-tab-prescription"
                className="rx-simple-panel"
              >
                <p className="panel-hint">
                  Enter your main eye’s spectacle numbers (minus-cylinder format). All values stay
                  only on this device.
                </p>
                <label className="studio-slider">
                  <div className="studio-slider-row">
                    <span>Sphere (S) — nearsighted (−) / farsighted (+)</span>
                    <strong className="tabular">
                      {config.eye.sphereD >= 0 ? '+' : ''}
                      {config.eye.sphereD.toFixed(2)} D
                    </strong>
                  </div>
                  <input
                    type="range"
                    min={-6}
                    max={5}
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

                {Math.abs(config.eye.cylinderD) > 1e-6 && (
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
              <div
                id="studio-panel-baselines"
                role="tabpanel"
                aria-labelledby="studio-tab-baselines"
                className="baselines-panel"
              >
                <p className="panel-hint">
                  Optical pre-compensation isn’t always better than simpler adaptations. Compare it
                  fairly against conventional readability methods right here:
                </p>

                {baselineMode === 'clearsight' && !isPersonalizedAlg && algorithmId !== 'unsharp-mask' && (
                  <div className="active-custom-pill" role="status">
                    <span>
                      Optical Lab method active: <strong>{activeAlgMeta?.name ?? algorithmId}</strong>
                    </span>
                  </div>
                )}

                <div className="baseline-choices" role="radiogroup" aria-label="Comparison method">
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'clearsight' && isPersonalizedAlg}
                    className={`feel-card ${baselineMode === 'clearsight' && isPersonalizedAlg ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('clearsight');
                      if (!isPersonalizedAlg) {
                        onChangeAlgorithm('clearsight-legibility');
                      }
                    }}
                  >
                    <strong>
                      ClearSight Optical Pre-Compensation
                      {isPersonalizedAlg && activeAlgMeta ? ` (${activeAlgMeta.shortName})` : ''}
                    </strong>
                    <p>Personalised wavefront inversion (zero text reflow or layout enlargement).</p>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={baselineMode === 'bold-tracked'}
                    className={`feel-card ${baselineMode === 'bold-tracked' ? 'active' : ''}`}
                    onClick={() => {
                      setBaselineMode('bold-tracked');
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

              {hdrCaps.canPresentHdr ? (
                <div className="studio-hdr-block">
                  <div className="studio-polarity-row">
                    <span>HDR headroom:</span>
                    <div className="segmented-pill" role="group" aria-label="HDR headroom mode">
                      <button
                        type="button"
                        className={hdrEnabled ? 'active' : ''}
                        onClick={() => onToggleHdr(true)}
                      >
                        HDR ({effectiveMaxDisplayRadiance.toFixed(1)}×)
                      </button>
                      <button
                        type="button"
                        className={!hdrEnabled ? 'active' : ''}
                        onClick={() => onToggleHdr(false)}
                      >
                        SDR (1×)
                      </button>
                    </div>
                  </div>
                  {hdrEnabled && (
                    <label className="studio-slider" style={{ marginTop: 6 }}>
                      <div className="studio-slider-row">
                        <span>Target luminance ceiling</span>
                        <strong className="tabular">{effectiveHdrState.shortLabel}</strong>
                      </div>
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
                  {hdrEnabled && (
                    <p className="field-hint" style={{ marginTop: 4, fontSize: '0.8125rem' }}>
                      {effectiveHdrState.detail}
                    </p>
                  )}
                  {hdrEnabled && hdrCaps.canRequestScreenDetails && !hdrCaps.detectedHeadroom && (
                    <button
                      type="button"
                      className="inline-link-btn"
                      style={{ marginTop: 4 }}
                      onClick={onDetectScreenHeadroom}
                    >
                      Detect OS-reported headroom →
                    </button>
                  )}
                </div>
              ) : (
                <div className="studio-hdr-sdr-note">
                  <span>Display range: SDR (1.0×)</span>
                </div>
              )}

              <div className="studio-tune-nudge">
                <button
                  type="button"
                  className="quiet-action-pill"
                  onClick={() => onNavigate('tune')}
                >
                  <Ruler size={15} aria-hidden="true" />
                  <span>Tune by eye &amp; match screen size</span>
                  <ArrowRight size={14} aria-hidden="true" />
                </button>
              </div>
            </div>
          </div>

          {/* Live 1:1 Interactive Preview Stage (appears first on mobile so preview & controls sit together) */}
          <div className="studio-stage">
            <div className="stage-topbar">
              <div className="segmented-pill" role="group" aria-label="Preview view mode">
                <button
                  type="button"
                  className={stageMode === 'direct' ? 'active' : ''}
                  onClick={() => setStageMode('direct')}
                  aria-label="See with your own eyes (1:1)"
                >
                  <Eye size={15} aria-hidden="true" /> Own eyes (1:1)
                </button>
                <button
                  type="button"
                  className={stageMode === 'curtain' ? 'active' : ''}
                  onClick={() => setStageMode('curtain')}
                  aria-label="Simulated eye curtain"
                >
                  <SplitSquareHorizontal size={15} aria-hidden="true" /> Eye curtain
                </button>
              </div>

              {stageMode === 'direct' && (
                <div className="mobile-compare-bar" role="group" aria-label="Compare filtered or original view">
                  <span className="visually-hidden">Compare:</span>
                  <div className="segmented-pill">
                    <button
                      type="button"
                      className={directFocusView === 'compensated' ? 'active' : ''}
                      onClick={() => setDirectFocusView('compensated')}
                    >
                      Filtered
                    </button>
                    <button
                      type="button"
                      className={directFocusView === 'unmodified' ? 'active' : ''}
                      onClick={() => setDirectFocusView('unmodified')}
                    >
                      Original
                    </button>
                    <button
                      type="button"
                      className={directFocusView === 'both' ? 'active' : ''}
                      onClick={() => setDirectFocusView('both')}
                    >
                      Both
                    </button>
                  </div>
                </div>
              )}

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

            {/* Honest Reliability Notice using active HiDPI preview PSF */}
            {activePreviewPsf && activePreviewPsf.modelReliability !== 'reliable' && (
              <div
                className={
                  activePreviewPsf.modelReliability === 'unreliable'
                    ? 'callout-danger'
                    : 'callout-warn'
                }
                role="alert"
              >
                <AlertTriangle size={16} aria-hidden="true" />
                <div>
                  <strong>
                    Optical model {activePreviewPsf.modelReliability} (
                    {(activePreviewPsf.capturedEnergyFraction * 100).toFixed(0)}% PSF captured
                    {renderScale > 1 ? ` at ${renderScale}× HiDPI` : ''}):
                  </strong>{' '}
                  At this blur level, flat 2D screens hit fundamental optical limits—try larger text
                  or moving closer.
                </div>
              </div>
            )}

            <div
              className={`stage-canvas-area ${
                previewStale || isSimulatingBaselineCurtain ? 'preview-stale' : ''
              }`}
            >
              {stageMode === 'direct' ? (
                <div className="home-direct-pair">
                  {showOrigFigure && (
                    <figure className="stage-figure">
                      <figcaption>
                        <strong>Unmodified</strong>
                        <span className="quiet-tag">
                          {renderScale > 1 ? `1:1 physical · ${renderScale}× HiDPI` : '1:1 CSS pixels'}
                        </span>
                      </figcaption>
                      <div className="physical-canvas-frame">
                        <div className="canvas-bezel">
                          <canvas
                            ref={origCanvasRef}
                            width={backingW}
                            height={backingH}
                            data-render-scale={renderScale}
                            className="physical-canvas-exact"
                            style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                          />
                        </div>
                      </div>
                    </figure>
                  )}

                  {showCompFigure && (
                    <figure className="stage-figure stage-figure-accent">
                      <figcaption>
                        <strong title={comparisonHeading}>{comparisonHeading}</strong>
                        <span className="quiet-tag quiet-tag-accent">{comparisonTagText}</span>
                      </figcaption>
                      <div className="physical-canvas-frame">
                        <div className="canvas-bezel canvas-bezel-accent">
                          {baselineMode === 'clearsight' ? (
                            <HdrCanvas
                              width={backingW}
                              height={backingH}
                              cssWidth={CANVAS_W}
                              cssHeight={CANVAS_H}
                              renderScale={renderScale}
                              useHdrPresentation={effectiveHdrState.usesHdrPresentation}
                              hdrBackend={hdrCaps.backend}
                              webgl2HdrFallbackAvailable={hdrCaps.webgl2HdrFallbackAvailable}
                              onPresentationFallback={onHdrPresentationFallback}
                              linearRgba={result?.displayedLinearRgba}
                              srgbRgba={result?.displayedRgba}
                              frameWidth={result?.width ?? backingW}
                              frameHeight={result?.height ?? backingH}
                              className="physical-canvas-exact"
                            />
                          ) : (
                            <canvas
                              ref={baselineCanvasRef}
                              width={backingW}
                              height={backingH}
                              data-render-scale={renderScale}
                              className="physical-canvas-exact"
                              style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                            />
                          )}
                        </div>
                      </div>
                    </figure>
                  )}
                </div>
              ) : (
                <div className="home-curtain-wrap">
                  <p className="curtain-caveat">
                    <strong>Simulated retinal projection</strong> ({activeProfileBadge}) — both
                    sides pass through the identical modeled ocular PSF (useful for intuition, not
                    proof of real human reading).
                    {result?.compensatedMetrics.retinalPeakRadiance &&
                      result.compensatedMetrics.retinalPeakRadiance > 1.02 &&
                      !effectiveHdrState.usesHdrPresentation && (
                        <>
                          {' '}
                          Simulated retinal peak{' '}
                          {result.compensatedMetrics.retinalPeakRadiance.toFixed(2)}× SDR clips on
                          SDR screens (penalized in extended-range metrics).
                        </>
                      )}
                  </p>
                  <div className="physical-canvas-frame">
                    <div
                      className="split-stage"
                      style={{ width: `${CANVAS_W}px`, height: `${CANVAS_H}px` }}
                    >
                      <canvas
                        ref={curtainLeftRef}
                        width={backingW}
                        height={backingH}
                        data-render-scale={renderScale}
                        className="split-canvas"
                      />
                      {baselineMode === 'clearsight' &&
                      effectiveHdrState.usesHdrPresentation &&
                      result?.compensatedRetinalLinearRgba ? (
                        <HdrCanvas
                          outerCanvasRef={curtainRightRef}
                          width={backingW}
                          height={backingH}
                          cssWidth={CANVAS_W}
                          cssHeight={CANVAS_H}
                          renderScale={renderScale}
                          useHdrPresentation={true}
                          hdrBackend={hdrCaps.backend}
                          webgl2HdrFallbackAvailable={hdrCaps.webgl2HdrFallbackAvailable}
                          onPresentationFallback={onHdrPresentationFallback}
                          linearRgba={result.compensatedRetinalLinearRgba}
                          srgbRgba={result.compensatedRetinalRgba}
                          frameWidth={result.width}
                          frameHeight={result.height}
                          className="split-canvas split-overlay"
                          style={{ clipPath: `inset(0 0 0 ${curtainPos}%)` }}
                        />
                      ) : (
                        <canvas
                          ref={curtainRightRef}
                          width={backingW}
                          height={backingH}
                          data-render-scale={renderScale}
                          className="split-canvas split-overlay"
                          style={{ clipPath: `inset(0 0 0 ${curtainPos}%)` }}
                        />
                      )}
                      <div className="split-divider" style={{ left: `${curtainPos}%` }}>
                        <span className="split-label split-left">Unmodified eye view</span>
                        <span className="split-label split-right">{comparisonCurtainLabel}</span>
                      </div>
                    </div>
                  </div>
                  <label className="studio-slider" style={{ maxWidth: 420, margin: '12px auto 0' }}>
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

            {/* Quick controls sit directly under the preview so adjusting and looking need no scrolling */}
            <div className="stage-quick-controls">
              <label className={`studio-slider ${!strengthApplies ? 'is-disabled' : ''}`}>
                <div className="studio-slider-row">
                  <span>Filter strength</span>
                  <strong className="tabular">
                    {!strengthApplies
                      ? baselineMode === 'bold-tracked'
                        ? 'N/A (Bold text)'
                        : baselineMode === 'magnified-135'
                          ? 'N/A (Larger text)'
                          : 'Off (Unmodified)'
                      : `${Math.round(algoParams.strength * 100)}%${algoParams.strength === 0 ? ' (off)' : ''}`}
                  </strong>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  disabled={!strengthApplies}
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
                  step={1}
                  aria-describedby="studio-distance-hint"
                  value={config.viewingDistanceCm}
                  onChange={(e) =>
                    onChangeConfig({
                      ...config,
                      viewingDistanceCm: parseInt(e.target.value, 10),
                    })
                  }
                />
              </label>
              <p id="studio-distance-hint" className="panel-hint studio-distance-hint">
                Set distance to where your eyes are <em>now</em>. If you lean in, slide it closer too: leaning
                in by a hand's width can make the filter read worse than none.
              </p>
              {distanceCheckEnabled && (
                <div className="studio-distance-check">
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={!calibrationStatus.isValidPhysicalScale}
                    onClick={() => setDistanceCheckOpen(true)}
                  >
                    Measure my distance
                  </button>
                  {!calibrationStatus.isValidPhysicalScale && (
                    <span className="panel-hint">Match your screen size first (needed for measuring).</span>
                  )}
                </div>
              )}
              {distanceCheckOpen && (
                <DistanceCheck
                  displayPpi={config.displayPpi}
                  onApply={(cm) => {
                    onChangeConfig({ ...config, viewingDistanceCm: cm });
                    setDistanceCheckOpen(false);
                  }}
                  onClose={() => setDistanceCheckOpen(false)}
                />
              )}

            </div>

            {/* Quiet Physical & Optical Footing */}
            <div className="stage-footbar">
              <span className="stage-foot-item">
                {calibrationStatus.isValidPhysicalScale ? (
                  <>
                    <CheckCircle2 size={15} aria-hidden="true" />
                    <span>
                      {calibrationStatus.shortLabel}
                      {res ? ` · ${res.pixelsPerDegree.toFixed(0)} px/deg` : ''}
                    </span>
                  </>
                ) : (
                  <>
                    <AlertTriangle size={15} aria-hidden="true" />
                    <span>{calibrationStatus.shortLabel}</span>
                    <button
                      type="button"
                      className="inline-link-btn"
                      onClick={() => onNavigate('tune')}
                    >
                      Match screen size →
                    </button>
                  </>
                )}
              </span>

              {effectiveMaxDisplayRadiance > 1.001 && result && (
                <span className="stage-foot-item hdr-foot-pill tabular">
                  {effectiveHdrState.shortLabel} · Peak {result.peakRadiance.toFixed(2)}× SDR (
                  {(result.hdrPixelFraction * 100).toFixed(0)}% &gt; 1.0)
                </span>
              )}

              {result?.computeBackend === 'webgpu' && (
                <span className="stage-foot-item tabular">
                  GPU · {result.compensatedMetrics.computeTimeMs.toFixed(0)} ms
                </span>
              )}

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
