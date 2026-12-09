import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmId, AlgorithmParams, runAlgorithm } from '../../algorithms';
import {
  computeMnreadMetrics,
  logMarToSnellen,
  MnreadSummary,
  MnreadTrial,
} from '../../metrics/metrics';
import {
  fisherYatesShuffle,
  FourAfcThresholdResult,
  scoreLandolt4Afc,
} from '../../metrics/psychophysics';
import {
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  PsfResult,
  rgbaToLinearRgb,
} from '../../optics';
import { computeOpticalFingerprint } from '../../optics/profileValidation';
import {
  LandoltDirection,
  logMarToPixels,
  MNREAD_SENTENCES,
  renderLandoltTrialCanvas,
  renderMnreadSentenceCanvas,
} from '../../stimuli/generators';
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Download,
  Eye,
  EyeOff,
  Play,
  RotateCcw,
  Timer,
} from 'lucide-react';

interface ReadabilityWorkspaceProps {
  config: OpticalConfig;
  psf: PsfResult | null;
  algoParams: AlgorithmParams;
}

// Separate Landolt C (strict equal-size angular conditions!) from Continuous Reading (where bold+tracking keeps x-height!)
type LandoltConditionId = 'unmodified' | 'csf-perceptual-admm' | 'realtime-fir' | 'unsharp-mask' | 'high-contrast';
type ReadingConditionId = 'unmodified' | 'csf-perceptual-admm' | 'realtime-fir' | 'unsharp-mask' | 'bold-tracked';

const LANDOLT_CONDITIONS: Array<{ id: LandoltConditionId; label: string }> = [
  { id: 'unmodified', label: 'Unmodified Baseline' },
  { id: 'csf-perceptual-admm', label: 'ClearSight CSF-ADMM' },
  { id: 'realtime-fir', label: 'Real-Time Compact FIR' },
  { id: 'unsharp-mask', label: 'Unsharp Mask (Generic)' },
  { id: 'high-contrast', label: 'High-Contrast Baseline' },
];

const READING_CONDITIONS: Array<{ id: ReadingConditionId; label: string }> = [
  { id: 'unmodified', label: 'Unmodified Baseline' },
  { id: 'csf-perceptual-admm', label: 'ClearSight CSF-ADMM' },
  { id: 'realtime-fir', label: 'Real-Time Compact FIR' },
  { id: 'unsharp-mask', label: 'Unsharp Mask (Generic)' },
  { id: 'bold-tracked', label: 'Bold + Wider Tracking (Same x-Height)' },
];

// 5 trials per level in 4AFC: exact binomial P(>=4/5 by chance) = 1.5625%
const LANDOLT_LEVELS_LOGMAR = [0.6, 0.45, 0.3, 0.15, 0.0, -0.1];
const LANDOLT_TRIALS_PER_LEVEL = 5;
const LANDOLT_STRICT_PASS = 4;
const DIRECTIONS: LandoltDirection[] = ['up', 'right', 'down', 'left'];

// Standard 0.10 logMAR steps (8 levels: +0.70 down to 0.00)
const READING_LEVELS_LOGMAR = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0];

interface LandoltResponse {
  logMar: number;
  expected: LandoltDirection;
  actual: LandoltDirection;
  correct: boolean;
}

interface LandoltRunRecord {
  conditionId: LandoltConditionId;
  responses: LandoltResponse[];
  scoring: FourAfcThresholdResult;
  snellenStrict: string;
  snellenSk: string;
  comfortRating: number;
  configFingerprint: string;
}

interface ReadingRunRecord {
  conditionId: ReadingConditionId;
  trials: MnreadTrial[];
  summary: MnreadSummary;
  comfortRating: number;
  configFingerprint: string;
  hadViewportClamping: boolean;
}

function applyAlgorithmToCanvas(
  canvas: HTMLCanvasElement,
  algId: AlgorithmId | 'bold-tracked',
  config: OpticalConfig,
  psf: PsfResult,
  algoParams: AlgorithmParams
) {
  if (algId === 'unmodified' || algId === 'bold-tracked') return;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;
  const { width, height } = canvas;
  const srcRgba = ctx.getImageData(0, 0, width, height).data;
  const linear = rgbaToLinearRgb(srcRgba, width, height);
  const out = runAlgorithm(
    algId,
    linear,
    { psf, luminanceCdM2: config.displayLuminanceCdM2 },
    { ...algoParams, admmIterations: Math.min(10, algoParams.admmIterations) }
  );
  const rgba = linearRgbToRgba(out.displayed);
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

function createBlindMap<T extends string>(ids: readonly T[]): Record<T, string> {
  const aliases = fisherYatesShuffle(ids.map((_, i) => `Mode ${String.fromCharCode(65 + i)}`));
  const map = {} as Record<T, string>;
  ids.forEach((id, i) => {
    map[id] = aliases[i];
  });
  return map;
}

export const ReadabilityWorkspace: React.FC<ReadabilityWorkspaceProps> = ({
  config,
  psf,
  algoParams,
}) => {
  const [subTest, setSubTest] = useState<'landolt' | 'mnread'>('landolt');
  const [blindMode, setBlindMode] = useState(true);
  const [revealed, setRevealed] = useState(false);

  const [landoltBlindMap, setLandoltBlindMap] = useState<Record<LandoltConditionId, string>>(() =>
    createBlindMap(LANDOLT_CONDITIONS.map((c) => c.id))
  );
  const [readingBlindMap, setReadingBlindMap] = useState<Record<ReadingConditionId, string>>(() =>
    createBlindMap(READING_CONDITIONS.map((c) => c.id))
  );

  const currentFingerprint = useMemo(() => computeOpticalFingerprint(config), [config]);
  const [sessionFingerprint, setSessionFingerprint] = useState<string | null>(null);
  const configDrifted = sessionFingerprint !== null && sessionFingerprint !== currentFingerprint;

  const landoltLabel = (id: LandoltConditionId) =>
    blindMode && !revealed
      ? landoltBlindMap[id]
      : (LANDOLT_CONDITIONS.find((c) => c.id === id)?.label ?? id);

  const readingLabel = (id: ReadingConditionId) =>
    blindMode && !revealed
      ? readingBlindMap[id]
      : (READING_CONDITIONS.find((c) => c.id === id)?.label ?? id);

  // --- LANDOLT C 4AFC STATE ---
  const [activeLandoltCond, setActiveLandoltCond] = useState<LandoltConditionId>('unmodified');
  const [landoltActive, setLandoltActive] = useState(false);
  const [landoltLevelIdx, setLandoltLevelIdx] = useState(0);
  const [landoltTrialInLevel, setLandoltTrialInLevel] = useState(0);
  const [landoltLevelDirs, setLandoltLevelDirs] = useState<LandoltDirection[]>([]);
  const [landoltResponses, setLandoltResponses] = useState<LandoltResponse[]>([]);
  const [landoltConsecFails, setLandoltConsecFails] = useState(0);
  const [landoltComfort, setLandoltComfort] = useState(3);
  const [landoltGeom, setLandoltGeom] = useState<{
    width: number;
    height: number;
    outerPx: number;
    gapPx: number;
  } | null>(null);
  const [landoltResults, setLandoltResults] = useState<
    Partial<Record<LandoltConditionId, LandoltRunRecord>>
  >({});
  const landoltCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- MNREAD-STYLE CONTINUOUS READING STATE ---
  const [activeReadingCond, setActiveReadingCond] = useState<ReadingConditionId>('unmodified');
  const [readingRunning, setReadingRunning] = useState(false);
  const [readingStepIdx, setReadingStepIdx] = useState(0);
  const [readingDeck, setReadingDeck] = useState<string[]>([]);
  const [readingPhase, setReadingPhase] = useState<'masked' | 'timing' | 'scoring'>('masked');
  const [readingTimerStart, setReadingTimerStart] = useState<number | null>(null);
  const [readingElapsedSec, setReadingElapsedSec] = useState<number>(0);
  const [readingErrors, setReadingErrors] = useState<number>(0);
  const [readingTrials, setReadingTrials] = useState<MnreadTrial[]>([]);
  const [readingComfort, setReadingComfort] = useState(3);
  const [readingGeom, setReadingGeom] = useState<{
    width: number;
    height: number;
    targetXHeightPx: number;
    measuredXHeightPx: number;
    clampedToViewport: boolean;
  } | null>(null);
  const [readingClampedAny, setReadingClampedAny] = useState(false);
  const [readingResults, setReadingResults] = useState<
    Partial<Record<ReadingConditionId, ReadingRunRecord>>
  >({});
  const readingCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Snapshot PSF for stability during an active trial run
  const effectivePsf = useMemo(() => psf ?? generatePsf(config, { maxKernelSize: 45 }), [psf, config]);

  // Generate balanced unbiased 5-trial direction sequence per level
  const makeLevelDirections = () => {
    const base = fisherYatesShuffle([...DIRECTIONS]);
    base.push(DIRECTIONS[Math.floor(Math.random() * 4)]);
    return fisherYatesShuffle(base);
  };

  const startLandolt = () => {
    if (!sessionFingerprint) setSessionFingerprint(currentFingerprint);
    setLandoltLevelIdx(0);
    setLandoltTrialInLevel(0);
    setLandoltLevelDirs(makeLevelDirections());
    setLandoltResponses([]);
    setLandoltConsecFails(0);
    setLandoltActive(true);
  };

  // Render active Landolt C optotype at strict 1:1 CSS pixels
  useEffect(() => {
    if (!landoltActive || !landoltCanvasRef.current) return;
    const lm = LANDOLT_LEVELS_LOGMAR[landoltLevelIdx];
    const dir = landoltLevelDirs[landoltTrialInLevel];
    if (lm === undefined || !dir) return;
    const sizePx = logMarToPixels(lm, effectivePsf.residual.pixelsPerDegree);
    const geom = renderLandoltTrialCanvas(landoltCanvasRef.current, sizePx, dir, config.polarity);
    applyAlgorithmToCanvas(
      landoltCanvasRef.current,
      activeLandoltCond,
      config,
      effectivePsf,
      algoParams
    );
    setLandoltGeom(geom);
  }, [
    landoltActive,
    landoltLevelIdx,
    landoltTrialInLevel,
    landoltLevelDirs,
    activeLandoltCond,
    config,
    effectivePsf,
    algoParams,
  ]);

  const finishLandoltRun = useCallback(
    (finalResponses: LandoltResponse[]) => {
      const scoring = scoreLandolt4Afc(
        finalResponses,
        LANDOLT_LEVELS_LOGMAR,
        LANDOLT_TRIALS_PER_LEVEL,
        LANDOLT_STRICT_PASS
      );
      const record: LandoltRunRecord = {
        conditionId: activeLandoltCond,
        responses: finalResponses,
        scoring,
        snellenStrict: logMarToSnellen(scoring.strictPassedLogMar),
        snellenSk: logMarToSnellen(scoring.spearmanKarberLogMar),
        comfortRating: landoltComfort,
        configFingerprint: currentFingerprint,
      };
      setLandoltResults((prev) => ({ ...prev, [activeLandoltCond]: record }));
      setLandoltActive(false);
    },
    [activeLandoltCond, landoltComfort, currentFingerprint]
  );

  const recordLandoltAnswer = useCallback(
    (dir: LandoltDirection) => {
      if (!landoltActive) return;
      const lm = LANDOLT_LEVELS_LOGMAR[landoltLevelIdx];
      const expected = landoltLevelDirs[landoltTrialInLevel];
      if (lm === undefined || !expected) return;

      const nextResponses: LandoltResponse[] = [
        ...landoltResponses,
        { logMar: lm, expected, actual: dir, correct: dir === expected },
      ];
      setLandoltResponses(nextResponses);

      if (landoltTrialInLevel + 1 < LANDOLT_TRIALS_PER_LEVEL) {
        setLandoltTrialInLevel((t) => t + 1);
      } else {
        // Completed 5 trials at current level -> check strict stopping rule
        const levelCorrect = nextResponses
          .filter((r) => Math.abs(r.logMar - lm) < 1e-6 && r.correct)
          .length;
        const passed = levelCorrect >= LANDOLT_STRICT_PASS;
        const nextConsecFails = passed ? 0 : landoltConsecFails + 1;
        setLandoltConsecFails(nextConsecFails);

        // Stop early if performance drops to chance (<=1/5) or fails 2 consecutive levels
        if (
          levelCorrect <= 1 ||
          nextConsecFails >= 2 ||
          landoltLevelIdx + 1 >= LANDOLT_LEVELS_LOGMAR.length
        ) {
          finishLandoltRun(nextResponses);
        } else {
          setLandoltLevelIdx((l) => l + 1);
          setLandoltTrialInLevel(0);
          setLandoltLevelDirs(makeLevelDirections());
        }
      }
    },
    [
      landoltActive,
      landoltLevelIdx,
      landoltTrialInLevel,
      landoltLevelDirs,
      landoltResponses,
      landoltConsecFails,
      finishLandoltRun,
    ]
  );

  useEffect(() => {
    if (!landoltActive) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'ArrowUp') {
        e.preventDefault();
        recordLandoltAnswer('up');
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        recordLandoltAnswer('right');
      } else if (e.key === 'ArrowDown') {
        e.preventDefault();
        recordLandoltAnswer('down');
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        recordLandoltAnswer('left');
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [landoltActive, recordLandoltAnswer]);

  // --- MNREAD-STYLE READING FLOW (MASKED UNTIL TIMER STARTS) ---
  const startReadingRun = () => {
    if (!sessionFingerprint) setSessionFingerprint(currentFingerprint);
    setReadingDeck(fisherYatesShuffle(MNREAD_SENTENCES));
    setReadingStepIdx(0);
    setReadingTrials([]);
    setReadingPhase('masked');
    setReadingTimerStart(null);
    setReadingElapsedSec(0);
    setReadingErrors(0);
    setReadingClampedAny(false);
    setReadingGeom(null);
    setReadingRunning(true);
  };

  useEffect(() => {
    if (readingPhase !== 'timing' || readingTimerStart === null) return;
    const id = window.setInterval(() => {
      setReadingElapsedSec((performance.now() - readingTimerStart) / 1000);
    }, 50);
    return () => window.clearInterval(id);
  }, [readingPhase, readingTimerStart]);

  // Render sentence ONLY when revealed ('timing' phase), never while 'masked'
  useEffect(() => {
    if (!readingRunning || readingPhase !== 'timing' || !readingCanvasRef.current) return;
    const lm = READING_LEVELS_LOGMAR[readingStepIdx];
    const sentence = readingDeck[readingStepIdx % readingDeck.length];
    if (lm === undefined || !sentence) return;

    const maxW = Math.min(680, Math.max(300, window.innerWidth - 64));
    const geom = renderMnreadSentenceCanvas(
      readingCanvasRef.current,
      sentence,
      lm,
      effectivePsf.residual.pixelsPerDegree,
      config.polarity,
      activeReadingCond === 'bold-tracked',
      maxW
    );
    applyAlgorithmToCanvas(
      readingCanvasRef.current,
      activeReadingCond,
      config,
      effectivePsf,
      algoParams
    );
    setReadingGeom(geom);
    if (geom.clampedToViewport) setReadingClampedAny(true);
  }, [
    readingRunning,
    readingPhase,
    readingStepIdx,
    readingDeck,
    activeReadingCond,
    config,
    effectivePsf,
    algoParams,
  ]);

  const revealAndStartTimer = () => {
    setReadingElapsedSec(0);
    setReadingErrors(0);
    setReadingPhase('timing');
    // Start timer on the next animation frame right as the rendered canvas paints
    requestAnimationFrame(() => {
      setReadingTimerStart(performance.now());
    });
  };

  const stopReadingTimer = () => {
    if (readingTimerStart === null) return;
    const elapsed = Math.max(0.25, (performance.now() - readingTimerStart) / 1000);
    setReadingElapsedSec(elapsed);
    setReadingTimerStart(null);
    setReadingPhase('scoring');
  };

  const commitReadingStep = (abandoned: boolean) => {
    const lm = READING_LEVELS_LOGMAR[readingStepIdx];
    if (!abandoned && (readingPhase !== 'scoring' || readingElapsedSec <= 0.1)) {
      return; // Never fabricate fallback duration!
    }
    const trial: MnreadTrial = {
      nominalLogMar: lm,
      durationSec: abandoned ? 0 : readingElapsedSec,
      errorsWords: abandoned ? 10 : readingErrors,
      abandoned,
    };
    const nextTrials = [...readingTrials, trial];
    setReadingTrials(nextTrials);
    setReadingTimerStart(null);
    setReadingElapsedSec(0);
    setReadingErrors(0);

    if (abandoned || readingStepIdx + 1 >= READING_LEVELS_LOGMAR.length) {
      const summary = computeMnreadMetrics(nextTrials);
      setReadingResults((prev) => ({
        ...prev,
        [activeReadingCond]: {
          conditionId: activeReadingCond,
          trials: nextTrials,
          summary,
          comfortRating: readingComfort,
          configFingerprint: currentFingerprint,
          hadViewportClamping: readingClampedAny,
        },
      }));
      setReadingRunning(false);
      setReadingPhase('masked');
    } else {
      setReadingStepIdx((i) => i + 1);
      setReadingPhase('masked');
    }
  };

  const exportSessionJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      disclaimer:
        'Experimental non-clinical self-evaluation recorded locally by Celestia ClearSight Optical Lab.',
      opticalConfig: config,
      configFingerprint: currentFingerprint,
      pixelsPerDegree: effectivePsf.residual.pixelsPerDegree,
      protocolMetadata: {
        landolt: {
          method: '4AFC descending 5-trials/level (>=4/5 strict pass, p_chance=1.56%) + Spearman-Karber 62.5% threshold',
          levelsLogMar: LANDOLT_LEVELS_LOGMAR,
        },
        reading: {
          method: 'MNREAD-style masked-until-timer 60-character sentences in 0.10 logMAR steps (non-clinical)',
          levelsLogMar: READING_LEVELS_LOGMAR,
        },
      },
      landolt4AfcRuns: Object.values(landoltResults),
      readingSpeedRuns: Object.values(readingResults),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `clearsight-human-eval-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const resetAllSessions = () => {
    setLandoltResults({});
    setReadingResults({});
    setSessionFingerprint(null);
    setRevealed(false);
    setLandoltActive(false);
    setReadingRunning(false);
    setLandoltBlindMap(createBlindMap(LANDOLT_CONDITIONS.map((c) => c.id)));
    setReadingBlindMap(createBlindMap(READING_CONDITIONS.map((c) => c.id)));
  };

  const recordedLandolt = Object.values(landoltResults).filter(Boolean) as LandoltRunRecord[];
  const recordedReading = Object.values(readingResults).filter(Boolean) as ReadingRunRecord[];

  return (
    <div className="workspace">
      <div className="callout-warn">
        <strong>Experimental Uncorrected Human Readability Lab (Non-Clinical):</strong> Simulated
        retinal SSIM does not guarantee easier human reading. Calibrate your screen PPI first,
        remove eyewear, position at <span className="mono">{config.viewingDistanceCm} cm</span>, and
        compare conditions at strict <strong>1:1 CSS pixels</strong>. All records stay local.
      </div>

      {configDrifted && (
        <div className="callout-warn">
          <AlertTriangle size={16} />
          <span>
            <strong>Optical configuration changed since this evaluation session began.</strong>{' '}
            Recorded rows from earlier settings may not be directly comparable—click{' '}
            <strong>Clear</strong> to start a consistent matched-config comparison.
          </span>
        </div>
      )}

      {/* Mode Switcher & Blinding Controls */}
      <div className="toolbar-card">
        <div className="toolbar-row">
          <div className="segmented">
            <button
              type="button"
              className={subTest === 'landolt' ? 'active' : ''}
              onClick={() => setSubTest('landolt')}
            >
              4AFC Landolt C Recognition
            </button>
            <button
              type="button"
              className={subTest === 'mnread' ? 'active' : ''}
              onClick={() => setSubTest('mnread')}
            >
              MNREAD-Style Reading Speed
            </button>
          </div>

          <div className="btn-group">
            <label className="checkbox-inline">
              <input
                type="checkbox"
                checked={blindMode}
                onChange={(e) => {
                  setBlindMode(e.target.checked);
                  if (!e.target.checked) setRevealed(true);
                }}
              />
              <span>Blind condition labels</span>
            </label>
            {blindMode && !revealed && (
              <button type="button" className="btn-secondary btn-sm" onClick={() => setRevealed(true)}>
                <EyeOff size={14} /> Reveal Labels
              </button>
            )}
            <button
              type="button"
              className="btn-secondary btn-sm"
              disabled={recordedLandolt.length === 0 && recordedReading.length === 0}
              onClick={exportSessionJson}
            >
              <Download size={14} /> Export Local JSON
            </button>
            <button type="button" className="btn-ghost btn-sm" onClick={resetAllSessions}>
              <RotateCcw size={14} /> Clear
            </button>
          </div>
        </div>
      </div>

      {/* TEST A: 4AFC LANDOLT C OPTOTYPE RECOGNITION */}
      {subTest === 'landolt' && (
        <section className="card">
          <div className="card-header">
            <div>
              <h3>Experimental 4AFC Landolt C Recognition Threshold (Non-Clinical)</h3>
              <p className="sub-caption">
                5 randomized gap orientations per logMAR level (≥4/5 pass criterion ⇒ 1.56% per-level
                guessing false-positive rate vs. 25% 4AFC chance) with early stopping and
                Spearman–Kärber 62.5% threshold estimation. All conditions use identical ISO 8596
                angular optotype geometry at 1:1 CSS pixels.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Select condition:</span>
            <div className="stimulus-pills">
              {LANDOLT_CONDITIONS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  disabled={landoltActive}
                  className={`pill ${activeLandoltCond === c.id ? 'active' : ''}`}
                  onClick={() => setActiveLandoltCond(c.id)}
                >
                  {landoltLabel(c.id)} {landoltResults[c.id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {!landoltActive ? (
            <div className="test-launch-box">
              <label className="control-inline">
                <span>Subjective Visual Comfort (1 = straining, 5 = effortless):</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={landoltComfort}
                  onChange={(e) => setLandoltComfort(parseInt(e.target.value, 10))}
                />
                <strong className="mono">{landoltComfort}/5</strong>
              </label>
              <button type="button" className="btn-primary" onClick={startLandolt}>
                <Play size={14} /> Start 4AFC Run ({landoltLabel(activeLandoltCond)})
              </button>
            </div>
          ) : (
            <div className="landolt-stage">
              <div className="trial-progress">
                <span>
                  Condition: <strong>{landoltLabel(activeLandoltCond)}</strong>
                </span>
                <span className="mono">
                  Level {landoltLevelIdx + 1}/{LANDOLT_LEVELS_LOGMAR.length} • Trial{' '}
                  {landoltTrialInLevel + 1}/{LANDOLT_TRIALS_PER_LEVEL} •{' '}
                  {LANDOLT_LEVELS_LOGMAR[landoltLevelIdx].toFixed(2)} logMAR (
                  {logMarToSnellen(LANDOLT_LEVELS_LOGMAR[landoltLevelIdx])})
                  {landoltGeom ? ` • gap=${landoltGeom.gapPx.toFixed(1)} CSS px (1:1)` : ''}
                </span>
              </div>

              <div className="physical-canvas-frame">
                <canvas
                  ref={landoltCanvasRef}
                  className="optotype-canvas-exact"
                  style={
                    landoltGeom
                      ? { width: `${landoltGeom.width}px`, height: `${landoltGeom.height}px` }
                      : undefined
                  }
                />
              </div>

              <div className="dpad" role="group" aria-label="Landolt C gap direction">
                <button type="button" className="dpad-btn" onClick={() => recordLandoltAnswer('up')}>
                  <ArrowUp size={20} /> Up
                </button>
                <div className="dpad-mid">
                  <button type="button" className="dpad-btn" onClick={() => recordLandoltAnswer('left')}>
                    <ArrowLeft size={20} /> Left
                  </button>
                  <button type="button" className="dpad-btn" onClick={() => recordLandoltAnswer('right')}>
                    Right <ArrowRight size={20} />
                  </button>
                </div>
                <button type="button" className="dpad-btn" onClick={() => recordLandoltAnswer('down')}>
                  <ArrowDown size={20} /> Down
                </button>
              </div>
              <span className="sub-caption">Use arrow keys (↑ ↓ ← →) or buttons. Stops automatically if performance drops to chance.</span>
            </div>
          )}

          {recordedLandolt.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Spearman–Kärber (62.5% ± SE)</th>
                    <th>Strict Contiguous (≥4/5)</th>
                    <th>Snellen (SK)</th>
                    <th>Accuracy</th>
                    <th>Comfort</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedLandolt.map((run) => (
                    <tr key={run.conditionId}>
                      <td>
                        <strong>{landoltLabel(run.conditionId)}</strong>
                        {run.configFingerprint !== currentFingerprint && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            Prior Config
                          </span>
                        )}
                      </td>
                      <td className="mono">
                        {run.scoring.spearmanKarberLogMar.toFixed(2)} ±{' '}
                        {run.scoring.standardErrorLogMar.toFixed(2)} logMAR
                      </td>
                      <td className="mono">
                        {run.scoring.strictPassedLogMar.toFixed(2)} logMAR ({run.snellenStrict})
                      </td>
                      <td className="mono">{run.snellenSk}</td>
                      <td className="mono">{Math.round(run.scoring.overallAccuracy * 100)}%</td>
                      <td className="mono">{run.comfortRating} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* TEST B: MNREAD-STYLE CONTINUOUS READING PERFORMANCE */}
      {subTest === 'mnread' && (
        <section className="card">
          <div className="card-header">
            <div>
              <h3>MNREAD-Style Experimental Reading Assessment (Non-Clinical)</h3>
              <p className="sub-caption">
                Strictly standardized <strong>60-character (10.0 standard-word)</strong> sentences
                in <strong>0.10 logMAR steps</strong> (+0.70 to 0.00 logMAR) with measured lowercase
                &lsquo;x&rsquo; height at 1:1 CSS pixels. Sentences remain{' '}
                <strong>masked until you start the timer</strong>; untimed submissions are blocked.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Select condition:</span>
            <div className="stimulus-pills">
              {READING_CONDITIONS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  disabled={readingRunning}
                  className={`pill ${activeReadingCond === c.id ? 'active' : ''}`}
                  onClick={() => setActiveReadingCond(c.id)}
                >
                  {readingLabel(c.id)} {readingResults[c.id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {!readingRunning ? (
            <div className="test-launch-box">
              <label className="control-inline">
                <span>Perceived Reading Comfort (1–5):</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={readingComfort}
                  onChange={(e) => setReadingComfort(parseInt(e.target.value, 10))}
                />
                <strong className="mono">{readingComfort}/5</strong>
              </label>
              <button type="button" className="btn-primary" onClick={startReadingRun}>
                <Play size={14} /> Start Timed Reading Run ({readingLabel(activeReadingCond)})
              </button>
            </div>
          ) : (
            <div className="mnread-stage">
              <div className="trial-progress">
                <span>
                  Condition: <strong>{readingLabel(activeReadingCond)}</strong>
                </span>
                <span className="mono">
                  Sentence {readingStepIdx + 1}/{READING_LEVELS_LOGMAR.length} •{' '}
                  {READING_LEVELS_LOGMAR[readingStepIdx].toFixed(2)} logMAR (
                  {logMarToSnellen(READING_LEVELS_LOGMAR[readingStepIdx])})
                  {readingGeom
                    ? ` • x-height=${readingGeom.measuredXHeightPx.toFixed(1)}/${readingGeom.targetXHeightPx.toFixed(1)} CSS px`
                    : ''}
                </span>
              </div>

              {readingGeom?.clampedToViewport && (
                <div className="inline-alert">
                  <AlertTriangle size={14} />
                  <span>
                    Viewport narrower than unclipped sentence width at this print size; canvas
                    preserves 1:1 CSS pixels inside horizontal scroll.
                  </span>
                </div>
              )}

              {readingPhase === 'masked' && (
                <div className="reading-mask-box">
                  <Eye size={22} />
                  <p>
                    <strong>Sentence Masked</strong> — Position your eyes at{' '}
                    <span className="mono">{config.viewingDistanceCm} cm</span> without eyewear, then
                    click below to reveal the sentence and start the clock simultaneously.
                  </p>
                  <div className="btn-group">
                    <button type="button" className="btn-primary" onClick={revealAndStartTimer}>
                      <Timer size={15} /> Reveal Sentence &amp; Start Timer
                    </button>
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => commitReadingStep(true)}
                    >
                      Skip / Too Small to Read (End Run)
                    </button>
                  </div>
                </div>
              )}

              {readingPhase === 'timing' && (
                <>
                  <div className="physical-canvas-frame">
                    <canvas
                      ref={readingCanvasRef}
                      className="mnread-canvas-exact"
                      style={
                        readingGeom
                          ? { width: `${readingGeom.width}px`, height: `${readingGeom.height}px` }
                          : undefined
                      }
                    />
                  </div>
                  <div className="mnread-controls">
                    <button type="button" className="btn-primary" onClick={stopReadingTimer}>
                      Finished Reading — Stop Timer ({readingElapsedSec.toFixed(2)} s)
                    </button>
                    <button
                      type="button"
                      className="btn-ghost"
                      onClick={() => commitReadingStep(true)}
                    >
                      Cannot Read (End Run)
                    </button>
                  </div>
                </>
              )}

              {readingPhase === 'scoring' && (
                <div className="reading-mask-box">
                  <p>
                    <strong>Recorded Time:</strong>{' '}
                    <span className="mono">{readingElapsedSec.toFixed(2)} s</span> (sentence masked
                    during scoring). Enter any skipped or misread words (0–10):
                  </p>
                  <div className="mnread-controls">
                    <label className="control-inline">
                      <span>Word Errors (0–10):</span>
                      <input
                        type="number"
                        min={0}
                        max={10}
                        value={readingErrors}
                        onChange={(e) =>
                          setReadingErrors(
                            Math.max(0, Math.min(10, parseInt(e.target.value || '0', 10)))
                          )
                        }
                        className="input-num-sm"
                      />
                    </label>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={() => commitReadingStep(false)}
                    >
                      Save Timed Trial &amp; Continue
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}

          {recordedReading.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Reading Acuity (RA)</th>
                    <th>Snellen</th>
                    <th>Max Speed (MRS)</th>
                    <th>Critical Print (CPS)</th>
                    <th>Partial Speed Index*</th>
                    <th>Comfort</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedReading.map((run) => (
                    <tr key={run.conditionId}>
                      <td>
                        <strong>{readingLabel(run.conditionId)}</strong>
                        {run.configFingerprint !== currentFingerprint && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            Prior Config
                          </span>
                        )}
                      </td>
                      <td className="mono">{run.summary.readingAcuityLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">{run.summary.snellenEquivalent}</td>
                      <td className="mono">{run.summary.maxReadingSpeedWpm} wpm</td>
                      <td className="mono">{run.summary.criticalPrintSizeLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">
                        {run.summary.coversFullRaiRange && run.summary.readingAccessibilityIndex !== null
                          ? `${run.summary.readingAccessibilityIndex.toFixed(2)} (Full RAI)`
                          : `${run.summary.partialSpeedIndex.toFixed(2)} (0.0–0.7)`}
                      </td>
                      <td className="mono">{run.comfortRating} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="sub-caption" style={{ marginTop: 6 }}>
                *Clinical MNREAD RAI (Calabrèse et al., 2016) requires all 10 sizes from 0.0 to 0.9
                logMAR; this browser protocol spans 0.0–0.7 logMAR and therefore reports a partial-range
                speed index (mean wpm / 200).
              </p>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
