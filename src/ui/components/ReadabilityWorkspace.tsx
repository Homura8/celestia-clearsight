import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlgorithmId,
  AlgorithmParams,
  runAlgorithm,
} from '../../algorithms';
import {
  computeMnreadMetrics,
  logMarToSnellen,
  MnreadSummary,
  MnreadTrial,
} from '../../metrics/metrics';
import {
  generatePsf,
  linearRgbToRgba,
  OpticalConfig,
  PsfResult,
  rgbaToLinearRgb,
} from '../../optics';
import {
  LandoltDirection,
  logMarToPixels,
  MNREAD_SENTENCES,
  renderLandoltTrialCanvas,
  renderMnreadSentenceCanvas,
} from '../../stimuli/generators';
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Download,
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

type EvalConditionId = 'unmodified' | 'csf-perceptual-admm' | 'realtime-fir' | 'unsharp-mask' | 'bold-enlarged';

interface EvalConditionMeta {
  id: EvalConditionId;
  label: string;
  blindAlias: string;
}

const EVAL_CONDITIONS: EvalConditionMeta[] = [
  { id: 'unmodified', label: 'Unmodified Baseline', blindAlias: 'Condition A' },
  { id: 'csf-perceptual-admm', label: 'ClearSight CSF-ADMM', blindAlias: 'Condition B' },
  { id: 'realtime-fir', label: 'Real-Time Compact FIR', blindAlias: 'Condition C' },
  { id: 'unsharp-mask', label: 'Unsharp Mask (Generic)', blindAlias: 'Condition D' },
  { id: 'bold-enlarged', label: 'Typographic Baseline (Bold/Larger)', blindAlias: 'Condition E' },
];

const LANDOLT_LEVELS_LOGMAR = [0.65, 0.5, 0.35, 0.2, 0.05, -0.05];
const TRIALS_PER_LEVEL = 3;
const DIRECTIONS: LandoltDirection[] = ['up', 'right', 'down', 'left'];

const MNREAD_LEVELS_LOGMAR = [0.75, 0.6, 0.45, 0.3, 0.15, 0.0];

interface LandoltResponse {
  logMar: number;
  expected: LandoltDirection;
  actual: LandoltDirection;
  correct: boolean;
}

interface LandoltRunSummary {
  conditionId: EvalConditionId;
  responses: LandoltResponse[];
  thresholdLogMar: number;
  snellen: string;
  overallAccuracy: number;
  comfortRating: number;
}

interface MnreadConditionRun {
  conditionId: EvalConditionId;
  trials: MnreadTrial[];
  summary: MnreadSummary;
  comfortRating: number;
}

function applyConditionToCanvas(
  canvas: HTMLCanvasElement,
  conditionId: EvalConditionId,
  config: OpticalConfig,
  psf: PsfResult,
  algoParams: AlgorithmParams
) {
  if (conditionId === 'unmodified' || conditionId === 'bold-enlarged') return;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return;
  const { width, height } = canvas;
  const srcRgba = ctx.getImageData(0, 0, width, height).data;
  const linear = rgbaToLinearRgb(srcRgba, width, height);
  const out = runAlgorithm(
    conditionId as AlgorithmId,
    linear,
    { psf, luminanceCdM2: config.displayLuminanceCdM2 },
    { ...algoParams, admmIterations: Math.min(10, algoParams.admmIterations) }
  );
  const rgba = linearRgbToRgba(out.displayed);
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
}

export const ReadabilityWorkspace: React.FC<ReadabilityWorkspaceProps> = ({
  config,
  psf,
  algoParams,
}) => {
  const [subTest, setSubTest] = useState<'landolt' | 'mnread'>('landolt');
  const [blindMode, setBlindMode] = useState(true);
  const [revealed, setRevealed] = useState(false);

  // Shuffled blind mapping (stable per session reset)
  const [blindMap, setBlindMap] = useState<Record<EvalConditionId, string>>(() => {
    const aliases = ['Mode A', 'Mode B', 'Mode C', 'Mode D', 'Mode E'];
    const ids: EvalConditionId[] = [
      'unmodified',
      'csf-perceptual-admm',
      'realtime-fir',
      'unsharp-mask',
      'bold-enlarged',
    ];
    // Deterministic Fisher-Yates using Math.random on mount
    const shuffled = [...aliases].sort(() => Math.random() - 0.5);
    const map = {} as Record<EvalConditionId, string>;
    ids.forEach((id, i) => {
      map[id] = shuffled[i];
    });
    return map;
  });

  const displayName = (id: EvalConditionId) => {
    if (blindMode && !revealed) return blindMap[id];
    return EVAL_CONDITIONS.find((c) => c.id === id)?.label ?? id;
  };

  // --- LANDOLT C STATE ---
  const [activeLandoltCond, setActiveLandoltCond] = useState<EvalConditionId>('unmodified');
  const [landoltActive, setLandoltActive] = useState(false);
  const [landoltQueue, setLandoltQueue] = useState<Array<{ logMar: number; dir: LandoltDirection }>>([]);
  const [landoltIdx, setLandoltIdx] = useState(0);
  const [landoltResponses, setLandoltResponses] = useState<LandoltResponse[]>([]);
  const [landoltComfort, setLandoltComfort] = useState(3);
  const [landoltResults, setLandoltResults] = useState<Partial<Record<EvalConditionId, LandoltRunSummary>>>({});
  const landoltCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- MNREAD STATE ---
  const [activeMnreadCond, setActiveMnreadCond] = useState<EvalConditionId>('unmodified');
  const [mnreadRunning, setMnreadRunning] = useState(false);
  const [mnreadStepIdx, setMnreadStepIdx] = useState(0);
  const [mnreadSentenceOffset, setMnreadSentenceOffset] = useState(0);
  const [mnreadTimerStart, setMnreadTimerStart] = useState<number | null>(null);
  const [mnreadElapsedSec, setMnreadElapsedSec] = useState<number>(0);
  const [mnreadErrors, setMnreadErrors] = useState<number>(0);
  const [mnreadTrials, setMnreadTrials] = useState<MnreadTrial[]>([]);
  const [mnreadComfort, setMnreadComfort] = useState(3);
  const [mnreadResults, setMnreadResults] = useState<Partial<Record<EvalConditionId, MnreadConditionRun>>>({});
  const mnreadCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const effectivePsf = useMemo(() => psf ?? generatePsf(config, { maxKernelSize: 37 }), [psf, config]);

  // Start Landolt C session
  const startLandolt = () => {
    const q: Array<{ logMar: number; dir: LandoltDirection }> = [];
    for (const lm of LANDOLT_LEVELS_LOGMAR) {
      for (let t = 0; t < TRIALS_PER_LEVEL; t++) {
        q.push({ logMar: lm, dir: DIRECTIONS[Math.floor(Math.random() * 4)] });
      }
    }
    setLandoltQueue(q);
    setLandoltIdx(0);
    setLandoltResponses([]);
    setLandoltActive(true);
  };

  // Render active Landolt C trial
  useEffect(() => {
    if (!landoltActive || !landoltCanvasRef.current || landoltIdx >= landoltQueue.length) return;
    const item = landoltQueue[landoltIdx];
    const sizePx = logMarToPixels(item.logMar, effectivePsf.residual.pixelsPerDegree);
    renderLandoltTrialCanvas(
      landoltCanvasRef.current,
      sizePx,
      item.dir,
      config.polarity,
      activeLandoltCond === 'bold-enlarged'
    );
    applyConditionToCanvas(
      landoltCanvasRef.current,
      activeLandoltCond,
      config,
      effectivePsf,
      algoParams
    );
  }, [landoltActive, landoltIdx, landoltQueue, activeLandoltCond, config, effectivePsf, algoParams]);

  const recordLandoltAnswer = useCallback(
    (dir: LandoltDirection) => {
      if (!landoltActive || landoltIdx >= landoltQueue.length) return;
      const item = landoltQueue[landoltIdx];
      const nextResponses: LandoltResponse[] = [
        ...landoltResponses,
        {
          logMar: item.logMar,
          expected: item.dir,
          actual: dir,
          correct: dir === item.dir,
        },
      ];
      setLandoltResponses(nextResponses);

      if (landoltIdx + 1 >= landoltQueue.length) {
        // Compute smallest logMAR with >= 2/3 correct
        let smallestPassed = LANDOLT_LEVELS_LOGMAR[0] + 0.15;
        for (const lm of LANDOLT_LEVELS_LOGMAR) {
          const atLevel = nextResponses.filter((r) => r.logMar === lm);
          const correctCount = atLevel.filter((r) => r.correct).length;
          if (correctCount >= 2) smallestPassed = lm;
        }
        const totalCorrect = nextResponses.filter((r) => r.correct).length;
        const summary: LandoltRunSummary = {
          conditionId: activeLandoltCond,
          responses: nextResponses,
          thresholdLogMar: smallestPassed,
          snellen: logMarToSnellen(smallestPassed),
          overallAccuracy: totalCorrect / nextResponses.length,
          comfortRating: landoltComfort,
        };
        setLandoltResults((prev) => ({ ...prev, [activeLandoltCond]: summary }));
        setLandoltActive(false);
      } else {
        setLandoltIdx((i) => i + 1);
      }
    },
    [landoltActive, landoltIdx, landoltQueue, landoltResponses, activeLandoltCond, landoltComfort]
  );

  // Keyboard arrow support during Landolt C test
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

  // --- MNREAD FLOW ---
  const startMnread = () => {
    setMnreadRunning(true);
    setMnreadStepIdx(0);
    setMnreadTrials([]);
    setMnreadTimerStart(null);
    setMnreadElapsedSec(0);
    setMnreadErrors(0);
    setMnreadSentenceOffset((prev) => (prev + MNREAD_LEVELS_LOGMAR.length) % MNREAD_SENTENCES.length);
  };

  // Live timer display while reading sentence
  useEffect(() => {
    if (mnreadTimerStart === null) return;
    const id = window.setInterval(() => {
      setMnreadElapsedSec((performance.now() - mnreadTimerStart) / 1000);
    }, 60);
    return () => window.clearInterval(id);
  }, [mnreadTimerStart]);

  // Render active MNREAD sentence canvas
  useEffect(() => {
    if (!mnreadRunning || !mnreadCanvasRef.current || mnreadStepIdx >= MNREAD_LEVELS_LOGMAR.length) return;
    const lm = MNREAD_LEVELS_LOGMAR[mnreadStepIdx];
    const sentence = MNREAD_SENTENCES[(mnreadSentenceOffset + mnreadStepIdx) % MNREAD_SENTENCES.length];
    renderMnreadSentenceCanvas(
      mnreadCanvasRef.current,
      sentence,
      lm,
      effectivePsf.residual.pixelsPerDegree,
      config.polarity,
      activeMnreadCond === 'bold-enlarged'
    );
    applyConditionToCanvas(
      mnreadCanvasRef.current,
      activeMnreadCond,
      config,
      effectivePsf,
      algoParams
    );
  }, [mnreadRunning, mnreadStepIdx, mnreadSentenceOffset, activeMnreadCond, config, effectivePsf, algoParams]);

  const commitMnreadStep = (abandoned: boolean) => {
    const lm = MNREAD_LEVELS_LOGMAR[mnreadStepIdx];
    const duration =
      mnreadTimerStart !== null
        ? Math.max(0.4, (performance.now() - mnreadTimerStart) / 1000)
        : Math.max(0.4, mnreadElapsedSec || 3.5);
    const trial: MnreadTrial = {
      nominalLogMar: lm,
      durationSec: abandoned ? 0 : duration,
      errorsWords: abandoned ? 10 : mnreadErrors,
      abandoned,
    };
    const nextTrials = [...mnreadTrials, trial];
    setMnreadTrials(nextTrials);
    setMnreadTimerStart(null);
    setMnreadElapsedSec(0);
    setMnreadErrors(0);

    if (abandoned || mnreadStepIdx + 1 >= MNREAD_LEVELS_LOGMAR.length) {
      const summary = computeMnreadMetrics(nextTrials);
      setMnreadResults((prev) => ({
        ...prev,
        [activeMnreadCond]: {
          conditionId: activeMnreadCond,
          trials: nextTrials,
          summary,
          comfortRating: mnreadComfort,
        },
      }));
      setMnreadRunning(false);
    } else {
      setMnreadStepIdx((i) => i + 1);
    }
  };

  const exportSessionJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      disclaimer:
        'Experimental self-evaluation recorded locally by Celestia ClearSight Optical Lab. Not clinical evidence.',
      opticalConfig: config,
      pixelsPerDegree: effectivePsf.residual.pixelsPerDegree,
      landoltAcuityRuns: Object.values(landoltResults),
      mnreadReadingRuns: Object.values(mnreadResults),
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
    setMnreadResults({});
    setRevealed(false);
    const aliases = ['Mode A', 'Mode B', 'Mode C', 'Mode D', 'Mode E'].sort(() => Math.random() - 0.5);
    const ids: EvalConditionId[] = [
      'unmodified',
      'csf-perceptual-admm',
      'realtime-fir',
      'unsharp-mask',
      'bold-enlarged',
    ];
    const map = {} as Record<EvalConditionId, string>;
    ids.forEach((id, i) => {
      map[id] = aliases[i];
    });
    setBlindMap(map);
  };

  const recordedLandolt = Object.values(landoltResults).filter(Boolean) as LandoltRunSummary[];
  const recordedMnread = Object.values(mnreadResults).filter(Boolean) as MnreadConditionRun[];

  return (
    <div className="workspace">
      <div className="callout-warn">
        <strong>Real Uncorrected Human Evaluation (Separate from Simulations):</strong> Simulated
        retinal SSIM does not guarantee easier human reading. Remove corrective eyewear, sit at your
        calibrated distance (<span className="mono">{config.viewingDistanceCm} cm</span>,{' '}
        <span className="mono">{config.displayPpi} PPI</span>), and test actual character recognition
        and reading speed across conditions. All data stays locally on your device.
      </div>

      {/* Mode Switcher & Blinding Controls */}
      <div className="toolbar-card">
        <div className="toolbar-row">
          <div className="segmented">
            <button
              type="button"
              className={subTest === 'landolt' ? 'active' : ''}
              onClick={() => setSubTest('landolt')}
            >
              Landolt C Optotype Acuity
            </button>
            <button
              type="button"
              className={subTest === 'mnread' ? 'active' : ''}
              onClick={() => setSubTest('mnread')}
            >
              MNREAD Continuous Reading Speed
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
              disabled={recordedLandolt.length === 0 && recordedMnread.length === 0}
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

      {/* TEST A: LANDOLT C OPTOTYPE RECOGNITION */}
      {subTest === 'landolt' && (
        <section className="card">
          <div className="card-header">
            <div>
              <h3>Randomized ISO Landolt C Recognition Threshold</h3>
              <p className="sub-caption">
                18 randomized gap orientations across 6 calibrated logMAR print sizes (+0.65 to −0.05
                logMAR). Use arrow keys or buttons to report the gap direction without memorizing.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Select condition to test:</span>
            <div className="stimulus-pills">
              {EVAL_CONDITIONS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  disabled={landoltActive}
                  className={`pill ${activeLandoltCond === c.id ? 'active' : ''}`}
                  onClick={() => setActiveLandoltCond(c.id)}
                >
                  {displayName(c.id)} {landoltResults[c.id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {!landoltActive ? (
            <div className="test-launch-box">
              <label className="control-inline">
                <span>Expected/Current Visual Comfort (1 = straining, 5 = effortless):</span>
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
                <Play size={14} /> Start 18-Trial Acuity Run ({displayName(activeLandoltCond)})
              </button>
            </div>
          ) : (
            <div className="landolt-stage">
              <div className="trial-progress">
                <span>
                  Condition: <strong>{displayName(activeLandoltCond)}</strong>
                </span>
                <span className="mono">
                  Trial {landoltIdx + 1} / {landoltQueue.length} • Size:{' '}
                  {landoltQueue[landoltIdx]?.logMar.toFixed(2)} logMAR (
                  {logMarToSnellen(landoltQueue[landoltIdx]?.logMar ?? 0)})
                </span>
              </div>

              <canvas ref={landoltCanvasRef} className="optotype-canvas" />

              <div className="dpad" role="group" aria-label="Landolt C gap direction">
                <button type="button" className="dpad-btn dpad-up" onClick={() => recordLandoltAnswer('up')}>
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
                <button type="button" className="dpad-btn dpad-down" onClick={() => recordLandoltAnswer('down')}>
                  <ArrowDown size={20} /> Down
                </button>
              </div>
              <span className="sub-caption">Tip: You can also press ↑ ↓ ← → on your keyboard.</span>
            </div>
          )}

          {recordedLandolt.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Smallest Passed (≥2/3)</th>
                    <th>Snellen Equiv.</th>
                    <th>Overall Accuracy</th>
                    <th>Comfort (1–5)</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedLandolt.map((run) => (
                    <tr key={run.conditionId}>
                      <td><strong>{displayName(run.conditionId)}</strong></td>
                      <td className="mono">{run.thresholdLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">{run.snellen}</td>
                      <td className="mono">{Math.round(run.overallAccuracy * 100)}%</td>
                      <td className="mono">{run.comfortRating} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* TEST B: MNREAD CONTINUOUS READING PERFORMANCE */}
      {subTest === 'mnread' && (
        <section className="card">
          <div className="card-header">
            <div>
              <h3>MNREAD-Inspired Continuous Reading Performance Test</h3>
              <p className="sub-caption">
                Measures Reading Acuity (RA), Maximum Reading Speed (MRS), Critical Print Size (CPS),
                and Reading Accessibility Index (RAI) using 60-character (10 standard-word) sentences
                at calibrated logMAR print sizes.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Select condition to test:</span>
            <div className="stimulus-pills">
              {EVAL_CONDITIONS.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  disabled={mnreadRunning}
                  className={`pill ${activeMnreadCond === c.id ? 'active' : ''}`}
                  onClick={() => setActiveMnreadCond(c.id)}
                >
                  {displayName(c.id)} {mnreadResults[c.id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {!mnreadRunning ? (
            <div className="test-launch-box">
              <label className="control-inline">
                <span>Perceived Reading Comfort (1–5):</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={mnreadComfort}
                  onChange={(e) => setMnreadComfort(parseInt(e.target.value, 10))}
                />
                <strong className="mono">{mnreadComfort}/5</strong>
              </label>
              <button type="button" className="btn-primary" onClick={startMnread}>
                <Play size={14} /> Start MNREAD Reading Run ({displayName(activeMnreadCond)})
              </button>
            </div>
          ) : (
            <div className="mnread-stage">
              <div className="trial-progress">
                <span>
                  Condition: <strong>{displayName(activeMnreadCond)}</strong>
                </span>
                <span className="mono">
                  Sentence {mnreadStepIdx + 1} / {MNREAD_LEVELS_LOGMAR.length} •{' '}
                  {MNREAD_LEVELS_LOGMAR[mnreadStepIdx].toFixed(2)} logMAR (
                  {logMarToSnellen(MNREAD_LEVELS_LOGMAR[mnreadStepIdx])})
                </span>
              </div>

              <canvas ref={mnreadCanvasRef} className="mnread-canvas" />

              <div className="mnread-controls">
                {mnreadTimerStart === null ? (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => {
                      setMnreadElapsedSec(0);
                      setMnreadTimerStart(performance.now());
                    }}
                  >
                    <Timer size={15} /> Start Timer & Read Aloud
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary"
                    onClick={() => {
                      setMnreadElapsedSec((performance.now() - mnreadTimerStart) / 1000);
                      setMnreadTimerStart(null);
                    }}
                  >
                    Stop Timer ({mnreadElapsedSec.toFixed(1)} s)
                  </button>
                )}

                <label className="control-inline">
                  <span>Misread / Skipped Words (0–10):</span>
                  <input
                    type="number"
                    min={0}
                    max={10}
                    value={mnreadErrors}
                    onChange={(e) =>
                      setMnreadErrors(Math.max(0, Math.min(10, parseInt(e.target.value || '0', 10))))
                    }
                    className="input-num-sm"
                  />
                </label>

                <button
                  type="button"
                  className="btn-secondary"
                  disabled={mnreadTimerStart !== null}
                  onClick={() => commitMnreadStep(false)}
                >
                  Save & Next Smaller Print
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => commitMnreadStep(true)}
                >
                  Cannot Read (End Run)
                </button>
              </div>
            </div>
          )}

          {recordedMnread.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Reading Acuity (RA)</th>
                    <th>Snellen Equiv.</th>
                    <th>Max Reading Speed (MRS)</th>
                    <th>Critical Print Size (CPS)</th>
                    <th>RAI</th>
                    <th>Comfort</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedMnread.map((run) => (
                    <tr key={run.conditionId}>
                      <td><strong>{displayName(run.conditionId)}</strong></td>
                      <td className="mono">{run.summary.readingAcuityLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">{run.summary.snellenEquivalent}</td>
                      <td className="mono">{run.summary.maxReadingSpeedWpm} wpm</td>
                      <td className="mono">{run.summary.criticalPrintSizeLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">{run.summary.readingAccessibilityIndex.toFixed(2)}</td>
                      <td className="mono">{run.comfortRating} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
