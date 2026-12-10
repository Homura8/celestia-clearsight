import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlgorithmId, AlgorithmParams, legibilityContextEnsemble, runAlgorithm } from '../../algorithms';
import {
  computeMnreadMetrics,
  logMarToSnellen,
  MnreadSummary,
  MnreadTrial,
} from '../../metrics/metrics';
import {
  drawIidUniform,
  fisherYatesShuffle,
  FourAfcThresholdResult,
  scoreLandolt4Afc,
} from '../../metrics/psychophysics';
import {
  linearRgbToRgba,
  OpticalConfig,
  OpticalModelReliability,
  PhysicalCalibrationStatus,
  PsfResult,
  resolveMatchingPsf,
  rgbaToLinearRgb,
} from '../../optics';
import {
  computeOpticalFingerprint,
  computeParamsFingerprint,
} from '../../optics/profileValidation';
import type { EffectiveHdrState } from '../../gpu/hdrDisplay';
import { ComputeWorkerClient, SupersededRequestError } from '../../worker/client';
import {
  LandoltDirection,
  LandoltTrialGeometry,
  MNREAD_SENTENCES,
  MnreadSentenceGeometry,
  renderLandoltTrialCanvas,
  renderMnreadSentenceCanvas,
} from '../../stimuli/generators';
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  Lock,
  Play,
  RotateCcw,
  Timer,
} from 'lucide-react';

interface ReadabilityWorkspaceProps {
  config: OpticalConfig;
  psf: PsfResult | null;
  psfFingerprint: string | null;
  algoParams: AlgorithmParams;
  calibrationStatus: PhysicalCalibrationStatus;
  effectiveHdrState?: EffectiveHdrState;
  onOpenCalibration?: () => void;
  workerClient: ComputeWorkerClient | null;
}

type LandoltConditionId =
  | 'unmodified'
  | 'clearsight-legibility'
  | 'csf-perceptual-admm'
  | 'realtime-fir'
  | 'unsharp-mask'
  | 'high-contrast';
// Reading arms are capped at 5 so 5 conditions x 8 sizes use the 40 unique MNREAD-style sentences
// without reuse; RT-FIR (dominated by Legibility in the 2026 effectiveness study) remains a Landolt arm.
type ReadingConditionId =
  | 'unmodified'
  | 'clearsight-legibility'
  | 'csf-perceptual-admm'
  | 'unsharp-mask'
  | 'bold-tracked';

const LANDOLT_CONDITIONS: Array<{ id: LandoltConditionId; label: string }> = [
  { id: 'unmodified', label: 'Unmodified Baseline' },
  { id: 'clearsight-legibility', label: 'ClearSight Legibility' },
  { id: 'csf-perceptual-admm', label: 'ClearSight CSF-ADMM' },
  { id: 'realtime-fir', label: 'Real-Time Compact FIR' },
  { id: 'unsharp-mask', label: 'Unsharp Mask (Generic)' },
  { id: 'high-contrast', label: 'High-Contrast Baseline' },
];

const READING_CONDITIONS: Array<{ id: ReadingConditionId; label: string }> = [
  { id: 'unmodified', label: 'Unmodified Baseline' },
  { id: 'clearsight-legibility', label: 'ClearSight Legibility' },
  { id: 'csf-perceptual-admm', label: 'ClearSight CSF-ADMM' },
  { id: 'unsharp-mask', label: 'Unsharp Mask (Generic)' },
  { id: 'bold-tracked', label: 'Bold + Wider Tracking (Same x-Height)' },
];

// Uniform 0.15 logMAR steps; 5 i.i.d. uniform trials per level (>=4/5 => exact 1.5625% chance FP)
const LANDOLT_LEVELS_LOGMAR = [0.6, 0.45, 0.3, 0.15, 0.0, -0.15];
const LANDOLT_TRIALS_PER_LEVEL = 5;
const LANDOLT_STRICT_PASS = 4;
const DIRECTIONS: LandoltDirection[] = ['up', 'right', 'down', 'left'];

// Standard 0.10 logMAR steps (8 levels: +0.70 down to 0.00)
const READING_LEVELS_LOGMAR = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0];

/**
 * Immutable snapshot frozen at the moment a Landolt C or Reading run begins.
 * Prevents mid-trial sidebar edits from mutating stimuli or recording mixed-condition runs.
 */
interface TrialRunSnapshot<TCond extends string> {
  conditionId: TCond;
  config: OpticalConfig;
  psf: PsfResult;
  algoParams: AlgorithmParams;
  configFingerprint: string;
  paramsFingerprint: string;
  modelReliability: OpticalModelReliability;
  capturedEnergyFraction: number;
  calibrationStatusAtStart: PhysicalCalibrationStatus;
  dynamicRangeMode: 'sdr-1.0x';
  startedAtIso: string;
}

interface LandoltResponse {
  logMar: number;
  actualLogMar: number;
  displayLimited: boolean;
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
  paramsFingerprint: string;
  modelReliability: OpticalModelReliability;
  physicalScaleValidAtStart: boolean;
  physicalScaleStateAtStart: PhysicalCalibrationStatus['state'];
  scaleChangedDuringRun: boolean;
  dynamicRangeMode: 'sdr-1.0x';
  startedAtIso: string;
}

interface ReadingRunRecord {
  conditionId: ReadingConditionId;
  trials: MnreadTrial[];
  summary: MnreadSummary;
  comfortRating: number;
  configFingerprint: string;
  paramsFingerprint: string;
  modelReliability: OpticalModelReliability;
  physicalScaleValidAtStart: boolean;
  physicalScaleStateAtStart: PhysicalCalibrationStatus['state'];
  scaleChangedDuringRun: boolean;
  dynamicRangeMode: 'sdr-1.0x';
  sentenceReused: boolean;
  startedAtIso: string;
}

function cloneOpticalConfig(cfg: OpticalConfig): OpticalConfig {
  return {
    ...cfg,
    eye: { ...cfg.eye },
    otherEye: cfg.otherEye ? { ...cfg.otherEye } : undefined,
    hoa: { ...cfg.hoa },
  };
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
    // Same context as the worker's filter-stimulus path (incl. the Legibility design ensemble)
    {
      psf,
      luminanceCdM2: config.displayLuminanceCdM2,
      psfEnsemble: legibilityContextEnsemble(algId, config, 65, psf),
    },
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
  psfFingerprint,
  algoParams,
  calibrationStatus,
  effectiveHdrState,
  onOpenCalibration,
  workerClient,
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
  // Counterbalanced condition orders per session to mitigate learning/fatigue bias
  const [landoltOrder, setLandoltOrder] = useState<LandoltConditionId[]>(() =>
    fisherYatesShuffle(LANDOLT_CONDITIONS.map((c) => c.id))
  );
  const [readingOrder, setReadingOrder] = useState<ReadingConditionId[]>(() =>
    fisherYatesShuffle(READING_CONDITIONS.map((c) => c.id))
  );

  const currentOptFp = useMemo(() => computeOpticalFingerprint(config), [config]);
  const currentParamsFp = useMemo(
    () => computeParamsFingerprint('csf-perceptual-admm', algoParams),
    [algoParams]
  );
  const currentFullFp = `${currentOptFp}|${currentParamsFp}`;
  const [sessionFingerprint, setSessionFingerprint] = useState<string | null>(null);
  const configDrifted = sessionFingerprint !== null && sessionFingerprint !== currentFullFp;

  const livePsf = useMemo(
    () => resolveMatchingPsf(config, psf, psfFingerprint, 65),
    [config, psf, psfFingerprint]
  );

  const landoltLabel = (id: LandoltConditionId) =>
    blindMode && !revealed
      ? landoltBlindMap[id]
      : (LANDOLT_CONDITIONS.find((c) => c.id === id)?.label ?? id);

  const readingLabel = (id: ReadingConditionId) =>
    blindMode && !revealed
      ? readingBlindMap[id]
      : (READING_CONDITIONS.find((c) => c.id === id)?.label ?? id);

  // --- LANDOLT C 4AFC STATE ---
  const [activeLandoltCond, setActiveLandoltCond] = useState<LandoltConditionId>(
    () => landoltOrder[0] ?? 'unmodified'
  );
  const [landoltPhase, setLandoltPhase] = useState<'idle' | 'running' | 'comfort'>('idle');
  const [landoltSnapshot, setLandoltSnapshot] =
    useState<TrialRunSnapshot<LandoltConditionId> | null>(null);
  const [landoltLevelIdx, setLandoltLevelIdx] = useState(0);
  const [landoltTrialInLevel, setLandoltTrialInLevel] = useState(0);
  const [landoltLevelDirs, setLandoltLevelDirs] = useState<LandoltDirection[]>([]);
  const [landoltResponses, setLandoltResponses] = useState<LandoltResponse[]>([]);
  const [landoltConsecFails, setLandoltConsecFails] = useState(0);
  const [landoltComfort, setLandoltComfort] = useState(3);
  const [landoltGeom, setLandoltGeom] = useState<LandoltTrialGeometry | null>(null);
  const [landoltFiltering, setLandoltFiltering] = useState(false);
  const [landoltScaleChangedDuringRun, setLandoltScaleChangedDuringRun] = useState(false);
  const [landoltResults, setLandoltResults] = useState<
    Partial<Record<LandoltConditionId, LandoltRunRecord>>
  >({});
  const landoltCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // --- MNREAD-STYLE CONTINUOUS READING STATE ---
  const [activeReadingCond, setActiveReadingCond] = useState<ReadingConditionId>(
    () => readingOrder[0] ?? 'unmodified'
  );
  const [readingPhase, setReadingPhase] = useState<
    'idle' | 'masked' | 'timing' | 'scoring' | 'comfort'
  >('idle');
  const [readingSnapshot, setReadingSnapshot] =
    useState<TrialRunSnapshot<ReadingConditionId> | null>(null);
  const [readingStepIdx, setReadingStepIdx] = useState(0);
  const [readingDeck, setReadingDeck] = useState<string[]>([]);
  const [readingRunReusedSentence, setReadingRunReusedSentence] = useState(false);
  const [readingTimerStart, setReadingTimerStart] = useState<number | null>(null);
  const [readingElapsedSec, setReadingElapsedSec] = useState<number>(0);
  const [readingErrors, setReadingErrors] = useState<number>(0);
  const [readingTrials, setReadingTrials] = useState<MnreadTrial[]>([]);
  const [readingComfort, setReadingComfort] = useState(3);
  const [readingGeom, setReadingGeom] = useState<MnreadSentenceGeometry | null>(null);
  const [readingFiltering, setReadingFiltering] = useState(false);
  const [readingScaleChangedDuringRun, setReadingScaleChangedDuringRun] = useState(false);
  const [readingResults, setReadingResults] = useState<
    Partial<Record<ReadingConditionId, ReadingRunRecord>>
  >({});
  const readingCanvasRef = useRef<HTMLCanvasElement | null>(null);
  // Session-wide non-repeating sentence queue across all 40 unique 60-character sentences
  const sentenceQueueRef = useRef<string[]>(fisherYatesShuffle(MNREAD_SENTENCES));
  const sentenceUsedCountRef = useRef<number>(0);

  const landoltActive = landoltPhase === 'running';
  const readingRunning =
    readingPhase === 'masked' || readingPhase === 'timing' || readingPhase === 'scoring';

  // Abort any queued trial worker jobs if the user leaves the Readability Lab cleanly
  useEffect(() => {
    return () => {
      workerClient?.cancelTrialJobs();
    };
  }, [workerClient]);

  // Detect mid-run physical scale / zoom / display changes during active runs
  useEffect(() => {
    if (!landoltActive || !landoltSnapshot) return;
    if (
      calibrationStatus.state !== landoltSnapshot.calibrationStatusAtStart.state ||
      calibrationStatus.isValidPhysicalScale !==
        landoltSnapshot.calibrationStatusAtStart.isValidPhysicalScale ||
      calibrationStatus.shortLabel !== landoltSnapshot.calibrationStatusAtStart.shortLabel
    ) {
      setLandoltScaleChangedDuringRun(true);
    }
  }, [landoltActive, landoltSnapshot, calibrationStatus]);

  useEffect(() => {
    if (!readingRunning || !readingSnapshot) return;
    if (
      calibrationStatus.state !== readingSnapshot.calibrationStatusAtStart.state ||
      calibrationStatus.isValidPhysicalScale !==
        readingSnapshot.calibrationStatusAtStart.isValidPhysicalScale ||
      calibrationStatus.shortLabel !== readingSnapshot.calibrationStatusAtStart.shortLabel
    ) {
      setReadingScaleChangedDuringRun(true);
    }
  }, [readingRunning, readingSnapshot, calibrationStatus]);

  const makeFrozenSnapshot = <TCond extends string>(cond: TCond): TrialRunSnapshot<TCond> => {
    const frozenCfg = cloneOpticalConfig(config);
    // Guarantee the frozen PSF strictly corresponds to frozenCfg — never reuse a stale worker PSF
    // belonging to a prior optical configuration!
    const frozenPsf = resolveMatchingPsf(frozenCfg, psf, psfFingerprint, 65);
    const frozenParams = { ...algoParams };
    return {
      conditionId: cond,
      config: frozenCfg,
      psf: frozenPsf,
      algoParams: frozenParams,
      configFingerprint: computeOpticalFingerprint(frozenCfg),
      paramsFingerprint: computeParamsFingerprint('csf-perceptual-admm', frozenParams),
      modelReliability: frozenPsf.modelReliability,
      capturedEnergyFraction: frozenPsf.capturedEnergyFraction,
      calibrationStatusAtStart: { ...calibrationStatus },
      dynamicRangeMode: 'sdr-1.0x',
      startedAtIso: new Date().toISOString(),
    };
  };

  // Draw 8 unique sentences for a reading run without repeating across conditions (40-sentence pool)
  const drawUniqueSentences = (count: number): { deck: string[]; reused: boolean } => {
    const deck: string[] = [];
    let reused = false;
    for (let i = 0; i < count; i++) {
      if (sentenceQueueRef.current.length === 0) {
        sentenceQueueRef.current = fisherYatesShuffle(MNREAD_SENTENCES);
      }
      if (sentenceUsedCountRef.current >= MNREAD_SENTENCES.length) {
        reused = true;
      }
      const next = sentenceQueueRef.current.pop()!;
      deck.push(next);
      sentenceUsedCountRef.current += 1;
    }
    return { deck, reused };
  };

  const startLandolt = () => {
    workerClient?.cancelTrialJobs();
    if (!sessionFingerprint) setSessionFingerprint(currentFullFp);
    const snap = makeFrozenSnapshot(activeLandoltCond);
    setLandoltSnapshot(snap);
    setLandoltLevelIdx(0);
    setLandoltTrialInLevel(0);
    // Pure i.i.d. uniform draws so binomial P(>=4/5 | p=0.25) = 1.5625% is exact
    setLandoltLevelDirs(drawIidUniform(DIRECTIONS, LANDOLT_TRIALS_PER_LEVEL));
    setLandoltResponses([]);
    setLandoltConsecFails(0);
    setLandoltComfort(3);
    setLandoltScaleChangedDuringRun(false);
    // Lock responses synchronously before the worker effect runs for compensated conditions
    setLandoltFiltering(Boolean(workerClient && activeLandoltCond !== 'unmodified'));
    setLandoltPhase('running');
  };

  // Render active Landolt C optotype STRICTLY from the frozen run snapshot (never reactive sidebar!)
  // Executes compensation off the main thread via trialWorker so mobile UI stays responsive.
  useEffect(() => {
    if (landoltPhase !== 'running' || !landoltCanvasRef.current || !landoltSnapshot) return;
    const lm = LANDOLT_LEVELS_LOGMAR[landoltLevelIdx];
    const dir = landoltLevelDirs[landoltTrialInLevel];
    if (lm === undefined || !dir) return;

    let cancelled = false;
    const targetCanvas = landoltCanvasRef.current;
    const offscreen = document.createElement('canvas');
    const geom = renderLandoltTrialCanvas(
      offscreen,
      lm,
      landoltSnapshot.psf.residual.pixelsPerDegree,
      dir,
      landoltSnapshot.config.polarity
    );
    setLandoltGeom(geom);

    const paintCanvas = (rgba: Uint8ClampedArray) => {
      if (cancelled) return;
      targetCanvas.width = geom.width;
      targetCanvas.height = geom.height;
      targetCanvas
        .getContext('2d')
        ?.putImageData(new ImageData(new Uint8ClampedArray(rgba), geom.width, geom.height), 0, 0);
    };

    const offCtx = offscreen.getContext('2d', { willReadFrequently: true });
    if (!offCtx) return;
    const rawRgba = offCtx.getImageData(0, 0, geom.width, geom.height).data;

    if (landoltSnapshot.conditionId === 'unmodified') {
      paintCanvas(rawRgba);
      setLandoltFiltering(false);
      return;
    }

    if (workerClient) {
      setLandoltFiltering(true);
      workerClient
        .filterStimulus({
          rgba: rawRgba,
          width: geom.width,
          height: geom.height,
          config: landoltSnapshot.config,
          psf: landoltSnapshot.psf,
          algorithmId: landoltSnapshot.conditionId,
          params: landoltSnapshot.algoParams,
        })
        .then((resp) => {
          if (cancelled) return;
          paintCanvas(resp.rgba);
          setLandoltFiltering(false);
        })
        .catch((err) => {
          if (cancelled || err instanceof SupersededRequestError) return;
          // Graceful local fallback if worker crashed unexpectedly
          applyAlgorithmToCanvas(
            offscreen,
            landoltSnapshot.conditionId,
            landoltSnapshot.config,
            landoltSnapshot.psf,
            landoltSnapshot.algoParams
          );
          const fallbackRgba = offCtx.getImageData(0, 0, geom.width, geom.height).data;
          paintCanvas(fallbackRgba);
          setLandoltFiltering(false);
        });
      return () => {
        cancelled = true;
      };
    }

    applyAlgorithmToCanvas(
      offscreen,
      landoltSnapshot.conditionId,
      landoltSnapshot.config,
      landoltSnapshot.psf,
      landoltSnapshot.algoParams
    );
    paintCanvas(offCtx.getImageData(0, 0, geom.width, geom.height).data);
    setLandoltFiltering(false);
    return () => {
      cancelled = true;
    };
  }, [
    landoltPhase,
    landoltLevelIdx,
    landoltTrialInLevel,
    landoltLevelDirs,
    landoltSnapshot,
    workerClient,
  ]);

  const recordLandoltAnswer = useCallback(
    (dir: LandoltDirection) => {
      if (landoltPhase !== 'running' || !landoltSnapshot || landoltFiltering) return;
      const lm = LANDOLT_LEVELS_LOGMAR[landoltLevelIdx];
      const expected = landoltLevelDirs[landoltTrialInLevel];
      if (lm === undefined || !expected) return;

      const actualLm = landoltGeom ? landoltGeom.actualLogMar : lm;
      const isDisplayLimited = landoltGeom ? landoltGeom.displayLimited : false;

      const nextResponses: LandoltResponse[] = [
        ...landoltResponses,
        {
          logMar: lm,
          actualLogMar: actualLm,
          displayLimited: isDisplayLimited,
          expected,
          actual: dir,
          correct: dir === expected,
        },
      ];
      setLandoltResponses(nextResponses);

      if (landoltTrialInLevel + 1 < LANDOLT_TRIALS_PER_LEVEL) {
        if (workerClient && landoltSnapshot.conditionId !== 'unmodified') {
          setLandoltFiltering(true);
        }
        setLandoltTrialInLevel((t) => t + 1);
      } else {
        const levelCorrect = nextResponses.filter(
          (r) => Math.abs(r.logMar - lm) < 1e-6 && r.correct
        ).length;
        const passed = levelCorrect >= LANDOLT_STRICT_PASS;
        const nextConsecFails = passed ? 0 : landoltConsecFails + 1;
        setLandoltConsecFails(nextConsecFails);

        if (
          levelCorrect <= 1 ||
          nextConsecFails >= 2 ||
          landoltLevelIdx + 1 >= LANDOLT_LEVELS_LOGMAR.length
        ) {
          // Move to POST-RUN comfort rating before saving record
          setLandoltFiltering(false);
          setLandoltPhase('comfort');
        } else {
          if (workerClient && landoltSnapshot.conditionId !== 'unmodified') {
            setLandoltFiltering(true);
          }
          setLandoltLevelIdx((l) => l + 1);
          setLandoltTrialInLevel(0);
          setLandoltLevelDirs(drawIidUniform(DIRECTIONS, LANDOLT_TRIALS_PER_LEVEL));
        }
      }
    },
    [
      landoltPhase,
      landoltSnapshot,
      landoltFiltering,
      landoltLevelIdx,
      landoltTrialInLevel,
      landoltLevelDirs,
      landoltResponses,
      landoltConsecFails,
      landoltGeom,
      workerClient,
    ]
  );

  const saveCompletedLandoltRun = () => {
    if (!landoltSnapshot) return;
    const scoring = scoreLandolt4Afc(
      landoltResponses,
      LANDOLT_LEVELS_LOGMAR,
      LANDOLT_TRIALS_PER_LEVEL,
      LANDOLT_STRICT_PASS
    );
    const record: LandoltRunRecord = {
      conditionId: landoltSnapshot.conditionId,
      responses: landoltResponses,
      scoring,
      snellenStrict:
        scoring.strictPassedLogMar !== null ? logMarToSnellen(scoring.strictPassedLogMar) : '—',
      snellenSk:
        scoring.spearmanKarberLogMar !== null
          ? `${scoring.censoring === 'ceiling-all-pass' ? '≤' : scoring.censoring === 'floor-all-fail' ? '>' : ''}${logMarToSnellen(scoring.spearmanKarberLogMar)}`
          : '—',
      comfortRating: landoltComfort,
      configFingerprint: landoltSnapshot.configFingerprint,
      paramsFingerprint: landoltSnapshot.paramsFingerprint,
      modelReliability: landoltSnapshot.modelReliability,
      physicalScaleValidAtStart: landoltSnapshot.calibrationStatusAtStart.isValidPhysicalScale,
      physicalScaleStateAtStart: landoltSnapshot.calibrationStatusAtStart.state,
      scaleChangedDuringRun: landoltScaleChangedDuringRun,
      dynamicRangeMode: landoltSnapshot.dynamicRangeMode,
      startedAtIso: landoltSnapshot.startedAtIso,
    };
    const nextResults = { ...landoltResults, [landoltSnapshot.conditionId]: record };
    setLandoltResults(nextResults);
    setLandoltPhase('idle');
    setLandoltSnapshot(null);
    setLandoltScaleChangedDuringRun(false);

    // Suggest next uncompleted condition in counterbalanced order
    const nextCond = landoltOrder.find((id) => !nextResults[id]);
    if (nextCond) setActiveLandoltCond(nextCond);
  };

  useEffect(() => {
    if (landoltPhase !== 'running') return;
    const onKey = (e: KeyboardEvent) => {
      if (landoltFiltering || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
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
  }, [landoltPhase, landoltFiltering, recordLandoltAnswer]);

  // --- MNREAD-STYLE READING FLOW (MASKED UNTIL CANVAS PAINTED, FROZEN SNAPSHOT) ---
  const startReadingRun = () => {
    workerClient?.cancelTrialJobs();
    if (!sessionFingerprint) setSessionFingerprint(currentFullFp);
    const snap = makeFrozenSnapshot(activeReadingCond);
    const { deck, reused } = drawUniqueSentences(READING_LEVELS_LOGMAR.length);
    setReadingSnapshot(snap);
    setReadingDeck(deck);
    setReadingRunReusedSentence(reused);
    setReadingStepIdx(0);
    setReadingTrials([]);
    setReadingPhase('masked');
    setReadingTimerStart(null);
    setReadingElapsedSec(0);
    setReadingErrors(0);
    setReadingComfort(3);
    setReadingGeom(null);
    setReadingFiltering(false);
    setReadingScaleChangedDuringRun(false);
  };

  useEffect(() => {
    if (readingPhase !== 'timing' || readingTimerStart === null) return;
    const id = window.setInterval(() => {
      setReadingElapsedSec((performance.now() - readingTimerStart) / 1000);
    }, 50);
    return () => window.clearInterval(id);
  }, [readingPhase, readingTimerStart]);

  // Render sentence ONLY when revealed ('timing' phase) using FROZEN snapshot.
  // Compensation runs off-thread via trialWorker, and timer starts ONLY AFTER filtered pixels paint!
  useEffect(() => {
    if (readingPhase !== 'timing' || !readingCanvasRef.current || !readingSnapshot) return;
    const lm = READING_LEVELS_LOGMAR[readingStepIdx];
    const sentence = readingDeck[readingStepIdx];
    if (lm === undefined || !sentence) return;

    let cancelled = false;
    let rafId = 0;
    const targetCanvas = readingCanvasRef.current;
    const offscreen = document.createElement('canvas');
    const viewportW = Math.max(300, window.innerWidth - 64);
    const geom = renderMnreadSentenceCanvas(
      offscreen,
      sentence,
      lm,
      readingSnapshot.psf.residual.pixelsPerDegree,
      readingSnapshot.config.polarity,
      readingSnapshot.conditionId === 'bold-tracked',
      viewportW
    );
    setReadingGeom(geom);

    const commitPixelsAndStartClock = (rgba: Uint8ClampedArray) => {
      if (cancelled) return;
      targetCanvas.width = geom.width;
      targetCanvas.height = geom.height;
      targetCanvas
        .getContext('2d')
        ?.putImageData(new ImageData(new Uint8ClampedArray(rgba), geom.width, geom.height), 0, 0);
      setReadingFiltering(false);
      rafId = requestAnimationFrame(() => {
        if (!cancelled) {
          setReadingTimerStart(performance.now());
        }
      });
    };

    const offCtx = offscreen.getContext('2d', { willReadFrequently: true });
    if (!offCtx) return;
    const rawRgba = offCtx.getImageData(0, 0, geom.width, geom.height).data;

    if (
      readingSnapshot.conditionId === 'unmodified' ||
      readingSnapshot.conditionId === 'bold-tracked'
    ) {
      commitPixelsAndStartClock(rawRgba);
      return () => {
        cancelled = true;
        cancelAnimationFrame(rafId);
      };
    }

    if (workerClient) {
      setReadingFiltering(true);
      workerClient
        .filterStimulus({
          rgba: rawRgba,
          width: geom.width,
          height: geom.height,
          config: readingSnapshot.config,
          psf: readingSnapshot.psf,
          algorithmId: readingSnapshot.conditionId,
          params: readingSnapshot.algoParams,
        })
        .then((resp) => commitPixelsAndStartClock(resp.rgba))
        .catch((err) => {
          if (cancelled || err instanceof SupersededRequestError) return;
          applyAlgorithmToCanvas(
            offscreen,
            readingSnapshot.conditionId,
            readingSnapshot.config,
            readingSnapshot.psf,
            readingSnapshot.algoParams
          );
          commitPixelsAndStartClock(offCtx.getImageData(0, 0, geom.width, geom.height).data);
        });
      return () => {
        cancelled = true;
        cancelAnimationFrame(rafId);
      };
    }

    applyAlgorithmToCanvas(
      offscreen,
      readingSnapshot.conditionId,
      readingSnapshot.config,
      readingSnapshot.psf,
      readingSnapshot.algoParams
    );
    commitPixelsAndStartClock(offCtx.getImageData(0, 0, geom.width, geom.height).data);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [readingPhase, readingStepIdx, readingDeck, readingSnapshot, workerClient]);

  const revealAndStartTimer = () => {
    setReadingElapsedSec(0);
    setReadingErrors(0);
    setReadingTimerStart(null);
    setReadingPhase('timing');
  };

  const stopReadingTimer = () => {
    if (readingTimerStart === null) return;
    const elapsed = Math.max(0.25, (performance.now() - readingTimerStart) / 1000);
    setReadingElapsedSec(elapsed);
    setReadingTimerStart(null);
    setReadingPhase('scoring');
  };

  const commitReadingStep = (abandoned: boolean) => {
    if (!readingSnapshot) return;
    if (abandoned) {
      workerClient?.cancelTrialJobs();
      setReadingFiltering(false);
    }
    const lm = READING_LEVELS_LOGMAR[readingStepIdx];
    if (!abandoned && (readingPhase !== 'scoring' || readingElapsedSec <= 0.1)) {
      return; // Never fabricate fallback duration!
    }
    const trial: MnreadTrial = {
      nominalLogMar: lm,
      actualLogMar: readingGeom ? Number(readingGeom.actualLogMar.toFixed(4)) : lm,
      displayLimited: readingGeom?.displayLimited ?? false,
      clipped: readingGeom?.clippedAtHardCeiling ?? false,
      durationSec: abandoned ? 0 : readingElapsedSec,
      errorsWords: abandoned ? 10 : readingErrors,
      abandoned,
    };
    const nextTrials = [...readingTrials, trial];
    setReadingTrials(nextTrials);
    setReadingTimerStart(null);
    setReadingElapsedSec(0);
    setReadingErrors(0);
    setReadingGeom(null);

    if (abandoned || readingStepIdx + 1 >= READING_LEVELS_LOGMAR.length) {
      // Move to POST-RUN comfort rating before saving record
      setReadingPhase('comfort');
    } else {
      setReadingStepIdx((i) => i + 1);
      setReadingPhase('masked');
    }
  };

  const saveCompletedReadingRun = () => {
    if (!readingSnapshot) return;
    const summary = computeMnreadMetrics(readingTrials, readingSnapshot.config.viewingDistanceCm);
    const record: ReadingRunRecord = {
      conditionId: readingSnapshot.conditionId,
      trials: readingTrials,
      summary,
      comfortRating: readingComfort,
      configFingerprint: readingSnapshot.configFingerprint,
      paramsFingerprint: readingSnapshot.paramsFingerprint,
      modelReliability: readingSnapshot.modelReliability,
      physicalScaleValidAtStart: readingSnapshot.calibrationStatusAtStart.isValidPhysicalScale,
      physicalScaleStateAtStart: readingSnapshot.calibrationStatusAtStart.state,
      scaleChangedDuringRun: readingScaleChangedDuringRun,
      dynamicRangeMode: readingSnapshot.dynamicRangeMode,
      sentenceReused: readingRunReusedSentence,
      startedAtIso: readingSnapshot.startedAtIso,
    };
    const nextResults = { ...readingResults, [readingSnapshot.conditionId]: record };
    setReadingResults(nextResults);
    setReadingPhase('idle');
    setReadingSnapshot(null);
    setReadingScaleChangedDuringRun(false);

    const nextCond = readingOrder.find((id) => !nextResults[id]);
    if (nextCond) setActiveReadingCond(nextCond);
  };

  const exportSessionJson = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      disclaimer:
        'Experimental non-clinical self-evaluation recorded locally by Celestia ClearSight Optical Lab.',
      liveOpticalConfig: config,
      liveConfigFingerprint: currentOptFp,
      liveParamsFingerprint: currentParamsFp,
      physicalCalibrationStatus: calibrationStatus,
      counterbalancedOrder: {
        landolt: landoltOrder,
        reading: readingOrder,
      },
      protocolMetadata: {
        landolt: {
          method:
            '4AFC descending 5 i.i.d. uniform trials/level (>=4/5 strict pass, exact p_chance=1.5625%) + arbitrary-spacing Spearman-Karber 62.5% threshold on actual rendered logMAR',
          levelsLogMar: LANDOLT_LEVELS_LOGMAR,
        },
        reading: {
          method:
            'ClearSight MNREAD-style masked-until-paint 60-character sentences (40-sentence non-repeating pool) in 0.10 logMAR steps scored on actual rendered x-height logMAR (non-clinical; distinct from Calabrèse 2016 ACC 0.4–1.3 logMAR @ 40 cm)',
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
    workerClient?.cancelTrialJobs();
    setLandoltResults({});
    setReadingResults({});
    setSessionFingerprint(null);
    setRevealed(false);
    setLandoltPhase('idle');
    setLandoltSnapshot(null);
    setLandoltFiltering(false);
    setLandoltScaleChangedDuringRun(false);
    setReadingPhase('idle');
    setReadingSnapshot(null);
    setReadingFiltering(false);
    setReadingScaleChangedDuringRun(false);
    setLandoltBlindMap(createBlindMap(LANDOLT_CONDITIONS.map((c) => c.id)));
    setReadingBlindMap(createBlindMap(READING_CONDITIONS.map((c) => c.id)));
    const newLOrder = fisherYatesShuffle(LANDOLT_CONDITIONS.map((c) => c.id));
    const newROrder = fisherYatesShuffle(READING_CONDITIONS.map((c) => c.id));
    setLandoltOrder(newLOrder);
    setReadingOrder(newROrder);
    setActiveLandoltCond(newLOrder[0]);
    setActiveReadingCond(newROrder[0]);
    sentenceQueueRef.current = fisherYatesShuffle(MNREAD_SENTENCES);
    sentenceUsedCountRef.current = 0;
  };

  const recordedLandolt = Object.values(landoltResults).filter(Boolean) as LandoltRunRecord[];
  const recordedReading = Object.values(readingResults).filter(Boolean) as ReadingRunRecord[];
  const activeRunSnapshot = subTest === 'landolt' ? landoltSnapshot : readingSnapshot;
  const activeRunLockedDiffersFromLive =
    activeRunSnapshot !== null &&
    (activeRunSnapshot.configFingerprint !== currentOptFp ||
      activeRunSnapshot.paramsFingerprint !== currentParamsFp);

  return (
    <div className="workspace">
      <div className="callout-warn">
        <div>
          <strong>Experimental Uncorrected Human Readability Lab (Non-Clinical):</strong> Simulated
          retinal SSIM does not guarantee easier human reading. Calibrate your screen PPI first,
          remove eyewear, position at <span className="mono">{config.viewingDistanceCm} cm</span>, and
          compare conditions at strict <strong>1:1 CSS pixels</strong>. Active runs freeze their
          optical snapshot and score on actual rendered angular sizes. All records stay local.
        </div>
      </div>

      {effectiveHdrState && effectiveHdrState.effectiveMaxRadiance > 1.001 && (
        <div className="callout-info" role="status">
          <AlertTriangle size={15} />
          <span>
            <strong>Standardized SDR Experiment Stimuli (1.0×):</strong> Your preview workspace has{' '}
            <span className="mono">{effectiveHdrState.shortLabel}</span> active, but Landolt C and
            reading trials below run strictly in standardized SDR <span className="mono">[0, 1]</span>{' '}
            linear light (recorded as <span className="mono">dynamicRangeMode: sdr-1.0x</span> in
            each frozen run snapshot) so luminance stays comparable across all tested conditions.
          </span>
        </div>
      )}

      {!calibrationStatus.isValidPhysicalScale && (
        <div className="callout-warn">
          <AlertTriangle size={16} />
          <span>
            <strong>Physical scale notice ({calibrationStatus.shortLabel}):</strong>{' '}
            {calibrationStatus.detail}
          </span>
          {onOpenCalibration && (
            <button type="button" className="btn-secondary btn-sm" onClick={onOpenCalibration}>
              Calibrate Screen
            </button>
          )}
        </div>
      )}

      {livePsf.modelReliability !== 'reliable' && (
        <div
          className={livePsf.modelReliability === 'unreliable' ? 'callout-danger' : 'callout-warn'}
        >
          <AlertTriangle size={16} />
          <span>
            <strong>
              Current optical PSF model is {livePsf.modelReliability.toUpperCase()} (
              {(livePsf.capturedEnergyFraction * 100).toFixed(1)}% energy captured):
            </strong>{' '}
            Pre-compensated stimuli under this severe defocus may not reflect physical ocular blur
            accurately. Model reliability is recorded alongside any test runs you perform.
          </span>
        </div>
      )}

      {activeRunLockedDiffersFromLive && (
        <div className="callout-info">
          <Lock size={15} />
          <span>
            <strong>Active run locked to starting snapshot:</strong> Your sidebar changes will NOT
            alter the in-progress trials and will only take effect on your next run.
          </span>
        </div>
      )}

      {configDrifted && !activeRunSnapshot && (
        <div className="callout-warn">
          <AlertTriangle size={16} />
          <span>
            <strong>Optical or algorithm settings changed since this evaluation session began.</strong>{' '}
            Rows recorded under earlier settings are tagged <strong>Prior Config</strong>—click{' '}
            <strong>Clear</strong> to start a matched-condition comparison.
          </span>
        </div>
      )}

      {/* Mode Switcher & Blinding Controls */}
      <div className="toolbar-card">
        <div className="toolbar-row">
          <div className="segmented">
            <button
              type="button"
              disabled={landoltActive || readingRunning}
              className={subTest === 'landolt' ? 'active' : ''}
              onClick={() => setSubTest('landolt')}
            >
              4AFC Landolt C Recognition
            </button>
            <button
              type="button"
              disabled={landoltActive || readingRunning}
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
                5 i.i.d. uniform gap orientations per level in uniform 0.15 logMAR steps (+0.60 to
                −0.15; ≥4/5 pass ⇒ exact 1.56% per-level chance FP) scored on{' '}
                <strong>actual rendered angular logMAR</strong> with ceiling/floor censoring and
                display-limit detection.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Counterbalanced order:</span>
            <div className="stimulus-pills">
              {landoltOrder.map((id, idx) => (
                <button
                  key={id}
                  type="button"
                  disabled={landoltPhase !== 'idle'}
                  className={`pill ${activeLandoltCond === id ? 'active' : ''}`}
                  onClick={() => setActiveLandoltCond(id)}
                >
                  {idx + 1}. {landoltLabel(id)} {landoltResults[id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {landoltPhase === 'idle' && (
            <div className="test-launch-box">
              <span className="sub-caption">
                Optical settings &amp; PSF freeze when you press Start. You will rate visual comfort
                after completing the condition.
              </span>
              <button type="button" className="btn-primary" onClick={startLandolt}>
                <Play size={14} /> Start 4AFC Run ({landoltLabel(activeLandoltCond)})
              </button>
            </div>
          )}

          {landoltPhase === 'running' && landoltSnapshot && (
            <div
              className="landolt-stage"
              data-filtering={landoltFiltering ? 'true' : 'false'}
            >
              {landoltScaleChangedDuringRun && (
                <div className="callout-warn" role="alert">
                  <AlertTriangle size={15} />
                  <span>
                    <strong>Physical scale changed during this run ({calibrationStatus.shortLabel}):</strong>{' '}
                    Zoom or display geometry shifted after this trial started; this run will be
                    flagged in saved results.
                  </span>
                </div>
              )}
              <div className="trial-progress">
                <span>
                  Condition: <strong>{landoltLabel(landoltSnapshot.conditionId)}</strong>
                </span>
                <span className="mono">
                  Level {landoltLevelIdx + 1}/{LANDOLT_LEVELS_LOGMAR.length} • Trial{' '}
                  {landoltTrialInLevel + 1}/{LANDOLT_TRIALS_PER_LEVEL} • nom{' '}
                  {LANDOLT_LEVELS_LOGMAR[landoltLevelIdx].toFixed(2)}
                  {landoltGeom
                    ? ` (actual ${landoltGeom.actualLogMar.toFixed(2)} logMAR • gap=${landoltGeom.gapPx.toFixed(1)} CSS px)`
                    : ''}
                </span>
              </div>

              {landoltGeom?.displayLimited && (
                <div className="inline-alert">
                  <AlertTriangle size={14} />
                  <span>
                    <strong>Display-limited optotype:</strong> Nominal{' '}
                    {landoltGeom.nominalLogMar.toFixed(2)} logMAR requires a{' '}
                    {(landoltGeom.nominalOuterPx / 5).toFixed(2)} px gap; rendered at{' '}
                    {landoltGeom.gapPx.toFixed(2)} px ({landoltGeom.actualLogMar.toFixed(2)} actual
                    logMAR). Scoring uses actual rendered size.
                  </span>
                </div>
              )}

              <div className="physical-canvas-frame">
                <div className="canvas-bezel">
                  <canvas
                    ref={landoltCanvasRef}
                    width={landoltGeom?.width}
                    height={landoltGeom?.height}
                    className={`optotype-canvas-exact physical-canvas-exact ${landoltFiltering ? 'preview-stale' : ''}`}
                    style={
                      landoltGeom
                        ? { width: `${landoltGeom.width}px`, height: `${landoltGeom.height}px` }
                        : undefined
                    }
                  />
                </div>
              </div>

              <div className="dpad" role="group" aria-label="Landolt C gap direction">
                <button
                  type="button"
                  className="dpad-btn"
                  disabled={landoltFiltering}
                  onClick={() => recordLandoltAnswer('up')}
                >
                  <ArrowUp size={20} /> Up
                </button>
                <div className="dpad-mid">
                  <button
                    type="button"
                    className="dpad-btn"
                    disabled={landoltFiltering}
                    onClick={() => recordLandoltAnswer('left')}
                  >
                    <ArrowLeft size={20} /> Left
                  </button>
                  <button
                    type="button"
                    className="dpad-btn"
                    disabled={landoltFiltering}
                    onClick={() => recordLandoltAnswer('right')}
                  >
                    Right <ArrowRight size={20} />
                  </button>
                </div>
                <button
                  type="button"
                  className="dpad-btn"
                  disabled={landoltFiltering}
                  onClick={() => recordLandoltAnswer('down')}
                >
                  <ArrowDown size={20} /> Down
                </button>
              </div>
              <span className="sub-caption">
                Use arrow keys (↑ ↓ ← →) or buttons. Stops automatically if performance drops to
                chance.
              </span>
              <button
                type="button"
                className="btn-ghost btn-sm"
                onClick={() => {
                  workerClient?.cancelTrialJobs();
                  setLandoltPhase('idle');
                  setLandoltSnapshot(null);
                  setLandoltFiltering(false);
                  setLandoltScaleChangedDuringRun(false);
                }}
              >
                Cancel Run
              </button>
            </div>
          )}

          {landoltPhase === 'comfort' && landoltSnapshot && (
            <div className="reading-mask-box" style={{ margin: '12px auto' }}>
              <CheckCircle2 size={22} />
              <p>
                <strong>Run Complete ({landoltLabel(landoltSnapshot.conditionId)})</strong> — Now
                that you have viewed this condition, rate your perceived visual comfort (1 =
                straining, 5 = effortless):
              </p>
              <label className="control-inline">
                <span>Post-Run Visual Comfort:</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={landoltComfort}
                  onChange={(e) => setLandoltComfort(parseInt(e.target.value, 10))}
                />
                <strong className="mono">{landoltComfort} / 5</strong>
              </label>
              <button type="button" className="btn-primary" onClick={saveCompletedLandoltRun}>
                Save Run &amp; Record Score
              </button>
            </div>
          )}

          {recordedLandolt.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Spearman–Kärber (62.5%)</th>
                    <th>Strict Contiguous (≥4/5)</th>
                    <th>Snellen</th>
                    <th>Accuracy</th>
                    <th>Comfort</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedLandolt.map((run) => (
                    <tr key={run.conditionId}>
                      <td>
                        <strong>{landoltLabel(run.conditionId)}</strong>
                        {(run.configFingerprint !== currentOptFp ||
                          run.paramsFingerprint !== currentParamsFp) && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            Prior Config
                          </span>
                        )}
                        {run.modelReliability !== 'reliable' && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            PSF {run.modelReliability}
                          </span>
                        )}
                      </td>
                      <td className="mono">{run.scoring.thresholdDisplayText}</td>
                      <td className="mono">
                        {run.scoring.strictPassedLogMar !== null
                          ? `${run.scoring.strictPassedLogMar.toFixed(2)} logMAR (${run.snellenStrict})`
                          : 'None passed'}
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
                40 unique <strong>60-character (10.0 standard-word)</strong> sentences (zero reuse
                across all 5 conditions × 8 sizes) in <strong>0.10 logMAR steps</strong> (+0.70 to
                0.00 logMAR) rendered unclipped at 1:1 CSS pixels and scored on{' '}
                <strong>actual rendered x-height</strong>. Timer starts only after filtered pixels
                paint.
              </p>
            </div>
          </div>

          <div className="cond-selector-row">
            <span>Counterbalanced order:</span>
            <div className="stimulus-pills">
              {readingOrder.map((id, idx) => (
                <button
                  key={id}
                  type="button"
                  disabled={readingPhase !== 'idle'}
                  className={`pill ${activeReadingCond === id ? 'active' : ''}`}
                  onClick={() => setActiveReadingCond(id)}
                >
                  {idx + 1}. {readingLabel(id)} {readingResults[id] ? '✓' : ''}
                </button>
              ))}
            </div>
          </div>

          {readingPhase === 'idle' && (
            <div className="test-launch-box">
              <span className="sub-caption">
                Optical settings &amp; PSF freeze when you start. Sentences stay masked until you
                reveal each sentence; comfort is rated after the run.
              </span>
              <button type="button" className="btn-primary" onClick={startReadingRun}>
                <Play size={14} /> Start Timed Reading Run ({readingLabel(activeReadingCond)})
              </button>
            </div>
          )}

          {readingRunning && readingSnapshot && (
            <div className="mnread-stage">
              {readingScaleChangedDuringRun && (
                <div className="callout-warn" role="alert">
                  <AlertTriangle size={15} />
                  <span>
                    <strong>Physical scale changed during this run ({calibrationStatus.shortLabel}):</strong>{' '}
                    Zoom or display geometry shifted after this reading run started; this run will
                    be flagged in saved results.
                  </span>
                </div>
              )}
              <div className="trial-progress">
                <span>
                  Condition: <strong>{readingLabel(readingSnapshot.conditionId)}</strong>
                </span>
                <span className="mono">
                  Sentence {readingStepIdx + 1}/{READING_LEVELS_LOGMAR.length} • nom{' '}
                  {READING_LEVELS_LOGMAR[readingStepIdx].toFixed(2)} logMAR
                  {readingGeom
                    ? ` (actual ${readingGeom.actualLogMar.toFixed(2)} • x=${readingGeom.measuredXHeightPx.toFixed(1)}/${readingGeom.targetXHeightPx.toFixed(1)} px)`
                    : ''}
                </span>
              </div>

              {readingGeom?.requiresHorizontalScroll && (
                <div className="inline-alert">
                  <AlertTriangle size={14} />
                  <span>
                    Sentence width ({readingGeom.width} CSS px) exceeds viewport width; full
                    unclipped text is preserved inside the horizontal scroll frame at 1:1 CSS
                    pixels.
                  </span>
                </div>
              )}

              {readingGeom?.displayLimited && (
                <div className="inline-alert">
                  <AlertTriangle size={14} />
                  <span>
                    <strong>Display-limited print size:</strong> Rendered x-height corresponds to{' '}
                    {readingGeom.actualLogMar.toFixed(2)} actual logMAR (nominal{' '}
                    {readingGeom.nominalLogMar.toFixed(2)}). Scoring uses actual angular size.
                  </span>
                </div>
              )}

              {readingPhase === 'masked' && (
                <div className="reading-mask-box">
                  <Eye size={22} />
                  <p>
                    <strong>Sentence Masked</strong> — Position your eyes at{' '}
                    <span className="mono">{readingSnapshot.config.viewingDistanceCm} cm</span>{' '}
                    without eyewear, then click below to render, reveal, and start the clock once
                    pixels paint.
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
                  {readingFiltering && (
                    <div className="inline-alert">
                      <span>Preparing filtered sentence off-thread (timer paused until painted)…</span>
                    </div>
                  )}
                  <div className="physical-canvas-frame">
                    <div className="canvas-bezel">
                      <canvas
                        ref={readingCanvasRef}
                        width={readingGeom?.width}
                        height={readingGeom?.height}
                        className={`mnread-canvas-exact physical-canvas-exact ${readingFiltering ? 'preview-stale' : ''}`}
                        style={
                          readingGeom
                            ? { width: `${readingGeom.width}px`, height: `${readingGeom.height}px` }
                            : undefined
                        }
                      />
                    </div>
                  </div>
                  <div className="mnread-controls">
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={readingTimerStart === null || readingFiltering}
                      onClick={stopReadingTimer}
                    >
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

          {readingPhase === 'comfort' && readingSnapshot && (
            <div className="reading-mask-box" style={{ margin: '12px auto' }}>
              <CheckCircle2 size={22} />
              <p>
                <strong>Reading Run Complete ({readingLabel(readingSnapshot.conditionId)})</strong>{' '}
                — Rate your perceived reading comfort for this condition (1 = straining, 5 =
                effortless):
              </p>
              <label className="control-inline">
                <span>Post-Run Reading Comfort:</span>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={readingComfort}
                  onChange={(e) => setReadingComfort(parseInt(e.target.value, 10))}
                />
                <strong className="mono">{readingComfort} / 5</strong>
              </label>
              <button type="button" className="btn-primary" onClick={saveCompletedReadingRun}>
                Save Reading Run &amp; Score
              </button>
            </div>
          )}

          {recordedReading.length > 0 && (
            <div className="table-scroll" style={{ marginTop: 18 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Reading Acuity (Actual RA)</th>
                    <th>Snellen</th>
                    <th>Max Speed (MRS)</th>
                    <th>Critical Print (CPS)</th>
                    <th>ClearSight Speed Index*</th>
                    <th>Comfort</th>
                  </tr>
                </thead>
                <tbody>
                  {recordedReading.map((run) => (
                    <tr key={run.conditionId}>
                      <td>
                        <strong>{readingLabel(run.conditionId)}</strong>
                        {(run.configFingerprint !== currentOptFp ||
                          run.paramsFingerprint !== currentParamsFp) && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            Prior Config
                          </span>
                        )}
                        {run.summary.anyDisplayLimited && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            Display-Limited
                          </span>
                        )}
                        {run.modelReliability !== 'reliable' && (
                          <span className="tag tag-warn" style={{ marginLeft: 6 }}>
                            PSF {run.modelReliability}
                          </span>
                        )}
                      </td>
                      <td className="mono">{run.summary.readingAcuityLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">{run.summary.snellenEquivalent}</td>
                      <td className="mono">{run.summary.maxReadingSpeedWpm} wpm</td>
                      <td className="mono">{run.summary.criticalPrintSizeLogMar.toFixed(2)} logMAR</td>
                      <td className="mono">
                        {run.summary.coversCalabreseAccRange && run.summary.calabreseAcc !== null
                          ? `${run.summary.calabreseAcc.toFixed(2)} (Calabrèse ACC)`
                          : `${run.summary.experimentalSpeedIndex.toFixed(2)} (${run.summary.testedRangeLabel})`}
                      </td>
                      <td className="mono">{run.comfortRating} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="sub-caption" style={{ marginTop: 6 }}>
                *Published Calabrèse Reading Accessibility Index (ACC, Calabrèse et al.,{' '}
                <em>JAMA Ophthalmology</em> 2016, PMC5369600) is defined strictly over the 10
                largest MNREAD print sizes spanning <strong>0.4–1.3 logMAR at 40 cm</strong> divided
                by 200 wpm. This ClearSight browser protocol spans 0.0–0.7 logMAR and therefore
                reports a ClearSight-specific experimental speed index (mean wpm / 200 across the
                actual rendered range), distinct from clinical ACC.
              </p>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
