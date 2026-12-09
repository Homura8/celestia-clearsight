import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlgorithmId,
  AlgorithmParams,
  DEFAULT_ALGORITHM_PARAMS,
} from './algorithms';
import { SensitivityPoint } from './metrics/metrics';
import {
  computePixelsPerDegree,
  DEFAULT_OPTICAL_CONFIG,
  OpticalConfig,
  PsfResult,
} from './optics';
import { renderStimulusToCanvas, StimulusId } from './stimuli/generators';
import {
  CalibrationDeviceMeta,
  computeFullSessionFingerprint,
  computeOpticalFingerprint,
  sanitizeStoredProfile,
} from './optics/profileValidation';
import { ComputeWorkerClient, SupersededRequestError } from './worker/client';
import type { BenchmarkRow, SingleProcessResponse } from './worker/computeWorker';
import { OpticalSidebar } from './ui/components/OpticalSidebar';
import { LabWorkspace } from './ui/components/LabWorkspace';
import {
  BenchmarkReliabilityMeta,
  DiagnosticsWorkspace,
} from './ui/components/DiagnosticsWorkspace';
import { CalibrationWorkspace } from './ui/components/CalibrationWorkspace';
import { ReadabilityWorkspace } from './ui/components/ReadabilityWorkspace';
import { ScienceWorkspace } from './ui/components/ScienceWorkspace';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Compass,
  Eye,
  FlaskConical,
  Lock,
  Ruler,
} from 'lucide-react';

type TabId = 'lab' | 'diagnostics' | 'calibration' | 'readability' | 'science';

const STORAGE_KEY = 'celestia-clearsight-profile-v1';
const BASE_CANVAS_W = 448;
const BASE_CANVAS_H = 336;
const BENCH_CANVAS_W = 224; // Exact 0.5x scale of 448x336 for exact angular PPI scaling
const BENCH_CANVAS_H = 168;

function loadLocalProfile() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return sanitizeStoredProfile(null);
    return sanitizeStoredProfile(JSON.parse(raw));
  } catch {
    return sanitizeStoredProfile(null);
  }
}

export const App: React.FC = () => {
  const initial = loadLocalProfile();
  const [activeTab, setActiveTab] = useState<TabId>('lab');
  const [uiMode, setUiMode] = useState<'guided' | 'scientific'>('guided');
  const [config, setConfig] = useState<OpticalConfig>(initial.config);
  const [algorithmId, setAlgorithmId] = useState<AlgorithmId>(initial.algorithmId);
  const [algoParams, setAlgoParams] = useState<AlgorithmParams>(initial.algoParams);
  const [calibrationMeta, setCalibrationMeta] = useState<CalibrationDeviceMeta | undefined>(
    initial.calibrationMeta
  );

  const [stimulusId, setStimulusId] = useState<StimulusId>('reading-safety');
  const [customText, setCustomText] = useState(
    'Take 12.5 mg (0.05 mL) twice daily with water.\nInvoice #8069-38 • Total: $1,482.09\nCheck confusion pairs: 38690 • 5S2Z • 1lI| • 0OQD'
  );
  const [uploadedImage, setUploadedImage] = useState<HTMLImageElement | null>(null);
  const [simulateOtherEye, setSimulateOtherEye] = useState(false);

  const [result, setResult] = useState<SingleProcessResponse | null>(null);
  const [resultKey, setResultKey] = useState<string | null>(null);
  const [psf, setPsf] = useState<PsfResult | null>(null);
  const [psfOpticalFingerprint, setPsfOpticalFingerprint] = useState<string | null>(null);
  const [isComputing, setIsComputing] = useState(false);
  const [workerError, setWorkerError] = useState<string | null>(null);

  const [benchmarkRows, setBenchmarkRows] = useState<BenchmarkRow[] | null>(null);
  const [benchmarkMeta, setBenchmarkMeta] = useState<BenchmarkReliabilityMeta | null>(null);
  const [benchmarkFingerprint, setBenchmarkFingerprint] = useState<string | null>(null);
  const [isBenchmarking, setIsBenchmarking] = useState(false);

  const [sensitivityAxis, setSensitivityAxis] = useState<'defocusD' | 'distanceCm' | 'pupilMm'>(
    'defocusD'
  );
  const [sensitivityPoints, setSensitivityPoints] = useState<SensitivityPoint[] | null>(null);
  const [sensitivityFingerprint, setSensitivityFingerprint] = useState<string | null>(null);
  const [isSweeping, setIsSweeping] = useState(false);

  const sourceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workerRef = useRef<ComputeWorkerClient | null>(null);
  const latestRunSeqRef = useRef(0);
  const benchSeqRef = useRef(0);
  const sweepSeqRef = useRef(0);

  const activeFingerprint = computeFullSessionFingerprint(config, algorithmId, algoParams);
  const activePreviewKey = `${activeFingerprint}|${stimulusId}|${simulateOtherEye ? '1' : '0'}|${stimulusId === 'custom-text' ? customText : ''}|${uploadedImage?.src ?? ''}`;

  // Persist user profile strictly locally
  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ config, algorithmId, algoParams, calibrationMeta })
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [config, algorithmId, algoParams, calibrationMeta]);

  // Initialize compute worker once
  useEffect(() => {
    const client = new ComputeWorkerClient();
    workerRef.current = client;
    return () => {
      client.dispose();
      workerRef.current = null;
    };
  }, []);

  const getActiveStimulusRgba = useCallback(() => {
    const canvas = sourceCanvasRef.current;
    if (!canvas) return null;
    const width = BASE_CANVAS_W;
    const height = BASE_CANVAS_H;
    const ppd = computePixelsPerDegree(config.displayPpi, config.viewingDistanceCm);
    renderStimulusToCanvas(canvas, {
      stimulusId,
      width,
      height,
      polarity: config.polarity,
      pixelsPerDegree: ppd,
      customText,
      uploadedImage,
    });
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const imgData = ctx.getImageData(0, 0, width, height);
    return { rgba: imgData.data, width, height };
  }, [stimulusId, config.polarity, config.displayPpi, config.viewingDistanceCm, customText, uploadedImage]);

  // Recompute active stimulus & PSF off-thread with latest-wins coalescing
  useEffect(() => {
    const runSeq = ++latestRunSeqRef.current;
    const targetPreviewKey = activePreviewKey;
    const targetOpticalFp = computeOpticalFingerprint(config);
    // Immediately abort any obsolete multi-second benchmark/sweep jobs on the analysis worker
    benchSeqRef.current++;
    sweepSeqRef.current++;
    workerRef.current?.cancelAnalysisJobs();
    setIsComputing(true);
    setIsBenchmarking(false);
    setIsSweeping(false);
    setBenchmarkRows(null);
    setBenchmarkMeta(null);
    setBenchmarkFingerprint(null);
    setSensitivityPoints(null);
    setSensitivityFingerprint(null);

    const timer = window.setTimeout(async () => {
      const worker = workerRef.current;
      const frame = getActiveStimulusRgba();
      if (!worker || !frame) return;
      try {
        const res = await worker.processSingle({
          rgba: frame.rgba,
          width: frame.width,
          height: frame.height,
          config,
          algorithmId,
          params: algoParams,
          simulateOtherEye,
        });
        if (runSeq === latestRunSeqRef.current) {
          setResult(res);
          setResultKey(targetPreviewKey);
          setPsf(res.psf);
          setPsfOpticalFingerprint(targetOpticalFp);
          setWorkerError(null);
          setIsComputing(false);
        }
      } catch (err) {
        if (err instanceof SupersededRequestError) return;
        console.error('ClearSight worker error:', err);
        if (runSeq === latestRunSeqRef.current) {
          setWorkerError(
            err instanceof Error
              ? err.message
              : 'Optical compute worker encountered an error; it has been restarted.'
          );
          setIsComputing(false);
        }
      }
    }, 65);

    return () => window.clearTimeout(timer);
  }, [config, algorithmId, algoParams, simulateOtherEye, activePreviewKey, getActiveStimulusRgba]);

  const handleRunBenchmarkAll = async () => {
    const worker = workerRef.current;
    const frame = getActiveStimulusRgba();
    if (!worker || !frame) return;
    const seq = ++benchSeqRef.current;
    const fp = activeFingerprint;
    setIsBenchmarking(true);
    try {
      const off = document.createElement('canvas');
      off.width = BENCH_CANVAS_W;
      off.height = BENCH_CANVAS_H;
      const octx = off.getContext('2d', { willReadFrequently: true });
      if (octx && sourceCanvasRef.current) {
        octx.drawImage(sourceCanvasRef.current, 0, 0, BENCH_CANVAS_W, BENCH_CANVAS_H);
        const small = octx.getImageData(0, 0, BENCH_CANVAS_W, BENCH_CANVAS_H);
        const exactScale = BENCH_CANVAS_W / BASE_CANVAS_W; // exact 0.5000
        const res = await worker.benchmarkAll({
          rgba: small.data,
          width: BENCH_CANVAS_W,
          height: BENCH_CANVAS_H,
          config: { ...config, displayPpi: config.displayPpi * exactScale },
          params: algoParams,
        });
        if (seq === benchSeqRef.current) {
          setBenchmarkRows(res.rows);
          setBenchmarkMeta({
            psfReliability: res.psfReliability,
            capturedEnergyFraction: res.capturedEnergyFraction,
            nyquistSafe: res.nyquistSafe,
            reliabilityNotes: res.reliabilityNotes,
          });
          setBenchmarkFingerprint(fp);
          setWorkerError(null);
        }
      }
    } catch (err) {
      if (!(err instanceof SupersededRequestError) && seq === benchSeqRef.current) {
        setWorkerError(err instanceof Error ? err.message : 'Benchmark failed.');
      }
    } finally {
      if (seq === benchSeqRef.current) {
        setIsBenchmarking(false);
      }
    }
  };

  const handleRunSensitivitySweep = async (axis: 'defocusD' | 'distanceCm' | 'pupilMm') => {
    const worker = workerRef.current;
    const frame = getActiveStimulusRgba();
    if (!worker || !frame || !sourceCanvasRef.current) return;
    const seq = ++sweepSeqRef.current;
    const fp = activeFingerprint;
    setSensitivityAxis(axis);
    setIsSweeping(true);
    try {
      const off = document.createElement('canvas');
      off.width = BENCH_CANVAS_W;
      off.height = BENCH_CANVAS_H;
      const octx = off.getContext('2d', { willReadFrequently: true });
      if (octx) {
        octx.drawImage(sourceCanvasRef.current, 0, 0, BENCH_CANVAS_W, BENCH_CANVAS_H);
        const small = octx.getImageData(0, 0, BENCH_CANVAS_W, BENCH_CANVAS_H);
        const exactScale = BENCH_CANVAS_W / BASE_CANVAS_W;
        const res = await worker.sensitivitySweep({
          rgba: small.data,
          width: BENCH_CANVAS_W,
          height: BENCH_CANVAS_H,
          config: { ...config, displayPpi: config.displayPpi * exactScale },
          algorithmId,
          params: algoParams,
          axis,
        });
        if (seq === sweepSeqRef.current) {
          setSensitivityPoints(res.points);
          setSensitivityFingerprint(fp);
          setWorkerError(null);
        }
      }
    } catch (err) {
      if (!(err instanceof SupersededRequestError) && seq === sweepSeqRef.current) {
        setWorkerError(err instanceof Error ? err.message : 'Sensitivity sweep failed.');
      }
    } finally {
      if (seq === sweepSeqRef.current) {
        setIsSweeping(false);
      }
    }
  };

  const handleResetLocal = () => {
    localStorage.removeItem(STORAGE_KEY);
    setConfig(DEFAULT_OPTICAL_CONFIG);
    setAlgorithmId('csf-perceptual-admm');
    setAlgoParams(DEFAULT_ALGORITHM_PARAMS);
    setCalibrationMeta(undefined);
  };

  return (
    <div className="app-shell">
      {/* Hidden offscreen source stimulus canvas shared cleanly across Lab & Diagnostics */}
      <canvas ref={sourceCanvasRef} width={448} height={336} style={{ display: 'none' }} />

      {/* Top Header */}
      <header className="app-header">
        <div className="brand-block">
          <div className="brand-mark">
            <Eye size={20} />
          </div>
          <div>
            <h1>Celestia ClearSight — Optical Lab</h1>
            <p className="brand-sub">
              Experimental computational vision accessibility research prototype • Local-first &amp; non-medical
            </p>
          </div>
        </div>

        <div className="header-right">
          <span className="privacy-pill" title="All prescriptions, images, and test scores stay locally in your browser">
            <Lock size={12} /> 100% Local Processing
          </span>

          <div className="segmented" role="group" aria-label="Interface complexity mode">
            <button
              type="button"
              className={uiMode === 'guided' ? 'active' : ''}
              onClick={() => setUiMode('guided')}
            >
              <Compass size={14} /> Guided Mode
            </button>
            <button
              type="button"
              className={uiMode === 'scientific' ? 'active' : ''}
              onClick={() => setUiMode('scientific')}
            >
              <FlaskConical size={14} /> Scientific Lab
            </button>
          </div>
        </div>
      </header>

      {/* Primary Workspace Navigation */}
      <nav className="nav-tabs" aria-label="Optical Lab sections">
        <button
          type="button"
          className={activeTab === 'lab' ? 'nav-tab active' : 'nav-tab'}
          onClick={() => setActiveTab('lab')}
        >
          <Eye size={15} /> Optical Lab &amp; Compare
        </button>
        <button
          type="button"
          className={activeTab === 'diagnostics' ? 'nav-tab active' : 'nav-tab'}
          onClick={() => setActiveTab('diagnostics')}
        >
          <Activity size={15} /> PSF, MTF &amp; Benchmarks
        </button>
        <button
          type="button"
          className={activeTab === 'calibration' ? 'nav-tab active' : 'nav-tab'}
          onClick={() => setActiveTab('calibration')}
        >
          <Ruler size={15} /> Screen &amp; Eye Calibration
        </button>
        <button
          type="button"
          className={activeTab === 'readability' ? 'nav-tab active' : 'nav-tab'}
          onClick={() => setActiveTab('readability')}
        >
          <FlaskConical size={15} /> Uncorrected Readability Lab
        </button>
        <button
          type="button"
          className={activeTab === 'science' ? 'nav-tab active' : 'nav-tab'}
          onClick={() => setActiveTab('science')}
        >
          <BookOpen size={15} /> Science, Limits &amp; Android
        </button>
      </nav>

      {/* Main Split Body */}
      <div className="app-body">
        <OpticalSidebar
          uiMode={uiMode}
          config={config}
          onChangeConfig={setConfig}
          algorithmId={algorithmId}
          onChangeAlgorithm={setAlgorithmId}
          algoParams={algoParams}
          onChangeAlgoParams={setAlgoParams}
          psf={psf}
          onResetLocal={handleResetLocal}
        />

        <main className="main-content">
          {workerError && (
            <div className="callout-warn" style={{ marginBottom: 12 }}>
              <AlertTriangle size={15} />
              <span>
                <strong>Compute notice:</strong> {workerError}
              </span>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => setWorkerError(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          {activeTab === 'lab' && (
            <LabWorkspace
              config={config}
              algorithmId={algorithmId}
              algoParams={algoParams}
              stimulusId={stimulusId}
              onChangeStimulus={setStimulusId}
              customText={customText}
              onChangeCustomText={setCustomText}
              uploadedImage={uploadedImage}
              onUploadImage={setUploadedImage}
              sourceCanvasRef={sourceCanvasRef}
              result={result}
              psf={psf}
              isComputing={isComputing}
              previewStale={result !== null && (isComputing || resultKey !== activePreviewKey)}
              simulateOtherEye={simulateOtherEye}
              onToggleOtherEye={setSimulateOtherEye}
            />
          )}

          {activeTab === 'diagnostics' && (
            <DiagnosticsWorkspace
              config={config}
              psf={psf}
              algorithmId={algorithmId}
              algoParams={algoParams}
              benchmarkRows={benchmarkRows}
              benchmarkMeta={benchmarkMeta}
              benchmarkStale={
                benchmarkFingerprint !== null && benchmarkFingerprint !== activeFingerprint
              }
              isBenchmarking={isBenchmarking}
              onRunBenchmarkAll={handleRunBenchmarkAll}
              sensitivityAxis={sensitivityAxis}
              sensitivityPoints={sensitivityPoints}
              sensitivityStale={
                sensitivityFingerprint !== null && sensitivityFingerprint !== activeFingerprint
              }
              isSweeping={isSweeping}
              onRunSensitivitySweep={handleRunSensitivitySweep}
            />
          )}

          {activeTab === 'calibration' && (
            <CalibrationWorkspace
              config={config}
              onChangeConfig={setConfig}
              algorithmId={algorithmId}
              onChangeAlgorithm={setAlgorithmId}
              algoParams={algoParams}
              calibrationMeta={calibrationMeta}
              onSaveCalibrationMeta={setCalibrationMeta}
            />
          )}

          {activeTab === 'readability' && (
            <ReadabilityWorkspace
              config={config}
              psf={psf}
              psfFingerprint={psfOpticalFingerprint}
              algoParams={algoParams}
            />
          )}

          {activeTab === 'science' && <ScienceWorkspace />}
        </main>
      </div>

      {/* Honest Non-Medical Disclaimer Footer */}
      <footer className="app-footer">
        <span>
          <strong>Experimental Accessibility Research Aid:</strong> Celestia ClearSight does not
          diagnose or treat eye disease and does not replace prescribed eyeglasses or contact lenses.
        </span>
        <span>All prescriptions, images, and test data remain strictly local in your browser.</span>
      </footer>
    </div>
  );
};

export default App;
