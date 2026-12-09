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
import { ComputeWorkerClient } from './worker/client';
import type { BenchmarkRow, SingleProcessResponse } from './worker/computeWorker';
import { OpticalSidebar } from './ui/components/OpticalSidebar';
import { LabWorkspace } from './ui/components/LabWorkspace';
import { DiagnosticsWorkspace } from './ui/components/DiagnosticsWorkspace';
import { CalibrationWorkspace } from './ui/components/CalibrationWorkspace';
import { ReadabilityWorkspace } from './ui/components/ReadabilityWorkspace';
import { ScienceWorkspace } from './ui/components/ScienceWorkspace';
import {
  Activity,
  BookOpen,
  Compass,
  Eye,
  FlaskConical,
  Lock,
  Ruler,
} from 'lucide-react';

type TabId = 'lab' | 'diagnostics' | 'calibration' | 'readability' | 'science';

const STORAGE_KEY = 'celestia-clearsight-profile-v1';

function loadLocalProfile(): {
  config: OpticalConfig;
  algorithmId: AlgorithmId;
  algoParams: AlgorithmParams;
} {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      return {
        config: DEFAULT_OPTICAL_CONFIG,
        algorithmId: 'csf-perceptual-admm',
        algoParams: DEFAULT_ALGORITHM_PARAMS,
      };
    }
    const parsed = JSON.parse(raw);
    return {
      config: {
        ...DEFAULT_OPTICAL_CONFIG,
        ...(parsed.config ?? {}),
        eye: { ...DEFAULT_OPTICAL_CONFIG.eye, ...(parsed.config?.eye ?? {}) },
        hoa: { ...DEFAULT_OPTICAL_CONFIG.hoa, ...(parsed.config?.hoa ?? {}) },
      },
      algorithmId: parsed.algorithmId ?? 'csf-perceptual-admm',
      algoParams: { ...DEFAULT_ALGORITHM_PARAMS, ...(parsed.algoParams ?? {}) },
    };
  } catch {
    return {
      config: DEFAULT_OPTICAL_CONFIG,
      algorithmId: 'csf-perceptual-admm',
      algoParams: DEFAULT_ALGORITHM_PARAMS,
    };
  }
}

export const App: React.FC = () => {
  const initial = loadLocalProfile();
  const [activeTab, setActiveTab] = useState<TabId>('lab');
  const [uiMode, setUiMode] = useState<'guided' | 'scientific'>('guided');
  const [config, setConfig] = useState<OpticalConfig>(initial.config);
  const [algorithmId, setAlgorithmId] = useState<AlgorithmId>(initial.algorithmId);
  const [algoParams, setAlgoParams] = useState<AlgorithmParams>(initial.algoParams);

  const [stimulusId, setStimulusId] = useState<StimulusId>('reading-safety');
  const [customText, setCustomText] = useState(
    'Take 12.5 mg (0.05 mL) twice daily with water.\nInvoice #8069-38 • Total: $1,482.09\nCheck confusion pairs: 38690 • 5S2Z • 1lI| • 0OQD'
  );
  const [uploadedImage, setUploadedImage] = useState<HTMLImageElement | null>(null);
  const [simulateOtherEye, setSimulateOtherEye] = useState(false);

  const [result, setResult] = useState<SingleProcessResponse | null>(null);
  const [psf, setPsf] = useState<PsfResult | null>(null);
  const [isComputing, setIsComputing] = useState(false);

  const [benchmarkRows, setBenchmarkRows] = useState<BenchmarkRow[] | null>(null);
  const [isBenchmarking, setIsBenchmarking] = useState(false);

  const [sensitivityAxis, setSensitivityAxis] = useState<'defocusD' | 'distanceCm' | 'pupilMm'>(
    'defocusD'
  );
  const [sensitivityPoints, setSensitivityPoints] = useState<SensitivityPoint[] | null>(null);
  const [isSweeping, setIsSweeping] = useState(false);

  const sourceCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const workerRef = useRef<ComputeWorkerClient | null>(null);
  const latestRunSeqRef = useRef(0);

  // Persist user profile strictly locally
  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ config, algorithmId, algoParams })
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [config, algorithmId, algoParams]);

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
    const width = 448;
    const height = 336;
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

  // Recompute active stimulus & PSF off-thread whenever inputs change (debounced gently)
  useEffect(() => {
    const runSeq = ++latestRunSeqRef.current;
    setIsComputing(true);
    setBenchmarkRows(null);
    setSensitivityPoints(null);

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
          setPsf(res.psf);
          setIsComputing(false);
        }
      } catch (err) {
        console.error('ClearSight worker error:', err);
        if (runSeq === latestRunSeqRef.current) {
          setIsComputing(false);
        }
      }
    }, 65);

    return () => window.clearTimeout(timer);
  }, [config, algorithmId, algoParams, simulateOtherEye, getActiveStimulusRgba]);

  const handleRunBenchmarkAll = async () => {
    const worker = workerRef.current;
    const frame = getActiveStimulusRgba();
    if (!worker || !frame) return;
    setIsBenchmarking(true);
    try {
      // Downscale slightly to 240x180 for snappy 9-algorithm comparison (~1-2s total)
      const off = document.createElement('canvas');
      off.width = 240;
      off.height = 180;
      const octx = off.getContext('2d', { willReadFrequently: true });
      if (octx && sourceCanvasRef.current) {
        octx.drawImage(sourceCanvasRef.current, 0, 0, 240, 180);
        const small = octx.getImageData(0, 0, 240, 180);
        const res = await worker.benchmarkAll({
          rgba: small.data,
          width: 240,
          height: 180,
          config: { ...config, displayPpi: config.displayPpi * 0.5 },
          params: algoParams,
        });
        setBenchmarkRows(res.rows);
      }
    } catch (err) {
      console.error('Benchmark error:', err);
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleRunSensitivitySweep = async (axis: 'defocusD' | 'distanceCm' | 'pupilMm') => {
    const worker = workerRef.current;
    if (!worker || !sourceCanvasRef.current) return;
    setSensitivityAxis(axis);
    setIsSweeping(true);
    try {
      const off = document.createElement('canvas');
      off.width = 240;
      off.height = 180;
      const octx = off.getContext('2d', { willReadFrequently: true });
      if (octx) {
        octx.drawImage(sourceCanvasRef.current, 0, 0, 240, 180);
        const small = octx.getImageData(0, 0, 240, 180);
        const res = await worker.sensitivitySweep({
          rgba: small.data,
          width: 240,
          height: 180,
          config: { ...config, displayPpi: config.displayPpi * 0.5 },
          algorithmId,
          params: algoParams,
          axis,
        });
        setSensitivityPoints(res.points);
      }
    } catch (err) {
      console.error('Sensitivity sweep error:', err);
    } finally {
      setIsSweeping(false);
    }
  };

  const handleResetLocal = () => {
    localStorage.removeItem(STORAGE_KEY);
    setConfig(DEFAULT_OPTICAL_CONFIG);
    setAlgorithmId('csf-perceptual-admm');
    setAlgoParams(DEFAULT_ALGORITHM_PARAMS);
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
              isBenchmarking={isBenchmarking}
              onRunBenchmarkAll={handleRunBenchmarkAll}
              sensitivityAxis={sensitivityAxis}
              sensitivityPoints={sensitivityPoints}
              isSweeping={isSweeping}
              onRunSensitivitySweep={handleRunSensitivitySweep}
            />
          )}

          {activeTab === 'calibration' && (
            <CalibrationWorkspace config={config} onChangeConfig={setConfig} />
          )}

          {activeTab === 'readability' && (
            <ReadabilityWorkspace config={config} psf={psf} algoParams={algoParams} />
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
