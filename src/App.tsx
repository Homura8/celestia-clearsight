import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlgorithmId,
  AlgorithmParams,
  DEFAULT_ALGORITHM_PARAMS,
} from './algorithms';
import {
  clampHdrHeadroom,
  DEFAULT_CONSERVATIVE_HDR_HEADROOM,
  detectHdrDisplayCapabilities,
  HdrBackend,
  HdrDisplayCapabilities,
  readSyncHdrMediaState,
  requestExactScreenHeadroom,
  resolveEffectiveHdrState,
} from './gpu/hdrDisplay';
import {
  getSharedWebGpuOpticalEngine,
  WEBGPU_SUPPORTED_ALGORITHMS,
  WebGpuOpticalEngine,
} from './gpu/webgpuOpticalEngine';
import { type PreviewDetail, SensitivityPoint } from './metrics/metrics';
import {
  computePixelsPerDegree,
  DEFAULT_OPTICAL_CONFIG,
  evaluatePhysicalCalibrationStatus,
  OpticalConfig,
  PhysicalCalibrationEnv,
  PsfResult,
} from './optics';
import {
  CalibrationDeviceMeta,
  computeFullSessionFingerprint,
  computeOpticalFingerprint,
  sanitizeStoredProfile,
} from './optics/profileValidation';
import { renderStimulusToCanvas, StimulusId } from './stimuli/generators';
import {
  AppearanceState,
  applyAppearanceToDocument,
  loadInitialAppearance,
  resolveLocalSkyPhase,
} from './theme/appearance';
import { ComputeWorkerClient, SupersededRequestError } from './worker/client';
import type { BenchmarkRow, SingleProcessResponse } from './worker/computeWorker';
import { CelestiaNav, PrimaryRoute } from './ui/components/CelestiaNav';
import { ExperienceHome, LabSubTab } from './ui/components/ExperienceHome';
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
  SlidersHorizontal,
} from 'lucide-react';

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

function readCalibrationEnv(): PhysicalCalibrationEnv {
  if (typeof window === 'undefined') {
    return { dpr: 1, screenW: 1440, screenH: 900, visualViewportScale: 1 };
  }
  return {
    dpr: window.devicePixelRatio || 1,
    screenW: window.screen.width,
    screenH: window.screen.height,
    visualViewportScale: window.visualViewport ? window.visualViewport.scale : 1,
  };
}

export const App: React.FC = () => {
  const initial = loadLocalProfile();

  // Primary navigation: consumer Experience Home by default, with 1-click access to Tune, Read Test & full Optical Lab
  const [activeRoute, setActiveRoute] = useState<PrimaryRoute>('home');
  const [labTab, setLabTab] = useState<LabSubTab>('compare');
  const [uiMode, setUiMode] = useState<'guided' | 'scientific'>('guided');
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  // Celestia v4.0 appearance & accessibility state
  const [appearance, setAppearance] = useState<AppearanceState>(() => loadInitialAppearance());

  // Core optical & algorithm state (shared seamlessly between Experience Home & full Optical Lab)
  const [config, setConfig] = useState<OpticalConfig>(initial.config);
  const [algorithmId, setAlgorithmId] = useState<AlgorithmId>(initial.algorithmId);
  const [algoParams, setAlgoParams] = useState<AlgorithmParams>(initial.algoParams);
  const [calibrationMeta, setCalibrationMeta] = useState<CalibrationDeviceMeta | undefined>(
    initial.calibrationMeta
  );
  const [calEnv, setCalEnv] = useState<PhysicalCalibrationEnv>(() => readCalibrationEnv());
  const [hdrCaps, setHdrCaps] = useState<HdrDisplayCapabilities>(() => ({
    ...readSyncHdrMediaState(),
    backend: 'sdr-2d',
    webgl2HdrFallbackAvailable: false,
    colorSpace: 'srgb',
    canPresentHdr: false,
    summary: 'Probing HDR display capabilities…',
  }));
  // Enable conservative HDR headroom (2.0× unless OS explicitly reports higher) on HDR displays;
  // stays strictly SDR (1.0×) on SDR screens unless the user opts into Lab simulation.
  const [hdrEnabled, setHdrEnabled] = useState(true);
  const [hdrHeadroomCap, setHdrHeadroomCap] = useState(DEFAULT_CONSERVATIVE_HDR_HEADROOM);
  const [hdrUserModifiedCap, setHdrUserModifiedCap] = useState(false);
  const [hdrSimulateOnSdr, setHdrSimulateOnSdr] = useState(false);
  const [hdrFallbackNotice, setHdrFallbackNotice] = useState<string | null>(null);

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
  const gpuEngineRef = useRef<WebGpuOpticalEngine | null>(null);
  const [workerClient, setWorkerClient] = useState<ComputeWorkerClient | null>(null);
  const latestRunSeqRef = useRef(0);
  const benchSeqRef = useRef(0);
  const sweepSeqRef = useRef(0);

  // Apply Celestia appearance tokens to document root
  useEffect(() => {
    applyAppearanceToDocument(appearance, false);
  }, []);

  const handleUpdateAppearance = useCallback((patch: Partial<AppearanceState>) => {
    setAppearance((prev) => {
      const next: AppearanceState = { ...prev, ...patch };
      next.resolvedSky = next.skyChoice === 'auto' ? resolveLocalSkyPhase() : next.skyChoice;
      applyAppearanceToDocument(next, true);
      return next;
    });
  }, []);

  // Follow system color-scheme changes when themeChoice === 'auto' & pause animations when tab hidden
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onSchemeChange = () => {
      setAppearance((prev) => {
        if (prev.themeChoice !== 'auto') return prev;
        const next: AppearanceState = {
          ...prev,
          resolvedTheme: mq.matches ? 'dark' : 'light',
        };
        applyAppearanceToDocument(next, true);
        return next;
      });
    };
    const onVisibility = () => {
      document.documentElement.classList.toggle('page-hidden', document.hidden);
    };
    mq.addEventListener('change', onSchemeChange);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      mq.removeEventListener('change', onSchemeChange);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, []);

  // Track screen size, DPR, and visualViewport zoom across the entire application
  useEffect(() => {
    if (typeof window === 'undefined') return;
    const syncEnv = () => setCalEnv(readCalibrationEnv());
    window.addEventListener('resize', syncEnv);
    window.visualViewport?.addEventListener('resize', syncEnv);
    const dprMq = window.matchMedia(`(resolution: ${calEnv.dpr}dppx)`);
    dprMq.addEventListener('change', syncEnv);
    return () => {
      window.removeEventListener('resize', syncEnv);
      window.visualViewport?.removeEventListener('resize', syncEnv);
      dprMq.removeEventListener('change', syncEnv);
    };
  }, [calEnv.dpr]);

  // Probe WebGPU/WebGL2 HDR canvas capabilities and react to monitor dynamic-range changes
  useEffect(() => {
    if (typeof window === 'undefined') return;
    let active = true;
    const refreshHdr = () => {
      void detectHdrDisplayCapabilities().then((caps) => {
        if (!active) return;
        setHdrCaps(caps);
        if (caps.detectedHeadroom !== null && caps.detectedHeadroom >= 1.0) {
          setHdrHeadroomCap(clampHdrHeadroom(caps.detectedHeadroom, 'floor'));
          setHdrUserModifiedCap(false);
        }
      });
    };
    refreshHdr();
    const drMq = window.matchMedia?.('(dynamic-range: high)');
    drMq?.addEventListener('change', refreshHdr);
    return () => {
      active = false;
      drMq?.removeEventListener('change', refreshHdr);
    };
  }, []);

  const handleChangeHdrHeadroomCap = useCallback((nextCap: number) => {
    setHdrHeadroomCap(clampHdrHeadroom(nextCap));
    setHdrUserModifiedCap(true);
  }, []);

  const handleDetectScreenHeadroom = useCallback(async () => {
    const measured = await requestExactScreenHeadroom();
    if (measured !== null && measured >= 1.0) {
      const clamped = clampHdrHeadroom(measured, 'floor');
      setHdrCaps((prev) => ({
        ...prev,
        detectedHeadroom: clamped,
      }));
      setHdrHeadroomCap(clamped);
      setHdrUserModifiedCap(false);
    }
  }, []);

  const handleHdrPresentationFallback = useCallback(
    (failedBackend: HdrBackend, nextBackend: HdrBackend, reason: string) => {
      if (nextBackend === 'sdr-2d') {
        setHdrCaps((prev) => ({
          ...prev,
          backend: 'sdr-2d',
          canPresentHdr: false,
          colorSpace: 'srgb',
          summary: `Fell back to SDR 2D after ${failedBackend} failure (${reason})`,
        }));
        // Clear both HDR presentation and SDR-screen HDR simulation so computed radiance truly resets to 1.0× SDR
        setHdrSimulateOnSdr(false);
        setHdrEnabled(false);
        setHdrFallbackNotice(
          `HDR presentation (${failedBackend}) fell back to SDR 2D (${reason}). Computed display radiance has been reset to 1.0× SDR so emitted light stays consistent with optimization bounds.`
        );
      } else if (nextBackend === 'webgl2-hdr') {
        setHdrCaps((prev) => ({
          ...prev,
          backend: 'webgl2-hdr',
          summary: `Switched HDR presenter to WebGL2 RGBA16F after ${failedBackend} failure (${reason})`,
        }));
      }
    },
    []
  );

  // Snap HiDPI preview backing scale to quarter-steps in [1, 2] so 448×336 * scale are exact integers.
  const previewRenderScale = useMemo(() => {
    const raw = calEnv.dpr || 1;
    return Math.min(2, Math.max(1, Math.round(raw * 4) / 4));
  }, [calEnv.dpr]);

  // Resolved HDR state with explicit provenance (never silently assumes 8× when OS headroom is unknown)
  const effectiveHdrState = useMemo(
    () =>
      resolveEffectiveHdrState({
        canPresentHdr: hdrCaps.canPresentHdr,
        detectedHeadroom: hdrCaps.detectedHeadroom,
        hdrEnabled,
        userRequestedHeadroom: hdrHeadroomCap,
        userModifiedHeadroom: hdrUserModifiedCap,
        simulateOnSdr: hdrSimulateOnSdr,
      }),
    [
      hdrCaps.canPresentHdr,
      hdrCaps.detectedHeadroom,
      hdrEnabled,
      hdrHeadroomCap,
      hdrUserModifiedCap,
      hdrSimulateOnSdr,
    ]
  );
  const effectiveMaxDisplayRadiance = effectiveHdrState.effectiveMaxRadiance;

  const calibrationStatus = useMemo(
    () => evaluatePhysicalCalibrationStatus(config.displayPpi, calibrationMeta, calEnv),
    [config.displayPpi, calibrationMeta, calEnv]
  );

  const activeFingerprint = computeFullSessionFingerprint(config, algorithmId, algoParams);
  const activePreviewKey = `${activeFingerprint}|${previewRenderScale}|hdr:${effectiveMaxDisplayRadiance.toFixed(2)}|${stimulusId}|${simulateOtherEye ? '1' : '0'}|${stimulusId === 'custom-text' ? customText : ''}|${uploadedImage?.src ?? ''}`;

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

  // Initialize multi-worker optical compute client + optional WebGPU compute engine once
  useEffect(() => {
    const client = new ComputeWorkerClient();
    workerRef.current = client;
    setWorkerClient(client);
    let active = true;
    void getSharedWebGpuOpticalEngine().then((eng) => {
      if (!active || !eng) return;
      gpuEngineRef.current = eng;
    });
    return () => {
      active = false;
      client.dispose();
      workerRef.current = null;
      setWorkerClient(null);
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
      renderScale: previewRenderScale,
      polarity: config.polarity,
      pixelsPerDegree: ppd,
      customText,
      uploadedImage,
    });
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    return {
      rgba: imgData.data,
      width: canvas.width,
      height: canvas.height,
      renderScale: previewRenderScale,
    };
  }, [
    stimulusId,
    config.polarity,
    config.displayPpi,
    config.viewingDistanceCm,
    customText,
    uploadedImage,
    previewRenderScale,
  ]);

  // Only the Optical Lab shows retinal fidelity metrics; every other view requests the cheaper
  // 'reading' preview (same displayed and retinal images, no PSNR/SSIM/CSF evaluation).
  const previewDetail: PreviewDetail = activeRoute === 'lab' ? 'full' : 'reading';

  // Recompute active stimulus & PSF off-thread with latest-wins coalescing
  useEffect(() => {
    const runSeq = ++latestRunSeqRef.current;
    const targetPreviewKey = activePreviewKey;
    const targetOpticalFp = computeOpticalFingerprint(config);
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

    const canUseGpuNow = Boolean(
      gpuEngineRef.current && WEBGPU_SUPPORTED_ALGORITHMS.has(algorithmId)
    );
    const timer = window.setTimeout(async () => {
      const worker = workerRef.current;
      const frame = getActiveStimulusRgba();
      if (!worker || !frame) return;
      try {
        let res: SingleProcessResponse | null = null;
        const gpuEngine = gpuEngineRef.current ?? (await getSharedWebGpuOpticalEngine());
        if (gpuEngine && !gpuEngineRef.current) {
          gpuEngineRef.current = gpuEngine;
        }
        let gpuFallbackReason: string | undefined;
        if (gpuEngine && WEBGPU_SUPPORTED_ALGORITHMS.has(algorithmId)) {
          res = await gpuEngine.processSingle({
            rgba: frame.rgba,
            width: frame.width,
            height: frame.height,
            renderScale: frame.renderScale,
            maxDisplayRadiance: effectiveMaxDisplayRadiance,
            config,
            algorithmId,
            params: algoParams,
            simulateOtherEye,
            detail: previewDetail,
          });
          if (!res && gpuEngine.lastFallbackReason) {
            gpuFallbackReason = gpuEngine.lastFallbackReason;
          }
        }
        if (!res) {
          if (runSeq !== latestRunSeqRef.current) return;
          res = await worker.processSingle({
            rgba: frame.rgba,
            width: frame.width,
            height: frame.height,
            renderScale: frame.renderScale,
            maxDisplayRadiance: effectiveMaxDisplayRadiance,
            config,
            algorithmId,
            params: algoParams,
            simulateOtherEye,
            detail: previewDetail,
          });
          if (gpuFallbackReason) {
            res = { ...res, computeFallbackReason: gpuFallbackReason };
          }
        }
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
    }, canUseGpuNow ? 16 : 50);

    return () => window.clearTimeout(timer);
  }, [
    config,
    algorithmId,
    algoParams,
    simulateOtherEye,
    effectiveMaxDisplayRadiance,
    activePreviewKey,
    getActiveStimulusRgba,
    previewDetail,
  ]);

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
          maxDisplayRadiance: effectiveMaxDisplayRadiance,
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
          maxDisplayRadiance: effectiveMaxDisplayRadiance,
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
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
    setConfig(DEFAULT_OPTICAL_CONFIG);
    setAlgorithmId('clearsight-legibility');
    setAlgoParams(DEFAULT_ALGORITHM_PARAMS);
    setCalibrationMeta(undefined);
  };

  const handleNavigate = (route: PrimaryRoute, nextLabTab?: LabSubTab) => {
    setActiveRoute(route);
    if (nextLabTab) setLabTab(nextLabTab);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  const previewStale = result !== null && (isComputing || resultKey !== activePreviewKey);

  return (
    <div className="celestia-app">
      <a className="skip-link" href="#main">
        skip to content
      </a>

      {/* Atmospheric Celestia v4.0 Background Washes (compositor-safe radial gradients) */}
      <div className="pastel-bg" aria-hidden="true" />
      <div className="liquid-orb orb-pink" aria-hidden="true" />
      <div className="liquid-orb orb-lav" aria-hidden="true" />
      <div className="liquid-orb orb-gold" aria-hidden="true" />

      {/* Hidden offscreen source stimulus canvas shared cleanly across Home, Lab & Diagnostics */}
      <canvas
        ref={sourceCanvasRef}
        width={Math.round(BASE_CANVAS_W * previewRenderScale)}
        height={Math.round(BASE_CANVAS_H * previewRenderScale)}
        style={{ display: 'none' }}
      />

      <CelestiaNav
        activeRoute={activeRoute}
        onNavigate={(r) => handleNavigate(r)}
        appearance={appearance}
        onUpdateAppearance={handleUpdateAppearance}
        calibrationStatus={calibrationStatus}
      />

      <main id="main" tabIndex={-1} className="celestia-main">
        {workerError && (
          <div className="global-notice-wrap">
            <div className="callout-warn">
              <AlertTriangle size={16} aria-hidden="true" />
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
          </div>
        )}

        {hdrFallbackNotice && (
          <div className="global-notice-wrap">
            <div className="callout-warn" role="status">
              <AlertTriangle size={16} aria-hidden="true" />
              <span>
                <strong>HDR fallback:</strong> {hdrFallbackNotice}
              </span>
              <button
                type="button"
                className="btn-ghost btn-xs"
                onClick={() => setHdrFallbackNotice(null)}
              >
                Dismiss
              </button>
            </div>
          </div>
        )}

        {/* ROUTE 1: CONSUMER EXPERIENCE HOME */}
        {activeRoute === 'home' && (
          <ExperienceHome
            config={config}
            onChangeConfig={setConfig}
            algorithmId={algorithmId}
            onChangeAlgorithm={setAlgorithmId}
            algoParams={algoParams}
            onChangeAlgoParams={setAlgoParams}
            stimulusId={stimulusId}
            onChangeStimulus={setStimulusId}
            customText={customText}
            onChangeCustomText={setCustomText}
            sourceCanvasRef={sourceCanvasRef}
            renderScale={previewRenderScale}
            hdrCaps={hdrCaps}
            hdrEnabled={hdrEnabled}
            onToggleHdr={setHdrEnabled}
            hdrHeadroomCap={hdrHeadroomCap}
            onChangeHdrHeadroomCap={handleChangeHdrHeadroomCap}
            effectiveHdrState={effectiveHdrState}
            onDetectScreenHeadroom={handleDetectScreenHeadroom}
            onHdrPresentationFallback={handleHdrPresentationFallback}
            result={result}
            psf={psf}
            isComputing={isComputing}
            previewStale={previewStale}
            calibrationStatus={calibrationStatus}
            workerClient={workerClient}
            highContrast={appearance.highContrast}
            onToggleHighContrast={() =>
              handleUpdateAppearance({ highContrast: !appearance.highContrast })
            }
            onNavigate={handleNavigate}
          />
        )}

        {/* ROUTE 2: GUIDED SCREEN & EYE CALIBRATION (TUNE) */}
        {activeRoute === 'tune' && (
          <div className="route-container">
            <header className="route-header">
              <div>
                <p className="eyebrow">✦ Screen &amp; Eye Tuning</p>
                <h1 className="route-title">
                  calibrate <em>your display &amp; filter.</em>
                </h1>
              </div>
              <p className="route-subtitle">
                Match a physical card for exact 1:1 angular pixel density, then preview candidate
                residual defocus tiles with your active optical filter.
              </p>
            </header>

            <CalibrationWorkspace
              config={config}
              onChangeConfig={setConfig}
              algorithmId={algorithmId}
              onChangeAlgorithm={setAlgorithmId}
              algoParams={algoParams}
              calibrationMeta={calibrationMeta}
              calibrationStatus={calibrationStatus}
              onSaveCalibrationMeta={setCalibrationMeta}
              effectiveHdrState={effectiveHdrState}
              workerClient={workerClient}
            />
          </div>
        )}

        {/* ROUTE 3: UNCORRECTED HUMAN READABILITY LAB (READ TEST) */}
        {activeRoute === 'read' && (
          <div className="route-container">
            <header className="route-header">
              <div>
                <p className="eyebrow">✦ Human Evaluation</p>
                <h1 className="route-title">
                  uncorrected <em>readability lab.</em>
                </h1>
              </div>
              <p className="route-subtitle">
                Simulated retinal metrics do not prove easier reading. Test blinded Landolt C letter
                recognition and timed 60-character sentences directly without glasses.
              </p>
            </header>

            <ReadabilityWorkspace
              config={config}
              psf={psf}
              psfFingerprint={psfOpticalFingerprint}
              algoParams={algoParams}
              calibrationStatus={calibrationStatus}
              effectiveHdrState={effectiveHdrState}
              onOpenCalibration={() => handleNavigate('tune')}
              workerClient={workerClient}
            />
          </div>
        )}

        {/* ROUTE 4: COMPLETE OPTICAL LAB (ALL SCIENTIFIC WORKSPACES & CONTROLS PRESERVED) */}
        {activeRoute === 'lab' && (
          <div className="lab-container">
            <div className="lab-top-shell silk-glass">
              <div className="lab-top-left">
                <div>
                  <p className="eyebrow" style={{ marginBottom: 4 }}>
                    ✦ Scientific Workbench
                  </p>
                  <h1 className="lab-heading">
                    ClearSight <em>Optical Lab</em>
                  </h1>
                </div>

                <div
                  className="lab-subtabs"
                  role="tablist"
                  aria-label="Optical Lab sections"
                  onKeyDown={(e) => {
                    const order: LabSubTab[] = ['compare', 'diagnostics', 'science'];
                    const idx = order.indexOf(labTab);
                    let nextIdx = idx;
                    if (e.key === 'ArrowRight') nextIdx = (idx + 1) % order.length;
                    else if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + order.length) % order.length;
                    else if (e.key === 'Home') nextIdx = 0;
                    else if (e.key === 'End') nextIdx = order.length - 1;
                    else return;
                    e.preventDefault();
                    setLabTab(order[nextIdx]);
                    const target = e.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]')[nextIdx];
                    target?.focus();
                  }}
                >
                  <button
                    type="button"
                    role="tab"
                    id="lab-tab-compare"
                    aria-selected={labTab === 'compare'}
                    aria-controls="lab-panel-active"
                    tabIndex={labTab === 'compare' ? 0 : -1}
                    className={`lab-subtab ${labTab === 'compare' ? 'active' : ''}`}
                    onClick={() => setLabTab('compare')}
                  >
                    <Eye size={15} aria-hidden="true" /> Compare &amp; WebGL2
                  </button>
                  <button
                    type="button"
                    role="tab"
                    id="lab-tab-diagnostics"
                    aria-selected={labTab === 'diagnostics'}
                    aria-controls="lab-panel-active"
                    tabIndex={labTab === 'diagnostics' ? 0 : -1}
                    className={`lab-subtab ${labTab === 'diagnostics' ? 'active' : ''}`}
                    onClick={() => setLabTab('diagnostics')}
                  >
                    <Activity size={15} aria-hidden="true" /> PSF, MTF &amp; Benchmarks
                  </button>
                  <button
                    type="button"
                    role="tab"
                    id="lab-tab-science"
                    aria-selected={labTab === 'science'}
                    aria-controls="lab-panel-active"
                    tabIndex={labTab === 'science' ? 0 : -1}
                    className={`lab-subtab ${labTab === 'science' ? 'active' : ''}`}
                    onClick={() => setLabTab('science')}
                  >
                    <BookOpen size={15} aria-hidden="true" /> Science, Limits &amp; Android
                  </button>
                </div>
              </div>

              <div className="lab-top-right">
                <button
                  type="button"
                  className="btn-secondary btn-sm mobile-sidebar-toggle"
                  aria-expanded={mobileSidebarOpen}
                  onClick={() => setMobileSidebarOpen((v) => !v)}
                >
                  <SlidersHorizontal size={14} aria-hidden="true" />
                  <span>{mobileSidebarOpen ? 'Hide Parameters' : 'Optical Parameters'}</span>
                </button>

                <span className="privacy-pill" title="All prescriptions, images, and test scores stay locally in your browser">
                  <Lock size={12} aria-hidden="true" /> 100% Local
                </span>

                <div className="segmented" role="group" aria-label="Optical sidebar detail level">
                  <button
                    type="button"
                    className={uiMode === 'guided' ? 'active' : ''}
                    onClick={() => setUiMode('guided')}
                  >
                    <Compass size={14} aria-hidden="true" /> Guided
                  </button>
                  <button
                    type="button"
                    className={uiMode === 'scientific' ? 'active' : ''}
                    onClick={() => setUiMode('scientific')}
                  >
                    <FlaskConical size={14} aria-hidden="true" /> Scientific
                  </button>
                </div>
              </div>
            </div>

            <div className="app-body">
              <div className={`sidebar-wrap ${mobileSidebarOpen ? 'is-open' : ''}`}>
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
              </div>

              <div
                id="lab-panel-active"
                role="tabpanel"
                aria-labelledby={`lab-tab-${labTab}`}
                className="main-content"
              >
                {labTab === 'compare' && (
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
                    renderScale={previewRenderScale}
                    hdrCaps={hdrCaps}
                    hdrEnabled={hdrEnabled}
                    onToggleHdr={setHdrEnabled}
                    hdrHeadroomCap={hdrHeadroomCap}
                    onChangeHdrHeadroomCap={handleChangeHdrHeadroomCap}
                    hdrSimulateOnSdr={hdrSimulateOnSdr}
                    onToggleHdrSimulateOnSdr={setHdrSimulateOnSdr}
                    effectiveHdrState={effectiveHdrState}
                    onDetectScreenHeadroom={handleDetectScreenHeadroom}
                    onHdrPresentationFallback={handleHdrPresentationFallback}
                    result={result}
                    psf={psf}
                    isComputing={isComputing}
                    previewStale={previewStale}
                    calibrationStatus={calibrationStatus}
                    onOpenCalibration={() => handleNavigate('tune')}
                    simulateOtherEye={simulateOtherEye}
                    onToggleOtherEye={setSimulateOtherEye}
                  />
                )}

                {labTab === 'diagnostics' && (
                  <DiagnosticsWorkspace
                    config={config}
                    psf={psf}
                    algorithmId={algorithmId}
                    algoParams={algoParams}
                    effectiveHdrState={effectiveHdrState}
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

                {labTab === 'science' && <ScienceWorkspace />}
              </div>
            </div>
          </div>
        )}
      </main>

      <footer className="site-footer">
        <div className="footer-row">
          <span className="footer-brand">
            <span className="brand-star" aria-hidden="true">
              ✦
            </span>
            <span>celestia clearsight.</span>
          </span>
          <span className="footer-meta">
            Experimental vision accessibility aid · 100% local processing · Not a medical device or
            replacement for prescribed eyewear.
          </span>
          <button
            type="button"
            className="back-top"
            onClick={() =>
              window.scrollTo({ top: 0, behavior: appearance.motionPaused ? 'auto' : 'smooth' })
            }
          >
            back to top ↑
          </button>
        </div>
      </footer>
    </div>
  );
};

export default App;
