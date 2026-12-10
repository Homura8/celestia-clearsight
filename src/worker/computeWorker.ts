/// <reference lib="webworker" />
import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  legibilityContextEnsemble,
  PrecompensationContext,
  runAlgorithm,
  simulateRetinalImage,
} from '../algorithms';
import {
  evaluateCanonicalRetinalMetrics,
  evaluateReadingRetinalMetrics,
  evaluateRetinalMetrics,
  type PreviewDetail,
  RetinalQualityMetrics,
  runMismatchSensitivitySweep,
  SensitivityPoint,
} from '../metrics/metrics';
import {
  buildCalibrationPatchModel,
  computeLinearHdrStats,
  generatePsf,
  linearRgbToFloat32Rgba,
  linearRgbToRgba,
  OpticalConfig,
  OpticalModelReliability,
  PsfResult,
  rgbaToLinearRgb,
} from '../optics';

export type WorkerRequest =
  | {
      type: 'process-single';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      /** HiDPI backing scale factor relative to CSS pixels (1 = standard CSS px, 2 = 2× Retina). */
      renderScale?: number;
      /** Physical display max linear radiance relative to SDR white (1.0 = SDR, >1.0 = HDR headroom). */
      maxDisplayRadiance?: number;
      config: OpticalConfig;
      algorithmId: AlgorithmId;
      params: AlgorithmParams;
      simulateOtherEye: boolean;
      /** 'reading' skips the Lab-only fidelity metrics (default 'full'). */
      detail?: PreviewDetail;
    }
  | {
      type: 'benchmark-all';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      maxDisplayRadiance?: number;
      config: OpticalConfig;
      params: AlgorithmParams;
    }
  | {
      type: 'sensitivity-sweep';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      maxDisplayRadiance?: number;
      config: OpticalConfig;
      algorithmId: AlgorithmId;
      params: AlgorithmParams;
      axis: 'defocusD' | 'distanceCm' | 'pupilMm';
    }
  | {
      type: 'calibration-sweep';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      config: OpticalConfig;
      algorithmId: AlgorithmId;
      params: AlgorithmParams;
      candidateDiopters: number[];
      residualSign: 1 | -1;
      activeTestCyl: number;
      activeAxis: number;
    }
  | {
      type: 'filter-stimulus';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      config: OpticalConfig;
      psf: PsfResult;
      algorithmId: AlgorithmId;
      params: AlgorithmParams;
    }
  | {
      type: 'simulate-retinal';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      psf: PsfResult;
    };

export interface SingleProcessResponse {
  type: 'single-result';
  requestId: number;
  /** 'reading' when the fidelity metrics were skipped (NaN); consumers that show them need 'full'. */
  metricsDetail?: PreviewDetail;
  /** Optional per-stage wall-clock breakdown (WebGPU path) for profiling. */
  stageTimingsMs?: Record<string, number>;
  /** Backing pixel dimensions of the returned RGBA buffers. */
  width: number;
  height: number;
  /** Backing pixel scale factor relative to CSS pixels. */
  renderScale: number;
  /** Physical maximum linear display radiance used for optimization & retinal simulation (>= 1.0). */
  maxDisplayRadiance: number;
  /** Actual peak linear radiance in `displayed` relative to SDR diffuse white (1.0). */
  peakRadiance: number;
  /** Fraction of displayed pixels utilizing HDR headroom above 1.0 SDR white. */
  hdrPixelFraction: number;
  /** Canonical CSS-grid PSF at `config.displayPpi` (for ReadabilityWorkspace, Sidebar, Diagnostics). */
  psf: PsfResult;
  /** HiDPI preview PSF at `config.displayPpi * renderScale` (matches returned RGBA buffers). */
  previewPsf: PsfResult;
  displayedRgba: Uint8ClampedArray;
  /** Unclamped linear float32 RGBA in [0, maxDisplayRadiance] when HDR > 1.0 is active. */
  displayedLinearRgba: Float32Array | null;
  unmodifiedRetinalRgba: Uint8ClampedArray;
  compensatedRetinalRgba: Uint8ClampedArray;
  /** Unclamped linear float32 RGBA of the simulated compensated retinal image when HDR > 1.0 is active. */
  compensatedRetinalLinearRgba?: Float32Array | null;
  otherEyeRetinalRgba: Uint8ClampedArray | null;
  unmodifiedMetrics: RetinalQualityMetrics;
  compensatedMetrics: RetinalQualityMetrics;
  preClipMin: number;
  preClipMax: number;
  iterationsUsed: number;
  objectiveInitial?: number;
  objectiveSolverFinal?: number;
  objectiveFinal?: number;
  primalResidual?: number;
  dualResidual?: number;
  converged?: boolean;
  /** Execution backend that produced this frame ('webgpu' GPU compute vs 'cpu-worker'). */
  computeBackend?: 'webgpu' | 'cpu-worker';
  /** Optional diagnostic note when WebGPU fell back to CPU worker (e.g., FFT > 1024 or device lost). */
  computeFallbackReason?: string;
}

export interface BenchmarkRow {
  algorithmId: AlgorithmId;
  name: string;
  shortName: string;
  category: string;
  personalized: boolean;
  metrics: RetinalQualityMetrics;
  preClipMin: number;
  preClipMax: number;
  displayedThumbRgba: Uint8ClampedArray;
  retinalThumbRgba: Uint8ClampedArray;
  thumbWidth: number;
  thumbHeight: number;
}

export interface BenchmarkAllResponse {
  type: 'benchmark-result';
  requestId: number;
  rows: BenchmarkRow[];
  psfReliability: OpticalModelReliability;
  capturedEnergyFraction: number;
  nyquistSafe: boolean;
  reliabilityNotes: string[];
}

export interface SensitivityResponse {
  type: 'sensitivity-result';
  requestId: number;
  axis: 'defocusD' | 'distanceCm' | 'pupilMm';
  points: SensitivityPoint[];
}

export interface CalibrationSweepPatchResult {
  magD: number;
  rgba: Uint8ClampedArray;
  reliability: OpticalModelReliability;
  capturedPct: number;
  nyquistSafe: boolean;
}

export interface CalibrationSweepPatchEvent {
  type: 'calibration-sweep-patch';
  requestId: number;
  index: number;
  patch: CalibrationSweepPatchResult;
}

export interface CalibrationSweepResponse {
  type: 'calibration-sweep-result';
  requestId: number;
  patches: CalibrationSweepPatchResult[];
}

export interface FilterStimulusResponse {
  type: 'filter-stimulus-result';
  requestId: number;
  rgba: Uint8ClampedArray;
}

export interface SimulateRetinalResponse {
  type: 'simulate-retinal-result';
  requestId: number;
  rgba: Uint8ClampedArray;
}

export type WorkerResponse =
  | SingleProcessResponse
  | BenchmarkAllResponse
  | SensitivityResponse
  | CalibrationSweepPatchEvent
  | CalibrationSweepResponse
  | FilterStimulusResponse
  | SimulateRetinalResponse
  | { type: 'error'; requestId: number; message: string };

/**
 * Small LRU cache of generated PSFs keyed by the full optical configuration, kernel cap and defocus
 * offset. Configuration changes are rare compared with image/frame changes, so caching removes
 * polychromatic wave-optics PSF generation (3 wavelengths x pupil FFT) from the per-frame cost and
 * makes the robust ±0.25 D design ensemble free after the first frame.
 */
const PSF_CACHE_LIMIT = 24;
const psfCache = new Map<string, PsfResult>();

function cachedPsf(
  config: OpticalConfig,
  maxKernelSize: number,
  defocusOffsetD = 0,
  eyeOverride?: OpticalConfig['eye']
): PsfResult {
  const key = JSON.stringify([config, maxKernelSize, defocusOffsetD, eyeOverride ?? null]);
  const hit = psfCache.get(key);
  if (hit) {
    psfCache.delete(key);
    psfCache.set(key, hit);
    return hit;
  }
  const psf = generatePsf(config, { maxKernelSize, defocusOffsetD, eyeOverride });
  psfCache.set(key, psf);
  while (psfCache.size > PSF_CACHE_LIMIT) {
    const oldest = psfCache.keys().next().value;
    if (oldest === undefined) break;
    psfCache.delete(oldest);
  }
  return psf;
}

/**
 * Build the PrecompensationContext for `algorithmId`, attaching the defocus-uncertainty design
 * ensemble ({M - 0.25 D, M, M + 0.25 D}) for 'clearsight-legibility'. The centre member is
 * exactly `psf` (which must have been generated from `config` at `maxKernelSize`).
 */
function buildContext(
  algorithmId: AlgorithmId,
  config: OpticalConfig,
  psf: PsfResult,
  maxKernelSize: number,
  extra: Omit<PrecompensationContext, 'psf' | 'luminanceCdM2' | 'psfEnsemble'> = {}
): PrecompensationContext {
  const ctx: PrecompensationContext = { psf, luminanceCdM2: config.displayLuminanceCdM2, ...extra };
  ctx.psfEnsemble = legibilityContextEnsemble(algorithmId, config, maxKernelSize, psf, cachedPsf);
  return ctx;
}

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'process-single') {
      const renderScale = Math.max(1, msg.renderScale ?? 1);
      const maxDisplayRadiance = Math.max(1.0, msg.maxDisplayRadiance ?? 1.0);
      const previewConfig: OpticalConfig =
        renderScale > 1
          ? { ...msg.config, displayPpi: msg.config.displayPpi * renderScale }
          : msg.config;
      const previewMaxKernel =
        renderScale > 1 ? Math.min(129, Math.round(65 * renderScale) | 1) : 65;

      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const previewPsf = cachedPsf(previewConfig, previewMaxKernel);
      const cssPsf = renderScale > 1 ? cachedPsf(msg.config, 65) : previewPsf;

      const algOut = runAlgorithm(
        msg.algorithmId,
        linearSrc,
        buildContext(msg.algorithmId, previewConfig, previewPsf, previewMaxKernel, {
          maxDisplayRadiance,
          pixelScale: renderScale,
        }),
        msg.params
      );

      // Identical optical degradation applied to both unmodified & compensated images
      const unmodRetinal = simulateRetinalImage(linearSrc, previewPsf, 1.0);
      const compRetinal =
        msg.algorithmId === 'unmodified'
          ? unmodRetinal
          : simulateRetinalImage(algOut.displayed, previewPsf, maxDisplayRadiance);

      const reading = msg.detail === 'reading';
      const unmodMetrics = reading
        ? evaluateReadingRetinalMetrics(unmodRetinal, renderScale, 0, 0)
        : evaluateCanonicalRetinalMetrics(
            linearSrc,
            unmodRetinal,
            previewPsf,
            cssPsf,
            renderScale,
            previewConfig.displayLuminanceCdM2,
            0,
            0
          );
      const compMetrics = reading
        ? evaluateReadingRetinalMetrics(compRetinal, renderScale, algOut.clippedFraction, algOut.computeTimeMs)
        : evaluateCanonicalRetinalMetrics(
            linearSrc,
            compRetinal,
            previewPsf,
            cssPsf,
            renderScale,
            previewConfig.displayLuminanceCdM2,
            algOut.clippedFraction,
            algOut.computeTimeMs
          );

      let otherEyeRetinalRgba: Uint8ClampedArray | null = null;
      if (msg.simulateOtherEye && previewConfig.otherEye) {
        const otherPsf = cachedPsf(previewConfig, previewMaxKernel, 0, previewConfig.otherEye);
        const otherRetinal = simulateRetinalImage(algOut.displayed, otherPsf, maxDisplayRadiance);
        otherEyeRetinalRgba = linearRgbToRgba(otherRetinal);
      }

      const hdrStats = computeLinearHdrStats(algOut.displayed);
      const displayedRgba = linearRgbToRgba(algOut.displayed);
      const displayedLinearRgba =
        maxDisplayRadiance > 1.001
          ? linearRgbToFloat32Rgba(algOut.displayed, maxDisplayRadiance)
          : null;
      const unmodifiedRetinalRgba = linearRgbToRgba(unmodRetinal);
      const compensatedRetinalRgba = linearRgbToRgba(compRetinal);
      const compensatedRetinalLinearRgba =
        maxDisplayRadiance > 1.001
          ? linearRgbToFloat32Rgba(compRetinal, maxDisplayRadiance)
          : null;

      const response: SingleProcessResponse = {
        type: 'single-result',
        requestId: msg.requestId,
        metricsDetail: reading ? 'reading' : 'full',
        width: msg.width,
        height: msg.height,
        renderScale,
        maxDisplayRadiance,
        peakRadiance: hdrStats.peakRadiance,
        hdrPixelFraction: hdrStats.hdrPixelFraction,
        psf: cssPsf,
        previewPsf,
        displayedRgba,
        displayedLinearRgba,
        unmodifiedRetinalRgba,
        compensatedRetinalRgba,
        compensatedRetinalLinearRgba,
        otherEyeRetinalRgba,
        unmodifiedMetrics: unmodMetrics,
        compensatedMetrics: compMetrics,
        preClipMin: algOut.preClipMin,
        preClipMax: algOut.preClipMax,
        iterationsUsed: algOut.iterationsUsed,
        objectiveInitial: algOut.objectiveInitial,
        objectiveSolverFinal: algOut.objectiveSolverFinal,
        objectiveFinal: algOut.objectiveFinal,
        primalResidual: algOut.primalResidual,
        dualResidual: algOut.dualResidual,
        converged: algOut.converged,
        computeBackend: 'cpu-worker',
      };
      const transferables: Transferable[] = [
        displayedRgba.buffer,
        unmodifiedRetinalRgba.buffer,
        compensatedRetinalRgba.buffer,
      ];
      if (displayedLinearRgba) transferables.push(displayedLinearRgba.buffer);
      if (compensatedRetinalLinearRgba) transferables.push(compensatedRetinalLinearRgba.buffer);
      if (otherEyeRetinalRgba) transferables.push(otherEyeRetinalRgba.buffer);
      self.postMessage(response, transferables);
    } else if (msg.type === 'benchmark-all') {
      const maxDisplayRadiance = Math.max(1.0, msg.maxDisplayRadiance ?? 1.0);
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const psf = cachedPsf(msg.config, 65);
      const rows: BenchmarkRow[] = [];

      for (const meta of ALGORITHM_CATALOG) {
        const out = runAlgorithm(
          meta.id,
          linearSrc,
          buildContext(meta.id, msg.config, psf, 65, { maxDisplayRadiance }),
          msg.params
        );
        const retinal = simulateRetinalImage(
          out.displayed,
          psf,
          meta.id === 'unmodified' ? 1.0 : maxDisplayRadiance
        );
        const metrics = evaluateRetinalMetrics(
          linearSrc,
          retinal,
          psf,
          msg.config.displayLuminanceCdM2,
          out.clippedFraction,
          out.computeTimeMs
        );
        rows.push({
          algorithmId: meta.id,
          name: meta.name,
          shortName: meta.shortName,
          category: meta.category,
          personalized: meta.personalized,
          metrics,
          preClipMin: out.preClipMin,
          preClipMax: out.preClipMax,
          displayedThumbRgba: linearRgbToRgba(out.displayed),
          retinalThumbRgba: linearRgbToRgba(retinal),
          thumbWidth: msg.width,
          thumbHeight: msg.height,
        });
      }

      const response: BenchmarkAllResponse = {
        type: 'benchmark-result',
        requestId: msg.requestId,
        rows,
        psfReliability: psf.modelReliability,
        capturedEnergyFraction: psf.capturedEnergyFraction,
        nyquistSafe: psf.nyquistSafe,
        reliabilityNotes: psf.reliabilityNotes,
      };
      self.postMessage(response);
    } else if (msg.type === 'sensitivity-sweep') {
      const maxDisplayRadiance = Math.max(1.0, msg.maxDisplayRadiance ?? 1.0);
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const psf = cachedPsf(msg.config, 45);
      const out = runAlgorithm(
        msg.algorithmId,
        linearSrc,
        buildContext(msg.algorithmId, msg.config, psf, 45, { maxDisplayRadiance }),
        msg.params
      );
      const points = runMismatchSensitivitySweep(
        linearSrc,
        out.displayed,
        msg.config,
        msg.axis,
        maxDisplayRadiance
      );
      const response: SensitivityResponse = {
        type: 'sensitivity-result',
        requestId: msg.requestId,
        axis: msg.axis,
        points,
      };
      self.postMessage(response);
    } else if (msg.type === 'calibration-sweep') {
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const patches: CalibrationSweepPatchResult[] = [];
      for (let idx = 0; idx < msg.candidateDiopters.length; idx++) {
        const magD = msg.candidateDiopters[idx];
        const targetResidualMD = magD === 0 ? 0 : msg.residualSign * magD;
        const { psf, config: patchConfig } = buildCalibrationPatchModel(
          msg.config,
          targetResidualMD,
          msg.activeTestCyl,
          msg.activeAxis,
          65
        );
        const res = runAlgorithm(
          msg.algorithmId,
          linearSrc,
          buildContext(msg.algorithmId, patchConfig, psf, 65),
          msg.params
        );
        const patch: CalibrationSweepPatchResult = {
          magD,
          rgba: linearRgbToRgba(res.displayed),
          reliability: psf.modelReliability,
          capturedPct: psf.capturedEnergyFraction * 100,
          nyquistSafe: psf.nyquistSafe,
        };
        patches.push(patch);
        const patchEvent: CalibrationSweepPatchEvent = {
          type: 'calibration-sweep-patch',
          requestId: msg.requestId,
          index: idx,
          patch,
        };
        self.postMessage(patchEvent);
      }
      const response: CalibrationSweepResponse = {
        type: 'calibration-sweep-result',
        requestId: msg.requestId,
        patches,
      };
      self.postMessage(response);
    } else if (msg.type === 'filter-stimulus') {
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const out = runAlgorithm(
        msg.algorithmId,
        linearSrc,
        // Frozen trial PSFs are generated with a 65 px cap (resolveMatchingPsf), so the ensemble matches it
        buildContext(msg.algorithmId, msg.config, msg.psf, 65),
        { ...msg.params, admmIterations: Math.min(10, msg.params.admmIterations) }
      );
      const response: FilterStimulusResponse = {
        type: 'filter-stimulus-result',
        requestId: msg.requestId,
        rgba: linearRgbToRgba(out.displayed),
      };
      self.postMessage(response);
    } else if (msg.type === 'simulate-retinal') {
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const retinal = simulateRetinalImage(linearSrc, msg.psf);
      const response: SimulateRetinalResponse = {
        type: 'simulate-retinal-result',
        requestId: msg.requestId,
        rgba: linearRgbToRgba(retinal),
      };
      self.postMessage(response);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      requestId: msg.requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
