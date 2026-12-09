/// <reference lib="webworker" />
import {
  ALGORITHM_CATALOG,
  AlgorithmId,
  AlgorithmParams,
  runAlgorithm,
  simulateRetinalImage,
} from '../algorithms';
import {
  evaluateRetinalMetrics,
  RetinalQualityMetrics,
  runMismatchSensitivitySweep,
  SensitivityPoint,
} from '../metrics/metrics';
import {
  buildCalibrationPatchModel,
  generatePsf,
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
      config: OpticalConfig;
      algorithmId: AlgorithmId;
      params: AlgorithmParams;
      simulateOtherEye: boolean;
    }
  | {
      type: 'benchmark-all';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
      config: OpticalConfig;
      params: AlgorithmParams;
    }
  | {
      type: 'sensitivity-sweep';
      requestId: number;
      rgba: Uint8ClampedArray;
      width: number;
      height: number;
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
  psf: PsfResult;
  displayedRgba: Uint8ClampedArray;
  unmodifiedRetinalRgba: Uint8ClampedArray;
  compensatedRetinalRgba: Uint8ClampedArray;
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

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'process-single') {
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const psf = generatePsf(msg.config, { maxKernelSize: 65 });

      const algOut = runAlgorithm(
        msg.algorithmId,
        linearSrc,
        { psf, luminanceCdM2: msg.config.displayLuminanceCdM2 },
        msg.params
      );

      // Identical optical degradation applied to both unmodified & compensated images
      const unmodRetinal = simulateRetinalImage(linearSrc, psf);
      const compRetinal =
        msg.algorithmId === 'unmodified'
          ? unmodRetinal
          : simulateRetinalImage(algOut.displayed, psf);

      const unmodMetrics = evaluateRetinalMetrics(
        linearSrc,
        unmodRetinal,
        psf,
        msg.config.displayLuminanceCdM2,
        0,
        0
      );
      const compMetrics = evaluateRetinalMetrics(
        linearSrc,
        compRetinal,
        psf,
        msg.config.displayLuminanceCdM2,
        algOut.clippedFraction,
        algOut.computeTimeMs
      );

      let otherEyeRetinalRgba: Uint8ClampedArray | null = null;
      if (msg.simulateOtherEye && msg.config.otherEye) {
        const otherPsf = generatePsf(msg.config, {
          maxKernelSize: 65,
          eyeOverride: msg.config.otherEye,
        });
        const otherRetinal = simulateRetinalImage(algOut.displayed, otherPsf);
        otherEyeRetinalRgba = linearRgbToRgba(otherRetinal);
      }

      const displayedRgba = linearRgbToRgba(algOut.displayed);
      const unmodifiedRetinalRgba = linearRgbToRgba(unmodRetinal);
      const compensatedRetinalRgba = linearRgbToRgba(compRetinal);

      const response: SingleProcessResponse = {
        type: 'single-result',
        requestId: msg.requestId,
        psf,
        displayedRgba,
        unmodifiedRetinalRgba,
        compensatedRetinalRgba,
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
      };
      self.postMessage(response);
    } else if (msg.type === 'benchmark-all') {
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const psf = generatePsf(msg.config, { maxKernelSize: 65 });
      const rows: BenchmarkRow[] = [];

      for (const meta of ALGORITHM_CATALOG) {
        const out = runAlgorithm(
          meta.id,
          linearSrc,
          { psf, luminanceCdM2: msg.config.displayLuminanceCdM2 },
          msg.params
        );
        const retinal = simulateRetinalImage(out.displayed, psf);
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
      const linearSrc = rgbaToLinearRgb(msg.rgba, msg.width, msg.height);
      const psf = generatePsf(msg.config, { maxKernelSize: 45 });
      const out = runAlgorithm(
        msg.algorithmId,
        linearSrc,
        { psf, luminanceCdM2: msg.config.displayLuminanceCdM2 },
        msg.params
      );
      const points = runMismatchSensitivitySweep(
        linearSrc,
        out.displayed,
        msg.config,
        msg.axis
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
        const { psf } = buildCalibrationPatchModel(
          msg.config,
          targetResidualMD,
          msg.activeTestCyl,
          msg.activeAxis,
          65
        );
        const res = runAlgorithm(
          msg.algorithmId,
          linearSrc,
          { psf, luminanceCdM2: msg.config.displayLuminanceCdM2 },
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
        { psf: msg.psf, luminanceCdM2: msg.config.displayLuminanceCdM2 },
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
