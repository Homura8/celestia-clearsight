import { AlgorithmId, AlgorithmParams } from '../algorithms';
import { OpticalConfig, PsfResult } from '../optics';
import type {
  BenchmarkAllResponse,
  CalibrationSweepPatchResult,
  CalibrationSweepResponse,
  FilterStimulusResponse,
  SensitivityResponse,
  SimulateRetinalResponse,
  SingleProcessResponse,
  WorkerRequest,
  WorkerResponse,
} from './computeWorker';

type PendingEntry = {
  kind: WorkerRequest['type'];
  resolve: (value: WorkerResponse) => void;
  reject: (err: Error) => void;
  onProgress?: (value: WorkerResponse) => void;
};

type QueuedSingle = {
  args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    renderScale?: number;
    maxDisplayRadiance?: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
    detail?: 'full' | 'reading';
  };
  resolve: (value: SingleProcessResponse) => void;
  reject: (err: Error) => void;
};

type QueuedSimulateRetinal = {
  args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    psf: PsfResult;
  };
  resolve: (value: SimulateRetinalResponse) => void;
  reject: (err: Error) => void;
};

export class SupersededRequestError extends Error {
  constructor() {
    super('Superseded by newer optical configuration');
    this.name = 'SupersededRequestError';
  }
}

/**
 * Multi-worker latest-wins promise client for ClearSight's optical compute pipeline.
 *
 * Isolates interactive previews, heavy analysis/calibration sweeps, and frozen readability trials:
 * - `previewWorker` handles `process-single` with strict single-slot latest-wins coalescing.
 * - `analysisWorker` handles heavy `benchmark-all`, `sensitivity-sweep`, and `calibration-sweep`
 *   jobs; starting a new analysis job or calling `cancelAnalysisJobs()` immediately terminates
 *   obsolete work and respawns a clean worker.
 * - `trialWorker` (lazily spawned) handles off-main-thread `filter-stimulus` for frozen Landolt C
 *   and MNREAD trials so mobile responsiveness stays fluid AND mid-trial sidebar edits never cancel
 *   an active frozen trial.
 */
export class ComputeWorkerClient {
  private previewWorker!: Worker;
  private analysisWorker!: Worker;
  private trialWorker: Worker | null = null;
  private nextId = 1;
  private previewPending = new Map<number, PendingEntry>();
  private analysisPending = new Map<number, PendingEntry>();
  private trialPending = new Map<number, PendingEntry>();
  private singleInFlightId: number | null = null;
  private latestQueuedSingle: QueuedSingle | null = null;
  private simulateRetinalInFlightId: number | null = null;
  private latestQueuedSimulateRetinal: QueuedSimulateRetinal | null = null;
  private disposed = false;

  constructor() {
    this.spawnPreviewWorker();
    this.spawnAnalysisWorker();
  }

  private spawnPreviewWorker(): void {
    this.previewWorker = new Worker(new URL('./computeWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.previewWorker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.previewPending.get(msg.requestId);
      if (this.singleInFlightId === msg.requestId) {
        this.singleInFlightId = null;
      }
      if (this.simulateRetinalInFlightId === msg.requestId) {
        this.simulateRetinalInFlightId = null;
      }
      if (entry) {
        this.previewPending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      }
      this.flushLatestSingle();
      this.flushLatestSimulateRetinal();
    };
    this.previewWorker.onerror = (ev) => {
      const err = new Error(ev.message || 'Preview compute worker crashed unexpectedly');
      for (const entry of this.previewPending.values()) entry.reject(err);
      this.previewPending.clear();
      this.singleInFlightId = null;
      this.simulateRetinalInFlightId = null;
      if (this.latestQueuedSingle) {
        this.latestQueuedSingle.reject(err);
        this.latestQueuedSingle = null;
      }
      if (this.latestQueuedSimulateRetinal) {
        this.latestQueuedSimulateRetinal.reject(err);
        this.latestQueuedSimulateRetinal = null;
      }
      if (!this.disposed) {
        try {
          this.previewWorker.terminate();
        } catch {
          // ignore
        }
        this.spawnPreviewWorker();
      }
    };
  }

  private spawnAnalysisWorker(): void {
    this.analysisWorker = new Worker(new URL('./computeWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.analysisWorker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.analysisPending.get(msg.requestId);
      if (!entry) return;
      if (msg.type === 'calibration-sweep-patch') {
        entry.onProgress?.(msg);
        return;
      }
      this.analysisPending.delete(msg.requestId);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };
    this.analysisWorker.onerror = (ev) => {
      const err = new Error(ev.message || 'Analysis compute worker crashed unexpectedly');
      for (const entry of this.analysisPending.values()) entry.reject(err);
      this.analysisPending.clear();
      if (!this.disposed) {
        try {
          this.analysisWorker.terminate();
        } catch {
          // ignore
        }
        this.spawnAnalysisWorker();
      }
    };
  }

  private ensureTrialWorker(): Worker {
    if (this.trialWorker) return this.trialWorker;
    const worker = new Worker(new URL('./computeWorker.ts', import.meta.url), {
      type: 'module',
    });
    worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.trialPending.get(msg.requestId);
      if (entry) {
        this.trialPending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      }
    };
    worker.onerror = (ev) => {
      const err = new Error(ev.message || 'Readability trial worker crashed unexpectedly');
      for (const entry of this.trialPending.values()) entry.reject(err);
      this.trialPending.clear();
      try {
        worker.terminate();
      } catch {
        // ignore
      }
      this.trialWorker = null;
    };
    this.trialWorker = worker;
    return worker;
  }

  /**
   * Immediately abort any in-flight benchmark, sensitivity, or calibration sweep job
   * on the analysis worker and respawn a fresh worker so obsolete jobs never accumulate.
   */
  public cancelAnalysisJobs(): void {
    if (this.disposed || this.analysisPending.size === 0) return;
    const err = new SupersededRequestError();
    for (const entry of this.analysisPending.values()) entry.reject(err);
    this.analysisPending.clear();
    try {
      this.analysisWorker.terminate();
    } catch {
      // ignore
    }
    this.spawnAnalysisWorker();
  }

  private flushLatestSingle(): void {
    if (this.disposed || this.singleInFlightId !== null || !this.latestQueuedSingle) return;
    const next = this.latestQueuedSingle;
    this.latestQueuedSingle = null;

    const requestId = this.nextId++;
    this.singleInFlightId = requestId;
    this.previewPending.set(requestId, {
      kind: 'process-single',
      resolve: next.resolve as (v: WorkerResponse) => void,
      reject: next.reject,
    });
    this.previewWorker.postMessage({
      type: 'process-single',
      requestId,
      ...next.args,
    });
  }

  private sendAnalysisLatestWins<T extends WorkerResponse>(
    payload: Omit<WorkerRequest, 'requestId'>,
    onProgress?: (value: WorkerResponse) => void
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    this.cancelAnalysisJobs();
    const requestId = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.analysisPending.set(requestId, {
        kind: payload.type,
        resolve: resolve as (v: WorkerResponse) => void,
        reject,
        onProgress,
      });
      this.analysisWorker.postMessage({ ...payload, requestId });
    });
  }

  public processSingle(args: QueuedSingle['args']): Promise<SingleProcessResponse> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    if (this.latestQueuedSingle) {
      this.latestQueuedSingle.reject(new SupersededRequestError());
      this.latestQueuedSingle = null;
    }
    return new Promise<SingleProcessResponse>((resolve, reject) => {
      this.latestQueuedSingle = { args, resolve, reject };
      this.flushLatestSingle();
    });
  }

  public benchmarkAll(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    maxDisplayRadiance?: number;
    config: OpticalConfig;
    params: AlgorithmParams;
  }): Promise<BenchmarkAllResponse> {
    return this.sendAnalysisLatestWins<BenchmarkAllResponse>({
      type: 'benchmark-all',
      ...args,
    });
  }

  public sensitivitySweep(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    maxDisplayRadiance?: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    axis: 'defocusD' | 'distanceCm' | 'pupilMm';
  }): Promise<SensitivityResponse> {
    return this.sendAnalysisLatestWins<SensitivityResponse>({
      type: 'sensitivity-sweep',
      ...args,
    });
  }

  public calibrationSweep(
    args: {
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
    },
    onPatch?: (index: number, patch: CalibrationSweepPatchResult) => void
  ): Promise<CalibrationSweepResponse> {
    return this.sendAnalysisLatestWins<CalibrationSweepResponse>(
      {
        type: 'calibration-sweep',
        ...args,
      },
      onPatch
        ? (msg) => {
            if (msg.type === 'calibration-sweep-patch') {
              onPatch(msg.index, msg.patch);
            }
          }
        : undefined
    );
  }

  /**
   * Immediately abort any in-flight readability trial computation on the dedicated
   * trial worker so cancelled or superseded trials never leave obsolete work queued.
   */
  public cancelTrialJobs(): void {
    if (this.trialPending.size > 0) {
      const err = new SupersededRequestError();
      for (const entry of this.trialPending.values()) entry.reject(err);
      this.trialPending.clear();
    }
    if (this.trialWorker) {
      try {
        this.trialWorker.terminate();
      } catch {
        // ignore
      }
      this.trialWorker = null;
    }
  }

  public filterStimulus(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    config: OpticalConfig;
    psf: PsfResult;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
  }): Promise<FilterStimulusResponse> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    if (this.trialPending.size > 0) {
      this.cancelTrialJobs();
    }
    const worker = this.ensureTrialWorker();
    const requestId = this.nextId++;
    return new Promise<FilterStimulusResponse>((resolve, reject) => {
      this.trialPending.set(requestId, {
        kind: 'filter-stimulus',
        resolve: resolve as (v: WorkerResponse) => void,
        reject,
      });
      worker.postMessage({ type: 'filter-stimulus', requestId, ...args });
    });
  }

  private flushLatestSimulateRetinal(): void {
    if (
      this.disposed ||
      this.simulateRetinalInFlightId !== null ||
      !this.latestQueuedSimulateRetinal
    ) {
      return;
    }
    const next = this.latestQueuedSimulateRetinal;
    this.latestQueuedSimulateRetinal = null;

    const requestId = this.nextId++;
    this.simulateRetinalInFlightId = requestId;
    this.previewPending.set(requestId, {
      kind: 'simulate-retinal',
      resolve: next.resolve as (v: WorkerResponse) => void,
      reject: next.reject,
    });
    this.previewWorker.postMessage({
      type: 'simulate-retinal',
      requestId,
      ...next.args,
    });
  }

  /**
   * Invalidate any queued or in-flight typographic baseline retinal simulation so switching
   * back to optical compensation or Direct View never lets stale pixels overwrite the curtain.
   */
  public cancelSimulateRetinal(): void {
    const err = new SupersededRequestError();
    if (this.latestQueuedSimulateRetinal) {
      this.latestQueuedSimulateRetinal.reject(err);
      this.latestQueuedSimulateRetinal = null;
    }
    if (this.simulateRetinalInFlightId !== null) {
      const entry = this.previewPending.get(this.simulateRetinalInFlightId);
      if (entry) {
        this.previewPending.delete(this.simulateRetinalInFlightId);
        entry.reject(err);
      }
    }
  }

  public simulateRetinal(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    psf: PsfResult;
  }): Promise<SimulateRetinalResponse> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    if (this.latestQueuedSimulateRetinal) {
      this.latestQueuedSimulateRetinal.reject(new SupersededRequestError());
      this.latestQueuedSimulateRetinal = null;
    }
    return new Promise<SimulateRetinalResponse>((resolve, reject) => {
      this.latestQueuedSimulateRetinal = { args, resolve, reject };
      this.flushLatestSimulateRetinal();
    });
  }

  public dispose(): void {
    this.disposed = true;
    const err = new SupersededRequestError();
    for (const entry of this.previewPending.values()) entry.reject(err);
    this.previewPending.clear();
    for (const entry of this.analysisPending.values()) entry.reject(err);
    this.analysisPending.clear();
    for (const entry of this.trialPending.values()) entry.reject(err);
    this.trialPending.clear();
    if (this.latestQueuedSingle) {
      this.latestQueuedSingle.reject(err);
      this.latestQueuedSingle = null;
    }
    if (this.latestQueuedSimulateRetinal) {
      this.latestQueuedSimulateRetinal.reject(err);
      this.latestQueuedSimulateRetinal = null;
    }
    this.singleInFlightId = null;
    this.simulateRetinalInFlightId = null;
    try {
      this.previewWorker.terminate();
    } catch {
      // ignore
    }
    try {
      this.analysisWorker.terminate();
    } catch {
      // ignore
    }
    if (this.trialWorker) {
      try {
        this.trialWorker.terminate();
      } catch {
        // ignore
      }
      this.trialWorker = null;
    }
  }
}
