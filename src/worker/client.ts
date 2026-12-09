import { AlgorithmId, AlgorithmParams } from '../algorithms';
import { OpticalConfig } from '../optics';
import type {
  BenchmarkAllResponse,
  SensitivityResponse,
  SingleProcessResponse,
  WorkerRequest,
  WorkerResponse,
} from './computeWorker';

type PendingEntry = {
  kind: WorkerRequest['type'];
  resolve: (value: WorkerResponse) => void;
  reject: (err: Error) => void;
};

type QueuedSingle = {
  args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
  };
  resolve: (value: SingleProcessResponse) => void;
  reject: (err: Error) => void;
};

export class SupersededRequestError extends Error {
  constructor() {
    super('Superseded by newer optical configuration');
    this.name = 'SupersededRequestError';
  }
}

/**
 * Dual-worker latest-wins promise client for the ClearSight Optical Compute Worker.
 *
 * Isolates interactive single-frame previews from heavy multi-algorithm analysis:
 * - `previewWorker` handles `process-single` with strict single-slot latest-wins coalescing
 *   (at most 1 in-flight + 1 waiting slot; obsolete slider-drag frames are immediately dropped).
 * - `analysisWorker` handles heavy `benchmark-all` and `sensitivity-sweep` jobs; starting a
 *   new analysis job or calling `cancelAnalysisJobs()` immediately terminates any stale in-flight
 *   heavy job and respawns a clean worker so stale multi-second jobs never accumulate or block previews.
 * - Both workers automatically respawn on unexpected runtime errors so the UI recovers cleanly.
 */
export class ComputeWorkerClient {
  private previewWorker!: Worker;
  private analysisWorker!: Worker;
  private nextId = 1;
  private previewPending = new Map<number, PendingEntry>();
  private analysisPending = new Map<number, PendingEntry>();
  private singleInFlightId: number | null = null;
  private latestQueuedSingle: QueuedSingle | null = null;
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
      if (entry) {
        this.previewPending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      }
      this.flushLatestSingle();
    };
    this.previewWorker.onerror = (ev) => {
      const err = new Error(ev.message || 'Preview compute worker crashed unexpectedly');
      for (const entry of this.previewPending.values()) entry.reject(err);
      this.previewPending.clear();
      this.singleInFlightId = null;
      if (this.latestQueuedSingle) {
        this.latestQueuedSingle.reject(err);
        this.latestQueuedSingle = null;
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
      if (entry) {
        this.analysisPending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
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

  /**
   * Immediately abort any in-flight benchmark or sensitivity sweep job on the analysis worker
   * and respawn a fresh worker so obsolete multi-second jobs never accumulate.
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
    payload: Omit<WorkerRequest, 'requestId'>
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    // Cancel any obsolete in-flight analysis job before starting the new one
    this.cancelAnalysisJobs();
    const requestId = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.analysisPending.set(requestId, {
        kind: payload.type,
        resolve: resolve as (v: WorkerResponse) => void,
        reject,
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

  public dispose(): void {
    this.disposed = true;
    const err = new SupersededRequestError();
    for (const entry of this.previewPending.values()) entry.reject(err);
    this.previewPending.clear();
    for (const entry of this.analysisPending.values()) entry.reject(err);
    this.analysisPending.clear();
    if (this.latestQueuedSingle) {
      this.latestQueuedSingle.reject(err);
      this.latestQueuedSingle = null;
    }
    this.singleInFlightId = null;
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
  }
}
