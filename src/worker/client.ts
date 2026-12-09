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
 * Latest-wins promise client for the ClearSight Optical Compute Worker.
 *
 * Prevents obsolete slider-drag computations from piling up in the worker FIFO queue:
 * - At most ONE `process-single` request is in-flight at a time.
 * - Any newer `process-single` arriving while busy supersedes any previously queued waiting
 *   request (never accumulating stale backlog).
 * - Automatically respawns the worker on unexpected runtime error so the UI can recover cleanly.
 */
export class ComputeWorkerClient {
  private worker!: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingEntry>();
  private singleInFlightId: number | null = null;
  private latestQueuedSingle: QueuedSingle | null = null;
  private disposed = false;

  constructor() {
    this.spawnWorker();
  }

  private spawnWorker(): void {
    this.worker = new Worker(new URL('./computeWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.pending.get(msg.requestId);
      if (this.singleInFlightId === msg.requestId) {
        this.singleInFlightId = null;
      }
      if (entry) {
        this.pending.delete(msg.requestId);
        if (msg.type === 'error') {
          entry.reject(new Error(msg.message));
        } else {
          entry.resolve(msg);
        }
      }
      this.flushLatestSingle();
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || 'Compute worker crashed unexpectedly');
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
      this.singleInFlightId = null;
      if (this.latestQueuedSingle) {
        this.latestQueuedSingle.reject(err);
        this.latestQueuedSingle = null;
      }
      // Respawn cleanly so subsequent user actions recover automatically
      if (!this.disposed) {
        try {
          this.worker.terminate();
        } catch {
          // ignore
        }
        this.spawnWorker();
      }
    };
  }

  private flushLatestSingle(): void {
    if (this.disposed || this.singleInFlightId !== null || !this.latestQueuedSingle) return;
    const next = this.latestQueuedSingle;
    this.latestQueuedSingle = null;

    const requestId = this.nextId++;
    this.singleInFlightId = requestId;
    this.pending.set(requestId, {
      kind: 'process-single',
      resolve: next.resolve as (v: WorkerResponse) => void,
      reject: next.reject,
    });
    this.worker.postMessage({
      type: 'process-single',
      requestId,
      ...next.args,
    });
  }

  private sendDirect<T extends WorkerResponse>(payload: Omit<WorkerRequest, 'requestId'>): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    const requestId = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, {
        kind: payload.type,
        resolve: resolve as (v: WorkerResponse) => void,
        reject,
      });
      this.worker.postMessage({ ...payload, requestId });
    });
  }

  public processSingle(args: QueuedSingle['args']): Promise<SingleProcessResponse> {
    if (this.disposed) {
      return Promise.reject(new Error('ComputeWorkerClient has been disposed'));
    }
    // Supersede any previously queued (not yet started) single-frame request immediately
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
    return this.sendDirect<BenchmarkAllResponse>({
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
    return this.sendDirect<SensitivityResponse>({
      type: 'sensitivity-sweep',
      ...args,
    });
  }

  public dispose(): void {
    this.disposed = true;
    const err = new SupersededRequestError();
    for (const entry of this.pending.values()) entry.reject(err);
    this.pending.clear();
    if (this.latestQueuedSingle) {
      this.latestQueuedSingle.reject(err);
      this.latestQueuedSingle = null;
    }
    this.singleInFlightId = null;
    this.worker.terminate();
  }
}
