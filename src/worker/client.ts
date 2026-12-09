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
  resolve: (value: WorkerResponse) => void;
  reject: (err: Error) => void;
};

/**
 * Clean promise-based client for the ClearSight Optical Compute Worker.
 */
export class ComputeWorkerClient {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, PendingEntry>();

  constructor() {
    this.worker = new Worker(new URL('./computeWorker.ts', import.meta.url), {
      type: 'module',
    });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const entry = this.pending.get(msg.requestId);
      if (!entry) return;
      this.pending.delete(msg.requestId);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || 'Compute worker error');
      for (const entry of this.pending.values()) entry.reject(err);
      this.pending.clear();
    };
  }

  private send<T extends WorkerResponse>(payload: Omit<WorkerRequest, 'requestId'>): Promise<T> {
    const requestId = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, {
        resolve: resolve as (v: WorkerResponse) => void,
        reject,
      });
      this.worker.postMessage({ ...payload, requestId });
    });
  }

  public processSingle(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    config: OpticalConfig;
    algorithmId: AlgorithmId;
    params: AlgorithmParams;
    simulateOtherEye: boolean;
  }): Promise<SingleProcessResponse> {
    return this.send<SingleProcessResponse>({
      type: 'process-single',
      ...args,
    });
  }

  public benchmarkAll(args: {
    rgba: Uint8ClampedArray;
    width: number;
    height: number;
    config: OpticalConfig;
    params: AlgorithmParams;
  }): Promise<BenchmarkAllResponse> {
    return this.send<BenchmarkAllResponse>({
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
    return this.send<SensitivityResponse>({
      type: 'sensitivity-sweep',
      ...args,
    });
  }

  public dispose(): void {
    this.worker.terminate();
    this.pending.clear();
  }
}
