// src/runtime/gpu/dispatcher.ts (T1769, T1898): GPU worker message dispatcher and
// device.destroy() cancellation lifecycle guards.
import type { FromGpu, Opened, Started, ToGpu } from "../contracts/gpu/protocol.ts";
import { generate, keysOf, prompt } from "./requests.ts";
import { open, start, stop, take } from "./start.ts";

export type GpuHandlers = {
  open(plan: Opened, flow: SharedArrayBuffer): unknown;
  take(data: Extract<ToGpu, { type: "weights" }>): unknown;
  start(memory: WebAssembly.Memory, plan: Started): unknown;
  prompt(data: Extract<ToGpu, { type: "prompt" }>): unknown;
  generate(data: Extract<ToGpu, { type: "tokens" }>): unknown;
  keysOf(data: Extract<ToGpu, { type: "keys" }>): unknown;
  stop(): unknown;
};

export type MapAsyncGuardResult<T> =
  | { cancelled: false; value: T }
  | { cancelled: true; reason: string };

export type DestroyCancellationGuard = {
  isDestroyed(): boolean;
  pendingCount(): number;
  markDestroyed(reason?: string): void;
  guardCallback<Args extends unknown[], R>(fn: (...args: Args) => R): (...args: Args) => R | undefined;
  guardMapAsync<T>(promise: Promise<T>, onCancel?: (reason: string) => void): Promise<MapAsyncGuardResult<T>>;
};

const DEFAULT_DESTROY_REASON = "GPU device destroyed";

/**
 * T1898: Lifecycle guard that suppresses delayed callbacks and safely cancels
 * pending `mapAsync` promises without unhandled rejections once `device.destroy()` runs.
 */
export function createDestroyCancellationGuard(): DestroyCancellationGuard {
  let destroyed = false;
  let destroyReason = DEFAULT_DESTROY_REASON;
  const pendingCancels = new Set<(reason: string) => void>();

  const invokeCancel = (cb: ((reason: string) => void) | undefined, reason: string): void => {
    if (!cb) return;
    try {
      cb(reason);
    } catch (_err) {
      // Best-effort cancellation callback; never block teardown or mask other cancellations.
    }
  };

  return {
    isDestroyed(): boolean {
      return destroyed;
    },
    pendingCount(): number {
      return pendingCancels.size;
    },
    markDestroyed(reason = DEFAULT_DESTROY_REASON): void {
      if (destroyed) return;
      destroyed = true;
      destroyReason = typeof reason === "string" && reason.trim() ? reason.trim() : DEFAULT_DESTROY_REASON;
      const snapshot = Array.from(pendingCancels);
      pendingCancels.clear();
      for (const cancel of snapshot) {
        invokeCancel(cancel, destroyReason);
      }
    },
    guardCallback<Args extends unknown[], R>(fn: (...args: Args) => R): (...args: Args) => R | undefined {
      if (typeof fn !== "function") {
        throw new Error("guardCallback: expected a callback function");
      }
      return (...args: Args): R | undefined => {
        if (destroyed) return undefined;
        return fn(...args);
      };
    },
    guardMapAsync<T>(promise: Promise<T>, onCancel?: (reason: string) => void): Promise<MapAsyncGuardResult<T>> {
      if (destroyed) {
        // Attach a no-op rejection handler so late mapAsync AbortErrors never go unhandled.
        Promise.resolve(promise).then(
          () => {},
          () => {},
        );
        invokeCancel(onCancel, destroyReason);
        return Promise.resolve({ cancelled: true, reason: destroyReason });
      }
      return new Promise<MapAsyncGuardResult<T>>((resolve, reject) => {
        let settled = false;
        const cancel = (reason: string): void => {
          if (settled) return;
          settled = true;
          pendingCancels.delete(cancel);
          invokeCancel(onCancel, reason);
          resolve({ cancelled: true, reason });
        };
        pendingCancels.add(cancel);
        Promise.resolve(promise).then(
          (value) => {
            pendingCancels.delete(cancel);
            if (settled) return;
            if (destroyed) {
              cancel(destroyReason);
              return;
            }
            settled = true;
            resolve({ cancelled: false, value });
          },
          (error) => {
            pendingCancels.delete(cancel);
            if (settled) return;
            if (destroyed) {
              cancel(destroyReason);
              return;
            }
            settled = true;
            reject(error);
          },
        );
      });
    },
  };
}

/**
 * Mark `guard` destroyed before invoking `device.destroy()` so synchronous
 * callbacks and pending `mapAsync` rejections triggered during teardown are
 * cleanly suppressed without unhandled rejections.
 */
export function destroyDeviceSafely(
  device: { destroy(): void } | null | undefined,
  guard: DestroyCancellationGuard,
  reason = DEFAULT_DESTROY_REASON,
): void {
  guard.markDestroyed(reason);
  if (!device || typeof device.destroy !== "function") return;
  try {
    device.destroy();
  } catch (_err) {
    // Device may already be lost/destroyed; teardown remains idempotent.
  }
}

const formatReason = (error: unknown): string => {
  const text = error instanceof Error ? error.message : String(error);
  return text.trim() || "GPU worker dispatch error";
};

const defaultReportFailure = (reason: string): void => {
  if (typeof postMessage !== "function") return;
  try {
    postMessage({ type: "failed", reason } satisfies FromGpu);
  } catch (_err) {
    // Worker channel is already closed; nothing more to report.
  }
};

const isNonNullObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null;

const isNonNegativeSafeInt = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 0;

export function createGpuDispatcher(
  handlers: GpuHandlers = { open, take, start, prompt, generate, keysOf, stop },
  reportFailure: (reason: string) => void = defaultReportFailure,
  guard?: DestroyCancellationGuard,
) {
  let stopped = false;

  const observe = (result: unknown, isStop = false): void => {
    if (isNonNullObject(result) && typeof result.catch === "function") {
      Promise.resolve(result).catch((err) => {
        if (!isStop && (stopped || guard?.isDestroyed())) return;
        reportFailure(formatReason(err));
      });
    }
  };

  return (data: ToGpu | null | undefined): boolean => {
    if (stopped || guard?.isDestroyed()) return false;
    if (!isNonNullObject(data) || typeof data.type !== "string") {
      reportFailure("Malformed GPU worker message");
      return false;
    }
    const messageType = data.type;
    try {
      if (data.type === "open") {
        if (!isNonNullObject(data.plan) || !isNonNullObject(data.flow)) {
          reportFailure("Invalid GPU 'open' message payload");
          return false;
        }
        observe(handlers.open(data.plan, data.flow));
        return true;
      }
      if (data.type === "weights") {
        if (!isNonNegativeSafeInt(data.offset) || !isNonNullObject(data.bytes)) {
          reportFailure("Invalid GPU 'weights' message payload");
          return false;
        }
        observe(handlers.take(data));
        return true;
      }
      if (data.type === "start") {
        if (!isNonNullObject(data.plan)) {
          reportFailure("Invalid GPU 'start' message payload");
          return false;
        }
        observe(handlers.start(data.memory, data.plan));
        return true;
      }
      if (data.type === "prompt") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'prompt' message payload");
          return false;
        }
        observe(handlers.prompt(data));
        return true;
      }
      if (data.type === "tokens") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'tokens' message payload");
          return false;
        }
        observe(handlers.generate(data));
        return true;
      }
      if (data.type === "keys") {
        if (!isNonNegativeSafeInt(data.serial)) {
          reportFailure("Invalid GPU 'keys' message payload");
          return false;
        }
        observe(handlers.keysOf(data));
        return true;
      }
      if (data.type === "stop") {
        stopped = true;
        guard?.markDestroyed("GPU worker stopped");
        observe(handlers.stop(), true);
        return true;
      }
      reportFailure(`Unknown GPU worker message type: ${messageType}`);
      return false;
    } catch (err) {
      reportFailure(formatReason(err));
      return false;
    }
  };
}
