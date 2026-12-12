// src/runtime/forward/gpu-recovery.ts (T953.2, T1718): Bounded WebGPU device.lost recovery controller.
// Attempts up to `maxRetries` device re-acquisition + weight/KV buffer rebuilds before safely
// falling back to CPU inference and notifying the caller/UI.

export const GPU_RECOVERY_MAX_RETRIES = 2;
export const GPU_RECOVERY_MAX_RETRIES_LIMIT = 32;

export type GpuRecoveryOutcome =
  | { recovered: true; attempt: number }
  | { recovered: false; attempts: number; reason: string; fallback: "cpu" };

export type GpuRecoveryOptions = {
  maxRetries?: number;
  rebuild: (attempt: number, reason: string) => Promise<boolean>;
  onFallback: (reason: string, attempts: number) => void;
};

export type GpuRecoveryController = {
  /** Handle a WebGPU `device.lost` event: retries rebuild up to `maxRetries`, else falls back to CPU. */
  handleDeviceLost(reason: string): Promise<GpuRecoveryOutcome>;
  /** Number of recovery attempts consumed so far. */
  attempts(): number;
  /** True while a recovery attempt is currently in flight. */
  isRecovering(): boolean;
  /** Reset attempt counter (e.g. after a fresh model load). */
  reset(): void;
};

/** Create a bounded WebGPU device-loss recovery controller with safe CPU fallback. */
export function createGpuRecovery({
  maxRetries = GPU_RECOVERY_MAX_RETRIES,
  rebuild,
  onFallback,
}: GpuRecoveryOptions): GpuRecoveryController {
  if (!Number.isSafeInteger(maxRetries) || maxRetries < 0 || maxRetries > GPU_RECOVERY_MAX_RETRIES_LIMIT) {
    throw new Error(
      `Invalid GPU recovery maxRetries: expected integer in [0, ${GPU_RECOVERY_MAX_RETRIES_LIMIT}], got ${String(maxRetries)}.`,
    );
  }
  if (typeof rebuild !== "function") {
    throw new Error("GPU recovery requires a rebuild function.");
  }
  if (typeof onFallback !== "function") {
    throw new Error("GPU recovery requires an onFallback function.");
  }

  let attemptCount = 0;
  let inFlight: Promise<GpuRecoveryOutcome> | null = null;
  let fallenBack = false;
  let generation = 0;

  function notifyFallbackOnce(reason: string, attempts: number): void {
    if (fallenBack) return;
    fallenBack = true;
    try {
      onFallback(reason, attempts);
    } catch (error) {
      console.warn(`gpu: onFallback handler threw (${String(error)})`);
    }
  }

  async function runRecovery(rawReason: string, runGen: number): Promise<GpuRecoveryOutcome> {
    const reason = rawReason.trim() || "unknown";
    if (runGen !== generation) {
      return { recovered: false, attempts: 0, reason, fallback: "cpu" };
    }
    if (fallenBack || attemptCount >= maxRetries) {
      notifyFallbackOnce(reason, attemptCount);
      return { recovered: false, attempts: attemptCount, reason, fallback: "cpu" };
    }
    while (attemptCount < maxRetries) {
      if (runGen !== generation) {
        return { recovered: false, attempts: 0, reason, fallback: "cpu" };
      }
      attemptCount += 1;
      const currentAttempt = attemptCount;
      try {
        const ok = await rebuild(currentAttempt, reason);
        if (runGen !== generation) {
          return { recovered: false, attempts: 0, reason, fallback: "cpu" };
        }
        if (ok === true) return { recovered: true, attempt: currentAttempt };
      } catch (error) {
        if (runGen !== generation) {
          return { recovered: false, attempts: 0, reason, fallback: "cpu" };
        }
        console.warn(`gpu: recovery attempt ${currentAttempt}/${maxRetries} failed (${String(error)})`);
      }
    }
    if (runGen !== generation) {
      return { recovered: false, attempts: 0, reason, fallback: "cpu" };
    }
    notifyFallbackOnce(reason, attemptCount);
    return { recovered: false, attempts: attemptCount, reason, fallback: "cpu" };
  }

  return {
    handleDeviceLost(reason: string): Promise<GpuRecoveryOutcome> {
      if (inFlight) return inFlight;
      const runGen = generation;
      const promise = runRecovery(reason, runGen).finally(() => {
        if (inFlight === promise) {
          inFlight = null;
        }
      });
      inFlight = promise;
      return promise;
    },
    attempts: () => attemptCount,
    isRecovering: () => inFlight !== null,
    reset() {
      generation += 1;
      attemptCount = 0;
      fallenBack = false;
      inFlight = null;
    },
  };
}
