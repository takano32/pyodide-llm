// src/runtime/forward/gpu-recovery.ts (T953.2): Bounded WebGPU device.lost recovery controller.
// Attempts up to `maxRetries` device re-acquisition + weight/KV buffer rebuilds before safely
// falling back to CPU inference and notifying the caller/UI.

export const GPU_RECOVERY_MAX_RETRIES = 2;

export type GpuRecoveryOutcome =
  | { recovered: true; attempt: number }
  | { recovered: false; attempts: number; reason: string; fallback: "cpu" };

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
}: {
  maxRetries?: number;
  rebuild: (attempt: number, reason: string) => Promise<boolean>;
  onFallback: (reason: string, attempts: number) => void;
}): GpuRecoveryController {
  let attemptCount = 0;
  let inFlight: Promise<GpuRecoveryOutcome> | null = null;
  let fallenBack = false;

  async function runRecovery(reason: string): Promise<GpuRecoveryOutcome> {
    if (fallenBack || attemptCount >= maxRetries) {
      if (!fallenBack) {
        fallenBack = true;
        onFallback(reason, attemptCount);
      }
      return { recovered: false, attempts: attemptCount, reason, fallback: "cpu" };
    }
    while (attemptCount < maxRetries) {
      attemptCount += 1;
      try {
        const ok = await rebuild(attemptCount, reason);
        if (ok) return { recovered: true, attempt: attemptCount };
      } catch (error) {
        console.warn(`gpu: recovery attempt ${attemptCount}/${maxRetries} failed (${String(error)})`);
      }
    }
    fallenBack = true;
    onFallback(reason, attemptCount);
    return { recovered: false, attempts: attemptCount, reason, fallback: "cpu" };
  }

  return {
    handleDeviceLost(reason: string): Promise<GpuRecoveryOutcome> {
      if (inFlight) return inFlight;
      inFlight = runRecovery(reason).finally(() => {
        inFlight = null;
      });
      return inFlight;
    },
    attempts: () => attemptCount,
    isRecovering: () => inFlight !== null,
    reset() {
      attemptCount = 0;
      fallenBack = false;
      inFlight = null;
    },
  };
}
