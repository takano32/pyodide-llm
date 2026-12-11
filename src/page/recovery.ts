// src/page/recovery.ts (T893.3): Error classification and cause-specific one-click recovery actions
// for network failures, OOM, WebGPU device loss, and OPFS storage pressure.

export type ErrorKind = "network" | "oom" | "webgpu-lost" | "storage" | "other";
export type RecoveryActionKind = "retry" | "reload-6bit" | "fallback-cpu" | "clear-cache";
export type RecoveryAction = { kind: RecoveryActionKind; label: string };

/** Classify a worker or load error message into a recovery category. */
export function classifyError(message: string, opts?: { memory?: boolean }): ErrorKind {
  if (opts?.memory || /out[- ]of[- ]memory|not enough memory|oom|killed|allocate|wasm memory|heap|memory limit/i.test(message)) {
    return "oom";
  }
  if (/device lost|gpu was lost|gpu stopped|webgpu|gpu adapter|gpu worker|shader|pipeline|refused a (?:block|step|token)/i.test(message)) {
    return "webgpu-lost";
  }
  if (/opfs|quota|not enough space|insufficient|free space|storage/i.test(message)) {
    return "storage";
  }
  if (/network|fetch|timeout|timed out|connection|offline|404|50[0-4]|aborted|err_/i.test(message)) {
    return "network";
  }
  return "other";
}

/** Return ordered one-click recovery buttons for the classified error cause. */
export function recoveryActionsFor(message: string, opts?: { memory?: boolean }): RecoveryAction[] {
  switch (classifyError(message, opts)) {
    case "oom":
      return [
        { kind: "reload-6bit", label: "6-bit で再読込" },
        { kind: "retry", label: "再試行" },
      ];
    case "webgpu-lost":
      return [
        { kind: "fallback-cpu", label: "CPU で続行" },
        { kind: "retry", label: "再試行" },
      ];
    case "storage":
      return [
        { kind: "clear-cache", label: "キャッシュを整理" },
        { kind: "retry", label: "再試行" },
      ];
    case "network":
    case "other":
      return [{ kind: "retry", label: "再試行" }];
  }
}

export const WORKER_AUTO_RESTART_MAX = 2;
export const WORKER_CRASH_WINDOW_MS = 60_000;

export interface LastModelConfig {
  modelId: string;
  bits?: string;
  without?: string;
}

export interface WorkerRecoveryPlan {
  shouldAutoRestart: boolean;
  crashCount: number;
  maxAutoRestarts: number;
  errorKind: ErrorKind;
  actions: RecoveryAction[];
  userNotice: string;
  restoreConfig: LastModelConfig | null;
}

/** T1323: Bounded worker crash supervisor that tracks last model config and prevents restart loops. */
export class WorkerCrashSupervisor {
  private readonly maxAutoRestarts: number;
  private readonly windowMs: number;
  private lastConfig: LastModelConfig | null = null;
  private crashTimestamps: number[] = [];

  constructor(options?: { maxAutoRestarts?: number; windowMs?: number }) {
    this.maxAutoRestarts = options?.maxAutoRestarts ?? WORKER_AUTO_RESTART_MAX;
    this.windowMs = options?.windowMs ?? WORKER_CRASH_WINDOW_MS;
  }

  recordModelConfig(config: LastModelConfig): void {
    this.lastConfig = { ...config };
  }

  getLastModelConfig(): LastModelConfig | null {
    return this.lastConfig ? { ...this.lastConfig } : null;
  }

  markHealthy(): void {
    this.crashTimestamps = [];
  }

  handleCrash(message: string, opts?: { memory?: boolean; now?: number }): WorkerRecoveryPlan {
    const now = opts?.now ?? Date.now();
    this.crashTimestamps = this.crashTimestamps.filter((ts) => now - ts <= this.windowMs);
    this.crashTimestamps.push(now);
    const crashCount = this.crashTimestamps.length;
    const errorKind = classifyError(message, { memory: opts?.memory });
    const actions = recoveryActionsFor(message, { memory: opts?.memory });
    const autoRestartEligible = errorKind !== "storage" && errorKind !== "webgpu-lost";
    const shouldAutoRestart = autoRestartEligible && crashCount <= this.maxAutoRestarts;

    const userNotice = shouldAutoRestart
      ? `Worker crashed unexpectedly (${crashCount}/${this.maxAutoRestarts}); restoring model state.`
      : `Worker stopped repeatedly (${crashCount} crashes). Select a recovery action to continue.`;

    return {
      shouldAutoRestart,
      crashCount,
      maxAutoRestarts: this.maxAutoRestarts,
      errorKind,
      actions,
      userNotice,
      restoreConfig: this.getLastModelConfig(),
    };
  }
}
