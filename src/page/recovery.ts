// src/page/recovery.ts (T893.3): Error classification and cause-specific one-click recovery actions
// for network failures, OOM, WebGPU device loss, and OPFS storage pressure.

export type ErrorKind = "network" | "oom" | "webgpu-lost" | "storage" | "other";
export type RecoveryActionKind = "retry" | "reload-6bit" | "fallback-cpu" | "clear-cache";
export type RecoveryAction = { kind: RecoveryActionKind; label: string };

/** Classify a worker or load error message into a recovery category. */
export function classifyError(message: string, opts?: { memory?: boolean }): ErrorKind {
  if (opts?.memory || /out[- ]of[- ]memory|not enough memory|oom|allocate|wasm memory|heap|memory limit/i.test(message)) {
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
