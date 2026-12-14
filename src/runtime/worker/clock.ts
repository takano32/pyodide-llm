// worker/clock.ts (T350): the seconds since a moment and those of a load's parts, and a turn of the event loop.
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import type { LoadSeconds } from "../contracts/messages.ts";

const VALID_PARTS: ReadonlySet<string> = new Set(["pyodide", "download", "convert", "construct"]);

export const since = (started: number): number => {
  if (!Number.isFinite(started)) {
    throw new Error(`worker/clock: started timestamp must be finite, got ${String(started)}`);
  }
  const now = performance.now();
  if (!Number.isFinite(now)) return 0;
  const elapsed = (now - started) / 1000;
  return elapsed > 0 ? elapsed : 0;
};

// How long the load took, in seconds: Pyodide once per session, the others per load (T460: a load begins with none of
// them, so that a site's model after a conversion does not say the conversion's seconds). The download of a model
// of this site runs while Pyodide loads and usually ends first, so its seconds are counted until the last byte
// arrives (not until the bytes reach Python, which has to wait for Pyodide). The page says that the two overlap
// instead of adding them up, but only for the model that was loaded while Pyodide was still coming.
const seconds: Partial<LoadSeconds> = {};

/** A part of the load (pyodide, download, convert, construct) took so many seconds */
export function took(part: keyof LoadSeconds, spent: number): void {
  if (!VALID_PARTS.has(part)) {
    throw new Error(`worker/clock: unknown load part ${String(part)}`);
  }
  if (!Number.isFinite(spent) || spent < 0) {
    throw new Error(`worker/clock: spent seconds for ${part} must be finite and >= 0, got ${String(spent)}`);
  }
  seconds[part] = spent;
}

/** A load begins: the parts of the one before are not its own (Pyodide's, once a session, stays) */
export function loadStarted(): void {
  delete seconds.download;
  delete seconds.construct;
  delete seconds.convert;
}

/** The seconds of the load's parts as they stand, for the ready a load reports */
export const secondsSoFar = (): LoadSeconds => ({ pyodide: 0, download: 0, construct: 0, ...seconds });

// Hand the event loop a turn, so that a message sent meanwhile is delivered. setTimeout would cost 4ms per
// call (the browsers clamp it), a MessageChannel comes back in the same millisecond.
export function breathe(): Promise<void> {
  return new Promise<void>((resolve) => {
    const defer = (): void => {
      const id = setTimeout(() => {
        clearTimeout(id);
        resolve();
      }, 0);
    };
    if (typeof MessageChannel === "undefined") {
      defer();
      return;
    }
    let channel: MessageChannel | null = null;
    try {
      channel = new MessageChannel();
    } catch (err: unknown) {
      void err;
      defer();
      return;
    }
    const active = channel;
    let settled = false;
    const finish = (): void => {
      if (settled) return;
      settled = true;
      active.port1.onmessage = null;
      active.port1.onmessageerror = null;
      if (typeof active.port1.close === "function") active.port1.close();
      if (typeof active.port2.close === "function") active.port2.close();
      resolve();
    };
    active.port1.onmessage = finish;
    active.port1.onmessageerror = finish;
    try {
      active.port2.postMessage(0);
    } catch (err: unknown) {
      void err;
      finish();
    }
  });
}

// T1800: Slow-CPU and active-computation heartbeat timeout evaluation to prevent false-positive stall detection
// under transient event-loop jitter while still catching genuine worker stalls.
export type HeartbeatTimeoutOptions = {
  baseTimeoutMs: number;
  slowCpuMultiplier?: number;
  activeComputation?: boolean;
  activeGraceMs?: number;
  maxTimeoutMs?: number;
};

export type HeartbeatTimeoutStatus = {
  timedOut: boolean;
  elapsedMs: number;
  effectiveTimeoutMs: number;
  remainingMs: number;
  reason: "ok" | "clock_skew" | "active_grace" | "stalled";
};

export function evaluateHeartbeatTimeout(
  lastProgressMs: number,
  nowMs: number,
  options: HeartbeatTimeoutOptions,
): HeartbeatTimeoutStatus {
  if (!Number.isFinite(lastProgressMs)) {
    throw new Error(`worker/clock: lastProgressMs must be finite, got ${String(lastProgressMs)}`);
  }
  if (!Number.isFinite(nowMs)) {
    throw new Error(`worker/clock: nowMs must be finite, got ${String(nowMs)}`);
  }
  const { baseTimeoutMs, slowCpuMultiplier = 1, activeComputation = false, activeGraceMs, maxTimeoutMs } = options;
  if (!Number.isFinite(baseTimeoutMs) || baseTimeoutMs <= 0) {
    throw new Error(`worker/clock: baseTimeoutMs must be finite and > 0, got ${String(baseTimeoutMs)}`);
  }
  if (!Number.isFinite(slowCpuMultiplier) || slowCpuMultiplier < 1) {
    throw new Error(`worker/clock: slowCpuMultiplier must be finite and >= 1, got ${String(slowCpuMultiplier)}`);
  }
  if (activeGraceMs !== undefined && (!Number.isFinite(activeGraceMs) || activeGraceMs < 0)) {
    throw new Error(`worker/clock: activeGraceMs must be finite and >= 0, got ${String(activeGraceMs)}`);
  }
  if (maxTimeoutMs !== undefined && (!Number.isFinite(maxTimeoutMs) || maxTimeoutMs < baseTimeoutMs)) {
    throw new Error(
      `worker/clock: maxTimeoutMs must be finite and >= baseTimeoutMs (${baseTimeoutMs}), got ${String(maxTimeoutMs)}`,
    );
  }

  const scaledTimeoutMs = baseTimeoutMs * slowCpuMultiplier;
  const graceMs = activeComputation ? (activeGraceMs ?? baseTimeoutMs) : 0;
  const unclampedTimeoutMs = scaledTimeoutMs + graceMs;
  const effectiveTimeoutMs = maxTimeoutMs !== undefined ? Math.min(unclampedTimeoutMs, maxTimeoutMs) : unclampedTimeoutMs;

  if (nowMs < lastProgressMs) {
    return {
      timedOut: false,
      elapsedMs: 0,
      effectiveTimeoutMs,
      remainingMs: effectiveTimeoutMs,
      reason: "clock_skew",
    };
  }

  const elapsedMs = nowMs - lastProgressMs;
  const timedOut = elapsedMs >= effectiveTimeoutMs;
  const remainingMs = timedOut ? 0 : effectiveTimeoutMs - elapsedMs;
  const reason = timedOut ? "stalled" : activeComputation && elapsedMs >= scaledTimeoutMs ? "active_grace" : "ok";

  return {
    timedOut,
    elapsedMs,
    effectiveTimeoutMs,
    remainingMs,
    reason,
  };
}

export type HeartbeatMonitor = {
  recordProgress(atMs: number): number;
  setActiveComputation(active: boolean): void;
  lastProgress(): number;
  check(nowMs: number, overrides?: Partial<HeartbeatTimeoutOptions>): HeartbeatTimeoutStatus;
};

export function createHeartbeatMonitor(initialMs: number, options: HeartbeatTimeoutOptions): HeartbeatMonitor {
  evaluateHeartbeatTimeout(initialMs, initialMs, options);
  let lastProgressMs = initialMs;
  let activeComputation = Boolean(options.activeComputation);
  return {
    recordProgress(atMs: number): number {
      if (!Number.isFinite(atMs)) {
        throw new Error(`worker/clock: progress timestamp must be finite, got ${String(atMs)}`);
      }
      if (atMs > lastProgressMs) {
        lastProgressMs = atMs;
      }
      return lastProgressMs;
    },
    setActiveComputation(active: boolean): void {
      activeComputation = active;
    },
    lastProgress(): number {
      return lastProgressMs;
    },
    check(nowMs: number, overrides?: Partial<HeartbeatTimeoutOptions>): HeartbeatTimeoutStatus {
      return evaluateHeartbeatTimeout(lastProgressMs, nowMs, {
        ...options,
        activeComputation,
        ...overrides,
      });
    },
  };
}
