// src/page/prewarm.ts (T1029): Idle Web Worker & Pyodide parallel prewarm policy
// Suppresses speculative prewarm on low-RAM devices (deviceMemory <= 4 GiB), unknown-memory browsers
// (Safari/Firefox), metered/slow networks, or hidden tabs so only high-RAM devices pay the ~140 MB warm heap cost.

export const PREWARM_MIN_MEMORY_GIB = 4;
export const PREWARM_ESTIMATED_OVERHEAD_MB = 140;

export type PrewarmEnv = {
  readonly deviceMemory?: number | null;
  readonly saveData?: boolean;
  readonly effectiveType?: string;
  readonly hidden?: boolean;
  readonly optedOut?: boolean;
};

export type PrewarmReason =
  | "ok"
  | "low-memory"
  | "unknown-memory"
  | "save-data"
  | "slow-network"
  | "tab-hidden"
  | "opted-out";

export type PrewarmDecision = {
  readonly allowed: boolean;
  readonly reason: PrewarmReason;
  readonly estimatedOverheadMb: number;
};

const SLOW_EFFECTIVE_TYPES = new Set(["slow-2g", "2g", "3g"]);

/** Evaluate whether idle Worker/Pyodide prewarm is safe for this device's RAM and network profile. */
export function evaluateWorkerPrewarm(env: PrewarmEnv): PrewarmDecision {
  if (env.optedOut) {
    return { allowed: false, reason: "opted-out", estimatedOverheadMb: 0 };
  }
  if (env.hidden) {
    return { allowed: false, reason: "tab-hidden", estimatedOverheadMb: 0 };
  }
  if (env.saveData) {
    return { allowed: false, reason: "save-data", estimatedOverheadMb: 0 };
  }
  if (env.effectiveType && SLOW_EFFECTIVE_TYPES.has(env.effectiveType.toLowerCase())) {
    return { allowed: false, reason: "slow-network", estimatedOverheadMb: 0 };
  }
  if (typeof env.deviceMemory !== "number" || !Number.isFinite(env.deviceMemory) || env.deviceMemory <= 0) {
    return { allowed: false, reason: "unknown-memory", estimatedOverheadMb: 0 };
  }
  if (env.deviceMemory <= PREWARM_MIN_MEMORY_GIB) {
    return { allowed: false, reason: "low-memory", estimatedOverheadMb: 0 };
  }
  return {
    allowed: true,
    reason: "ok",
    estimatedOverheadMb: PREWARM_ESTIMATED_OVERHEAD_MB,
  };
}

/** Safely read current browser memory, network, visibility, and URL opt-out state without casts. */
export function readPrewarmEnv(
  nav: object | undefined = typeof navigator !== "undefined" ? navigator : undefined,
  doc: { readonly hidden?: boolean } | undefined = typeof document !== "undefined" ? document : undefined,
  search: string = typeof location !== "undefined" ? location.search : "",
): PrewarmEnv {
  const rawMem = nav && "deviceMemory" in nav ? Reflect.get(nav, "deviceMemory") : undefined;
  const deviceMemory = typeof rawMem === "number" && Number.isFinite(rawMem) ? rawMem : undefined;

  const rawConn = nav && "connection" in nav ? Reflect.get(nav, "connection") : undefined;
  const conn = typeof rawConn === "object" && rawConn !== null ? rawConn : undefined;
  const saveData = conn && "saveData" in conn ? Boolean(Reflect.get(conn, "saveData")) : false;
  const rawEff = conn && "effectiveType" in conn ? Reflect.get(conn, "effectiveType") : undefined;
  const effectiveType = typeof rawEff === "string" ? rawEff : undefined;

  const params = new URLSearchParams(search);
  const optedOut = params.get("prewarm") === "0" || params.get("prewarm") === "off";

  return {
    deviceMemory,
    saveData,
    effectiveType,
    hidden: Boolean(doc?.hidden),
    optedOut,
  };
}

export type PrewarmScheduler = {
  requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number;
  cancelIdleCallback?: (id: number) => void;
  setTimeout: (cb: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimeout: (id: ReturnType<typeof setTimeout>) => void;
};

/** Schedule an idle Worker/Pyodide prewarm only when the device passes the memory/network guard. */
export function scheduleWorkerPrewarm(
  prewarmFn: () => void,
  env: PrewarmEnv = readPrewarmEnv(),
  scheduler: PrewarmScheduler = {
    requestIdleCallback: typeof globalThis.requestIdleCallback === "function"
      ? (cb, opts) => globalThis.requestIdleCallback(cb, opts)
      : undefined,
    cancelIdleCallback: typeof globalThis.cancelIdleCallback === "function"
      ? (id) => globalThis.cancelIdleCallback(id)
      : undefined,
    setTimeout: (cb, ms) => globalThis.setTimeout(cb, ms),
    clearTimeout: (id) => globalThis.clearTimeout(id),
  },
  idleTimeoutMs = 2000,
): { readonly decision: PrewarmDecision; readonly cancel: () => void } {
  const decision = evaluateWorkerPrewarm(env);
  if (!decision.allowed) {
    return { decision, cancel: () => {} };
  }

  let cancelled = false;
  let ran = false;
  const run = () => {
    if (cancelled || ran) return;
    ran = true;
    prewarmFn();
  };

  if (typeof scheduler.requestIdleCallback === "function") {
    const id = scheduler.requestIdleCallback(run, { timeout: idleTimeoutMs });
    return {
      decision,
      cancel: () => {
        cancelled = true;
        scheduler.cancelIdleCallback?.(id);
      },
    };
  }

  const timerId = scheduler.setTimeout(run, 120);
  return {
    decision,
    cancel: () => {
      cancelled = true;
      scheduler.clearTimeout(timerId);
    },
  };
}
