// src/page/startup-timing.ts (T1027): Startup phase timing telemetry (TTFB / WASM / Pyodide / Model / Ready)
// Captures browser Navigation/Resource Timing entries alongside worker Ready.seconds so cold-start bottlenecks
// are visible in #load-stats and Performance marks without affecting initial bundle budgets.

export type StartupPhaseTimings = {
  readonly ttfbMs: number | null;
  readonly wasmMs: number | null;
  readonly pyodideMs: number;
  readonly modelMs: number;
  readonly totalToReadyMs: number | null;
};

export type LoadSecondsLike = {
  readonly pyodide: number;
  readonly download: number;
  readonly construct: number;
};

export type PerformanceLike = {
  now(): number;
  getEntriesByType?(type: string): ReadonlyArray<object>;
  mark?(name: string): unknown;
};

function finiteNonNegativeTiming(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : null;
}

/** Extract TTFB (responseStart - requestStart) from Navigation Timing when available. */
export function readTtfbMs(perf?: PerformanceLike): number | null {
  const entries = perf?.getEntriesByType?.("navigation");
  const nav = entries && entries.length > 0 ? entries[0] : undefined;
  if (!nav) return null;
  const responseStart = finiteNonNegativeTiming(Reflect.get(nav, "responseStart"));
  const requestStart = finiteNonNegativeTiming(Reflect.get(nav, "requestStart"));
  if (responseStart === null || requestStart === null) return null;
  return Math.max(0, responseStart - requestStart);
}

/** Extract cumulative WASM resource fetch/transfer duration from Resource Timing entries. */
export function readWasmResourceMs(perf?: PerformanceLike): number | null {
  const entries = perf?.getEntriesByType?.("resource");
  if (!entries || entries.length === 0) return null;
  let total = 0;
  let found = false;
  for (const entry of entries) {
    const rawName = Reflect.get(entry, "name");
    const name = typeof rawName === "string" ? rawName : "";
    if (!name.includes(".wasm")) continue;
    const duration = finiteNonNegativeTiming(Reflect.get(entry, "duration"));
    if (duration !== null) {
      total += duration;
      found = true;
    }
  }
  return found ? total : null;
}

/** Build a structured startup timing snapshot from Performance APIs and worker Ready.seconds. */
export function captureStartupTimings(
  loadSeconds: LoadSecondsLike,
  perf: PerformanceLike | null | undefined = typeof performance !== "undefined" ? performance : null,
): StartupPhaseTimings {
  const pyodideMs = Math.max(0, (Number.isFinite(loadSeconds.pyodide) ? loadSeconds.pyodide : 0) * 1000);
  const downloadMs = Math.max(0, (Number.isFinite(loadSeconds.download) ? loadSeconds.download : 0) * 1000);
  const constructMs = Math.max(0, (Number.isFinite(loadSeconds.construct) ? loadSeconds.construct : 0) * 1000);
  const modelMs = downloadMs + constructMs;
  const ttfbMs = readTtfbMs(perf ?? undefined);
  const wasmMs = readWasmResourceMs(perf ?? undefined);
  const totalToReadyMs = perf ? finiteNonNegativeTiming(perf.now()) : null;
  try {
    perf?.mark?.("pyodide-llm:ready");
  } catch (error) {
    console.warn(`startup-timing: performance.mark failed (${error instanceof Error ? error.message : String(error)})`);
  }
  return {
    ttfbMs,
    wasmMs,
    pyodideMs,
    modelMs,
    totalToReadyMs,
  };
}

function formatDurationMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const sec = ms / 1000;
  return `${sec.toFixed(sec < 10 ? 2 : 1)} s`;
}

/** Format a compact single-line breakdown of startup phases for #load-stats. */
export function formatStartupTimingLine(snapshot: StartupPhaseTimings): string {
  const parts: string[] = [];
  if (snapshot.ttfbMs !== null) parts.push(`TTFB ${formatDurationMs(snapshot.ttfbMs)}`);
  if (snapshot.wasmMs !== null) parts.push(`WASM ${formatDurationMs(snapshot.wasmMs)}`);
  parts.push(`Pyodide ${formatDurationMs(snapshot.pyodideMs)}`);
  parts.push(`Model ${formatDurationMs(snapshot.modelMs)}`);
  if (snapshot.totalToReadyMs !== null) parts.push(`Ready ${formatDurationMs(snapshot.totalToReadyMs)}`);
  return `Startup phases · ${parts.join(" · ")}`;
}
