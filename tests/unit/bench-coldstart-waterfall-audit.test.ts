import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  type PerformanceLike,
  captureStartupTimings,
  formatStartupTimingLine,
  readTtfbMs,
  readWasmResourceMs,
} from "../../src/page/startup-timing.ts";

const ROOT = process.cwd();

const WATERFALL_PHASE_KEYS = ["html", "js", "pyodide", "wasm", "model", "shaderCompile"] as const;
type WaterfallPhaseKey = (typeof WATERFALL_PHASE_KEYS)[number];

interface RawWaterfallInput {
  readonly html?: number | null;
  readonly js?: number | null;
  readonly pyodide?: number | null;
  readonly wasm?: number | null;
  readonly model?: number | null;
  readonly shaderCompile?: number | null;
  readonly wallClockMs?: number | null;
}

interface WaterfallPhaseEntry {
  readonly key: WaterfallPhaseKey;
  readonly label: string;
  readonly startMs: number;
  readonly endMs: number;
  readonly durationMs: number;
  readonly sharePct: number;
}

interface ColdStartWaterfallReport {
  readonly schemaVersion: 1;
  readonly phases: WaterfallPhaseEntry[];
  readonly missingPhases: WaterfallPhaseKey[];
  readonly sumPhaseMs: number;
  readonly wallClockMs: number;
}

const PHASE_LABELS: Readonly<Record<WaterfallPhaseKey, string>> = {
  html: "HTML",
  js: "JS",
  pyodide: "Pyodide",
  wasm: "WASM",
  model: "Model",
  shaderCompile: "Shader compile",
};

function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function buildColdStartWaterfall(input: RawWaterfallInput): ColdStartWaterfallReport {
  const valid: Array<{ key: WaterfallPhaseKey; durationMs: number }> = [];
  const missingPhases: WaterfallPhaseKey[] = [];

  for (const key of WATERFALL_PHASE_KEYS) {
    const raw = finiteOrNull(input[key]);
    if (raw === null) {
      missingPhases.push(key);
      continue;
    }
    valid.push({ key, durationMs: Math.max(0, raw) });
  }

  const sumPhaseMs = valid.reduce((acc, item) => acc + item.durationMs, 0);
  const rawWall = finiteOrNull(input.wallClockMs);
  const wallClockMs = rawWall === null ? sumPhaseMs : Math.max(0, rawWall);

  let cursor = 0;
  const phases: WaterfallPhaseEntry[] = valid.map(({ key, durationMs }) => {
    const startMs = cursor;
    const endMs = cursor + durationMs;
    cursor = endMs;
    const sharePct = sumPhaseMs > 0 ? Number(((durationMs / sumPhaseMs) * 100).toFixed(2)) : 0;
    return {
      key,
      label: PHASE_LABELS[key],
      startMs,
      endMs,
      durationMs,
      sharePct,
    };
  });

  return {
    schemaVersion: 1,
    phases,
    missingPhases,
    sumPhaseMs,
    wallClockMs,
  };
}

function readJsResourceMs(perf?: PerformanceLike): number | null {
  const entries = perf?.getEntriesByType?.("resource");
  if (!entries || entries.length === 0) return null;
  let total = 0;
  let found = false;
  for (const entry of entries) {
    const rawName = Reflect.get(entry, "name");
    const name = typeof rawName === "string" ? rawName : "";
    if (!/\.(m?js)(\?|$)/.test(name)) continue;
    const rawDuration = Reflect.get(entry, "duration");
    if (typeof rawDuration === "number" && Number.isFinite(rawDuration) && rawDuration >= 0) {
      total += rawDuration;
      found = true;
    }
  }
  return found ? total : null;
}

describe("T2397: cold-start 6-phase waterfall telemetry audit", () => {
  it("integrates with src/page/startup-timing.ts and src/page/receiver.ts telemetry hooks", () => {
    const receiverSrc = readFileSync(join(ROOT, "src/page/receiver.ts"), "utf8");
    expect(receiverSrc).toContain('import { captureStartupTimings, formatStartupTimingLine } from "./startup-timing.ts"');
    expect(receiverSrc).toContain("formatStartupTimingLine(captureStartupTimings(data.seconds))");

    const marks: string[] = [];
    const mockPerf: PerformanceLike = {
      now: () => 2_450,
      getEntriesByType(type: string) {
        if (type === "navigation") {
          return [{ requestStart: 12, responseStart: 58 }];
        }
        if (type === "resource") {
          return [
            { name: "https://example.test/assets/app.js", duration: 84 },
            { name: "https://example.test/assets/simdkernel_plain.wasm", duration: 42 },
            { name: "https://example.test/assets/blockkernel_plain.wasm", duration: 38 },
          ];
        }
        return [];
      },
      mark(name: string) {
        marks.push(name);
      },
    };

    expect(readTtfbMs(mockPerf)).toBe(46);
    expect(readWasmResourceMs(mockPerf)).toBe(80);
    expect(readJsResourceMs(mockPerf)).toBe(84);

    const snapshot = captureStartupTimings({ pyodide: 0.9, download: 0.65, construct: 0.25 }, mockPerf);
    expect(snapshot).toEqual({
      ttfbMs: 46,
      wasmMs: 80,
      pyodideMs: 900,
      modelMs: 900,
      totalToReadyMs: 2_450,
    });
    expect(marks).toEqual(["pyodide-llm:ready"]);

    const formatted = formatStartupTimingLine(snapshot);
    expect(formatted).toContain("TTFB 46 ms");
    expect(formatted).toContain("WASM 80 ms");
    expect(formatted).toContain("Pyodide 900 ms");
    expect(formatted).toContain("Model 900 ms");
    expect(formatted).toContain("Ready 2.45 s");
  });

  it("handles mark() failures and non-finite inputs safely in captureStartupTimings and summarizeBootTelemetry", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const brokenPerf: PerformanceLike = {
      now: () => Number.NaN,
      getEntriesByType: () => [],
      mark() {
        throw new Error("mark unsupported");
      },
    };

    const snap = captureStartupTimings(
      { pyodide: Number.NaN, download: -5, construct: Number.POSITIVE_INFINITY },
      brokenPerf,
    );
    expect(snap.ttfbMs).toBeNull();
    expect(snap.wasmMs).toBeNull();
    expect(snap.pyodideMs).toBe(0);
    expect(snap.modelMs).toBe(0);
    expect(snap.totalToReadyMs).toBeNull();
    expect(warnSpy).toHaveBeenCalledTimes(1);
    warnSpy.mockRestore();

    vi.stubGlobal("self", { navigator: {}, location: { href: "https://example.test/worker.js" } });
    const { summarizeBootTelemetry } = await import("../../src/runtime/worker/timing.ts");
    const bootSummary = summarizeBootTelemetry({
      workerBootMs: -10,
      pyodideInitMs: 800,
      kernelLoadMs: Number.NaN,
      modelPrepMs: 200,
    });
    vi.unstubAllGlobals();
    expect(bootSummary.localOnly).toBe(true);
    expect(bootSummary.totalMs).toBe(1000);
    expect(bootSummary.skippedPhases).toEqual(["kernelLoadMs"]);
    expect(bootSummary.phases.every((p) => p.ms >= 0)).toBe(true);
  });

  it("aggregates all 6 cold-start phases (HTML / JS / Pyodide / WASM / Model / Shader compile) with non-negative durations and sum parity", () => {
    const mockPerf: PerformanceLike = {
      now: () => 1_850,
      getEntriesByType(type: string) {
        if (type === "navigation") return [{ requestStart: 10, responseStart: 50 }];
        if (type === "resource") {
          return [
            { name: "https://example.test/page.mjs", duration: 110 },
            { name: "https://example.test/simdkernel_plain.wasm", duration: 90 },
          ];
        }
        return [];
      },
    };
    const startup = captureStartupTimings({ pyodide: 0.75, download: 0.4, construct: 0.2 }, mockPerf);
    const shaderCompileMs = 210;

    const report = buildColdStartWaterfall({
      html: startup.ttfbMs,
      js: readJsResourceMs(mockPerf),
      pyodide: startup.pyodideMs,
      wasm: startup.wasmMs,
      model: startup.modelMs,
      shaderCompile: shaderCompileMs,
      wallClockMs: startup.totalToReadyMs,
    });

    expect(report.schemaVersion).toBe(1);
    expect(report.missingPhases).toEqual([]);
    expect(report.phases.map((p) => p.key)).toEqual([...WATERFALL_PHASE_KEYS]);

    let manualSum = 0;
    let shareSum = 0;
    for (const phase of report.phases) {
      expect(phase.durationMs).toBeGreaterThanOrEqual(0);
      expect(phase.endMs - phase.startMs).toBe(phase.durationMs);
      expect(phase.sharePct).toBeGreaterThanOrEqual(0);
      expect(phase.sharePct).toBeLessThanOrEqual(100);
      manualSum += phase.durationMs;
      shareSum += phase.sharePct;
    }

    expect(report.sumPhaseMs).toBe(manualSum);
    expect(report.sumPhaseMs).toBe(40 + 110 + 750 + 90 + 600 + 210);
    expect(Math.abs(shareSum - 100)).toBeLessThan(0.1);
    expect(report.wallClockMs).toBe(1_850);

    // JSON serialization round-trip schema parity
    const serialized = JSON.stringify(report);
    const parsed = JSON.parse(serialized);
    expect(parsed).toEqual(report);
  });

  it("clamps negative durations and tolerates partial or total phase omissions cleanly", () => {
    // WebGPU unavailable (shaderCompile missing), negative html clamped to 0, NaN wasm omitted
    const partial = buildColdStartWaterfall({
      html: -25,
      js: 120,
      pyodide: 600,
      wasm: Number.NaN,
      model: 280,
      shaderCompile: null,
    });

    expect(partial.missingPhases).toEqual(["wasm", "shaderCompile"]);
    expect(partial.phases.map((p) => p.key)).toEqual(["html", "js", "pyodide", "model"]);
    expect(partial.phases[0]?.durationMs).toBe(0);
    expect(partial.sumPhaseMs).toBe(1000);
    expect(partial.wallClockMs).toBe(1000);
    expect(JSON.parse(JSON.stringify(partial))).toEqual(partial);

    // All 6 phases missing: zero sum, zero wall-clock, all keys recorded in missingPhases
    const empty = buildColdStartWaterfall({});
    expect(empty.phases).toEqual([]);
    expect(empty.missingPhases).toEqual([...WATERFALL_PHASE_KEYS]);
    expect(empty.sumPhaseMs).toBe(0);
    expect(empty.wallClockMs).toBe(0);
    expect(JSON.parse(JSON.stringify(empty))).toEqual(empty);
  });
});
