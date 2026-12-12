import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";

vi.mock("../../src/runtime/worker/runtime.ts", () => ({ forwardModule: null }));
vi.mock("../../src/runtime/worker/request.ts", () => ({ threadsRequest: null, threadsFound: () => {} }));
vi.mock("../../src/runtime/worker/loaded.ts", () => ({ llama: null, engineNow: () => null }));
vi.mock("../../src/runtime/worker/pool.ts", () => ({ memoryShared: () => false }));

import {
  type BootPhaseKey,
  type BootTelemetrySample,
  formatBootTelemetry,
  summarizeBootTelemetry,
} from "../../src/runtime/worker/timing.ts";

describe("summarizeBootTelemetry", () => {
  it("summarizes all four boot phases with accurate total and share percentages", () => {
    const sample: BootTelemetrySample = {
      workerBootMs: 100,
      pyodideInitMs: 500,
      kernelLoadMs: 150,
      modelPrepMs: 250,
    };
    const summary = summarizeBootTelemetry(sample);

    expect(summary.localOnly).toBe(true);
    expect(summary.totalMs).toBe(1000);
    expect(summary.skippedPhases).toEqual([]);
    expect(summary.phases).toEqual([
      { key: "workerBootMs", label: "Worker boot", ms: 100, sharePct: 10 },
      { key: "pyodideInitMs", label: "Pyodide init", ms: 500, sharePct: 50 },
      { key: "kernelLoadMs", label: "Kernel load", ms: 150, sharePct: 15 },
      { key: "modelPrepMs", label: "Model prep", ms: 250, sharePct: 25 },
    ]);
  });

  it("filters missing, null, NaN, and Infinity values while clamping negative durations to 0", () => {
    const sample: BootTelemetrySample = {
      workerBootMs: -42,
      pyodideInitMs: Number.NaN,
      kernelLoadMs: null,
      modelPrepMs: 200,
    };
    const summary = summarizeBootTelemetry(sample);

    expect(summary.totalMs).toBe(200);
    expect(summary.skippedPhases).toEqual(["pyodideInitMs", "kernelLoadMs"]);
    expect(summary.phases).toEqual([
      { key: "workerBootMs", label: "Worker boot", ms: 0, sharePct: 0 },
      { key: "modelPrepMs", label: "Model prep", ms: 200, sharePct: 100 },
    ]);

    const infSummary = summarizeBootTelemetry({
      workerBootMs: Number.POSITIVE_INFINITY,
      pyodideInitMs: Number.NEGATIVE_INFINITY,
    });
    expect(infSummary.phases).toEqual([]);
    expect(infSummary.totalMs).toBe(0);
    expect(infSummary.skippedPhases).toEqual<BootPhaseKey[]>([
      "workerBootMs",
      "pyodideInitMs",
      "kernelLoadMs",
      "modelPrepMs",
    ]);
  });

  it("handles all-zero valid durations without dividing by zero", () => {
    const summary = summarizeBootTelemetry({
      workerBootMs: 0,
      pyodideInitMs: 0,
      kernelLoadMs: 0,
      modelPrepMs: 0,
    });

    expect(summary.totalMs).toBe(0);
    expect(summary.skippedPhases).toEqual([]);
    for (const phase of summary.phases) {
      expect(phase.ms).toBe(0);
      expect(phase.sharePct).toBe(0);
      expect(Number.isFinite(phase.sharePct)).toBe(true);
    }
  });
});

describe("formatBootTelemetry", () => {
  it("formats sub-second and multi-second durations clearly from raw sample or precomputed summary", () => {
    const sample: BootTelemetrySample = {
      workerBootMs: 85.4,
      pyodideInitMs: 1250,
      kernelLoadMs: 164.6,
      modelPrepMs: 500,
    };
    const fromSample = formatBootTelemetry(sample);
    const fromSummary = formatBootTelemetry(summarizeBootTelemetry(sample));

    expect(fromSample).toBe(fromSummary);
    expect(fromSample).toBe(
      "Boot telemetry (local): total 2.00s — Worker boot 85ms (4.3%), Pyodide init 1.25s (62.5%), Kernel load 165ms (8.2%), Model prep 500ms (25.0%)",
    );
  });

  it("reports empty state and optional skipped phase list cleanly", () => {
    expect(formatBootTelemetry({})).toBe("Boot telemetry (local): no valid phase durations");
    expect(formatBootTelemetry({ workerBootMs: Number.NaN, pyodideInitMs: null })).toBe(
      "Boot telemetry (local): no valid phase durations",
    );

    const partial = formatBootTelemetry({ workerBootMs: 50, modelPrepMs: 150 }, { includeSkipped: true });
    expect(partial).toBe(
      "Boot telemetry (local): total 200ms — Worker boot 50ms (25.0%), Model prep 150ms (75.0%) [skipped: pyodideInitMs, kernelLoadMs]",
    );

    const partialWithoutSkipped = formatBootTelemetry({ workerBootMs: 50, modelPrepMs: 150 });
    expect(partialWithoutSkipped).not.toContain("skipped");
  });

  it("keeps worker/timing.ts strictly local-only with zero outbound network API calls", () => {
    const timingPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../src/runtime/worker/timing.ts");
    const src = fs.readFileSync(timingPath, "utf8");
    expect(src).not.toMatch(/\b(fetch\s*\(|XMLHttpRequest|sendBeacon\s*\(|WebSocket|EventSource)\b/);
  });
});
