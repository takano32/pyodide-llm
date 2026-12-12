import { describe, expect, it } from "vitest";
import { benchmarkJsonOf, evaluateThermalDrift, warnings } from "../../src/bench.ts";

describe("T1459 thermal/battery throttling late-run drift warning metric", () => {
  it("reports severity=none and empty warning for stable throughput", () => {
    const m = evaluateThermalDrift([50.2, 51.0, 49.8, 50.5]);
    expect(m).not.toBeNull();
    expect(m?.severity).toBe("none");
    expect(m?.warning).toBe("");
    expect(m?.earlySamples).toBe(2);
    expect(m?.lateSamples).toBe(2);
  });

  it("detects moderate throttling (warn) and severe throttling (severe) with unsteady warning", () => {
    const warn = evaluateThermalDrift([100, 98, 84, 82]);
    expect(warn?.severity).toBe("warn");
    expect(warn?.degradationPct).toBeGreaterThan(10);
    expect(warn?.warning).toContain("unsteady");
    expect(warnings([{ title: "Model", status: "ok", markdown: warn?.warning ?? "" }])).toHaveLength(1);

    const severe = evaluateThermalDrift([100, 96, 65, 60]);
    expect(severe?.severity).toBe("severe");
    expect(severe?.ratio).toBeLessThan(0.75);
    expect(severe?.warning).toContain("severe");
  });

  it("supports lower-is-better latency samples (ms/token)", () => {
    const slowed = evaluateThermalDrift([2.0, 2.0, 3.0, 3.0], { mode: "lower-is-better" });
    expect(slowed?.severity).toBe("severe");
    expect(slowed?.ratio).toBeCloseTo(2 / 3, 3);
  });

  it("returns null when fewer than 2 valid positive samples exist", () => {
    expect(evaluateThermalDrift([])).toBeNull();
    expect(evaluateThermalDrift([10])).toBeNull();
    expect(evaluateThermalDrift([0, -5, Number.NaN, 12])).toBeNull();
  });

  it("surfaces thermalDrift in benchmarkJsonOf() when measured rounds are present", () => {
    const exported = benchmarkJsonOf({
      results: {},
      measured: {
        name: "tiny-lm",
        pyodide: "0.27",
        rows: [
          { name: "r1", without: [], tokens: 64, speed: 100, backend: "webgpu", seconds: 1.0 },
          { name: "r2", without: [], tokens: 64, speed: 95, backend: "webgpu", seconds: 1.1 },
          { name: "r3", without: [], tokens: 64, speed: 68, backend: "webgpu", seconds: 1.5 },
          { name: "r4", without: [], tokens: 64, speed: 64, backend: "webgpu", seconds: 1.6 },
        ],
      },
      environment: { userAgent: "Mozilla/5.0 Android Chrome/131.0", threads: 8, memory: 8 },
      exportedAt: "2026-12-12T10:00:00.000Z",
    });
    expect(exported.thermalDrift?.severity).toBe("severe");
    expect(exported.thermalDrift?.warning).toContain("unsteady");
  });
});
