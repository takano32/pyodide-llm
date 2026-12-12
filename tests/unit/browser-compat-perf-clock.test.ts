// tests/unit/browser-compat-perf-clock.test.ts (T2792):
// Cross-browser compatibility tests for performance.now() COI vs non-COI coarsened clock precision.

import { describe, expect, it } from "vitest";
import { advanced, leftSaid, secondsLeft } from "../../src/page/remaining.ts";
import { since } from "../../src/runtime/worker/clock.ts";

describe("Cross-browser performance.now() COI precision tolerance (T2792)", () => {
  it("handles zero-delta (dt === 0) and 1 ms / 2 ms coarsened non-COI clocks without NaN/Infinity", () => {
    // Non-COI Safari/Firefox can clamp performance.now() to 1 ms or 2 ms buckets
    let state = advanced(undefined, 1_000_000, 1000);
    // Same-millisecond tick (dt === 0) must not divide by zero
    state = advanced(state, 2_000_000, 1000);
    expect(state.speed).toBeUndefined();
    expect(secondsLeft(state, 20_000_000, 1000)).toBeUndefined();

    // Coarsened 2 ms steps over 4 seconds at 2 MB/s
    for (let t = 1002; t <= 5000; t += 2) {
      const bytes = 1_000_000 + (t - 1000) * 2_000;
      state = advanced(state, bytes, t);
    }
    const left = secondsLeft(state, 21_000_000, 5000);
    expect(left).toBeDefined();
    expect(Number.isFinite(left)).toBe(true);
    expect(left).toBeCloseTo(6, 0);
    expect(leftSaid(left)).toMatch(/about \d+ s left/);
  });

  it("produces consistent estimates under 5 us COI precision and 1 ms coarsened precision", () => {
    const runWithGranularity = (stepMs: number) => {
      let state = advanced(undefined, 0, 0);
      for (let t = stepMs; t <= 4000; t += stepMs) {
        const quantized = Math.floor(t / stepMs) * stepMs;
        state = advanced(state, quantized * 1000, quantized);
      }
      return secondsLeft(state, 10_000_000, 4000);
    };

    const coi = runWithGranularity(0.005);
    const nonCoi = runWithGranularity(1);
    expect(coi).toBeDefined();
    expect(nonCoi).toBeDefined();
    expect(Math.abs((coi ?? 0) - (nonCoi ?? 0))).toBeLessThan(0.5);
  });

  it("worker clock since() returns finite non-negative seconds", () => {
    const t0 = performance.now();
    const dt = since(t0);
    expect(Number.isFinite(dt)).toBe(true);
    expect(dt).toBeGreaterThanOrEqual(0);
  });
});
