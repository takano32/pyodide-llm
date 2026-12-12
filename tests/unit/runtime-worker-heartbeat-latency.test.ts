// tests/unit/runtime-worker-heartbeat-latency.test.ts (T1800):
// Slow-CPU / simulated-latency Worker heartbeat & response timeout false-positive prevention tests.
import { describe, expect, it } from "vitest";
import { createHeartbeatMonitor, evaluateHeartbeatTimeout } from "../../src/runtime/worker/clock.ts";

describe("evaluateHeartbeatTimeout (T1800)", () => {
  it("reports ok before baseTimeoutMs and stalled at or beyond baseTimeoutMs on normal ticks", () => {
    const start = evaluateHeartbeatTimeout(1000, 1000, { baseTimeoutMs: 5000 });
    expect(start).toEqual({
      timedOut: false,
      elapsedMs: 0,
      effectiveTimeoutMs: 5000,
      remainingMs: 5000,
      reason: "ok",
    });

    const mid = evaluateHeartbeatTimeout(1000, 5999, { baseTimeoutMs: 5000 });
    expect(mid).toEqual({
      timedOut: false,
      elapsedMs: 4999,
      effectiveTimeoutMs: 5000,
      remainingMs: 1,
      reason: "ok",
    });

    const exact = evaluateHeartbeatTimeout(1000, 6000, { baseTimeoutMs: 5000 });
    expect(exact).toEqual({
      timedOut: true,
      elapsedMs: 5000,
      effectiveTimeoutMs: 5000,
      remainingMs: 0,
      reason: "stalled",
    });
  });

  it("prevents false-positive timeouts under slow-CPU multiplier while respecting maxTimeoutMs cap", () => {
    // 12s event-loop jitter exceeds 5s baseTimeoutMs, but stays within 3x slow-CPU window (15s)
    const jittered = evaluateHeartbeatTimeout(0, 12000, {
      baseTimeoutMs: 5000,
      slowCpuMultiplier: 3,
    });
    expect(jittered.timedOut).toBe(false);
    expect(jittered.effectiveTimeoutMs).toBe(15000);
    expect(jittered.remainingMs).toBe(3000);
    expect(jittered.reason).toBe("ok");

    // Genuine stall past 15s times out
    const stalled = evaluateHeartbeatTimeout(0, 15000, {
      baseTimeoutMs: 5000,
      slowCpuMultiplier: 3,
    });
    expect(stalled.timedOut).toBe(true);
    expect(stalled.reason).toBe("stalled");

    // maxTimeoutMs caps extreme slowCpuMultiplier + activeGraceMs
    const capped = evaluateHeartbeatTimeout(0, 20000, {
      baseTimeoutMs: 5000,
      slowCpuMultiplier: 10,
      activeComputation: true,
      maxTimeoutMs: 20000,
    });
    expect(capped.effectiveTimeoutMs).toBe(20000);
    expect(capped.timedOut).toBe(true);
    expect(capped.reason).toBe("stalled");
  });

  it("applies active computation grace period without masking genuine stalls", () => {
    // Default grace equals baseTimeoutMs (5000 * 2 + 5000 = 15000)
    const inGrace = evaluateHeartbeatTimeout(1000, 12500, {
      baseTimeoutMs: 5000,
      slowCpuMultiplier: 2,
      activeComputation: true,
    });
    expect(inGrace).toEqual({
      timedOut: false,
      elapsedMs: 11500,
      effectiveTimeoutMs: 15000,
      remainingMs: 3500,
      reason: "active_grace",
    });

    // Custom activeGraceMs
    const customGrace = evaluateHeartbeatTimeout(0, 7500, {
      baseTimeoutMs: 5000,
      activeComputation: true,
      activeGraceMs: 3000,
    });
    expect(customGrace.timedOut).toBe(false);
    expect(customGrace.effectiveTimeoutMs).toBe(8000);
    expect(customGrace.reason).toBe("active_grace");

    // Exceeding scaled + grace still reports genuine stall
    const pastGrace = evaluateHeartbeatTimeout(0, 8000, {
      baseTimeoutMs: 5000,
      activeComputation: true,
      activeGraceMs: 3000,
    });
    expect(pastGrace.timedOut).toBe(true);
    expect(pastGrace.reason).toBe("stalled");

    // activeGraceMs is not added when activeComputation is false
    const inactive = evaluateHeartbeatTimeout(0, 5000, {
      baseTimeoutMs: 5000,
      activeComputation: false,
      activeGraceMs: 10000,
    });
    expect(inactive.effectiveTimeoutMs).toBe(5000);
    expect(inactive.timedOut).toBe(true);
    expect(inactive.reason).toBe("stalled");
  });

  it("handles backward clock skew safely without false-positive timeout", () => {
    const skewed = evaluateHeartbeatTimeout(10000, 9200, {
      baseTimeoutMs: 5000,
      slowCpuMultiplier: 2,
    });
    expect(skewed).toEqual({
      timedOut: false,
      elapsedMs: 0,
      effectiveTimeoutMs: 10000,
      remainingMs: 10000,
      reason: "clock_skew",
    });
  });

  it("rejects non-finite or out-of-range parameters with Error", () => {
    expect(() => evaluateHeartbeatTimeout(Number.NaN, 100, { baseTimeoutMs: 1000 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, Number.POSITIVE_INFINITY, { baseTimeoutMs: 1000 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, 100, { baseTimeoutMs: 0 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, 100, { baseTimeoutMs: -50 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, 100, { baseTimeoutMs: 1000, slowCpuMultiplier: 0.5 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, 100, { baseTimeoutMs: 1000, activeGraceMs: -1 })).toThrow(Error);
    expect(() => evaluateHeartbeatTimeout(0, 100, { baseTimeoutMs: 1000, maxTimeoutMs: 500 })).toThrow(Error);
  });
});

describe("createHeartbeatMonitor (T1800)", () => {
  it("tracks monotonic progress across simulated event-loop jitter and catches genuine stalls", () => {
    const monitor = createHeartbeatMonitor(1000, {
      baseTimeoutMs: 4000,
      slowCpuMultiplier: 2,
      activeComputation: true,
      activeGraceMs: 4000,
      maxTimeoutMs: 12000,
    });

    // Simulated slow-CPU ticks with heavy jitter (7s, 9s, 11s gaps) while progress arrives
    expect(monitor.check(8000).timedOut).toBe(false);
    expect(monitor.recordProgress(8000)).toBe(8000);

    // Out-of-order / skewed older progress timestamp must not regress lastProgress
    expect(monitor.recordProgress(6500)).toBe(8000);
    expect(monitor.lastProgress()).toBe(8000);

    // Inside active_grace window (8000 + 9500 = 17500; scaled is 8000, effective is 12000)
    const graceCheck = monitor.check(17500);
    expect(graceCheck.timedOut).toBe(false);
    expect(graceCheck.reason).toBe("active_grace");
    expect(monitor.recordProgress(17500)).toBe(17500);

    // Computation finishes -> grace window drops back to 8000ms
    monitor.setActiveComputation(false);
    expect(monitor.check(25499).timedOut).toBe(false);
    const genuineStall = monitor.check(25500);
    expect(genuineStall.timedOut).toBe(true);
    expect(genuineStall.reason).toBe("stalled");

    // Per-check override can temporarily extend during a known burst
    expect(monitor.check(25500, { activeComputation: true }).timedOut).toBe(false);
  });

  it("rejects non-finite initial or progress timestamps", () => {
    expect(() => createHeartbeatMonitor(Number.NaN, { baseTimeoutMs: 1000 })).toThrow(Error);
    const monitor = createHeartbeatMonitor(0, { baseTimeoutMs: 1000 });
    expect(() => monitor.recordProgress(Number.POSITIVE_INFINITY)).toThrow(Error);
  });
});
