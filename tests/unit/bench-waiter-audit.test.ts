// tests/unit/bench-waiter-audit.test.ts (T2389):
// Audit & regression tests for src/runtime/benchmark/waiter.ts covering measurement
// precision, timeout resilience, spurious wakeups, fractional/zero/short-buffer bounds,
// JSON schema compatibility (ToWaiter/Waited), mobile minimal SAB footprint, and cleanup.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { runWaiterRoundTrips } from "../../src/runtime/benchmark/waiter.ts";
import type { ToWaiter, Waited } from "../../src/runtime/contracts/benchmark.ts";

const WAITER_SRC = readFileSync("src/runtime/benchmark/waiter.ts", "utf-8");
const PAGE_GPU_SRC = readFileSync("src/benchmark/gpu.ts", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/runtime/benchmark/waiter.ts (T2389 static & lifecycle audit)", () => {
  it("complies with src/runtime/ strict TypeScript guardrails (zero any, ts-ignore, as casts, RangeError/TypeError)", () => {
    const code = stripComments(WAITER_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(WAITER_SRC).not.toContain("@ts-ignore");
    expect(WAITER_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    expect(code).not.toMatch(/\b(RangeError|TypeError)\b/);
    expect(code).toContain("postMessage(result satisfies Waited);");
  });

  it("ensures page caller terminates the waiter worker to free SharedArrayBuffer/worker resources", () => {
    expect(PAGE_GPU_SRC).toContain('worker("benchmark/waiter.js")');
    expect(PAGE_GPU_SRC).toContain("waiter.terminate()");
  });
});

describe("src/runtime/benchmark/waiter.ts (T2389 precision, timeouts, bounds, JSON schema)", () => {
  it("handles minimal 8-byte mobile SharedArrayBuffer, spurious wakeups, and clock skew safely", () => {
    // 8 bytes = 2 Int32 slots (minimum mobile footprint)
    const sab = new SharedArrayBuffer(8);
    const words = new Int32Array(sab);
    let clock = 50;
    let waitCalls = 0;

    const result = runWaiterRoundTrips(words, 3, {
      now: () => clock,
      wait: (arr, idx, expected) => {
        waitCalls += 1;
        // First wait per round simulates a spurious wakeup (value unchanged)
        if (waitCalls % 2 === 1) {
          expect(Atomics.load(arr, idx)).toBe(expected);
          return "ok";
        }
        // Second wait answers with current request counter; simulate slight backward clock jitter on round 2
        const req = Atomics.load(arr, 0);
        clock = req === 2 ? clock - 0.1 : clock + 0.5;
        Atomics.store(arr, idx, req);
        return "not-equal";
      },
    });

    expect(waitCalls).toBe(6);
    expect(result.timedOut).toBeUndefined();
    expect(result.completedRounds).toBe(3);
    expect(Number.isFinite(result.microseconds)).toBe(true);
    expect(result.microseconds).toBeGreaterThanOrEqual(0);
    // Total elapsed: +0.5 - 0.1 + 0.5 = 0.9 ms -> 300 µs/round
    expect(result.microseconds).toBeCloseTo(300, 5);
  });

  it("handles fractional (<1), zero, negative, NaN, and Infinity rounds without NaN/Infinity division", () => {
    const words = new Int32Array(new SharedArrayBuffer(8));
    for (const badRounds of [0, 0.5, 0.999, -1, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      const res = runWaiterRoundTrips(words, badRounds);
      expect(res, `rounds=${String(badRounds)}`).toEqual({ microseconds: 0, completedRounds: 0 });
      expect(Number.isFinite(res.microseconds)).toBe(true);
    }
  });

  it("throws Error when Int32Array has fewer than 2 slots (< 8 bytes)", () => {
    const shortWords = new Int32Array(new SharedArrayBuffer(4));
    expect(() => runWaiterRoundTrips(shortWords, 2)).toThrow(/at least 2 Int32 slots/);
  });

  it("normalizes negative and NaN timeoutMs to 0 and returns 0 microseconds on round-1 timeout", () => {
    const words = new Int32Array(new SharedArrayBuffer(8));
    const observedTimeouts: Array<number | undefined> = [];

    for (const rawTimeout of [-5, Number.NaN, Number.POSITIVE_INFINITY, 0, 25]) {
      const res = runWaiterRoundTrips(words, 4, {
        timeoutMs: rawTimeout,
        wait: (_arr, _idx, _val, ms) => {
          observedTimeouts.push(ms);
          return "timed-out";
        },
      });
      expect(res).toEqual({ microseconds: 0, timedOut: true, completedRounds: 0 });
    }

    expect(observedTimeouts).toEqual([0, 0, 0, 0, 25]);
  });

  it("produces JSON-serializable Waited payloads matching contracts/benchmark.ts", () => {
    const sab = new SharedArrayBuffer(8);
    const req: ToWaiter = { memory: sab, rounds: 2, timeoutMs: 50 };
    const words = new Int32Array(req.memory);
    let clock = 10;

    const okResult: Waited = runWaiterRoundTrips(words, req.rounds, {
      timeoutMs: req.timeoutMs,
      now: () => {
        clock += 0.1;
        return clock;
      },
      wait: (arr, idx) => {
        Atomics.store(arr, idx, Atomics.load(arr, 0));
        return "ok";
      },
    });
    expect(JSON.parse(JSON.stringify(okResult))).toEqual(okResult);

    const timedOutResult: Waited = runWaiterRoundTrips(new Int32Array(new SharedArrayBuffer(8)), 3, {
      timeoutMs: 1,
      wait: () => "timed-out",
    });
    expect(JSON.parse(JSON.stringify(timedOutResult))).toEqual(timedOutResult);
  });
});
