// tests/unit/runtime-worker-pool.test.ts (T1748):
// Unit & contract tests for src/runtime/worker/pool.ts.
import { afterEach, describe, expect, it, vi } from "vitest";

if (!("self" in globalThis)) {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true, writable: true });
}

const {
  buildThreadDegradationLadder,
  memoryShared,
  pooled,
  pooledWeights,
  resetWeightsPool,
  spawnWorkerPoolWithDegradation,
  weightsBytes,
  weightsInPython,
} = await import("../../src/runtime/worker/pool.ts");

afterEach(() => {
  resetWeightsPool();
  vi.restoreAllMocks();
});

describe("buildThreadDegradationLadder", () => {
  it("builds descending power-of-two ladders ending at 1", () => {
    expect(buildThreadDegradationLadder(8)).toEqual([8, 4, 2, 1]);
    expect(buildThreadDegradationLadder(6)).toEqual([6, 4, 2, 1]);
    expect(buildThreadDegradationLadder(5)).toEqual([5, 4, 2, 1]);
    expect(buildThreadDegradationLadder(4)).toEqual([4, 2, 1]);
    expect(buildThreadDegradationLadder(2)).toEqual([2, 1]);
    expect(buildThreadDegradationLadder(1)).toEqual([1]);
  });

  it("clamps zero, negative, and fractional thread counts to valid integers >= 1", () => {
    expect(buildThreadDegradationLadder(0)).toEqual([1]);
    expect(buildThreadDegradationLadder(-8)).toEqual([1]);
    expect(buildThreadDegradationLadder(3.9)).toEqual([3, 2, 1]);
  });

  it("rejects NaN and Infinity to prevent corrupted ladders or infinite loops", () => {
    expect(() => buildThreadDegradationLadder(Number.NaN)).toThrow("Invalid requestedThreads");
    expect(() => buildThreadDegradationLadder(Number.POSITIVE_INFINITY)).toThrow("Invalid requestedThreads");
    expect(() => buildThreadDegradationLadder(Number.NEGATIVE_INFINITY)).toThrow("Invalid requestedThreads");
  });
});

describe("spawnWorkerPoolWithDegradation", () => {
  it("returns single-threaded result without spawning helpers when requestedThreads <= 1", async () => {
    const spawnOne = vi.fn(async () => ({ terminate() {} }));
    const res = await spawnWorkerPoolWithDegradation(1, spawnOne);
    expect(res).toEqual({
      workers: [],
      requestedThreads: 1,
      effectiveThreads: 1,
      degraded: false,
      attempts: 0,
      errors: [],
    });
    expect(spawnOne).not.toHaveBeenCalled();

    const zeroRes = await spawnWorkerPoolWithDegradation(0, spawnOne);
    expect(zeroRes.effectiveThreads).toBe(1);
    expect(zeroRes.degraded).toBe(false);
  });

  it("spawns requested helper workers on the first attempt with no degradation", async () => {
    let alive = 0;
    const res = await spawnWorkerPoolWithDegradation(4, async () => {
      alive += 1;
      return {
        terminate() {
          alive -= 1;
        },
      };
    });
    expect(res.requestedThreads).toBe(4);
    expect(res.effectiveThreads).toBe(4);
    expect(res.degraded).toBe(false);
    expect(res.attempts).toBe(1);
    expect(res.errors).toEqual([]);
    expect(res.workers.length).toBe(3);
    expect(alive).toBe(3);

    for (const w of res.workers) w.terminate();
    expect(alive).toBe(0);
  });

  it("recovers from transient spawn failure on retry and terminates partial workers", async () => {
    let alive = 0;
    let failedOnce = false;
    const res = await spawnWorkerPoolWithDegradation(
      4,
      async (index) => {
        if (!failedOnce && index === 2) {
          failedOnce = true;
          throw new Error("transient init timeout");
        }
        alive += 1;
        return {
          terminate() {
            alive -= 1;
          },
        };
      },
      { retriesPerLevel: 1 },
    );
    expect(res.effectiveThreads).toBe(4);
    expect(res.degraded).toBe(false);
    expect(res.attempts).toBe(2);
    expect(res.errors.length).toBe(1);
    expect(res.errors[0]).toContain("transient init timeout");
    expect(alive).toBe(3);

    for (const w of res.workers) w.terminate();
    expect(alive).toBe(0);
  });

  it("progressively degrades 8 -> 4 -> 2 -> 1 and cleans up even when terminate() throws", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    let terminatedGood = 0;
    const res = await spawnWorkerPoolWithDegradation(
      8,
      async (index) => {
        if (index === 0) {
          return {
            terminate() {
              throw new Error("already closed");
            },
          };
        }
        if (index === 1) {
          return {
            terminate() {
              terminatedGood += 1;
            },
          };
        }
        throw new Error("OOM creating worker");
      },
      { retriesPerLevel: 0 },
    );

    // At 8 (7 helpers): spawns index 0, 1 then fails at 2 -> terminates 0 (throws) & 1 (succeeds).
    // At 4 (3 helpers): spawns index 0, 1 then fails at 2 -> terminates 0 (throws) & 1 (succeeds).
    // At 2 (1 helper): spawns index 0 -> succeeds!
    expect(res.requestedThreads).toBe(8);
    expect(res.effectiveThreads).toBe(2);
    expect(res.degraded).toBe(true);
    expect(res.workers.length).toBe(1);
    expect(terminatedGood).toBe(2);
    expect(warnSpy).toHaveBeenCalledTimes(2);
  });

  it("falls back to 1 thread when every helper spawn fails", async () => {
    const res = await spawnWorkerPoolWithDegradation(
      8,
      async () => {
        throw new Error("worker creation blocked");
      },
      { retriesPerLevel: 0 },
    );
    expect(res.effectiveThreads).toBe(1);
    expect(res.degraded).toBe(true);
    expect(res.workers).toEqual([]);
    expect(res.attempts).toBe(3);
    expect(res.errors.length).toBe(3);
  });

  it("rejects non-finite requestedThreads and retriesPerLevel", async () => {
    const spawnOne = async () => ({ terminate() {} });
    await expect(spawnWorkerPoolWithDegradation(Number.NaN, spawnOne)).rejects.toThrow("Invalid requestedThreads");
    await expect(spawnWorkerPoolWithDegradation(Number.POSITIVE_INFINITY, spawnOne)).rejects.toThrow(
      "Invalid requestedThreads",
    );
    await expect(
      spawnWorkerPoolWithDegradation(4, spawnOne, { retriesPerLevel: Number.POSITIVE_INFINITY }),
    ).rejects.toThrow("Invalid retriesPerLevel");
    await expect(spawnWorkerPoolWithDegradation(4, spawnOne, { retriesPerLevel: Number.NaN })).rejects.toThrow(
      "Invalid retriesPerLevel",
    );
  });
});

describe("weights memory tracking & pooledWeights guards", () => {
  it("tracks active WebAssembly.Memory bytes and resets cleanly", () => {
    expect(weightsBytes()).toBe(0);
    expect(memoryShared()).toBe(false);

    const mem = new WebAssembly.Memory({ initial: 2 });
    pooled(mem);
    expect(weightsBytes()).toBe(2 * 65536);

    weightsInPython();
    expect(weightsBytes()).toBe(0);

    pooled(mem);
    expect(weightsBytes()).toBe(2 * 65536);
    resetWeightsPool();
    resetWeightsPool();
    expect(weightsBytes()).toBe(0);
    expect(memoryShared()).toBe(false);
  });

  it("validates size, after, ahead bounds and forwardModule initialization in pooledWeights", () => {
    expect(() => pooledWeights(-1, 0, false, false)).toThrow("Invalid size");
    expect(() => pooledWeights(Number.NaN, 0, false, false)).toThrow("Invalid size");
    expect(() => pooledWeights(1024, -1, false, false)).toThrow("Invalid after");
    expect(() => pooledWeights(1024, Number.POSITIVE_INFINITY, false, false)).toThrow("Invalid after");
    expect(() => pooledWeights(1024, 0, false, false, -5)).toThrow("Invalid ahead");
    expect(() => pooledWeights(1024, 0, false, false, Number.NaN)).toThrow("Invalid ahead");
    expect(() => pooledWeights(1024, 0, false, false)).toThrow("forwardModule not initialized");
  });
});
