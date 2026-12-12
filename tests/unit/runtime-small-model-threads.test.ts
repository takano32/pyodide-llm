// T1797: Unit tests for small-model (stories260K / stories15M) thread-count auto-cap
// in src/runtime/worker/pool.ts.

import { describe, expect, it } from "vitest";

// pool.ts references `self` in sharedWanted(); provide globalThis as self in Node test env.
if (typeof globalThis.self === "undefined") {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true, writable: true });
}

const pool = await import("../../src/runtime/worker/pool.ts");

const {
  TINY_MODEL_MAX_BYTES,
  SMALL_MODEL_MAX_BYTES,
  COMPACT_MODEL_MAX_BYTES,
  smallModelThreadCap,
  recommendedThreadCountForModel,
  spawnWorkerPoolWithDegradation,
} = pool;

const MiB = 1024 * 1024;
const STORIES_260K_BYTES = 1_081_600; // ~1.03 MiB fp32
const STORIES_15M_Q8_BYTES = 15 * MiB; // ~15 MiB quantized
const STORIES_15M_FP32_BYTES = 60 * MiB; // ~60 MiB fp32

describe("smallModelThreadCap (T1797)", () => {
  it("caps tiny models (stories260K, 0 bytes, up to TINY_MODEL_MAX_BYTES) to 1 thread", () => {
    expect(smallModelThreadCap(0)).toBe(1);
    expect(smallModelThreadCap(STORIES_260K_BYTES)).toBe(1);
    expect(smallModelThreadCap(TINY_MODEL_MAX_BYTES)).toBe(1);
  });

  it("caps small models (stories15M quantized, up to SMALL_MODEL_MAX_BYTES) to 2 threads", () => {
    expect(smallModelThreadCap(TINY_MODEL_MAX_BYTES + 1)).toBe(2);
    expect(smallModelThreadCap(STORIES_15M_Q8_BYTES)).toBe(2);
    expect(smallModelThreadCap(SMALL_MODEL_MAX_BYTES)).toBe(2);
  });

  it("caps compact models (stories15M fp32, up to COMPACT_MODEL_MAX_BYTES) to 4 threads", () => {
    expect(smallModelThreadCap(SMALL_MODEL_MAX_BYTES + 1)).toBe(4);
    expect(smallModelThreadCap(STORIES_15M_FP32_BYTES)).toBe(4);
    expect(smallModelThreadCap(COMPACT_MODEL_MAX_BYTES)).toBe(4);
  });

  it("returns null (uncapped) for medium and large models above COMPACT_MODEL_MAX_BYTES", () => {
    expect(smallModelThreadCap(COMPACT_MODEL_MAX_BYTES + 1)).toBeNull();
    expect(smallModelThreadCap(256 * MiB)).toBeNull();
    expect(smallModelThreadCap(2 * 1024 * MiB)).toBeNull();
  });

  it("rejects negative, NaN, and infinite modelBytes", () => {
    expect(() => smallModelThreadCap(-1)).toThrow(/Invalid modelBytes/);
    expect(() => smallModelThreadCap(Number.NaN)).toThrow(/Invalid modelBytes/);
    expect(() => smallModelThreadCap(Number.POSITIVE_INFINITY)).toThrow(/Invalid modelBytes/);
    expect(() => smallModelThreadCap(Number.NEGATIVE_INFINITY)).toThrow(/Invalid modelBytes/);
  });
});

describe("recommendedThreadCountForModel (T1797)", () => {
  it("caps stories260K to 1 thread even on high-core machines", () => {
    expect(recommendedThreadCountForModel(8, STORIES_260K_BYTES)).toBe(1);
    expect(recommendedThreadCountForModel(16, STORIES_260K_BYTES, 32)).toBe(1);
    expect(recommendedThreadCountForModel(1, STORIES_260K_BYTES, 4)).toBe(1);
  });

  it("caps stories15M quantized to <= 2 and fp32 to <= 4 without exceeding requestedThreads", () => {
    expect(recommendedThreadCountForModel(8, STORIES_15M_Q8_BYTES)).toBe(2);
    expect(recommendedThreadCountForModel(1, STORIES_15M_Q8_BYTES)).toBe(1);
    expect(recommendedThreadCountForModel(8, STORIES_15M_FP32_BYTES)).toBe(4);
    expect(recommendedThreadCountForModel(2, STORIES_15M_FP32_BYTES)).toBe(2);
    expect(recommendedThreadCountForModel(8, STORIES_15M_FP32_BYTES, 3)).toBe(3);
  });

  it("allows higher concurrency for medium and large models bounded by hardwareConcurrency", () => {
    expect(recommendedThreadCountForModel(8, 128 * MiB)).toBe(8);
    expect(recommendedThreadCountForModel(12, 512 * MiB, 8)).toBe(8);
    expect(recommendedThreadCountForModel(4, 1024 * MiB, 16)).toBe(4);
  });

  it("normalizes zero, negative, and fractional requestedThreads and hardwareConcurrency", () => {
    expect(recommendedThreadCountForModel(0, 512 * MiB)).toBe(1);
    expect(recommendedThreadCountForModel(-4, 512 * MiB)).toBe(1);
    expect(recommendedThreadCountForModel(5.9, 512 * MiB)).toBe(5);
    expect(recommendedThreadCountForModel(8, 512 * MiB, 3.8)).toBe(3);
  });

  it("rejects non-finite or invalid arguments with Error", () => {
    expect(() => recommendedThreadCountForModel(Number.NaN, STORIES_260K_BYTES)).toThrow(/Invalid requestedThreads/);
    expect(() => recommendedThreadCountForModel(Number.POSITIVE_INFINITY, STORIES_260K_BYTES)).toThrow(
      /Invalid requestedThreads/,
    );
    expect(() => recommendedThreadCountForModel(4, -10)).toThrow(/Invalid modelBytes/);
    expect(() => recommendedThreadCountForModel(4, Number.NaN)).toThrow(/Invalid modelBytes/);
    expect(() => recommendedThreadCountForModel(4, 128 * MiB, 0)).toThrow(/Invalid hardwareConcurrency/);
    expect(() => recommendedThreadCountForModel(4, 128 * MiB, -2)).toThrow(/Invalid hardwareConcurrency/);
    expect(() => recommendedThreadCountForModel(4, 128 * MiB, Number.NaN)).toThrow(/Invalid hardwareConcurrency/);
    expect(() => recommendedThreadCountForModel(4, 128 * MiB, Number.POSITIVE_INFINITY)).toThrow(
      /Invalid hardwareConcurrency/,
    );
  });
});

describe("spawnWorkerPoolWithDegradation modelBytes integration (T1797)", () => {
  it("spawns 0 helper workers for stories260K even when 8 threads are requested", async () => {
    let spawnCalls = 0;
    const result = await spawnWorkerPoolWithDegradation(
      8,
      async () => {
        spawnCalls += 1;
        return { terminate() {} };
      },
      { modelBytes: STORIES_260K_BYTES, hardwareConcurrency: 16 },
    );
    expect(spawnCalls).toBe(0);
    expect(result.workers).toHaveLength(0);
    expect(result.requestedThreads).toBe(1);
    expect(result.effectiveThreads).toBe(1);
    expect(result.degraded).toBe(false);
    expect(result.attempts).toBe(0);
    expect(result.errors).toEqual([]);
  });

  it("caps stories15M quantized to 2 threads (1 helper) and fp32 to 4 threads (3 helpers)", async () => {
    const q8 = await spawnWorkerPoolWithDegradation(
      8,
      async (idx) => ({ idx, terminate() {} }),
      { modelBytes: STORIES_15M_Q8_BYTES },
    );
    expect(q8.requestedThreads).toBe(2);
    expect(q8.effectiveThreads).toBe(2);
    expect(q8.workers).toHaveLength(1);
    expect(q8.degraded).toBe(false);

    const fp32 = await spawnWorkerPoolWithDegradation(
      8,
      async (idx) => ({ idx, terminate() {} }),
      { modelBytes: STORIES_15M_FP32_BYTES },
    );
    expect(fp32.requestedThreads).toBe(4);
    expect(fp32.effectiveThreads).toBe(4);
    expect(fp32.workers).toHaveLength(3);
    expect(fp32.degraded).toBe(false);
  });

  it("allows full thread count for large models and degrades cleanly if spawning fails", async () => {
    const terminated: number[] = [];
    const result = await spawnWorkerPoolWithDegradation(
      8,
      async (idx) => {
        if (idx >= 3) throw new Error("oom");
        return {
          terminate() {
            terminated.push(idx);
          },
        };
      },
      { modelBytes: 512 * MiB, hardwareConcurrency: 8, retriesPerLevel: 0 },
    );
    expect(result.requestedThreads).toBe(8);
    expect(result.effectiveThreads).toBe(4);
    expect(result.workers).toHaveLength(3);
    expect(result.degraded).toBe(true);
    expect(terminated).toEqual([0, 1, 2]);
  });

  it("validates hardwareConcurrency even when modelBytes is omitted", async () => {
    await expect(
      spawnWorkerPoolWithDegradation(4, async () => ({ terminate() {} }), { hardwareConcurrency: 0 }),
    ).rejects.toThrow(/Invalid hardwareConcurrency/);
  });
});
