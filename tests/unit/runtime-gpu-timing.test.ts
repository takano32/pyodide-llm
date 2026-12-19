// tests/unit/runtime-gpu-timing.test.ts (T1820):
// Unit & contract tests for src/runtime/gpu/timing.ts.
import { describe, expect, it } from "vitest";
import {
  MAX_TIMESTAMP_DELTA_NS,
  MOST_PASSES,
  PAIRS,
  ROUNDS,
  TIMED_MS,
  type RoundsModel,
  type TimestampQueryBufferLike,
  type TimestampQueryDeviceLike,
  type TimestampResolveEncoderLike,
  type TimingModel,
  convertTimestampDeltaNsToMs,
  createTimestampQueryCollector,
  pairedMs,
  resolveTimingSource,
  roundsMs,
  summarizeCoarseSamples,
  supportsTimestampQuery,
  withTimestampQueryCollector,
} from "../../src/runtime/gpu/timing.ts";
import { gpuMarkdown, layerStepsTable } from "../../src/bench.ts";

type FakeCmd = { readonly label: string };

function makeFakeTimingModel(opts: {
  fallback?: boolean;
  onSubmit?: () => void;
  stepMs: () => number;
}): TimingModel<FakeCmd> {
  let clock = 0;
  return {
    fallback: opts.fallback ?? false,
    now: () => clock,
    device: {
      queue: {
        submit: () => {
          opts.onSubmit?.();
        },
        onSubmittedWorkDone: async () => {
          clock += opts.stepMs();
          return undefined;
        },
      },
    },
  };
}

describe("summarizeCoarseSamples", () => {
  it("handles empty, all-non-finite, zero, and single-element inputs cleanly", () => {
    expect(summarizeCoarseSamples([])).toEqual({ medianMs: 0, iqrMs: 0, jitterRatio: 0, validCount: 0 });
    expect(summarizeCoarseSamples([Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY])).toEqual({
      medianMs: 0,
      iqrMs: 0,
      jitterRatio: 0,
      validCount: 0,
    });
    expect(summarizeCoarseSamples([0, 0, 0])).toEqual({ medianMs: 0, iqrMs: 0, jitterRatio: 0, validCount: 3 });
    expect(summarizeCoarseSamples([4.5])).toEqual({ medianMs: 4.5, iqrMs: 0, jitterRatio: 0, validCount: 1 });
  });

  it("filters negative outliers and computes median, IQR, and jitterRatio accurately", () => {
    const summary = summarizeCoarseSamples([-10, Number.NaN, 2, 4, 6, 8]);
    expect(summary.validCount).toBe(4);
    expect(summary.medianMs).toBe(5);
    expect(summary.iqrMs).toBe(4);
    expect(summary.jitterRatio).toBeCloseTo(0.8, 6);
  });

  it("clamps all-negative degenerate noise to 0", () => {
    const summary = summarizeCoarseSamples([-3, -1]);
    expect(summary.validCount).toBe(2);
    expect(summary.medianMs).toBe(0);
    expect(summary.iqrMs).toBe(0);
    expect(summary.jitterRatio).toBe(0);
  });
});

describe("pairedMs", () => {
  it("returns empty array immediately for empty items without touching GPU queue", async () => {
    let submitted = 0;
    const model = makeFakeTimingModel({
      onSubmit: () => {
        submitted += 1;
      },
      stepMs: () => 1,
    });
    const out = await pairedMs(model, [], () => ({ label: "unused" }));
    expect(out).toEqual([]);
    expect(submitted).toBe(0);
    expect(TIMED_MS).toBeGreaterThan(0);
    expect(MOST_PASSES).toBeGreaterThanOrEqual(1);
    expect(PAIRS).toBeGreaterThanOrEqual(1);
  });

  it("clamps pass doubling to non-power-of-two `most` cap", async () => {
    let pending = 0;
    const seenPasses: number[] = [];
    const model = makeFakeTimingModel({ stepMs: () => pending });

    const out = await pairedMs(
      model,
      ["k"],
      (_item, passes) => {
        seenPasses.push(passes);
        pending = 1 + passes * 0.5;
        return { label: `p-${passes}` };
      },
      3,
    );

    expect(out.length).toBe(1);
    expect(out[0]).toBeCloseTo(0.5, 4);
    // Warmup/doubling hits 1, 1, 2, then clamps at 3 (never 4); paired rounds submit (3, 6) / (6, 3)
    expect(seenPasses).toContain(3);
    expect(seenPasses).not.toContain(4);
    expect(Math.max(...seenPasses)).toBe(6);
  });

  it("uses a single round without doubling on fallback adapters", async () => {
    let pending = 0;
    const seenPasses: number[] = [];
    const model = makeFakeTimingModel({ fallback: true, stepMs: () => pending });

    const out = await pairedMs(model, ["a"], (_item, passes) => {
      seenPasses.push(passes);
      pending = 2 + passes * 3;
      return { label: `fb-${passes}` };
    });

    expect(out[0]).toBeCloseTo(3, 4);
    // 1 warm (1 pass) + 1 pair (1 pass, 2 passes)
    expect(seenPasses).toEqual([1, 1, 2]);
  });

  it("rejects invalid `most` bounds and propagates queue/record errors cleanly", async () => {
    const model = makeFakeTimingModel({ stepMs: () => 1 });
    await expect(pairedMs(model, ["a"], () => ({ label: "x" }), 0)).rejects.toThrow("Invalid most passes");
    await expect(pairedMs(model, ["a"], () => ({ label: "x" }), -4)).rejects.toThrow("Invalid most passes");
    await expect(pairedMs(model, ["a"], () => ({ label: "x" }), 2.5)).rejects.toThrow("Invalid most passes");
    await expect(pairedMs(model, ["a"], () => ({ label: "x" }), Number.NaN)).rejects.toThrow("Invalid most passes");

    const failingModel: TimingModel<FakeCmd> = {
      fallback: false,
      now: () => 0,
      device: {
        queue: {
          submit: () => {},
          onSubmittedWorkDone: async () => {
            throw new Error("GPUDevice lost");
          },
        },
      },
    };
    await expect(pairedMs(failingModel, ["a"], () => ({ label: "x" }))).rejects.toThrow("GPUDevice lost");
  });
});

describe("roundsMs", () => {
  it("returns empty array for empty items and computes median across ROUNDS", async () => {
    let clock = 0;
    const model: RoundsModel = { fallback: false, now: () => clock };

    expect(await roundsMs(model, [], async () => {})).toEqual([]);

    const durations = new Map<string, number[]>([
      ["fast", [99, 2, 10, 4]], // warmup=99, rounds=[2, 10, 4] -> median 4
      ["slow", [88, 12, 14, 16]], // warmup=88, rounds=[12, 14, 16] -> median 14
    ]);
    const calls = new Map<string, number>();

    const out = await roundsMs(model, ["fast", "slow"], async (item) => {
      const idx = calls.get(item) ?? 0;
      calls.set(item, idx + 1);
      clock += durations.get(item)?.[idx] ?? 0;
    });

    expect(calls.get("fast")).toBe(1 + ROUNDS);
    expect(calls.get("slow")).toBe(1 + ROUNDS);
    expect(out).toEqual([4, 14]);
  });

  it("runs only 1 timed round on fallback adapters and propagates run errors", async () => {
    let clock = 0;
    const model: RoundsModel = { fallback: true, now: () => clock };
    let count = 0;

    const out = await roundsMs(model, ["only"], async () => {
      count += 1;
      clock += count === 1 ? 50 : 7;
    });
    expect(count).toBe(2);
    expect(out).toEqual([7]);

    await expect(
      roundsMs(model, ["err"], async () => {
        throw new Error("shader dispatch failed");
      }),
    ).rejects.toThrow("shader dispatch failed");
  });
});

describe("T3160.1.3: WebGPU timestamp-query native timing & wall-clock fallback", () => {
  it("converts nanosecond timestamp deltas to ms and guards against disjoint/overflow values", () => {
    expect(convertTimestampDeltaNsToMs(1_000_000n, 2_500_000n)).toEqual({
      durationNs: 1_500_000,
      durationMs: 1.5,
      disjoint: false,
    });
    expect(convertTimestampDeltaNsToMs(500n, 500n)).toEqual({
      durationNs: 0,
      durationMs: 0,
      disjoint: false,
    });
    // Disjoint / inverted clock (end < start)
    expect(convertTimestampDeltaNsToMs(5_000_000n, 4_000_000n)).toEqual({
      durationNs: 0,
      durationMs: 0,
      disjoint: true,
    });
    // Overflow / wraparound exceeding MAX_TIMESTAMP_DELTA_NS
    expect(convertTimestampDeltaNsToMs(0n, MAX_TIMESTAMP_DELTA_NS + 1n)).toEqual({
      durationNs: 0,
      durationMs: 0,
      disjoint: true,
    });
    expect(convertTimestampDeltaNsToMs(0n, 0xffff_ffff_ffff_ffffn)).toEqual({
      durationNs: 0,
      durationMs: 0,
      disjoint: true,
    });
  });

  it("resolves timingSource cleanly for supported and unsupported devices", () => {
    expect(supportsTimestampQuery(null)).toBe(false);
    expect(resolveTimingSource(null)).toBe("wall-clock");
    expect(resolveTimingSource({ features: { has: () => false } })).toBe("wall-clock");
    expect(
      resolveTimingSource({
        features: { has: (name: string) => name === "timestamp-query" },
      }),
    ).toBe("wall-clock");

    const supportedDevice: TimestampQueryDeviceLike = {
      features: { has: (name: string) => name === "timestamp-query" },
      createQuerySet: () => ({ destroy: () => {} }),
      createBuffer: () => ({
        mapAsync: async () => {},
        getMappedRange: () => new ArrayBuffer(16),
        unmap: () => {},
        destroy: () => {},
      }),
    };
    expect(supportsTimestampQuery(supportedDevice)).toBe(true);
    expect(resolveTimingSource(supportedDevice)).toBe("timestamp-query");
  });

  it("collects native GPU timestamps, computes spanMs, guards disjoint samples, and destroys resources in finally", async () => {
    const raw = new ArrayBuffer(32);
    const dv = new DataView(raw);
    // Pass 0: 1.0 ms (1_000_000 -> 2_000_000 ns)
    dv.setBigUint64(0, 1_000_000n, true);
    dv.setBigUint64(8, 2_000_000n, true);
    // Pass 1: 0.75 ms (2_250_000 -> 3_000_000 ns), overall span = 2.0 ms
    dv.setBigUint64(16, 2_250_000n, true);
    dv.setBigUint64(24, 3_000_000n, true);

    let destroyed = 0;
    let unmapped = 0;
    let resolvedQueryCount = 0;
    let copiedBytes = 0;

    const makeBuffer = (): TimestampQueryBufferLike => ({
      async mapAsync() {},
      getMappedRange(offset = 0, size = raw.byteLength) {
        return raw.slice(offset, offset + size);
      },
      unmap() {
        unmapped += 1;
      },
      destroy() {
        destroyed += 1;
      },
    });

    const device: TimestampQueryDeviceLike = {
      features: { has: (name: string) => name === "timestamp-query" },
      createQuerySet() {
        return {
          destroy() {
            destroyed += 1;
          },
        };
      },
      createBuffer() {
        return makeBuffer();
      },
    };

    const encoder: TimestampResolveEncoderLike = {
      resolveQuerySet(_qs, _first, count) {
        resolvedQueryCount = count;
      },
      copyBufferToBuffer(_src, _srcOff, _dst, _dstOff, size) {
        copiedBytes = size;
      },
    };

    const report = await withTimestampQueryCollector(
      device,
      async (collector) => {
        expect(collector.supported).toBe(true);
        expect(collector.timingSource).toBe("timestamp-query");
        expect(collector.timestampWritesFor("layer0")).toBeDefined();
        expect(collector.timestampWritesFor("layer1")).toBeDefined();
        collector.resolve(encoder);
        return collector.readResults();
      },
      4,
    );

    expect(resolvedQueryCount).toBe(4);
    expect(copiedBytes).toBe(32);
    expect(report.timingSource).toBe("timestamp-query");
    expect(report.disjoint).toBe(false);
    expect(report.totalMs).toBeCloseTo(1.75, 6);
    expect(report.spanMs).toBeCloseTo(2.0, 6);
    expect(unmapped).toBe(1);
    expect(destroyed).toBe(3);

    // Disjoint / inverted sample marks report.disjoint = true and clamps pass duration to 0
    dv.setBigUint64(0, 9_000_000n, true);
    dv.setBigUint64(8, 1_000_000n, true);
    const disjointReport = await withTimestampQueryCollector(
      device,
      async (collector) => {
        collector.timestampWritesFor("inverted");
        collector.resolve(encoder);
        return collector.readResults();
      },
      2,
    );
    expect(disjointReport.disjoint).toBe(true);
    expect(disjointReport.passes[0]?.disjoint).toBe(true);
    expect(disjointReport.passes[0]?.durationMs).toBe(0);
    expect(disjointReport.totalMs).toBe(0);

    // Resource cleanup in finally even when callback throws
    destroyed = 0;
    await expect(
      withTimestampQueryCollector(
        device,
        async () => {
          throw new Error("pass failed");
        },
        2,
      ),
    ).rejects.toThrow("pass failed");
    expect(destroyed).toBe(3);
  });

  it("falls back cleanly to wall-clock when timestamp-query is unsupported or createQuerySet/createBuffer throws", async () => {
    let querySetDestroyed = 0;
    const throwingCreateQuerySetDevice: TimestampQueryDeviceLike = {
      features: { has: (name: string) => name === "timestamp-query" },
      createQuerySet() {
        throw new Error("timestamp query disabled by driver policy");
      },
      createBuffer() {
        return {
          mapAsync: async () => {},
          getMappedRange: () => new ArrayBuffer(16),
          unmap: () => {},
          destroy: () => {},
        };
      },
    };

    const collector1 = createTimestampQueryCollector(throwingCreateQuerySetDevice, 4);
    expect(collector1.supported).toBe(false);
    expect(collector1.mode).toBe("fallback");
    expect(collector1.timingSource).toBe("wall-clock");
    expect(collector1.timestampWritesFor("pass")).toBeUndefined();
    collector1.recordFallbackPass("pass", 3.25);
    const report1 = await collector1.readResults();
    expect(report1.timingSource).toBe("wall-clock");
    expect(report1.totalMs).toBeCloseTo(3.25, 6);
    expect(report1.spanMs).toBeCloseTo(3.25, 6);
    expect(report1.disjoint).toBe(false);
    collector1.destroy();

    // If createBuffer throws after createQuerySet succeeded, querySet is destroyed cleanly
    const throwingCreateBufferDevice: TimestampQueryDeviceLike = {
      features: { has: (name: string) => name === "timestamp-query" },
      createQuerySet() {
        return {
          destroy() {
            querySetDestroyed += 1;
          },
        };
      },
      createBuffer() {
        throw new Error("OOM allocating timestamp resolve buffer");
      },
    };
    const collector2 = createTimestampQueryCollector(throwingCreateBufferDevice, 4);
    expect(collector2.supported).toBe(false);
    expect(collector2.timingSource).toBe("wall-clock");
    expect(querySetDestroyed).toBe(1);
    collector2.destroy();
  });

  it("surfaces timingSource and disjoint notes cleanly in /benchmark/ Markdown tables", () => {
    const mdNative = gpuMarkdown(
      {
        info: {
          name: "the adapter",
          result: {
            worker: true,
            adapter: "mock · gpu",
            fallback: false,
            maxStorageBufferBindingSize: 2 ** 30,
            maxBufferSize: 2 ** 31,
            maxComputeWorkgroupStorageSize: 32768,
            maxComputeInvocationsPerWorkgroup: 256,
            subgroupSizes: [32, 32],
            features: ["shader-f16", "subgroups", "timestamp-query"],
            wgsl: [],
            packed: true,
            timingSource: "timestamp-query",
          },
        },
        bandwidth: [],
        token: [],
      },
      { microseconds: 10 },
      undefined,
      undefined,
    ).markdown;
    expect(mdNative.split("\n")[0]).toContain("timing timestamp-query");

    const mdFallback = gpuMarkdown(
      {
        info: {
          name: "the adapter",
          result: {
            worker: true,
            adapter: "mock · gpu",
            fallback: false,
            maxStorageBufferBindingSize: 2 ** 30,
            maxBufferSize: 2 ** 31,
            maxComputeWorkgroupStorageSize: 32768,
            maxComputeInvocationsPerWorkgroup: 256,
            subgroupSizes: null,
            features: [],
            wgsl: [],
            packed: false,
            timingSource: "wall-clock",
          },
        },
        bandwidth: [],
        token: [],
      },
      { microseconds: 10 },
      undefined,
      undefined,
    ).markdown;
    expect(mdFallback.split("\n")[0]).toContain("timing wall-clock");

    const fallbackSteps = layerStepsTable(
      {
        name: "the steps of a layer",
        result: {
          model: "Llama 3.2 1B",
          pos: 127,
          layers: 16,
          copies: 2,
          GB: 0.0684,
          dp4a: false,
          chosen: { by: "packed" },
          forms: [],
          steps: [],
          lengths: {},
          timestamps: {
            timingSource: "wall-clock",
            none: "this device gives no timestamp-query (the GPU's own clock) to this page",
          },
        },
      },
      undefined,
      undefined,
    ).join("\n");
    expect(fallbackSteps).toContain("(timing source: wall-clock)");

    const disjointSteps = layerStepsTable(
      {
        name: "the steps of a layer",
        result: {
          model: "Llama 3.2 1B",
          pos: 127,
          layers: 16,
          copies: 2,
          GB: 0.0684,
          dp4a: false,
          chosen: { by: "packed" },
          forms: [{ form: "llama.cpp, fused (T150)", check: "a", normApart: false, dispatches: 5, ms: 2.0 }],
          steps: [],
          lengths: {},
          timestamps: {
            timingSource: "timestamp-query",
            disjoint: true,
            layers: 32,
            rounds: 5,
            forms: [{ form: "llama.cpp, fused (T150)", ms: 1.9, span: 1.95 }],
          },
        },
      },
      undefined,
      undefined,
    ).join("\n");
    expect(disjointSteps).toContain("disjoint/overflow GPU timestamp samples were discarded");
  });
});
