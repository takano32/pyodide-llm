// tests/unit/runtime-gpu-timing.test.ts (T1820):
// Unit & contract tests for src/runtime/gpu/timing.ts.
import { describe, expect, it } from "vitest";
import {
  MOST_PASSES,
  PAIRS,
  ROUNDS,
  TIMED_MS,
  type RoundsModel,
  type TimingModel,
  pairedMs,
  roundsMs,
  summarizeCoarseSamples,
} from "../../src/runtime/gpu/timing.ts";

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
