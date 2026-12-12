import { describe, expect, it } from "vitest";
import { pairedMs, summarizeCoarseSamples } from "../../src/runtime/gpu/timing.ts";
import type { Model } from "../../src/runtime/gpu/device.ts";

describe("T1069 onSubmittedWorkDone coarse profiler accuracy", () => {
  it("rejects negative OS-stall spikes and computes accurate median and IQR", () => {
    // A single negative glitch from an OS stall on the `once` submission must not drag median negative
    const stats = summarizeCoarseSamples([-4.5, 1.2, 1.25, 1.3, 9.8]);
    expect(stats.validCount).toBe(4);
    expect(stats.medianMs).toBeCloseTo(1.275, 6);
    expect(stats.iqrMs).toBeGreaterThanOrEqual(0);
    expect(stats.jitterRatio).toBeGreaterThanOrEqual(0);

    // All-negative degenerate noise clamps safely to 0
    expect(summarizeCoarseSamples([-2.0, -0.5]).medianMs).toBe(0);
    expect(summarizeCoarseSamples([]).validCount).toBe(0);
  });

  it("cancels submission overhead and linear thermal drift via alternating (n, 2n)/(2n, n) rounds", async () => {
    let clock = 0;
    let callIdx = 0;
    const passCosts = new Map<string, number>([
      ["fast", 0.5],
      ["slow", 1.2],
    ]);
    const recordedOrder: Array<{ item: string; passes: number }> = [];

    let pendingDuration = 0;
    const fakeModel = {
      fallback: false,
      now: () => clock,
      device: {
        queue: {
          submit: () => {},
          onSubmittedWorkDone: async () => {
            clock += pendingDuration;
            pendingDuration = 0;
          },
        },
      },
    } as unknown as Model;

    const results = await pairedMs(
      fakeModel,
      ["fast", "slow"],
      (item, passes) => {
        recordedOrder.push({ item, passes });
        // Fixed 4ms submission overhead + 0.02ms linear thermal drift per call + true pass cost
        const overhead = 4.0 + callIdx * 0.02;
        callIdx += 1;
        pendingDuration = overhead + passes * (passCosts.get(item) ?? 1);
        return {} as unknown as GPUCommandBuffer;
      },
      64,
    );

    expect(results[0]).toBeCloseTo(0.5, 1);
    expect(results[1]).toBeCloseTo(1.2, 1);
    expect(results[0]!).toBeLessThan(results[1]!);
    // Verify alternating order occurred (some pairs submitted 2n before n)
    const hasReversed = recordedOrder.some(
      (entry, idx) => idx > 0 && entry.item === recordedOrder[idx - 1]!.item && entry.passes * 2 === recordedOrder[idx - 1]!.passes,
    );
    expect(hasReversed).toBe(true);
  });
});
