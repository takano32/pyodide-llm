// tests/unit/runtime-forward-choice.test.ts (T1708):
// Unit & contract tests for src/runtime/forward/choice.ts (promptTimes, tokenTimes, gpuLine, lowerMedian).

import { describe, expect, it } from "vitest";
import {
  BETTER,
  GPU_BLOCK,
  GPU_END_MS,
  GPU_RECHECK,
  GPU_TOKENS,
  gpuLine,
  lowerMedian,
  PROMPTS_CPU,
  PROMPTS_GPU,
  PROMPTS_UNTIMED,
  promptTimes,
  STOPS_MOST,
  TOKEN_RECHECK,
  tokenTimes,
} from "../../src/runtime/forward/choice.ts";

describe("runtime/forward/choice constants & lowerMedian (T1708)", () => {
  it("exports expected scheduling constants", () => {
    expect(GPU_END_MS).toBe(5000);
    expect(GPU_BLOCK).toBe(64);
    expect(GPU_TOKENS).toBe(4);
    expect(GPU_RECHECK).toBe(8);
    expect(TOKEN_RECHECK).toBe(4);
    expect(STOPS_MOST).toBe(8);
    expect(BETTER).toBe(0.95);
  });

  it("computes lowerMedian without mutating input and ignores non-finite values", () => {
    const input = [40, 10, 30, 20];
    expect(lowerMedian(input)).toBe(20);
    expect(input).toEqual([40, 10, 30, 20]);
    expect(lowerMedian([50, 10, 30])).toBe(30);
    expect(lowerMedian([Number.NaN, 12, Number.POSITIVE_INFINITY, 8])).toBe(8);
    expect(Number.isNaN(lowerMedian([]))).toBe(true);
    expect(Number.isNaN(lowerMedian([Number.NaN, Number.NEGATIVE_INFINITY]))).toBe(true);
  });
});

describe("promptTimes state transitions & boundary guards (T1708)", () => {
  it("returns null before GPU startup or before TIMED CPU samples", () => {
    const pt = promptTimes();
    expect(pt.of(16, 4)).toBeNull();
    expect(pt.threshold(64, 4)).toBeNull();

    pt.started([
      { count: 16, ms: 20 },
      { count: 64, ms: 44 },
    ]);
    pt.cpu(4, 1.0); // only 1 sample (< TIMED = 2)
    expect(pt.of(64, 4)).toBeNull();

    pt.cpu(4, 1.0); // 2nd sample -> verdict available
    const verdict = pt.of(64, 4);
    expect(verdict).not.toBeNull();
    expect(verdict?.cpu).toBeCloseTo(64);
    expect(verdict?.gpu).toBeCloseTo(44);
    expect(verdict?.faster).toBe(true);
  });

  it("computes threshold crossover and handles always-slower GPU", () => {
    const pt = promptTimes();
    // GPU line: fixed = 12, perToken = 0.5 -> at 16: 20ms, at 64: 44ms
    pt.started([
      { count: 64, ms: 44 }, // reversed order must still sort cleanly
      { count: 16, ms: 20 },
    ]);
    pt.cpu(4, 1.0);
    pt.cpu(4, 1.0);
    // GPU faster when 12 + 0.5*n < 0.95*n => 12 < 0.45*n => n >= 27
    expect(pt.threshold(64, 4)).toBe(27);

    // If GPU slows down 5x via real-run ratio scaling, threshold exceeds most
    for (let i = 0; i < 5; i++) pt.gpu(64, 220);
    expect(pt.threshold(64, 4)).toBe(65);
  });

  it("handles empty/corrupted started() blocks and ignores invalid timing samples", () => {
    const pt = promptTimes();
    pt.started([]);
    pt.cpu(4, 1.0);
    pt.cpu(4, 1.0);
    expect(pt.of(16, 4)).toBeNull();

    pt.started([
      { count: 0, ms: 10 },
      { count: -4, ms: 20 },
      { count: 16, ms: Number.NaN },
      { count: 64, ms: -5 },
    ]);
    expect(pt.of(16, 4)).toBeNull();

    // Valid startup followed by corrupted cpu/gpu samples must not poison verdict
    pt.started([{ count: 16, ms: 10 }]);
    pt.cpu(4, Number.NaN);
    pt.cpu(4, -2);
    pt.cpu(0, 1.0);
    pt.cpu(-2, 1.0);
    pt.cpu(1.5, 1.0);
    pt.gpu(0, 10);
    pt.gpu(16, Number.POSITIVE_INFINITY);
    pt.gpu(16, -1);

    const v = pt.of(16, 4);
    expect(v).not.toBeNull();
    expect(v?.cpu).toBeCloseTo(16);
    expect(v?.gpu).toBeCloseTo(10);
    expect(v?.faster).toBe(true);

    // Invalid query arguments return null cleanly
    expect(pt.of(0, 4)).toBeNull();
    expect(pt.of(-8, 4)).toBeNull();
    expect(pt.of(Number.NaN, 4)).toBeNull();
    expect(pt.of(16, 0)).toBeNull();
    expect(pt.threshold(0, 4)).toBeNull();
    expect(pt.threshold(Number.NaN, 4)).toBeNull();
  });
});

describe("tokenTimes state transitions & boundary guards (T1708)", () => {
  it("tracks per-thread CPU and GPU rolling windows and rejects corrupted samples", () => {
    const tt = tokenTimes();
    expect(tt.of(4)).toBeNull();

    tt.cpu(4, 20);
    tt.gpu(10);
    expect(tt.of(4)).toBeNull(); // still only 1 CPU sample

    tt.cpu(4, 20);
    expect(tt.of(4)).toEqual({ cpu: 20, gpu: 10, faster: true });
    expect(tt.of(8)).toBeNull(); // separate thread bucket

    // Corrupted samples are ignored
    tt.cpu(4, Number.NaN);
    tt.cpu(4, -5);
    tt.cpu(0, 1);
    tt.gpu(Number.POSITIVE_INFINITY);
    tt.gpu(-1);
    expect(tt.of(4)).toEqual({ cpu: 20, gpu: 10, faster: true });

    // Rolling window (KEEP=5): push 5 slow GPU samples -> flips verdict to CPU
    for (let i = 0; i < 5; i++) tt.gpu(25);
    expect(tt.of(4)).toEqual({ cpu: 20, gpu: 25, faster: false });
    expect(tt.of(0)).toBeNull();
    expect(tt.of(-1)).toBeNull();
  });
});

describe("gpuLine status formatting (T1708)", () => {
  it("formats combined and fallback status strings accurately", () => {
    expect(gpuLine(null, "gpu")).toBeNull();
    expect(gpuLine(undefined, "gpu")).toBeUndefined();
    expect(gpuLine(PROMPTS_GPU, null)).toBe(PROMPTS_GPU);
    expect(gpuLine(PROMPTS_UNTIMED, "untimed")).toBe("WebGPU where it is faster than the CPU");
    expect(gpuLine(PROMPTS_GPU, "gpu")).toBe("prompts and answers on WebGPU");
    expect(gpuLine(PROMPTS_CPU, "cpu")).toBe("prompts and answers on the CPU (faster here than WebGPU)");
    expect(gpuLine(PROMPTS_GPU, "why")).toBe("prompts on WebGPU, answers on the CPU");
    expect(gpuLine("prompts of 32 tokens and more on WebGPU", "cpu")).toBe(
      "prompts of 32 tokens and more on WebGPU, answers on the CPU (faster here)",
    );
  });
});
