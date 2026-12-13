// tests/unit/gpu-sampling-readback.test.ts (T1896): Unit tests for compareSamplingReadback in src/runtime/shaders/sample.ts
import { describe, expect, it } from "vitest";
import { SAMPLE, compareSamplingReadback } from "../../src/runtime/shaders/sample.ts";

describe("compareSamplingReadback byte-savings and speedup ratios", () => {
  it("quantifies 4B argmax and default topK=1 readback savings for typical LLM vocab sizes", () => {
    const cases = [
      { vocabSize: 32_000, expectedFullBytes: 128_000 },
      { vocabSize: 128_256, expectedFullBytes: 513_024 },
      { vocabSize: 256_000, expectedFullBytes: 1_024_000 },
    ] as const;

    for (const c of cases) {
      const res = compareSamplingReadback(c.vocabSize);
      expect(res.fullLogitsBytes).toBe(c.expectedFullBytes);
      expect(res.gpuArgmaxBytes).toBe(4);
      expect(res.gpuTopKBytes).toBe(8);
      expect(res.argmaxReductionRatio).toBe(c.vocabSize);
      expect(res.topKReductionRatio).toBe(c.vocabSize / 2);
    }
  });

  it("computes exact top-k readback bytes (8B/entry) and reduction ratios for realistic topK values", () => {
    const llama2 = compareSamplingReadback(32_000, 40);
    expect(llama2.fullLogitsBytes).toBe(128_000);
    expect(llama2.gpuArgmaxBytes).toBe(4);
    expect(llama2.gpuTopKBytes).toBe(320);
    expect(llama2.argmaxReductionRatio).toBe(32_000);
    expect(llama2.topKReductionRatio).toBe(400);

    const llama3 = compareSamplingReadback(128_256, 64);
    expect(llama3.fullLogitsBytes).toBe(513_024);
    expect(llama3.gpuTopKBytes).toBe(512);
    expect(llama3.argmaxReductionRatio).toBe(128_256);
    expect(llama3.topKReductionRatio).toBeCloseTo(1002, 10);

    const gemma = compareSamplingReadback(256_000, 50);
    expect(gemma.fullLogitsBytes).toBe(1_024_000);
    expect(gemma.gpuTopKBytes).toBe(400);
    expect(gemma.argmaxReductionRatio).toBe(256_000);
    expect(gemma.topKReductionRatio).toBe(2_560);
  });

  it("handles boundary values vocabSize=1, topK=vocabSize, and break-even topK=vocabSize/2", () => {
    const tiny = compareSamplingReadback(1);
    expect(tiny).toEqual({
      fullLogitsBytes: 4,
      gpuArgmaxBytes: 4,
      gpuTopKBytes: 8,
      argmaxReductionRatio: 1,
      topKReductionRatio: 0.5,
    });

    const fullTopK = compareSamplingReadback(100, 100);
    expect(fullTopK.fullLogitsBytes).toBe(400);
    expect(fullTopK.gpuTopKBytes).toBe(800);
    expect(fullTopK.topKReductionRatio).toBe(0.5);

    const breakEven = compareSamplingReadback(100, 50);
    expect(breakEven.fullLogitsBytes).toBe(400);
    expect(breakEven.gpuTopKBytes).toBe(400);
    expect(breakEven.topKReductionRatio).toBe(1);
  });

  it("rejects invalid vocabSize values", () => {
    for (const badVocab of [0, -1, -32_000, 32.5, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => compareSamplingReadback(badVocab)).toThrow(/vocabSize/);
    }
    expect(() => compareSamplingReadback(Number.MAX_SAFE_INTEGER)).toThrow(/safe integer range/);
  });

  it("rejects invalid or out-of-range topK values", () => {
    for (const badTopK of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 32_001]) {
      expect(() => compareSamplingReadback(32_000, badTopK)).toThrow(/topK/);
    }
    expect(() => compareSamplingReadback(1, 2)).toThrow(/topK/);
  });

  it("preserves existing SAMPLE shader export", () => {
    expect(typeof SAMPLE).toBe("string");
    expect(SAMPLE).toContain("@compute @workgroup_size(WG_SIZE)");
  });
});
