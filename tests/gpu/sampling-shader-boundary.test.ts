// tests/gpu/sampling-shader-boundary.test.ts (T1051):
// Structural WGSL contract checks for sampling_primitives.wgsl / SAMPLE
// and numerical boundary tests for sampling (NaN, +/-Inf, ties, extreme logits, top-k/top-p/min-p, penalties).

import { describe, expect, it } from "vitest";
import { SAMPLE } from "../../src/runtime/shaders/sample.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { penalizeLikeCpu, sampleLikeCpu } from "../lib/likecpu.ts";

describe("T1051 GPU sampling WGSL modularization & numerical boundary tests", () => {
  it("sources SAMPLER_COMMON primitives from WGSL_MODULES.sampling_primitives", () => {
    expect(WGSL_MODULES.sampling_primitives).toContain("fn is_nan_magnitude(");
    expect(WGSL_MODULES.sampling_primitives).toContain("fn any_of(");
    expect(WGSL_MODULES.sampling_primitives).toContain("fn scan(");
    expect(WGSL_MODULES.sampling_primitives).toContain("fn best_of(");
    expect(SAMPLE).toContain("const BELOW_ONE = 0.99999994;");
    expect(SAMPLE).toContain("const NUCLEUS_FLOOR = 16.118095;");
    expect(SAMPLE).toContain("const INFINITY_BITS = 0x7f800000u;");
    expect(SAMPLE).toContain("workgroupUniformLoad(&uniform_word)");
  });

  it("refuses NaN, +Infinity, and all -Infinity logits cleanly", () => {
    expect(() => sampleLikeCpu(new Float32Array([1.0, Number.NaN, 0.5]), 0.8, 0.9, 0.5)).toThrow();
    expect(() => sampleLikeCpu(new Float32Array([1.0, Number.POSITIVE_INFINITY, 0.5]), 0.8, 0.9, 0.5)).toThrow();
    expect(() => sampleLikeCpu(new Float32Array([Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY]), 0.8, 0.9, 0.5)).toThrow();
    // Also refused under greedy (temperature = 0)
    expect(() => sampleLikeCpu(new Float32Array([Number.NaN, 2.0]), 0, 1.0, 0.5)).toThrow();
    expect(() => sampleLikeCpu(new Float32Array([Number.POSITIVE_INFINITY, 2.0]), 0, 1.0, 0.5)).toThrow();
  });

  it("never draws -Infinity masked tokens and resolves ties deterministically by lowest index", () => {
    const masked = new Float32Array([Number.NEGATIVE_INFINITY, 3.0, Number.NEGATIVE_INFINITY, 3.0]);
    // Greedy tie-break: index 1 beats index 3 (lowest index wins)
    expect(sampleLikeCpu(masked, 0, 1.0, 0.5)).toBe(1);
    // Stochastic draws over masked logits only ever return unmasked indices (1 or 3)
    for (const r of [0.0, 0.25, 0.5, 0.75, 0.99999994]) {
      const picked = sampleLikeCpu(masked, 1.0, 1.0, r);
      expect([1, 3]).toContain(picked);
    }
  });

  it("handles extreme logit magnitudes (+1e4, -1e4) without softmax overflow", () => {
    const huge = new Float32Array([10000.0, 10001.0, -10000.0, 9999.0]);
    expect(sampleLikeCpu(huge, 0, 1.0, 0.5)).toBe(1);
    const drawn = sampleLikeCpu(huge, 1.0, 0.9, 0.1);
    expect([0, 1, 3]).toContain(drawn);
  });

  it("enforces top_k = 1, tiny top_p, and high min_p boundaries cleanly", () => {
    const logits = new Float32Array([0.1, 2.5, 1.9, 1.8, -1.0]);
    for (const r of [0.0, 0.5, 0.99999994]) {
      expect(sampleLikeCpu(logits, 1.0, 1.0, r, 1, 0)).toBe(1);
      expect(sampleLikeCpu(logits, 1.0, 0.001, r, 0, 0)).toBe(1);
      expect(sampleLikeCpu(logits, 1.0, 1.0, r, 0, 0.99)).toBe(1);
    }
  });

  it("applies repetition and presence penalties with correct sign handling", () => {
    const base = new Float32Array([2.0, -2.0, 1.0]);
    const noop = new Float32Array(base);
    penalizeLikeCpu(noop, [0, 1], 1.0, 0.0);
    expect(Array.from(noop)).toEqual([2.0, -2.0, 1.0]);

    const penalized = new Float32Array(base);
    penalizeLikeCpu(penalized, [0, 1], 2.0, 0.5);
    // Positive logit divided by penalty then minus presence: 2.0 / 2.0 - 0.5 = 0.5
    // Negative logit multiplied by penalty then minus presence: -2.0 * 2.0 - 0.5 = -4.5
    expect(penalized[0]).toBeCloseTo(0.5, 5);
    expect(penalized[1]).toBeCloseTo(-4.5, 5);
    expect(penalized[2]).toBeCloseTo(1.0, 5);
  });
});
