import { describe, expect, it } from "vitest";
import {
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  MOE_ROUTER_TOPK,
  ergoMoeRouterParams,
  moeDownParams,
  moeExpertGateUpShader,
  moeExpertParams,
  moeRouteLikeCpu,
  moeRouterParams,
} from "../../src/runtime/shaders/moe.ts";

function hasBalancedBraces(wgsl: string): boolean {
  let depth = 0;
  for (const ch of wgsl) {
    if (ch === "{") depth += 1;
    else if (ch === "}") depth -= 1;
    if (depth < 0) return false;
  }
  return depth === 0;
}

describe("runtime/shaders/moe WGSL invariants, uniform builders, and CPU reference (T1841)", () => {
  it("generates valid WGSL with expected entry points, bindings, and activation expressions", () => {
    const silu = moeExpertGateUpShader({ activation: "silu" });
    const gelu = moeExpertGateUpShader({ activation: "gelu" });
    const relu2 = moeExpertGateUpShader({ activation: "relu2" });

    expect(silu).toContain("exp(-g)");
    expect(gelu).toContain("tanh(");
    expect(relu2).toContain("max(g, 0.0)");

    for (const shader of [MOE_ROUTER_TOPK, ERGO_MOE_ROUTER_TOPK, MOE_EXPERT_DOWN_ACCUM, silu, gelu, relu2]) {
      expect(shader).toContain("@compute @workgroup_size(64)");
      expect(shader).toContain("fn main(");
      expect(shader).not.toContain("undefined");
      expect(shader).not.toContain("NaN");
      expect(hasBalancedBraces(shader)).toBe(true);
    }

    // Verify all 6 bindings (0..5) exist in gate/up and down+accum shaders.
    for (const shader of [silu, MOE_EXPERT_DOWN_ACCUM]) {
      for (let b = 0; b <= 5; b++) {
        expect(shader).toContain(`@group(0) @binding(${b})`);
      }
    }
  });

  it("packs 16-byte aligned uniform buffers with exact field values", () => {
    const rp = moeRouterParams(128, 8, 2, true, 1024, 128, 4);
    expect(rp.byteLength).toBe(32);
    expect(Array.from(rp)).toEqual([128, 8, 2, 1, 1024, 128, 4, 0]);

    const erp = ergoMoeRouterParams(128, 16, 4, false, 2048, 256, 2, true, 2.5);
    expect(erp.byteLength).toBe(48);
    const erpU32 = new Uint32Array(erp.buffer);
    const erpF32 = new Float32Array(erp.buffer);
    expect(Array.from(erpU32.subarray(0, 8))).toEqual([128, 16, 4, 0, 2048, 256, 2, 1]);
    expect(erpF32[8]).toBeCloseTo(2.5, 6);

    const ep = moeExpertParams(64, 128, 8, 2, 65536, 64, 3, 5, true, 7.0, 1.702);
    expect(ep.byteLength).toBe(48);
    const epU32 = new Uint32Array(ep.buffer);
    const epF32 = new Float32Array(ep.buffer);
    expect(Array.from(epU32.subarray(0, 9))).toEqual([64, 128, 8, 2, 65536, 64, 3, 5, 1]);
    expect(epF32[9]).toBeCloseTo(7.0, 6);
    expect(epF32[10]).toBeCloseTo(1.702, 6);

    const dp = moeDownParams(64, 128, 8, 2, 128, true, 3, 5, true);
    expect(dp.byteLength).toBe(48);
    expect(Array.from(dp)).toEqual([64, 128, 8, 2, 128, 1, 3, 5, 1, 0, 0, 0]);

    // Upper u32 boundary (0xFFFF_FFFF) succeeds for offsets/layers.
    const maxOffset = 0xffff_ffff;
    expect(moeRouterParams(64, 4, 1, false, maxOffset, 64, 1)[4]).toBe(maxOffset);
    expect(moeDownParams(64, 64, 4, 1, 64, false, 1, maxOffset)[7]).toBe(maxOffset);
  });

  it("rejects out-of-range u32 uniforms, topK > experts, stride < dim, and non-finite scalingFactor", () => {
    const overU32 = 0x1_0000_0000;

    // Router uniforms
    expect(() => moeRouterParams(0, 8, 2, true, 0, 64, 1)).toThrow("Invalid MoE uniform dim");
    expect(() => moeRouterParams(64, 2, 3, true, 0, 64, 1)).toThrow("exceeds experts");
    expect(() => moeRouterParams(64, 8, 2, true, -1, 64, 1)).toThrow("Invalid MoE uniform layerOffset");
    expect(() => moeRouterParams(64, 8, 2, true, overU32, 64, 1)).toThrow("Invalid MoE uniform layerOffset");
    expect(() => moeRouterParams(64, 8, 2, true, 0, 32, 1)).toThrow("Invalid MoE uniform xStride");
    expect(() => moeRouterParams(64, 8, 2, true, 0, 64, 0)).toThrow("Invalid MoE uniform tokens");

    // Ergo router uniforms
    expect(() => ergoMoeRouterParams(64, 8, 2, true, 0, 64, 1, true, Number.NaN)).toThrow("scalingFactor");
    expect(() => ergoMoeRouterParams(64, 8, 2, true, 0, 64, 1, false, Number.POSITIVE_INFINITY)).toThrow(
      "scalingFactor",
    );
    expect(() => ergoMoeRouterParams(64, 2, 4, true, 0, 64, 1, false, 1.0)).toThrow("exceeds experts");

    // Expert & down uniforms
    expect(() => moeExpertParams(64, 0, 8, 2, 0, 64, 1, 0)).toThrow("Invalid MoE uniform expertDim");
    expect(() => moeExpertParams(64, 128, 8, 2, 0, 32, 1, 0)).toThrow("Invalid MoE uniform xStride");
    expect(() => moeExpertParams(64, 128, 8, 2, 0, 64, 1, -1)).toThrow("Invalid MoE uniform layer");
    expect(() => moeDownParams(64, 128, 8, 2, 32, true, 1, 0)).toThrow("Invalid MoE uniform outStride");
    expect(() => moeDownParams(64, 128, 8, 2, 64, true, 0, 0)).toThrow("Invalid MoE uniform tokens");
  });

  it("moeRouteLikeCpu handles ties, normTopK=true/false, topK=1/n, and large shifted logits stably", () => {
    // Deterministic lower-index tie-break with normalization.
    const tied = moeRouteLikeCpu(new Float32Array([0.1, 2.0, -1.0, 2.0, 0.5]), 2, true);
    expect(Array.from(tied.indices)).toEqual([1, 3]);
    expect(tied.weights[0]).toBeCloseTo(0.5, 6);
    expect(tied.weights[1]).toBeCloseTo(0.5, 6);

    // Without normalization, top-k weights sum to < 1 when topK < n.
    const unnorm = moeRouteLikeCpu(new Float32Array([0.0, 0.0, 0.0, 0.0]), 2, false);
    expect(Array.from(unnorm.indices)).toEqual([0, 1]);
    expect(unnorm.weights[0]).toBeCloseTo(0.25, 6);
    expect(unnorm.weights[1]).toBeCloseTo(0.25, 6);

    // topK === n selects all experts in descending order and sums to 1.
    const all = moeRouteLikeCpu(new Float32Array([1.0, 3.0, 2.0]), 3, true);
    expect(Array.from(all.indices)).toEqual([1, 2, 0]);
    expect(all.weights[0] + all.weights[1] + all.weights[2]).toBeCloseTo(1.0, 6);

    // Large magnitude logits remain numerically finite (max-subtraction prevents exp overflow).
    const shifted = moeRouteLikeCpu(new Float32Array([1000.0, 1001.0, 999.0]), 2, true);
    expect(Array.from(shifted.indices)).toEqual([1, 0]);
    expect(Number.isFinite(shifted.weights[0])).toBe(true);
    expect(shifted.weights[0] + shifted.weights[1]).toBeCloseTo(1.0, 6);
  });

  it("moeRouteLikeCpu rejects empty logits, invalid topK, and non-finite logits", () => {
    expect(() => moeRouteLikeCpu(new Float32Array(0), 1, true)).toThrow("at least one expert logit");
    expect(() => moeRouteLikeCpu(new Float32Array([1, 2]), 0, true)).toThrow("Invalid moeRouteLikeCpu topK");
    expect(() => moeRouteLikeCpu(new Float32Array([1, 2]), -1, true)).toThrow("Invalid moeRouteLikeCpu topK");
    expect(() => moeRouteLikeCpu(new Float32Array([1, 2]), 3, true)).toThrow("Invalid moeRouteLikeCpu topK");
    expect(() => moeRouteLikeCpu(new Float32Array([1, 2]), 1.5, true)).toThrow("Invalid moeRouteLikeCpu topK");
    expect(() => moeRouteLikeCpu(new Float32Array([1, Number.NaN]), 1, true)).toThrow("expected finite number");
    expect(() => moeRouteLikeCpu(new Float32Array([Number.POSITIVE_INFINITY, 0]), 1, true)).toThrow(
      "expected finite number",
    );
    expect(() => moeRouteLikeCpu(new Float32Array([Number.NEGATIVE_INFINITY, 0]), 1, true)).toThrow(
      "expected finite number",
    );
  });
});
