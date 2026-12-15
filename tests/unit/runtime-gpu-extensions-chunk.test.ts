import { describe, expect, it } from "vitest";
import {
  type DestroyableGpuResource,
  destroyExtensionResources,
  ERGO_MOE_ROUTER_TOPK,
  ERGO_PER_DIM_RESIDUAL,
  EXTENSION_SHADER_NAMES,
  GATED_RESIDUAL_MIX,
  KV_Q8_0_ATTN,
  MOE_EXPERT_DOWN_ACCUM,
  MOE_ROUTER_TOPK,
  MXFP4_INTERLEAVED_MATVEC,
  MXFP4_MATMUL,
  MXFP4_MATVEC,
  type MoeGateUpActivation,
  moeExpertGateUpShader,
  resolveExtensionShader,
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  VIT_ATTN,
  VIT_PATCH_EMBED,
  validateExtensionWgsl,
} from "../../src/runtime/gpu/extensions-chunk.ts";

describe("extensions-chunk WGSL compatibility audit", () => {
  it("exports all 14 named extension shaders and passes Dawn/naga structural validation for each", () => {
    expect(EXTENSION_SHADER_NAMES).toHaveLength(14);

    const staticShaders: readonly [string, string][] = [
      ["VIT_PATCH_EMBED", VIT_PATCH_EMBED],
      ["VIT_ATTN", VIT_ATTN],
      ["MXFP4_MATVEC", MXFP4_MATVEC],
      ["MXFP4_MATMUL", MXFP4_MATMUL],
      ["MXFP4_INTERLEAVED_MATVEC", MXFP4_INTERLEAVED_MATVEC],
      ["MOE_ROUTER_TOPK", MOE_ROUTER_TOPK],
      ["ERGO_MOE_ROUTER_TOPK", ERGO_MOE_ROUTER_TOPK],
      ["MOE_EXPERT_DOWN_ACCUM", MOE_EXPERT_DOWN_ACCUM],
      ["SPARSE_BLOCK_INDEXER", SPARSE_BLOCK_INDEXER],
      ["SPARSE_FLASH_ATTN", SPARSE_FLASH_ATTN],
      ["GATED_RESIDUAL_MIX", GATED_RESIDUAL_MIX],
      ["ERGO_PER_DIM_RESIDUAL", ERGO_PER_DIM_RESIDUAL],
      ["KV_Q8_0_ATTN", KV_Q8_0_ATTN],
    ];

    for (const [name, source] of staticShaders) {
      const result = validateExtensionWgsl(name, source);
      expect(result.ok, `${name} failed validation: ${result.ok ? "" : result.issues.join("; ")}`).toBe(true);
      if (result.ok) {
        expect(result.entryPointCount).toBeGreaterThanOrEqual(1);
      }
    }

    const activations: readonly MoeGateUpActivation[] = ["silu", "gelu", "relu2"];
    for (const activation of activations) {
      const wgsl = moeExpertGateUpShader({ activation });
      const result = validateExtensionWgsl(`moeExpertGateUpShader:${activation}`, wgsl);
      expect(result.ok, `${activation} failed: ${result.ok ? "" : result.issues.join("; ")}`).toBe(true);
    }
  });

  it("resolves every shader in EXTENSION_SHADER_NAMES and handles dynamic activation options", () => {
    for (const name of EXTENSION_SHADER_NAMES) {
      const wgsl = resolveExtensionShader(name);
      expect(typeof wgsl).toBe("string");
      expect(wgsl.length).toBeGreaterThan(20);
      expect(validateExtensionWgsl(name, wgsl).ok).toBe(true);
    }

    const silu = resolveExtensionShader("moeExpertGateUpShader", { activation: "silu" });
    const gelu = resolveExtensionShader("moeExpertGateUpShader", { activation: "gelu" });
    const relu2 = resolveExtensionShader("moeExpertGateUpShader", { activation: "relu2" });
    expect(silu).toContain("exp(-g)");
    expect(gelu).toContain("tanh(");
    expect(relu2).toContain("max(g, 0.0)");
  });

  it("rejects malformed WGSL, oversized workgroup dimensions, non-finite literals, and invalid maxInvocations", () => {
    const empty = validateExtensionWgsl("empty", "   ");
    expect(empty.ok).toBe(false);

    const unbalanced = validateExtensionWgsl("unbalanced", "@compute @workgroup_size(64) fn main() { let x = 1; ");
    expect(unbalanced.ok).toBe(false);
    if (!unbalanced.ok) {
      expect(unbalanced.issues.some((msg) => msg.includes("Unbalanced braces"))).toBe(true);
    }

    const missingCompute = validateExtensionWgsl("no_compute", "@workgroup_size(64) fn main() {}");
    expect(missingCompute.ok).toBe(false);

    const tooBig = validateExtensionWgsl("too_big", "@compute @workgroup_size(16, 16, 2) fn main() {}", 256);
    expect(tooBig.ok).toBe(false);
    if (!tooBig.ok) {
      expect(tooBig.issues.some((msg) => msg.includes("exceed maxInvocations"))).toBe(true);
    }

    const zeroDim = validateExtensionWgsl("zero_dim", "@compute @workgroup_size(0) fn main() {}");
    expect(zeroDim.ok).toBe(false);

    const nanLiteral = validateExtensionWgsl("nan_lit", "@compute @workgroup_size(64) fn main() { let x = NaN; }");
    expect(nanLiteral.ok).toBe(false);
    if (!nanLiteral.ok) {
      expect(nanLiteral.issues.some((msg) => msg.includes("non-finite"))).toBe(true);
    }

    expect(() => validateExtensionWgsl("bad_limit", VIT_PATCH_EMBED, 0)).toThrow(/maxInvocations/);
    expect(() => validateExtensionWgsl("bad_limit", VIT_PATCH_EMBED, -1)).toThrow(/maxInvocations/);
    expect(() => validateExtensionWgsl("bad_limit", VIT_PATCH_EMBED, Number.NaN)).toThrow(/maxInvocations/);
  });

  it("safely destroys GPU resources and isolates individual destroy() failures", () => {
    const calls: string[] = [];
    const bufA: DestroyableGpuResource = {
      destroy() {
        calls.push("A");
      },
    };
    const bufFail: DestroyableGpuResource = {
      destroy() {
        calls.push("FAIL");
        throw new Error("device already lost");
      },
    };
    const bufB: DestroyableGpuResource = {
      destroy() {
        calls.push("B");
      },
    };

    const res = destroyExtensionResources([bufA, null, bufFail, undefined, bufB]);
    expect(calls).toEqual(["A", "FAIL", "B"]);
    expect(res.destroyed).toBe(2);
    expect(res.errors).toHaveLength(1);
    expect(res.errors[0].message).toBe("device already lost");

    const emptyRes = destroyExtensionResources([null, undefined]);
    expect(emptyRes).toEqual({ destroyed: 0, errors: [] });
  });
});
