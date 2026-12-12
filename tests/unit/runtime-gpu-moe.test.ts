import { describe, expect, it, vi } from "vitest";
import type { Moe } from "../../src/runtime/contracts/form.ts";
import {
  MOE_MAX_WORKGROUPS_PER_DIM,
  destroyMoe,
  moeBufferBytes,
  moeDispatchGrid,
  validateMoeConfig,
} from "../../src/runtime/gpu/moe.ts";
import {
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  MOE_ROUTER_TOPK,
  ergoMoeRouterParams,
  moeDownParams,
  moeExpertGateUpShader,
  moeExpertParams,
  moeRouterParams,
} from "../../src/runtime/shaders/moe.ts";

const SAMPLE_MOE: Moe = {
  experts: 8,
  top_k: 2,
  shared: 1,
  expert_dim: 128,
  shared_dim: 128,
  norm_topk: true,
};

describe("runtime/gpu/moe validation, sizing, dispatch grid, and cleanup (T1813)", () => {
  it("validates MoE dimensions and rejects invalid or non-finite configs", () => {
    expect(() => validateMoeConfig(SAMPLE_MOE, 64, 4)).not.toThrow();
    expect(() =>
      validateMoeConfig({ ...SAMPLE_MOE, router: "sigmoid", routed_scaling_factor: 2.5 }, 64, 1),
    ).not.toThrow();

    // top_k > experts rejected.
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, experts: 2, top_k: 3 }, 64, 1)).toThrow("exceeds experts");

    // Non-positive or non-integer dimensions rejected.
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, experts: 0 }, 64, 1)).toThrow("Invalid MoE experts");
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, top_k: 0 }, 64, 1)).toThrow("Invalid MoE top_k");
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, expert_dim: -16 }, 64, 1)).toThrow("Invalid MoE expert_dim");
    expect(() => validateMoeConfig(SAMPLE_MOE, 0, 1)).toThrow("Invalid MoE dim");
    expect(() => validateMoeConfig(SAMPLE_MOE, 64, 0)).toThrow("Invalid MoE batch");
    expect(() => validateMoeConfig(SAMPLE_MOE, Number.NaN, 1)).toThrow("Invalid MoE dim");
    expect(() => validateMoeConfig(SAMPLE_MOE, 64, 1.5)).toThrow("Invalid MoE batch");

    // Non-finite routed_scaling_factor rejected.
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, routed_scaling_factor: Number.NaN }, 64, 1)).toThrow(
      "routed_scaling_factor",
    );
    expect(() => validateMoeConfig({ ...SAMPLE_MOE, routed_scaling_factor: Number.POSITIVE_INFINITY }, 64, 1)).toThrow(
      "routed_scaling_factor",
    );
  });

  it("computes 4-byte aligned scratch buffer sizes with 16-byte WebGPU minimum floor", () => {
    // Tiny dimensions hit the 16-byte floor for each of the 4 buffers (topkIdx, topkWeight, expertHidden, moeOut).
    const tinyMoe: Moe = { experts: 2, top_k: 1, shared: 0, expert_dim: 1, shared_dim: 1, norm_topk: false };
    expect(moeBufferBytes(tinyMoe, 1, 1)).toBe(64);

    // Standard dimensions: topk=4*2*4=32, hidden=4*2*128*4=4096, out=4*64*4=1024 -> 32*2 + 4096 + 1024 = 5184.
    const standardBytes = moeBufferBytes(SAMPLE_MOE, 64, 4);
    expect(standardBytes).toBe(5184);
    expect(standardBytes % 4).toBe(0);

    // Overflowing dimensions throw instead of returning Infinity.
    const hugeMoe: Moe = { ...SAMPLE_MOE, expert_dim: 1_000_000_000 };
    expect(() => moeBufferBytes(hugeMoe, 64, 10_000_000)).toThrow("overflows safe integer range");
  });

  it("computes workgroup dispatch grids and enforces WebGPU 65535 workgroup limit", () => {
    const nonAlignedMoe: Moe = { ...SAMPLE_MOE, expert_dim: 129, top_k: 3 };
    const grid = moeDispatchGrid({ moe: nonAlignedMoe, dim: 65, batch: 4 }, 4);
    expect(grid).toEqual({
      router: [4, 1],
      gateUp: [Math.ceil(129 / 64), 12],
      downAccum: [Math.ceil(65 / 64), 4],
    });

    // tokens > batch or non-positive tokens rejected.
    expect(() => moeDispatchGrid({ moe: SAMPLE_MOE, dim: 64, batch: 4 }, 5)).toThrow("exceeds allocated batch");
    expect(() => moeDispatchGrid({ moe: SAMPLE_MOE, dim: 64, batch: 4 }, 0)).toThrow("Invalid MoE tokens");
    expect(() => moeDispatchGrid({ moe: SAMPLE_MOE, dim: 64, batch: 4 }, -1)).toThrow("Invalid MoE tokens");
    expect(() => moeDispatchGrid({ moe: SAMPLE_MOE, dim: 64, batch: 4 }, Number.NaN)).toThrow("Invalid MoE tokens");

    // Exceeding WebGPU maxComputeWorkgroupsPerDimension (65535) on gateUp.y rejected.
    expect(() =>
      moeDispatchGrid({ moe: SAMPLE_MOE, dim: 64, batch: 40_000 }, 32_768),
    ).toThrow(`out of WebGPU bounds [1, ${MOE_MAX_WORKGROUPS_PER_DIM}]`);

    // Exceeding WebGPU maxComputeWorkgroupsPerDimension on downAccum.x rejected.
    expect(() =>
      moeDispatchGrid({ moe: SAMPLE_MOE, dim: (MOE_MAX_WORKGROUPS_PER_DIM + 1) * 64, batch: 1 }, 1),
    ).toThrow(`out of WebGPU bounds [1, ${MOE_MAX_WORKGROUPS_PER_DIM}]`);
  });

  it("destroyMoe cleans up all scratch buffers and isolates throwing destroy() calls", () => {
    // Null / undefined safe no-op.
    expect(() => destroyMoe(null)).not.toThrow();
    expect(() => destroyMoe(undefined)).not.toThrow();

    const calls: string[] = [];
    const makeBuf = (name: string, shouldThrow = false) => ({
      destroy(): void {
        calls.push(name);
        if (shouldThrow) throw new Error(`destroy failed for ${name}`);
      },
    });

    // Without emptyBias (standard softmax router).
    destroyMoe({
      emptyBias: null,
      topkIdx: makeBuf("topkIdx"),
      topkWeight: makeBuf("topkWeight"),
      expertHidden: makeBuf("expertHidden"),
      moeOut: makeBuf("moeOut"),
    });
    expect(calls).toEqual(["topkIdx", "topkWeight", "expertHidden", "moeOut"]);

    // With emptyBias and a failing destroy() on the first buffer: remaining buffers still destroyed.
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    calls.length = 0;
    destroyMoe({
      emptyBias: makeBuf("emptyBias", true),
      topkIdx: makeBuf("topkIdx"),
      topkWeight: makeBuf("topkWeight", true),
      expertHidden: makeBuf("expertHidden"),
      moeOut: makeBuf("moeOut"),
    });
    expect(calls).toEqual(["emptyBias", "topkIdx", "topkWeight", "expertHidden", "moeOut"]);
    expect(warnSpy).toHaveBeenCalledTimes(2);
    warnSpy.mockRestore();
  });

  it("MoE WGSL shaders and uniform builders satisfy WebGPU 16-byte alignment and workgroup contracts", () => {
    for (const shader of [
      MOE_ROUTER_TOPK,
      ERGO_MOE_ROUTER_TOPK,
      MOE_EXPERT_DOWN_ACCUM,
      moeExpertGateUpShader({ activation: "silu" }),
      moeExpertGateUpShader({ activation: "gelu" }),
      moeExpertGateUpShader({ activation: "relu2" }),
    ]) {
      expect(shader).toContain("@compute @workgroup_size(64)");
      expect(shader).toContain("fn main(");
      expect(shader).not.toContain("undefined");
    }

    expect(moeRouterParams(64, 8, 2, true, 0, 64, 1).byteLength % 16).toBe(0);
    expect(moeExpertParams(64, 128, 8, 2, 65536, 64, 1, 0).byteLength % 16).toBe(0);
    expect(moeDownParams(64, 128, 8, 2, 64, true, 1, 0).byteLength % 16).toBe(0);

    const ergoBytes = ergoMoeRouterParams(64, 8, 2, true, 0, 64, 2, true, 1.75);
    expect(ergoBytes.byteLength).toBe(48);
    expect(ergoBytes.byteLength % 16).toBe(0);
    const scaling = new Float32Array(ergoBytes.buffer, 32, 1)[0];
    expect(scaling).toBeCloseTo(1.75, 5);
  });
});
