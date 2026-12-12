import { describe, expect, it } from "vitest";
import {
  ERGO_PER_DIM_RESIDUAL,
  ergoResidualParams,
  GATED_RESIDUAL_MIX,
  gatedResidualParams,
} from "../../src/runtime/shaders/gated-residual.ts";

describe("shaders/gated-residual", () => {
  describe("GATED_RESIDUAL_MIX WGSL invariants", () => {
    it("declares 16-byte uniform struct, expected bindings, workgroup size, and bounds guard", () => {
      const code = GATED_RESIDUAL_MIX.replace(/\/\/[^\n]*/g, "");
      expect(code).toContain("struct GatedResidualParams");
      expect(code).toContain("@group(0) @binding(0) var<storage, read> gr_streams_in: array<f32>;");
      expect(code).toContain("@group(0) @binding(1) var<storage, read> gr_sublayer_out: array<f32>;");
      expect(code).toContain("@group(0) @binding(2) var<storage, read> gr_beta: array<f32>;");
      expect(code).toContain("@group(0) @binding(3) var<storage, read> gr_mix: array<f32>;");
      expect(code).toContain("@group(0) @binding(4) var<storage, read_write> gr_streams_out: array<f32>;");
      expect(code).toContain("@group(0) @binding(5) var<uniform> gr_p: GatedResidualParams;");
      expect(code).toContain("@compute @workgroup_size(64)");
      expect(code).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
      expect(code).toContain("if (d >= gr_p.dim || i >= gr_p.streams) { return; }");
      // Early return is safe for naga/Dawn because no workgroupBarrier exists in this kernel
      expect(code).not.toContain("workgroupBarrier");
    });
  });

  describe("ERGO_PER_DIM_RESIDUAL WGSL invariants", () => {
    it("declares 16-byte uniform struct, bindings, uniform workgroupBarrier flow, and numerical guards", () => {
      const code = ERGO_PER_DIM_RESIDUAL.replace(/\/\/[^\n]*/g, "");
      expect(code).toContain("struct ErgoResidualParams");
      expect(code).toContain("@group(0) @binding(0) var<storage, read_write> er_residual: array<f32>;");
      expect(code).toContain("@group(0) @binding(1) var<storage, read> er_sublayer: array<f32>;");
      expect(code).toContain("@group(0) @binding(2) var<storage, read> er_norm_out: array<f32>;");
      expect(code).toContain("@group(0) @binding(3) var<storage, read> er_gate: array<f32>;");
      expect(code).toContain("@group(0) @binding(4) var<uniform> er_p: ErgoResidualParams;");
      expect(code).toContain("var<workgroup> er_ss: array<f32, 64>;");
      expect(code).toContain("@compute @workgroup_size(64)");
      expect(code).toContain("fn main(@builtin(local_invocation_id) lid: vec3u)");

      // Naga uniformity: 2 barriers and no early return statement anywhere in the shader code
      const barriers = code.match(/workgroupBarrier\(\)/g) ?? [];
      expect(barriers).toHaveLength(2);
      expect(code).not.toMatch(/\breturn\b/);

      // Numerical stability guards
      expect(code).toContain("max(er_p.dim, 1u)");
      expect(code).toContain("max(er_p.eps, 1e-12)");
      expect(code).toContain("clamp(g_raw, -60.0, 60.0)");
    });
  });

  describe("gatedResidualParams", () => {
    it("packs 16-byte uniform buffer for normal and boundary dimensions", () => {
      const normal = gatedResidualParams(2048, 4);
      expect(normal.byteLength).toBe(16);
      expect([...normal]).toEqual([2048, 4, 0, 0]);

      const minBound = gatedResidualParams(1, 1);
      expect([...minBound]).toEqual([1, 1, 0, 0]);

      const maxBound = gatedResidualParams(0xffff_ffff, 1);
      expect([...maxBound]).toEqual([0xffff_ffff, 1, 0, 0]);
    });

    it("rejects non-positive, non-integer, out-of-range, and u32-overflowing dimensions", () => {
      for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 0x1_0000_0000]) {
        expect(() => gatedResidualParams(bad, 4)).toThrow(/dim must be a positive u32 integer/);
        expect(() => gatedResidualParams(64, bad)).toThrow(/streams must be a positive u32 integer/);
      }
      expect(() => gatedResidualParams(0x8000_0000, 2)).toThrow(/exceeds u32 index limit/);
    });
  });

  describe("ergoResidualParams", () => {
    it("packs 16-byte uniform buffer with dim, useSigmoid flag, f32 eps, and zero pad0", () => {
      const withSig = ergoResidualParams(2048, 1e-6, true);
      expect(withSig.byteLength).toBe(16);
      const u32a = new Uint32Array(withSig.buffer, withSig.byteOffset, 4);
      const f32a = new Float32Array(withSig.buffer, withSig.byteOffset, 4);
      expect(u32a[0]).toBe(2048);
      expect(u32a[1]).toBe(1);
      expect(Math.abs((f32a[2] ?? 0) - 1e-6)).toBeLessThan(1e-10);
      expect(u32a[3]).toBe(0);

      const withoutSig = ergoResidualParams(1, 1e-12, false);
      const u32b = new Uint32Array(withoutSig.buffer, withoutSig.byteOffset, 4);
      const f32b = new Float32Array(withoutSig.buffer, withoutSig.byteOffset, 4);
      expect(u32b[0]).toBe(1);
      expect(u32b[1]).toBe(0);
      expect(Math.abs((f32b[2] ?? 0) - 1e-12)).toBeLessThan(1e-16);
      expect(u32b[3]).toBe(0);
    });

    it("rejects invalid dim, eps, and non-boolean useSigmoid", () => {
      for (const badDim of [0, -8, 3.5, Number.NaN, Number.POSITIVE_INFINITY, 0x1_0000_0000]) {
        expect(() => ergoResidualParams(badDim, 1e-6, true)).toThrow(/dim must be a positive u32 integer/);
      }
      for (const badEps of [0, -1e-6, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => ergoResidualParams(64, badEps, true)).toThrow(/eps must be a positive finite number/);
      }
      expect(() => Reflect.apply(ergoResidualParams, undefined, [64, 1e-6, 1])).toThrow(
        /useSigmoid must be a boolean/,
      );
    });
  });
});
