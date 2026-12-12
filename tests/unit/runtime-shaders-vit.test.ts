// tests/unit/runtime-shaders-vit.test.ts (T1853):
// WebGPU (naga/Dawn) WGSL invariants, uniform packing, boundary dimensions, and CPU reference tests for shaders/vit.ts.
import { describe, expect, it } from "vitest";
import {
  VIT_ATTN,
  VIT_PATCH_EMBED,
  vitAttnLikeCpu,
  vitAttnParams,
  vitPatchEmbedLikeCpu,
  vitPatchParams,
} from "../../src/runtime/shaders/vit.ts";

describe("shaders/vit.ts WGSL invariants (T1853)", () => {
  it("exports valid WebGPU/naga-compatible WGSL for VIT_PATCH_EMBED and VIT_ATTN", () => {
    for (const [name, wgsl] of [
      ["VIT_PATCH_EMBED", VIT_PATCH_EMBED],
      ["VIT_ATTN", VIT_ATTN],
    ] as const) {
      expect(typeof wgsl, name).toBe("string");
      expect(wgsl.length, name).toBeGreaterThan(100);
      expect(wgsl, name).toContain("@compute @workgroup_size(64)");
      expect(wgsl, name).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
      expect(wgsl, name).toContain("arrayLength(&");
      // Portable base WebGPU WGSL without mandatory optional extensions
      expect(wgsl, name).not.toMatch(/\benable\s+(f16|subgroups)\b/);
    }

    // VIT_PATCH_EMBED bindings 0..5 and 16-byte uniform struct
    expect(VIT_PATCH_EMBED).toContain("struct VitPatchParams");
    for (let b = 0; b <= 5; b++) {
      expect(VIT_PATCH_EMBED).toContain(`@group(0) @binding(${b})`);
    }
    expect(VIT_PATCH_EMBED).toContain("@binding(5) var<uniform> vp_p: VitPatchParams;");

    // VIT_ATTN bindings 0..4, zero-dim guard, and safe zero-sum select
    expect(VIT_ATTN).toContain("struct VitAttnParams");
    for (let b = 0; b <= 4; b++) {
      expect(VIT_ATTN).toContain(`@group(0) @binding(${b})`);
    }
    expect(VIT_ATTN).toContain("@binding(4) var<uniform> va_p: VitAttnParams;");
    expect(VIT_ATTN).toContain("va_p.head_dim == 0u");
    expect(VIT_ATTN).toContain("select(0.0, acc / l_sum, l_sum > 0.0)");
  });
});

describe("vitPatchParams & vitAttnParams", () => {
  it("packs 16-byte WebGPU uniform structs and validates u32 bounds", () => {
    const pDefault = vitPatchParams(196, 768, 512);
    expect(pDefault.byteLength).toBe(16);
    expect(Array.from(pDefault)).toEqual([196, 768, 512, 1]);

    const pNoPos = vitPatchParams(1, 1, 1, false);
    expect(pNoPos.byteLength).toBe(16);
    expect(Array.from(pNoPos)).toEqual([1, 1, 1, 0]);

    const aParams = vitAttnParams(196, 12, 64);
    expect(aParams.byteLength).toBe(16);
    expect(Array.from(aParams)).toEqual([196, 12, 64, 0]);

    for (const bad of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 0x1_0000_0000]) {
      expect(() => vitPatchParams(bad, 4, 4)).toThrow(Error);
      expect(() => vitPatchParams(4, bad, 4)).toThrow(Error);
      expect(() => vitPatchParams(4, 4, bad)).toThrow(Error);
      expect(() => vitAttnParams(bad, 2, 4)).toThrow(Error);
      expect(() => vitAttnParams(2, bad, 4)).toThrow(Error);
      expect(() => vitAttnParams(2, 4, bad)).toThrow(Error);
    }

    // u32 product overflow rejected before WGSL wraparound
    expect(() => vitPatchParams(0x10000, 0x10000, 1)).toThrow(/exceeds u32 bounds/);
    expect(() => vitAttnParams(0x10000, 0x10000, 2)).toThrow(/exceeds u32 bounds/);
  });
});

describe("vitPatchEmbedLikeCpu", () => {
  it("computes patch projection + bias + optional posEmbed and handles padded buffers", () => {
    const patches = new Float32Array([1, 2, 3, 4]); // 2 patches x 2 patchDim
    const weight = new Float32Array([
      1, 0, // d=0
      0, 1, // d=1
      1, -1, // d=2
    ]); // 3 embedDim x 2 patchDim
    const bias = new Float32Array([0.5, -0.5, 2.0]);
    const posEmbed = new Float32Array([10, 20, 30, 40, 50, 60]);

    const withoutPos = vitPatchEmbedLikeCpu(patches, weight, bias, null, 2, 2, 3);
    expect(Array.from(withoutPos)).toEqual([1.5, 1.5, 1.0, 3.5, 3.5, 1.0]);

    const withPos = vitPatchEmbedLikeCpu(patches, weight, bias, posEmbed, 2, 2, 3);
    expect(Array.from(withPos)).toEqual([11.5, 21.5, 31.0, 43.5, 53.5, 61.0]);

    // Padded buffers larger than required succeed (matches arbitrary-resolution GPU storage buffers)
    const paddedPatches = new Float32Array([1, 2, 3, 4, 999, 999]);
    const paddedOut = vitPatchEmbedLikeCpu(paddedPatches, weight, bias, null, 2, 2, 3);
    expect(Array.from(paddedOut)).toEqual(Array.from(withoutPos));
  });

  it("throws explicit Error on undersized buffers or invalid dimensions", () => {
    const ok2 = new Float32Array(2);
    const ok4 = new Float32Array(4);
    expect(() => vitPatchEmbedLikeCpu(new Float32Array(3), ok4, ok2, null, 2, 2, 2)).toThrow(/patches length/);
    expect(() => vitPatchEmbedLikeCpu(ok4, new Float32Array(3), ok2, null, 2, 2, 2)).toThrow(/weight length/);
    expect(() => vitPatchEmbedLikeCpu(ok4, ok4, new Float32Array(1), null, 2, 2, 2)).toThrow(/bias length/);
    expect(() => vitPatchEmbedLikeCpu(ok4, ok4, ok2, new Float32Array(3), 2, 2, 2)).toThrow(/posEmbed length/);
    expect(() => vitPatchEmbedLikeCpu(ok4, ok4, ok2, null, 0, 2, 2)).toThrow(Error);
  });
});

describe("vitAttnLikeCpu", () => {
  it("computes bidirectional multi-head attention, single-patch identity, and numerically stable softmax", () => {
    // 1 patch identity: output must equal v
    const q1 = new Float32Array([5, -3]);
    const k1 = new Float32Array([2, 7]);
    const v1 = new Float32Array([1.25, -4.5]);
    const out1 = vitAttnLikeCpu(q1, k1, v1, 1, 1, 2);
    expect(out1[0]).toBeCloseTo(1.25, 6);
    expect(out1[1]).toBeCloseTo(-4.5, 6);

    // 2 heads, 2 patches, headDim=2: query 0 attends bidirectionally to patch 1 (strongly aligned key)
    const q = new Float32Array([
      // head 0: patch 0 aligns strongly with key 1; patch 1 aligns with key 0
      0, 10, 10, 0,
      // head 1: uniform zero queries -> 50/50 average of v
      0, 0, 0, 0,
    ]);
    const k = new Float32Array([
      // head 0
      10, 0, 0, 10,
      // head 1
      1, 2, 3, 4,
    ]);
    const v = new Float32Array([
      // head 0: patch 0 = [1, 2], patch 1 = [3, 4]
      1, 2, 3, 4,
      // head 1: patch 0 = [10, 20], patch 1 = [30, 40]
      10, 20, 30, 40,
    ]);
    const out = vitAttnLikeCpu(q, k, v, 2, 2, 2);
    // Head 0: patch 0 attends almost 100% to patch 1 ([3, 4]) — proves bidirectional attention
    expect(out[0]).toBeCloseTo(3, 5);
    expect(out[1]).toBeCloseTo(4, 5);
    expect(out[2]).toBeCloseTo(1, 5);
    expect(out[3]).toBeCloseTo(2, 5);
    // Head 1: uniform average ([20, 30])
    expect(out[4]).toBeCloseTo(20, 5);
    expect(out[5]).toBeCloseTo(30, 5);
    expect(out[6]).toBeCloseTo(20, 5);
    expect(out[7]).toBeCloseTo(30, 5);

    // Large logits stay finite (max-subtraction prevents exp overflow)
    const bigQ = new Float32Array([1000, 1000]);
    const bigK = new Float32Array([1000, 1000]);
    const bigV = new Float32Array([7, 9]);
    const bigOut = vitAttnLikeCpu(bigQ, bigK, bigV, 1, 1, 2);
    expect(Number.isFinite(bigOut[0])).toBe(true);
    expect(bigOut[0]).toBeCloseTo(7, 5);
    expect(bigOut[1]).toBeCloseTo(9, 5);

    // Non-finite scores degrade safely to 0 without NaN
    const infQ = new Float32Array([Number.NEGATIVE_INFINITY]);
    const infK = new Float32Array([1]);
    const infV = new Float32Array([5]);
    const infOut = vitAttnLikeCpu(infQ, infK, infV, 1, 1, 1);
    expect(infOut[0]).toBe(0);
  });

  it("throws explicit Error on undersized q/k/v or invalid dimensions", () => {
    const ok = new Float32Array(8);
    expect(() => vitAttnLikeCpu(new Float32Array(7), ok, ok, 2, 2, 2)).toThrow(/q length/);
    expect(() => vitAttnLikeCpu(ok, new Float32Array(7), ok, 2, 2, 2)).toThrow(/k length/);
    expect(() => vitAttnLikeCpu(ok, ok, new Float32Array(7), 2, 2, 2)).toThrow(/v length/);
    expect(() => vitAttnLikeCpu(ok, ok, ok, 2, 0, 2)).toThrow(Error);
    expect(() => vitAttnLikeCpu(ok, ok, ok, 2, 2, -1)).toThrow(Error);
  });
});
