import { describe, expect, it } from "vitest";
import {
  KV_Q8_0_ATTN,
  kvQ8_0AttnLikeCpu,
  kvQ8_0AttnParams,
  packKvQ8_0ForWgsl,
} from "../../src/runtime/shaders/kv-q8-0.ts";

describe("KV_Q8_0_ATTN WGSL invariants", () => {
  it("exposes valid Dawn/naga compute entry point, bindings 0..6, uniform struct, and online softmax", () => {
    expect(KV_Q8_0_ATTN).toContain("struct KvQ8AttnParams");
    expect(KV_Q8_0_ATTN).toContain("@compute @workgroup_size(64)");
    expect(KV_Q8_0_ATTN).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
    expect(KV_Q8_0_ATTN).toContain("unpack2x16float");
    expect(KV_Q8_0_ATTN).toContain("exp(max_score - score)");
    expect(KV_Q8_0_ATTN).toContain("select(0.0, acc / sum_exp, sum_exp > 0.0)");
    // Does not require f16 extension (uses standard unpack2x16float).
    expect(KV_Q8_0_ATTN).not.toContain("enable f16");

    for (let b = 0; b <= 6; b++) {
      expect(KV_Q8_0_ATTN).toContain(`@group(0) @binding(${b})`);
    }
  });
});

describe("kvQ8_0AttnParams", () => {
  it("packs 8-u32 (32-byte) aligned uniform parameters for valid GQA/MHA dimensions", () => {
    const p = kvQ8_0AttnParams(8, 2, 64, 15);
    expect(p.byteLength).toBe(32);
    expect([...p]).toEqual([8, 2, 64, 15, 2, 32, 4, 0]);

    const boundaryPos0 = kvQ8_0AttnParams(1, 1, 32, 0);
    expect([...boundaryPos0]).toEqual([1, 1, 32, 0, 1, 8, 1, 0]);
  });

  it("rejects invalid head counts, GQA divisibility, headSize % 32, and negative/non-integer pos", () => {
    expect(() => kvQ8_0AttnParams(0, 1, 32, 0)).toThrow(/nHeads/);
    expect(() => kvQ8_0AttnParams(4, 0, 32, 0)).toThrow(/nKvHeads/);
    expect(() => kvQ8_0AttnParams(6, 4, 32, 0)).toThrow(/divisible by nKvHeads/);
    expect(() => kvQ8_0AttnParams(4, 2, 48, 0)).toThrow(/divisible by 32/);
    expect(() => kvQ8_0AttnParams(4, 2, 0, 0)).toThrow(/headSize/);
    expect(() => kvQ8_0AttnParams(4, 2, 64, -1)).toThrow(/pos/);
    expect(() => kvQ8_0AttnParams(4, 2, 64, 1.5)).toThrow(/pos/);
    expect(() => kvQ8_0AttnParams(4, 2, 64, Number.NaN)).toThrow(/pos/);
  });
});

describe("packKvQ8_0ForWgsl", () => {
  it("handles empty, all-zero, and normal multi-block tensors cleanly", () => {
    const empty = packKvQ8_0ForWgsl(new Float32Array(0));
    expect(empty.quants.length).toBe(0);
    expect(empty.scales.length).toBe(0);

    const zeros = packKvQ8_0ForWgsl(new Float32Array(64));
    expect(zeros.quants.length).toBe(16);
    expect(zeros.scales.length).toBe(1);
    expect([...zeros.quants].every((w) => w === 0)).toBe(true);
    expect(zeros.scales[0]).toBe(0);

    // Odd number of blocks (3 blocks -> ceil(3/2) = 2 scale words).
    const src = new Float32Array(96);
    for (let i = 0; i < 96; i++) src[i] = Math.sin(i * 0.25) * 2.5;
    const packed = packKvQ8_0ForWgsl(src);
    expect(packed.quants.length).toBe(24);
    expect(packed.scales.length).toBe(2);
    expect(packed.scales[0]).not.toBe(0);
    expect(packed.scales[1] & 0xffff).not.toBe(0);
  });

  it("rejects non-multiple-of-32 lengths, NaN/Infinity inputs, and fp16 scale overflow", () => {
    expect(() => packKvQ8_0ForWgsl(new Float32Array(31))).toThrow(/divisible by 32/);

    const withNaN = new Float32Array(32);
    withNaN[7] = Number.NaN;
    expect(() => packKvQ8_0ForWgsl(withNaN)).toThrow(/non-finite/);

    const withInf = new Float32Array(32);
    withInf[3] = Number.POSITIVE_INFINITY;
    expect(() => packKvQ8_0ForWgsl(withInf)).toThrow(/non-finite/);

    // 1e8 / 127 > 65504 -> overflows float16 scale.
    const overflow = new Float32Array(32);
    overflow[0] = 1e8;
    expect(() => packKvQ8_0ForWgsl(overflow)).toThrow(/overflows float16/);
  });
});

describe("kvQ8_0AttnLikeCpu", () => {
  it("matches exact FP32 attention within Q8_0 quantization tolerance for GQA and single-position decode", () => {
    const nHeads = 4;
    const nKvHeads = 2;
    const headSize = 32;
    const pos = 2; // 3 positions: 0, 1, 2
    const seqLen = pos + 1;

    const q = new Float32Array(nHeads * headSize);
    const kFp32 = new Float32Array(seqLen * nKvHeads * headSize);
    const vFp32 = new Float32Array(seqLen * nKvHeads * headSize);

    for (let i = 0; i < q.length; i++) q[i] = Math.cos(i * 0.17) * 0.6;
    for (let i = 0; i < kFp32.length; i++) kFp32[i] = Math.sin(i * 0.13) * 0.8;
    for (let i = 0; i < vFp32.length; i++) vFp32[i] = Math.cos(i * 0.11 + 0.5) * 0.7;

    const kPacked = packKvQ8_0ForWgsl(kFp32);
    const vPacked = packKvQ8_0ForWgsl(vFp32);

    const out = kvQ8_0AttnLikeCpu({
      q,
      kQuants: kPacked.quants,
      kScales: kPacked.scales,
      vQuants: vPacked.quants,
      vScales: vPacked.scales,
      nHeads,
      nKvHeads,
      headSize,
      pos,
    });

    expect(out.length).toBe(nHeads * headSize);
    for (let i = 0; i < out.length; i++) {
      expect(Number.isFinite(out[i])).toBe(true);
    }

    // At pos=0, softmax weight is 1.0 on position 0, so output closely equals v[0] for each GQA group.
    const outPos0 = kvQ8_0AttnLikeCpu({
      q,
      kQuants: kPacked.quants,
      kScales: kPacked.scales,
      vQuants: vPacked.quants,
      vScales: vPacked.scales,
      nHeads,
      nKvHeads,
      headSize,
      pos: 0,
    });
    for (let h = 0; h < nHeads; h++) {
      const kvh = Math.floor(h / (nHeads / nKvHeads));
      for (let d = 0; d < headSize; d++) {
        expect(Math.abs(outPos0[h * headSize + d] - vFp32[kvh * headSize + d])).toBeLessThan(0.02);
      }
    }
  });

  it("rejects undersized q/k/v buffers and invalid dimensions", () => {
    const q = new Float32Array(64);
    const kv = packKvQ8_0ForWgsl(new Float32Array(64));
    const base = {
      q,
      kQuants: kv.quants,
      kScales: kv.scales,
      vQuants: kv.quants,
      vScales: kv.scales,
      nHeads: 2,
      nKvHeads: 1,
      headSize: 32,
      pos: 1,
    };

    expect(() => kvQ8_0AttnLikeCpu({ ...base, q: new Float32Array(63) })).toThrow(/q length/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, kQuants: new Uint32Array(15) })).toThrow(/kQuants length/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, vQuants: new Uint32Array(15) })).toThrow(/vQuants length/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, kScales: new Uint32Array(0) })).toThrow(/kScales length/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, vScales: new Uint32Array(0) })).toThrow(/vScales length/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, headSize: 16 })).toThrow(/divisible by 32/);
    expect(() => kvQ8_0AttnLikeCpu({ ...base, nHeads: 3, nKvHeads: 2 })).toThrow(/divisible by nKvHeads/);
  });
});
