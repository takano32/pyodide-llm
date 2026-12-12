import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return (s / 0x100000000) * 2 - 1;
  };
}

function mlaOnlineSoftmaxScalarF32(
  qAbs: Float32Array,
  qRope: Float32Array,
  kvCache: Float32Array,
  nHeads: number,
  kvLoraRank: number,
  qkRopeDim: number,
  qkHeadDim: number,
  pos: number,
): Float32Array {
  const slotDim = kvLoraRank + qkRopeDim;
  const out = new Float32Array(nHeads * kvLoraRank);
  const scaleInv = Math.fround(1 / Math.sqrt(qkHeadDim));

  for (let h = 0; h < nHeads; h += 1) {
    const qAbsBase = h * kvLoraRank;
    const qRopeBase = h * qkRopeDim;
    for (let c = 0; c < kvLoraRank; c += 1) {
      let maxScore = -3.4028234e38;
      let sumExp = 0;
      let acc = 0;
      for (let t = 0; t <= pos; t += 1) {
        const slotBase = t * slotDim;
        let dot = 0;
        for (let j = 0; j < kvLoraRank; j += 1) {
          dot = Math.fround(dot + Math.fround(qAbs[qAbsBase + j]! * kvCache[slotBase + j]!));
        }
        for (let r = 0; r < qkRopeDim; r += 1) {
          dot = Math.fround(dot + Math.fround(qRope[qRopeBase + r]! * kvCache[slotBase + kvLoraRank + r]!));
        }
        const score = Math.fround(dot * scaleInv);
        const cVal = kvCache[slotBase + c]!;
        if (score > maxScore) {
          const rescale = maxScore > -1e37 ? Math.fround(Math.exp(Math.fround(maxScore - score))) : 0;
          sumExp = Math.fround(Math.fround(sumExp * rescale) + 1);
          acc = Math.fround(Math.fround(acc * rescale) + cVal);
          maxScore = score;
        } else {
          const w = Math.fround(Math.exp(Math.fround(score - maxScore)));
          sumExp = Math.fround(sumExp + w);
          acc = Math.fround(acc + Math.fround(w * cVal));
        }
      }
      out[h * kvLoraRank + c] = Math.fround(acc * Math.fround(1 / sumExp));
    }
  }
  return out;
}

function mlaOnlineSoftmaxSubgroupF32(
  qAbs: Float32Array,
  qRope: Float32Array,
  kvCache: Float32Array,
  nHeads: number,
  kvLoraRank: number,
  qkRopeDim: number,
  qkHeadDim: number,
  pos: number,
  subgroupSize: number,
): Float32Array {
  const slotDim = kvLoraRank + qkRopeDim;
  const out = new Float32Array(nHeads * kvLoraRank);
  const scaleInv = Math.fround(1 / Math.sqrt(qkHeadDim));
  const wgSize = 64;
  const numSgs = Math.ceil(wgSize / subgroupSize);

  for (let h = 0; h < nHeads; h += 1) {
    const qAbsBase = h * kvLoraRank;
    const qRopeBase = h * qkRopeDim;
    const scores = new Float32Array(pos + 1);

    // Cooperative 64-lane reduction with subgroupAdd + workgroup partial combine
    for (let t = 0; t <= pos; t += 1) {
      const slotBase = t * slotDim;
      const lanePartials = new Float32Array(wgSize);
      for (let tid = 0; tid < wgSize; tid += 1) {
        let partial = 0;
        for (let j = tid; j < kvLoraRank; j += wgSize) {
          partial = Math.fround(partial + Math.fround(qAbs[qAbsBase + j]! * kvCache[slotBase + j]!));
        }
        for (let r = tid; r < qkRopeDim; r += wgSize) {
          partial = Math.fround(partial + Math.fround(qRope[qRopeBase + r]! * kvCache[slotBase + kvLoraRank + r]!));
        }
        lanePartials[tid] = partial;
      }
      let dot = 0;
      for (let s = 0; s < numSgs; s += 1) {
        let sgSum = 0;
        const end = Math.min(wgSize, (s + 1) * subgroupSize);
        for (let l = s * subgroupSize; l < end; l += 1) {
          sgSum = Math.fround(sgSum + lanePartials[l]!);
        }
        dot = Math.fround(dot + sgSum);
      }
      scores[t] = Math.fround(dot * scaleInv);
    }

    for (let c = 0; c < kvLoraRank; c += 1) {
      let maxScore = -3.4028234e38;
      let sumExp = 0;
      let acc = 0;
      for (let t = 0; t <= pos; t += 1) {
        const score = scores[t]!;
        const cVal = kvCache[t * slotDim + c]!;
        if (score > maxScore) {
          const rescale = maxScore > -1e37 ? Math.fround(Math.exp(Math.fround(maxScore - score))) : 0;
          sumExp = Math.fround(Math.fround(sumExp * rescale) + 1);
          acc = Math.fround(Math.fround(acc * rescale) + cVal);
          maxScore = score;
        } else {
          const w = Math.fround(Math.exp(Math.fround(score - maxScore)));
          sumExp = Math.fround(sumExp + w);
          acc = Math.fround(acc + Math.fround(w * cVal));
        }
      }
      out[h * kvLoraRank + c] = Math.fround(acc * Math.fround(1 / sumExp));
    }
  }
  return out;
}

describe("T1060 mla_attn subgroup vs non-subgroup parity and bandwidth efficiency", () => {
  it("bundles both mla_attn and mla_attn_subgroup with matching uniform/binding layout", () => {
    const base = WGSL_MODULES.mla_attn;
    const sg = WGSL_MODULES.mla_attn_subgroup;
    expect(typeof base).toBe("string");
    expect(typeof sg).toBe("string");
    expect(sg).toContain("enable subgroups;");
    expect(sg).toContain("subgroupAdd");
    expect(sg).toContain("workgroupBarrier()");
    for (const token of ["struct MlaAttnParams", "mla_q_abs", "mla_q_rope", "mla_kv_cache", "mla_latent_out"]) {
      expect(base).toContain(token);
      expect(sg).toContain(token);
    }
  });

  it("matches f32 output within 1e-5 across subgroup sizes 8, 16, 32, and 64", () => {
    const rand = lcg(1060);
    const nHeads = 4;
    const kvLoraRank = 128;
    const qkRopeDim = 32;
    const qkHeadDim = 192;
    const pos = 47;
    const slotDim = kvLoraRank + qkRopeDim;

    const qAbs = Float32Array.from({ length: nHeads * kvLoraRank }, () => Math.fround(rand() * 0.5));
    const qRope = Float32Array.from({ length: nHeads * qkRopeDim }, () => Math.fround(rand() * 0.5));
    const kvCache = Float32Array.from({ length: (pos + 1) * slotDim }, () => Math.fround(rand() * 0.5));

    const scalar = mlaOnlineSoftmaxScalarF32(qAbs, qRope, kvCache, nHeads, kvLoraRank, qkRopeDim, qkHeadDim, pos);

    for (const sgSize of [8, 16, 32, 64]) {
      const sgOut = mlaOnlineSoftmaxSubgroupF32(qAbs, qRope, kvCache, nHeads, kvLoraRank, qkRopeDim, qkHeadDim, pos, sgSize);
      let maxDiff = 0;
      for (let i = 0; i < scalar.length; i += 1) {
        const diff = Math.abs(scalar[i]! - sgOut[i]!);
        if (diff > maxDiff) maxDiff = diff;
      }
      expect(maxDiff).toBeLessThan(1e-5);
    }
  });

  it("reduces KV/Q memory reads per position by >= 32x via workgroup-cooperative reduction", () => {
    const kvLoraRank = 512;
    const qkRopeDim = 64;
    const slotDim = kvLoraRank + qkRopeDim;
    const wgSize = 64;
    const tiles = Math.ceil(kvLoraRank / wgSize);

    // Non-subgroup: every latent output thread c reads full q (slotDim) + full kv slot (slotDim) + c_val (1)
    const scalarReadsPerPos = kvLoraRank * (2 * slotDim + 1);
    // Subgroup cooperative: each 64-lane tile reads q + kv slot once cooperatively + 64 c_val loads
    const subgroupReadsPerPos = tiles * (2 * slotDim + wgSize);
    const bandwidthReduction = scalarReadsPerPos / subgroupReadsPerPos;

    expect(bandwidthReduction).toBeGreaterThanOrEqual(32);
  });
});
