// shaders/mla.ts (T3139.1.2): WebGPU WGSL wrappers, uniform parameter packer, and CPU reference
// for DeepSeek MLA compressed latent KV-cache decode attention (`mla_attn.wgsl` and `mla_attn_subgroup.wgsl`).
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const MLA_ATTN = WGSL_MODULES.mla_attn;
export const MLA_ATTN_SUBGROUP = WGSL_MODULES.mla_attn_subgroup;

const MLA_MAX_U32 = 0xffff_ffff;

function mlaRequirePositiveU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1 || value > MLA_MAX_U32) {
    throw new Error(`mla: ${name} must be a positive u32 integer, got ${String(value)}`);
  }
  return value;
}

function mlaRequireNonNegativeU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > MLA_MAX_U32) {
    throw new Error(`mla: ${name} must be a non-negative u32 integer, got ${String(value)}`);
  }
  return value;
}

/** Build 32-byte (16-byte aligned) `MlaAttnParams` uniform buffer for `MLA_ATTN` / `MLA_ATTN_SUBGROUP`. */
export function mlaAttnParams(
  nHeads: number,
  kvLoraRank: number,
  qkRopeHeadDim: number,
  qkHeadDim: number,
  pos: number,
): Uint32Array<ArrayBuffer> {
  const h = mlaRequirePositiveU32(nHeads, "nHeads");
  const rank = mlaRequirePositiveU32(kvLoraRank, "kvLoraRank");
  const rope = mlaRequireNonNegativeU32(qkRopeHeadDim, "qkRopeHeadDim");
  const qkDim = mlaRequirePositiveU32(qkHeadDim, "qkHeadDim");
  const p = mlaRequireNonNegativeU32(pos, "pos");
  const slotDim = rank + rope;
  if (slotDim > MLA_MAX_U32) {
    throw new Error(`mla: slotDim (${slotDim}) exceeds u32 range`);
  }
  return new Uint32Array([h, rank, rope, qkDim, p, slotDim, 0, 0]);
}

/** Reference JS implementation matching `mla_attn.wgsl` and `mla_attn_subgroup.wgsl` online softmax. */
export function mlaAttnLikeCpu(
  qAbs: Float32Array,
  qRope: Float32Array,
  kvCache: Float32Array,
  nHeads: number,
  kvLoraRank: number,
  qkRopeHeadDim: number,
  qkHeadDim: number,
  pos: number,
): Float32Array {
  const hCount = mlaRequirePositiveU32(nHeads, "nHeads");
  const rank = mlaRequirePositiveU32(kvLoraRank, "kvLoraRank");
  const rope = mlaRequireNonNegativeU32(qkRopeHeadDim, "qkRopeHeadDim");
  const qkDim = mlaRequirePositiveU32(qkHeadDim, "qkHeadDim");
  const p = mlaRequireNonNegativeU32(pos, "pos");
  const slotDim = rank + rope;

  if (qAbs.length < hCount * rank) {
    throw new Error(`mlaAttnLikeCpu: qAbs length (${qAbs.length}) < required (${hCount * rank})`);
  }
  if (qRope.length < hCount * rope) {
    throw new Error(`mlaAttnLikeCpu: qRope length (${qRope.length}) < required (${hCount * rope})`);
  }
  if (kvCache.length < (p + 1) * slotDim) {
    throw new Error(`mlaAttnLikeCpu: kvCache length (${kvCache.length}) < required (${(p + 1) * slotDim})`);
  }

  const out = new Float32Array(hCount * rank);
  const scaleInv = 1 / Math.sqrt(qkDim);

  for (let h = 0; h < hCount; h++) {
    const qAbsBase = h * rank;
    const qRopeBase = h * rope;
    let maxScore = -3.4028234e38;
    let sumExp = 0;
    const acc = new Float64Array(rank);

    for (let t = 0; t <= p; t++) {
      const slotBase = t * slotDim;
      let dot = 0;
      for (let j = 0; j < rank; j++) {
        dot += (qAbs[qAbsBase + j] ?? 0) * (kvCache[slotBase + j] ?? 0);
      }
      for (let r = 0; r < rope; r++) {
        dot += (qRope[qRopeBase + r] ?? 0) * (kvCache[slotBase + rank + r] ?? 0);
      }
      const score = dot * scaleInv;

      if (score > maxScore) {
        const rescale = maxScore > -1.0e37 ? Math.exp(maxScore - score) : 0;
        sumExp = sumExp * rescale + 1;
        for (let c = 0; c < rank; c++) {
          acc[c] = (acc[c] ?? 0) * rescale + (kvCache[slotBase + c] ?? 0);
        }
        maxScore = score;
      } else {
        const w = Math.exp(score - maxScore);
        sumExp += w;
        for (let c = 0; c < rank; c++) {
          acc[c] = (acc[c] ?? 0) + w * (kvCache[slotBase + c] ?? 0);
        }
      }
    }

    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let c = 0; c < rank; c++) {
      out[qAbsBase + c] = (acc[c] ?? 0) * invSum;
    }
  }
  return out;
}
