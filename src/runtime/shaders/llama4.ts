// shaders/llama4.ts (T3139.1.2): WebGPU WGSL wrapper, uniform parameter packer, and CPU reference
// for Llama 4 Attention (`llama4_attn.wgsl`: NoPE global temperature scaling + RoPE chunked local attention).
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const LLAMA4_ATTN = WGSL_MODULES.llama4_attn;

const LLAMA4_MAX_U32 = 0xffff_ffff;

function llama4RequirePositiveU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 1 || value > LLAMA4_MAX_U32) {
    throw new Error(`llama4: ${name} must be a positive u32 integer, got ${String(value)}`);
  }
  return value;
}

function llama4RequireNonNegativeU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > LLAMA4_MAX_U32) {
    throw new Error(`llama4: ${name} must be a non-negative u32 integer, got ${String(value)}`);
  }
  return value;
}

function llama4RequireFinite(value: number, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`llama4: ${name} must be a finite number, got ${String(value)}`);
  }
  return value;
}

/** Build 32-byte (16-byte aligned) `Llama4AttnParams` uniform buffer for `LLAMA4_ATTN`. */
export function llama4AttnParams(
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  pos: number,
  chunkSize: number,
  isNope: boolean,
  floorScale = 8192,
  attnScale = 0.1,
): Uint8Array<ArrayBuffer> {
  const h = llama4RequirePositiveU32(nHeads, "nHeads");
  const kvh = llama4RequirePositiveU32(nKvHeads, "nKvHeads");
  if (h % kvh !== 0) {
    throw new Error(`llama4: nHeads (${h}) must be divisible by nKvHeads (${kvh})`);
  }
  const d = llama4RequirePositiveU32(headDim, "headDim");
  const p = llama4RequireNonNegativeU32(pos, "pos");
  const chunk = llama4RequirePositiveU32(chunkSize, "chunkSize");
  const fl = llama4RequireFinite(floorScale, "floorScale");
  const sc = llama4RequireFinite(attnScale, "attnScale");

  const buf = new ArrayBuffer(32);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = h;
  u32[1] = kvh;
  u32[2] = d;
  u32[3] = p;
  u32[4] = chunk;
  u32[5] = isNope ? 1 : 0;
  f32[6] = fl;
  f32[7] = sc;
  return new Uint8Array(buf);
}

/** Reference JS implementation matching `llama4_attn.wgsl` (NoPE temperature scaling + chunked local attention). */
export function llama4AttnLikeCpu(
  q: Float32Array,
  kCache: Float32Array,
  vCache: Float32Array,
  nHeads: number,
  nKvHeads: number,
  headDim: number,
  pos: number,
  chunkSize: number,
  isNope: boolean,
  floorScale = 8192,
  attnScale = 0.1,
): Float32Array {
  const hCount = llama4RequirePositiveU32(nHeads, "nHeads");
  const kvCount = llama4RequirePositiveU32(nKvHeads, "nKvHeads");
  if (hCount % kvCount !== 0) {
    throw new Error(`llama4AttnLikeCpu: nHeads (${hCount}) must be divisible by nKvHeads (${kvCount})`);
  }
  const d = llama4RequirePositiveU32(headDim, "headDim");
  const p = llama4RequireNonNegativeU32(pos, "pos");
  const chunk = llama4RequirePositiveU32(chunkSize, "chunkSize");
  const fl = llama4RequireFinite(floorScale, "floorScale");
  const sc = llama4RequireFinite(attnScale, "attnScale");

  const kvStride = kvCount * d;
  const maxKvSlots = Math.floor(Math.min(kCache.length, vCache.length) / kvStride);
  if (q.length < hCount * d) {
    throw new Error(`llama4AttnLikeCpu: q length (${q.length}) < required (${hCount * d})`);
  }
  if (maxKvSlots === 0) {
    return new Float32Array(hCount * d);
  }
  const safePos = Math.min(p, maxKvSlots - 1);

  let temp = 1.0;
  let startPos = 0;
  if (isNope) {
    const safeFloor = Math.max(fl, 1.0);
    const bucket = Math.floor((safePos + 1.0) / safeFloor);
    temp = Math.log(bucket + 1.0) * sc + 1.0;
    startPos = 0;
  } else {
    const safeChunk = Math.max(chunk, 1);
    startPos = Math.floor(safePos / safeChunk) * safeChunk;
  }

  const scale = (1.0 / Math.sqrt(d)) * temp;
  const group = Math.max(Math.floor(hCount / kvCount), 1);
  const out = new Float32Array(hCount * d);

  for (let h = 0; h < hCount; h++) {
    const kvH = Math.min(Math.floor(h / group), kvCount - 1);
    const qBase = h * d;
    let maxScore = -3.402823466e38;
    let sumExp = 0;
    const acc = new Float64Array(d);

    for (let t = startPos; t <= safePos; t++) {
      const kvBase = (t * kvCount + kvH) * d;
      let dot = 0;
      for (let i = 0; i < d; i++) {
        dot += (q[qBase + i] ?? 0) * (kCache[kvBase + i] ?? 0);
      }
      const score = dot * scale;
      if (score > maxScore) {
        const rescale = maxScore < -1.0e30 ? 0 : Math.exp(maxScore - score);
        sumExp = sumExp * rescale + 1;
        for (let i = 0; i < d; i++) {
          acc[i] = (acc[i] ?? 0) * rescale + (vCache[kvBase + i] ?? 0);
        }
        maxScore = score;
      } else {
        const w = Math.exp(score - maxScore);
        sumExp += w;
        for (let i = 0; i < d; i++) {
          acc[i] = (acc[i] ?? 0) + w * (vCache[kvBase + i] ?? 0);
        }
      }
    }

    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let i = 0; i < d; i++) {
      out[qBase + i] = (acc[i] ?? 0) * invSum;
    }
  }
  return out;
}
