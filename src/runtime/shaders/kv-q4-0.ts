// shaders/kv-q4-0.ts (T3139.3.1): WebGPU block-32 symmetric Q4_0 KV cache quantization/dequantization,
// decode attention shader wrappers, buffer layout sizing, and CPU reference implementation.

import { floatOfHalf } from "./halves.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const KV_Q4_0_ATTN = WGSL_MODULES.kv_q4_0_attn;
export const KV_Q4_0_QUANTIZE = WGSL_MODULES.kv_q4_0_quantize;

export const KV_Q4_BLOCK_SIZE = 32;
export const KV_Q4_WORDS_PER_BLOCK = 4;

const KV_Q4_MAX_U32 = 0xffff_ffff;

export type KvQ4CacheLayout = {
  readonly nKvHeads: number;
  readonly headSize: number;
  readonly capacity: number;
  readonly blocksPerHead: number;
  readonly kvDimWords: number;
  readonly kvDimBlocks: number;
  readonly quantsWords: number;
  readonly scalesWords: number;
  readonly quantsBytes: number;
  readonly scalesBytes: number;
  readonly totalPerTensorBytes: number;
  readonly totalKvBytes: number;
  readonly fp16BaselineBytes: number;
  readonly compressionRatio: number;
};

function kvQ4RequirePositiveInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value <= 0 || value > KV_Q4_MAX_U32) {
    throw new Error(`${name} must be a positive u32 integer, got ${String(value)}.`);
  }
  return value;
}

function kvQ4RequireNonNegativeInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > KV_Q4_MAX_U32) {
    throw new Error(`${name} must be a non-negative u32 integer, got ${String(value)}.`);
  }
  return value;
}

function kvQ4ValidateDims(nHeads: number, nKvHeads: number, headSize: number, pos: number): void {
  kvQ4RequirePositiveInt(nHeads, "nHeads");
  kvQ4RequirePositiveInt(nKvHeads, "nKvHeads");
  if (nHeads % nKvHeads !== 0) {
    throw new Error(`nHeads (${nHeads}) must be divisible by nKvHeads (${nKvHeads}).`);
  }
  kvQ4RequirePositiveInt(headSize, "headSize");
  if (headSize % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by ${KV_Q4_BLOCK_SIZE}.`);
  }
  kvQ4RequireNonNegativeInt(pos, "pos");
}

function kvQ4RequireMinLength(len: number, minLen: number, name: string): void {
  if (len < minLen) {
    throw new Error(`${name} length (${len}) is smaller than required (${minLen}).`);
  }
}

function kvQ4F32ToF16Bits(v: number): number {
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = v;
  const bits = u32[0] ?? 0;
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 112;
  let mant = bits & 0x7fffff;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x800000;
    const shift = 14 - exp;
    const rest = mant & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    let val = mant >>> shift;
    if (rest > mid || (rest === mid && (val & 1) !== 0)) val += 1;
    return sign | val;
  }
  const rest = mant & 0x1fff;
  let val = (exp << 10) | (mant >>> 13);
  if (rest > 0x1000 || (rest === 0x1000 && (val & 1) !== 0)) val += 1;
  return sign | val;
}

/** Compute GPU storage buffer layout and compression ratio for a block-32 Q4_0 KV cache. */
export function kvQ4_0CacheLayout(nKvHeads: number, headSize: number, capacity: number): KvQ4CacheLayout {
  kvQ4RequirePositiveInt(nKvHeads, "nKvHeads");
  kvQ4RequirePositiveInt(headSize, "headSize");
  if (headSize % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by ${KV_Q4_BLOCK_SIZE}.`);
  }
  kvQ4RequirePositiveInt(capacity, "capacity");
  const blocksPerHead = headSize >> 5;
  const kvDimWords = (nKvHeads * headSize) >> 3;
  const kvDimBlocks = nKvHeads * blocksPerHead;
  const quantsWords = capacity * kvDimWords;
  const scalesWords = Math.ceil((capacity * kvDimBlocks) / 2);
  const quantsBytes = quantsWords * 4;
  const scalesBytes = scalesWords * 4;
  const totalPerTensorBytes = quantsBytes + scalesBytes;
  const totalKvBytes = totalPerTensorBytes * 2;
  const fp16BaselineBytes = capacity * nKvHeads * headSize * 2 * 2;
  const compressionRatio = totalKvBytes > 0 ? fp16BaselineBytes / totalKvBytes : 0;
  return {
    nKvHeads,
    headSize,
    capacity,
    blocksPerHead,
    kvDimWords,
    kvDimBlocks,
    quantsWords,
    scalesWords,
    quantsBytes,
    scalesBytes,
    totalPerTensorBytes,
    totalKvBytes,
    fp16BaselineBytes,
    compressionRatio,
  };
}

/** Build uniform parameters for KV_Q4_0_QUANTIZE (32 bytes, 16-byte aligned). */
export function kvQ4_0QuantizeParams(nKvHeads: number, headSize: number, pos: number): Uint32Array<ArrayBuffer> {
  kvQ4RequirePositiveInt(nKvHeads, "nKvHeads");
  kvQ4RequirePositiveInt(headSize, "headSize");
  if (headSize % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by ${KV_Q4_BLOCK_SIZE}.`);
  }
  kvQ4RequireNonNegativeInt(pos, "pos");
  const blocksPerHead = headSize >> 5;
  const kvDimWords = (nKvHeads * headSize) >> 3;
  const kvDimBlocks = nKvHeads * blocksPerHead;
  return new Uint32Array([nKvHeads, headSize, pos, blocksPerHead, kvDimWords, kvDimBlocks, 0, 0]);
}

/** Build uniform parameters for KV_Q4_0_ATTN (32 bytes, 16-byte aligned). */
export function kvQ4_0AttnParams(
  nHeads: number,
  nKvHeads: number,
  headSize: number,
  pos: number,
): Uint32Array<ArrayBuffer> {
  kvQ4ValidateDims(nHeads, nKvHeads, headSize, pos);
  const blocksPerHead = headSize >> 5;
  const kvDimWords = (nKvHeads * headSize) >> 3;
  const kvDimBlocks = nKvHeads * blocksPerHead;
  return new Uint32Array([nHeads, nKvHeads, headSize, pos, blocksPerHead, kvDimWords, kvDimBlocks, 0]);
}

/** Pack float32 tensor [rows * dim] (dim % 32 === 0) into WGSL Q4_0 (u32 packed 8x4-bit nibbles + u32 packed 2x f16 scales). */
export function packKvQ4_0ForWgsl(src: Float32Array): { quants: Uint32Array; scales: Uint32Array } {
  if (src.length % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`packKvQ4_0ForWgsl requires length divisible by ${KV_Q4_BLOCK_SIZE}, got ${src.length}`);
  }
  const numBlocks = src.length >> 5;
  const quants = new Uint32Array(src.length >> 3);
  const scales = new Uint32Array(Math.ceil(numBlocks / 2));

  for (let b = 0; b < numBlocks; b++) {
    const base = b << 5;
    let amax = 0;
    for (let i = 0; i < KV_Q4_BLOCK_SIZE; i++) {
      const val = src[base + i] ?? 0;
      if (!Number.isFinite(val)) {
        throw new Error(`packKvQ4_0ForWgsl encountered non-finite value at index ${base + i}: ${String(val)}`);
      }
      const a = Math.abs(val);
      if (a > amax) amax = a;
    }
    const f16 = kvQ4F32ToF16Bits(amax / 7);
    const sc = floatOfHalf(f16);
    if (!Number.isFinite(sc)) {
      throw new Error(`packKvQ4_0ForWgsl block ${b} scale overflows float16 (amax=${amax}).`);
    }
    const pairIdx = b >> 1;
    const prev = scales[pairIdx] ?? 0;
    if ((b & 1) === 0) {
      scales[pairIdx] = (prev & 0xffff0000) | f16;
    } else {
      scales[pairIdx] = (prev & 0x0000ffff) | (f16 << 16);
    }
    const inv = sc > 0 ? 1 / sc : 0;
    const wBase = b << 2;
    for (let w = 0; w < KV_Q4_WORDS_PER_BLOCK; w++) {
      let packed = 0;
      for (let lane = 0; lane < 8; lane++) {
        const val = src[base + w * 8 + lane] ?? 0;
        const q = Math.max(-8, Math.min(7, Math.round(val * inv)));
        packed |= ((q + 8) & 0xf) << (lane * 4);
      }
      quants[wBase + w] = packed >>> 0;
    }
  }
  return { quants, scales };
}

/** Dequantize WGSL Q4_0 packed nibbles + f16 scales back into float32. */
export function unpackKvQ4_0FromWgsl(quants: Uint32Array, scales: Uint32Array, numElements: number): Float32Array {
  kvQ4RequireNonNegativeInt(numElements, "numElements");
  if (numElements % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`unpackKvQ4_0FromWgsl requires numElements divisible by ${KV_Q4_BLOCK_SIZE}, got ${numElements}`);
  }
  const numBlocks = numElements >> 5;
  kvQ4RequireMinLength(quants.length, numElements >> 3, "quants");
  kvQ4RequireMinLength(scales.length, Math.ceil(numBlocks / 2), "scales");

  const out = new Float32Array(numElements);
  for (let b = 0; b < numBlocks; b++) {
    const wordScale = scales[b >>> 1] ?? 0;
    const sc = floatOfHalf((b & 1) === 0 ? wordScale & 0xffff : (wordScale >>> 16) & 0xffff);
    const wBase = b << 2;
    const eBase = b << 5;
    for (let w = 0; w < KV_Q4_WORDS_PER_BLOCK; w++) {
      const word = quants[wBase + w] ?? 0;
      for (let lane = 0; lane < 8; lane++) {
        const nibble = (word >>> (lane * 4)) & 0xf;
        out[eBase + w * 8 + lane] = (nibble - 8) * sc;
      }
    }
  }
  return out;
}

/** CPU reference mirroring KV_Q4_0_ATTN WGSL math (packed 8x4-bit nibbles + packed 2x f16 scales). */
export function kvQ4_0AttnLikeCpu(opts: {
  q: Float32Array;
  kQuants: Uint32Array;
  kScales: Uint32Array;
  vQuants: Uint32Array;
  vScales: Uint32Array;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  pos: number;
}): Float32Array {
  const { q, kQuants, kScales, vQuants, vScales, nHeads, nKvHeads, headSize, pos } = opts;
  kvQ4ValidateDims(nHeads, nKvHeads, headSize, pos);

  const kvMul = nHeads / nKvHeads;
  const headWords = headSize >> 3;
  const headBlocks = headSize >> 5;
  const kvDimWords = nKvHeads * headWords;
  const kvDimBlocks = nKvHeads * headBlocks;
  const seqLen = pos + 1;
  const reqWords = seqLen * kvDimWords;
  const reqScaleWords = Math.ceil((seqLen * kvDimBlocks) / 2);

  kvQ4RequireMinLength(q.length, nHeads * headSize, "q");
  kvQ4RequireMinLength(kQuants.length, reqWords, "kQuants");
  kvQ4RequireMinLength(vQuants.length, reqWords, "vQuants");
  kvQ4RequireMinLength(kScales.length, reqScaleWords, "kScales");
  kvQ4RequireMinLength(vScales.length, reqScaleWords, "vScales");

  const invSqrt = 1 / Math.sqrt(headSize);
  const out = new Float32Array(nHeads * headSize);

  const unpackQ4 = (word: number, lane: number) => ((word >>> ((lane & 7) * 4)) & 0xf) - 8;
  const readScale = (scales: Uint32Array, idx: number) => {
    const word = scales[idx >>> 1] ?? 0;
    return floatOfHalf((idx & 1) === 0 ? word & 0xffff : (word >>> 16) & 0xffff);
  };

  for (let h = 0; h < nHeads; h++) {
    const kvh = (h / kvMul) | 0;
    const qBase = h * headSize;
    const scores = new Float32Array(pos + 1);
    let maxScore = -Infinity;
    for (let t = 0; t <= pos; t++) {
      const kWordBase = t * kvDimWords + kvh * headWords;
      const kBlkBase = t * kvDimBlocks + kvh * headBlocks;
      let dot = 0;
      for (let b = 0; b < headBlocks; b++) {
        const sc = readScale(kScales, kBlkBase + b);
        let bDot = 0;
        const w0 = b * KV_Q4_WORDS_PER_BLOCK;
        const e0 = b * KV_Q4_BLOCK_SIZE;
        for (let w = 0; w < KV_Q4_WORDS_PER_BLOCK; w++) {
          const word = kQuants[kWordBase + w0 + w] ?? 0;
          const e = e0 + w * 8;
          for (let lane = 0; lane < 8; lane++) {
            bDot += (q[qBase + e + lane] ?? 0) * unpackQ4(word, lane);
          }
        }
        dot += bDot * sc;
      }
      const s = dot * invSqrt;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }

    let sumExp = 0;
    for (let t = 0; t <= pos; t++) {
      const w = Math.exp((scores[t] ?? 0) - maxScore);
      scores[t] = w;
      sumExp += w;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;

    for (let d = 0; d < headSize; d++) {
      const dWord = d >> 3;
      const dLane = d & 7;
      const dBlock = d >> 5;
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const vWordBase = t * kvDimWords + kvh * headWords;
        const vBlkBase = t * kvDimBlocks + kvh * headBlocks;
        const vSc = readScale(vScales, vBlkBase + dBlock);
        const vVal = unpackQ4(vQuants[vWordBase + dWord] ?? 0, dLane) * vSc;
        acc += (scores[t] ?? 0) * invSum * vVal;
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}
