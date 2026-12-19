// shaders/kv-q8-0.ts (T909.2.2, T1838): WebGPU decode attention shader wrapper and CPU reference
// for block-32 Q8_0 quantized KV caches (packed 4x i8 quants + packed 2x f16 scales).

import { f32ToF16Bits, floatOfHalf, readPackedHalf } from "./halves.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const KV_Q8_0_ATTN = WGSL_MODULES.kv_q8_0_attn;

const KV_Q8_MAX_U32 = 0xffffffff;

export type KvQuantAttnOpts = {
  q: Float32Array;
  kQuants: Uint32Array;
  kScales: Uint32Array;
  vQuants: Uint32Array;
  vScales: Uint32Array;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  pos: number;
};

export function requireKvPositiveU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value <= 0 || value > KV_Q8_MAX_U32) {
    throw new Error(`${name} must be a positive u32 integer, got ${String(value)}.`);
  }
  return value;
}

export function requireKvNonNegativeU32(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > KV_Q8_MAX_U32) {
    throw new Error(`${name} must be a non-negative u32 integer, got ${String(value)}.`);
  }
  return value;
}

export function validateKvBlockAttnDims(nHeads: number, nKvHeads: number, headSize: number, pos: number): void {
  requireKvPositiveU32(nHeads, "nHeads");
  requireKvPositiveU32(nKvHeads, "nKvHeads");
  if (nHeads % nKvHeads !== 0) {
    throw new Error(`nHeads (${nHeads}) must be divisible by nKvHeads (${nKvHeads}).`);
  }
  requireKvPositiveU32(headSize, "headSize");
  if (headSize % 32 !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by 32.`);
  }
  requireKvNonNegativeU32(pos, "pos");
}

export function requireKvMinLength(len: number, minLen: number, name: string): void {
  if (len < minLen) {
    throw new Error(`${name} length (${len}) is smaller than required (${minLen}).`);
  }
}

export function kvQuantAttnLikeCpu(
  opts: KvQuantAttnOpts,
  elemsPerWordShift: number,
  unpack: (word: number, lane: number) => number,
): Float32Array {
  const { q, kQuants, kScales, vQuants, vScales, nHeads, nKvHeads, headSize, pos } = opts;
  validateKvBlockAttnDims(nHeads, nKvHeads, headSize, pos);

  const elemsPerWord = 1 << elemsPerWordShift;
  const wordsPerBlock = 32 >> elemsPerWordShift;
  const laneMask = elemsPerWord - 1;
  const kvMul = nHeads / nKvHeads;
  const headWords = headSize >> elemsPerWordShift;
  const headBlocks = headSize >> 5;
  const kvDimWords = nKvHeads * headWords;
  const kvDimBlocks = nKvHeads * headBlocks;
  const seqLen = pos + 1;
  const reqWords = seqLen * kvDimWords;
  const reqScaleWords = Math.ceil((seqLen * kvDimBlocks) / 2);

  requireKvMinLength(q.length, nHeads * headSize, "q");
  requireKvMinLength(kQuants.length, reqWords, "kQuants");
  requireKvMinLength(vQuants.length, reqWords, "vQuants");
  requireKvMinLength(kScales.length, reqScaleWords, "kScales");
  requireKvMinLength(vScales.length, reqScaleWords, "vScales");

  const invSqrt = 1 / Math.sqrt(headSize);
  const out = new Float32Array(nHeads * headSize);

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
        const sc = readPackedHalf(kScales, kBlkBase + b);
        let bDot = 0;
        const w0 = b * wordsPerBlock;
        const e0 = b * 32;
        for (let w = 0; w < wordsPerBlock; w++) {
          const word = kQuants[kWordBase + w0 + w] ?? 0;
          const e = e0 + w * elemsPerWord;
          for (let lane = 0; lane < elemsPerWord; lane++) {
            bDot += (q[qBase + e + lane] ?? 0) * unpack(word, lane);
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
      const dWord = d >> elemsPerWordShift;
      const dLane = d & laneMask;
      const dBlock = d >> 5;
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const vWordBase = t * kvDimWords + kvh * headWords;
        const vBlkBase = t * kvDimBlocks + kvh * headBlocks;
        const vSc = readPackedHalf(vScales, vBlkBase + dBlock);
        const vVal = unpack(vQuants[vWordBase + dWord] ?? 0, dLane) * vSc;
        acc += (scores[t] ?? 0) * invSum * vVal;
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}

/** Build uniform parameters for KV_Q8_0_ATTN. */
export function kvQ8_0AttnParams(
  nHeads: number,
  nKvHeads: number,
  headSize: number,
  pos: number,
): Uint32Array<ArrayBuffer> {
  validateKvBlockAttnDims(nHeads, nKvHeads, headSize, pos);
  const blocksPerHead = headSize >> 5;
  const kvDimWords = (nKvHeads * headSize) >> 2;
  const kvDimBlocks = nKvHeads * blocksPerHead;
  return new Uint32Array([nHeads, nKvHeads, headSize, pos, blocksPerHead, kvDimWords, kvDimBlocks, 0]);
}

/** Pack float32 tensor [rows * dim] (dim % 32 === 0) into WGSL Q8_0 (u32 packed i8 quants + u32 packed f16 scales). */
export function packKvQ8_0ForWgsl(src: Float32Array): { quants: Uint32Array; scales: Uint32Array } {
  if (src.length % 32 !== 0) {
    throw new Error(`packKvQ8_0ForWgsl requires length divisible by 32, got ${src.length}`);
  }
  const numBlocks = src.length >> 5;
  const quants = new Uint32Array(src.length >> 2);
  const scales = new Uint32Array(Math.ceil(numBlocks / 2));

  for (let b = 0; b < numBlocks; b++) {
    const base = b << 5;
    let amax = 0;
    for (let i = 0; i < 32; i++) {
      const val = src[base + i];
      if (!Number.isFinite(val)) {
        throw new Error(`packKvQ8_0ForWgsl encountered non-finite value at index ${base + i}: ${val}`);
      }
      const a = Math.abs(val);
      if (a > amax) amax = a;
    }
    const f16 = f32ToF16Bits(amax / 127);
    const sc = floatOfHalf(f16);
    if (!Number.isFinite(sc)) {
      throw new Error(`packKvQ8_0ForWgsl block ${b} scale overflows float16 (amax=${amax}).`);
    }
    const pairIdx = b >> 1;
    if ((b & 1) === 0) {
      scales[pairIdx] = (scales[pairIdx] & 0xffff0000) | f16;
    } else {
      scales[pairIdx] = (scales[pairIdx] & 0x0000ffff) | (f16 << 16);
    }
    const inv = sc > 0 ? 1 / sc : 0;
    const wBase = b << 3;
    for (let w = 0; w < 8; w++) {
      let packed = 0;
      for (let lane = 0; lane < 4; lane++) {
        const q = Math.max(-127, Math.min(127, Math.round(src[base + w * 4 + lane] * inv)));
        packed |= (q & 0xff) << (lane * 8);
      }
      quants[wBase + w] = packed >>> 0;
    }
  }
  return { quants, scales };
}

/** CPU reference mirroring KV_Q8_0_ATTN WGSL math (packed 4x i8 quants + packed 2x f16 scales). */
export function kvQ8_0AttnLikeCpu(opts: KvQuantAttnOpts): Float32Array {
  return kvQuantAttnLikeCpu(opts, 2, (word, lane) => (word << (24 - lane * 8)) >> 24);
}
