// shaders/kv-q8-0.ts (T909.2.2, T1838): WebGPU decode attention shader wrapper and CPU reference
// for block-32 Q8_0 quantized KV caches (packed 4x i8 quants + packed 2x f16 scales).

import { floatOfHalf } from "./halves.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const KV_Q8_0_ATTN = WGSL_MODULES.kv_q8_0_attn;

const KV_Q8_MAX_U32 = 0xffffffff;

function requirePositiveInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value <= 0 || value > KV_Q8_MAX_U32) {
    throw new Error(`${name} must be a positive u32 integer, got ${value}.`);
  }
  return value;
}

function requireKvQ8NonNegativeInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0 || value > KV_Q8_MAX_U32) {
    throw new Error(`${name} must be a non-negative u32 integer, got ${value}.`);
  }
  return value;
}

function validateAttnDims(nHeads: number, nKvHeads: number, headSize: number, pos: number): void {
  requirePositiveInt(nHeads, "nHeads");
  requirePositiveInt(nKvHeads, "nKvHeads");
  if (nHeads % nKvHeads !== 0) {
    throw new Error(`nHeads (${nHeads}) must be divisible by nKvHeads (${nKvHeads}).`);
  }
  requirePositiveInt(headSize, "headSize");
  if (headSize % 32 !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by 32.`);
  }
  requireKvQ8NonNegativeInt(pos, "pos");
}

function requireMinLength(len: number, minLen: number, name: string): void {
  if (len < minLen) {
    throw new Error(`${name} length (${len}) is smaller than required (${minLen}).`);
  }
}

/** Build uniform parameters for KV_Q8_0_ATTN. */
export function kvQ8_0AttnParams(
  nHeads: number,
  nKvHeads: number,
  headSize: number,
  pos: number,
): Uint32Array<ArrayBuffer> {
  validateAttnDims(nHeads, nKvHeads, headSize, pos);
  const blocksPerHead = headSize >> 5;
  const kvDimWords = (nKvHeads * headSize) >> 2;
  const kvDimBlocks = nKvHeads * blocksPerHead;
  return new Uint32Array([nHeads, nKvHeads, headSize, pos, blocksPerHead, kvDimWords, kvDimBlocks, 0]);
}

function f32ToF16Bits(v: number): number {
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  f32[0] = v;
  const bits = u32[0];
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
export function kvQ8_0AttnLikeCpu(opts: {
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
  validateAttnDims(nHeads, nKvHeads, headSize, pos);

  const kvMul = nHeads / nKvHeads;
  const headWords = headSize >> 2;
  const headBlocks = headSize >> 5;
  const kvDimWords = nKvHeads * headWords;
  const kvDimBlocks = nKvHeads * headBlocks;
  const seqLen = pos + 1;
  const reqWords = seqLen * kvDimWords;
  const reqScaleWords = Math.ceil((seqLen * kvDimBlocks) / 2);

  requireMinLength(q.length, nHeads * headSize, "q");
  requireMinLength(kQuants.length, reqWords, "kQuants");
  requireMinLength(vQuants.length, reqWords, "vQuants");
  requireMinLength(kScales.length, reqScaleWords, "kScales");
  requireMinLength(vScales.length, reqScaleWords, "vScales");

  const invSqrt = 1 / Math.sqrt(headSize);
  const out = new Float32Array(nHeads * headSize);

  const unpackI8 = (word: number, lane: number) => (word << (24 - lane * 8)) >> 24;
  const readScale = (scales: Uint32Array, idx: number) => {
    const word = scales[idx >>> 1];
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
        const w0 = b * 8;
        const e0 = b * 32;
        for (let w = 0; w < 8; w++) {
          const word = kQuants[kWordBase + w0 + w];
          const e = e0 + w * 4;
          bDot += q[qBase + e + 0] * unpackI8(word, 0);
          bDot += q[qBase + e + 1] * unpackI8(word, 1);
          bDot += q[qBase + e + 2] * unpackI8(word, 2);
          bDot += q[qBase + e + 3] * unpackI8(word, 3);
        }
        dot += bDot * sc;
      }
      const s = dot * invSqrt;
      scores[t] = s;
      if (s > maxScore) maxScore = s;
    }

    let sumExp = 0;
    for (let t = 0; t <= pos; t++) {
      const w = Math.exp(scores[t] - maxScore);
      scores[t] = w;
      sumExp += w;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;

    for (let d = 0; d < headSize; d++) {
      const dWord = d >> 2;
      const dLane = d & 3;
      const dBlock = d >> 5;
      let acc = 0;
      for (let t = 0; t <= pos; t++) {
        const vWordBase = t * kvDimWords + kvh * headWords;
        const vBlkBase = t * kvDimBlocks + kvh * headBlocks;
        const vSc = readScale(vScales, vBlkBase + dBlock);
        const vVal = unpackI8(vQuants[vWordBase + dWord], dLane) * vSc;
        acc += scores[t] * invSum * vVal;
      }
      out[qBase + d] = acc;
    }
  }
  return out;
}
