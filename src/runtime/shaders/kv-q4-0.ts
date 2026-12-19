// shaders/kv-q4-0.ts (T3139.3.1): WebGPU block-32 symmetric Q4_0 KV cache quantization/dequantization,
// decode attention shader wrappers, buffer layout sizing, and CPU reference implementation.

import { f32ToF16Bits, floatOfHalf } from "./halves.ts";
import { kvQuantAttnLikeCpu, requireKvMinLength, requireKvNonNegativeU32, requireKvPositiveU32, validateKvBlockAttnDims, type KvQuantAttnOpts } from "./kv-q8-0.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const KV_Q4_0_ATTN = WGSL_MODULES.kv_q4_0_attn;
export const KV_Q4_0_QUANTIZE = WGSL_MODULES.kv_q4_0_quantize;

export const KV_Q4_BLOCK_SIZE = 32;
export const KV_Q4_WORDS_PER_BLOCK = 4;
/** GGML Q4_0 block bytes: 2-byte f16 scale + 16-byte packed 4-bit nibbles = 18 bytes / 32 elements. */
export const KV_Q4_BLOCK_BYTES = 18;
export const KV_Q4_BYTES_PER_ELEM = KV_Q4_BLOCK_BYTES / KV_Q4_BLOCK_SIZE;
/** GGML Q8_0 block bytes: 2-byte f16 scale + 32-byte int8 quants = 34 bytes / 32 elements. */
export const KV_Q8_BLOCK_BYTES = 34;
export const KV_Q8_BYTES_PER_ELEM = KV_Q8_BLOCK_BYTES / KV_Q4_BLOCK_SIZE;

export type KvQ4VramComparison = {
  readonly nLayers: number;
  readonly nKvHeads: number;
  readonly headSize: number;
  readonly capacity: number;
  readonly q4Bytes: number;
  readonly q8Bytes: number;
  readonly fp16Bytes: number;
  readonly fp32Bytes: number;
  readonly q4BytesPerElem: number;
  readonly q8BytesPerElem: number;
  readonly reductionVsQ8: number;
  readonly reductionVsFp16: number;
  readonly compressionVsQ8: number;
  readonly compressionVsFp16: number;
};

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

/** Compute GPU storage buffer layout and compression ratio for a block-32 Q4_0 KV cache. */
export function kvQ4_0CacheLayout(nKvHeads: number, headSize: number, capacity: number): KvQ4CacheLayout {
  requireKvPositiveU32(nKvHeads, "nKvHeads");
  requireKvPositiveU32(headSize, "headSize");
  if (headSize % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by ${KV_Q4_BLOCK_SIZE}.`);
  }
  requireKvPositiveU32(capacity, "capacity");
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

/** Compare GPU storage VRAM footprint across Q4_0, Q8_0, FP16, and FP32 KV caches (K + V across `nLayers`). */
export function kvQ4_0VramComparison(
  nKvHeads: number,
  headSize: number,
  capacity: number,
  nLayers = 1,
): KvQ4VramComparison {
  requireKvPositiveU32(nLayers, "nLayers");
  const q4Layout = kvQ4_0CacheLayout(nKvHeads, headSize, capacity);
  const q4Bytes = q4Layout.totalKvBytes * nLayers;
  const q8QuantsWords = capacity * ((nKvHeads * headSize) >> 2);
  const q8ScalesWords = q4Layout.scalesWords;
  const q8Bytes = (q8QuantsWords * 4 + q8ScalesWords * 4) * 2 * nLayers;
  const fp16Bytes = q4Layout.fp16BaselineBytes * nLayers;
  const fp32Bytes = fp16Bytes * 2;
  const totalElems = 2 * nLayers * capacity * nKvHeads * headSize;
  const q4BytesPerElem = totalElems > 0 ? q4Bytes / totalElems : 0;
  const q8BytesPerElem = totalElems > 0 ? q8Bytes / totalElems : 0;
  const reductionVsQ8 = q8Bytes > 0 ? 1 - q4Bytes / q8Bytes : 0;
  const reductionVsFp16 = fp16Bytes > 0 ? 1 - q4Bytes / fp16Bytes : 0;
  const compressionVsQ8 = q4Bytes > 0 ? q8Bytes / q4Bytes : 0;
  const compressionVsFp16 = q4Bytes > 0 ? fp16Bytes / q4Bytes : 0;
  return {
    nLayers,
    nKvHeads,
    headSize,
    capacity,
    q4Bytes,
    q8Bytes,
    fp16Bytes,
    fp32Bytes,
    q4BytesPerElem,
    q8BytesPerElem,
    reductionVsQ8,
    reductionVsFp16,
    compressionVsQ8,
    compressionVsFp16,
  };
}

/** Build uniform parameters for KV_Q4_0_QUANTIZE (32 bytes, 16-byte aligned). */
export function kvQ4_0QuantizeParams(nKvHeads: number, headSize: number, pos: number): Uint32Array<ArrayBuffer> {
  requireKvPositiveU32(nKvHeads, "nKvHeads");
  requireKvPositiveU32(headSize, "headSize");
  if (headSize % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`headSize (${headSize}) must be divisible by ${KV_Q4_BLOCK_SIZE}.`);
  }
  requireKvNonNegativeU32(pos, "pos");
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
  validateKvBlockAttnDims(nHeads, nKvHeads, headSize, pos);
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
    const f16 = f32ToF16Bits(amax / 7);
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
  requireKvNonNegativeU32(numElements, "numElements");
  if (numElements % KV_Q4_BLOCK_SIZE !== 0) {
    throw new Error(`unpackKvQ4_0FromWgsl requires numElements divisible by ${KV_Q4_BLOCK_SIZE}, got ${numElements}`);
  }
  const numBlocks = numElements >> 5;
  requireKvMinLength(quants.length, numElements >> 3, "quants");
  requireKvMinLength(scales.length, Math.ceil(numBlocks / 2), "scales");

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
export function kvQ4_0AttnLikeCpu(opts: KvQuantAttnOpts): Float32Array {
  return kvQuantAttnLikeCpu(opts, 3, (word, lane) => ((word >>> ((lane & 7) * 4)) & 0xf) - 8);
}
