// shaders/superblocks.ts (T642.1, T3160.3.1): llama.cpp's blocks of 256 weights on the GPU, one table of the types, SUPERBLOCKS: of
// each, the WGSL that reads its blocks as the checkpoint holds them (with what every type shares: BLOCK_COMMON) and
// JavaScript's reading of them (the checks' answer). The GPU's reader of the types src/python/convert/superblocks.py
// reads for the converter. Moved out of prompt.ts (T642.1): the prompt's DP4A tile (prompt.ts), a token's matrix
// (fused.ts) and the embedding's rows (run.ts) take the texts from here, the GPU worker's checks the reading.
// A part of src/runtime/shaders.ts, which is the window: everything outside src/runtime/shaders/ imports that file and no part.
// A part takes its neighbours' names by static imports (T367.3: a bundler links them).
import { floatOfHalf } from "./halves.ts";
import { wgslFn } from "./common.ts";
import type { BlockPacking } from "./common.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";
// T1049, T3160.3.1: K/IQ/extended superblock WGSL decoders extracted to src/runtime/shaders/wgsl/{superblocks_helpers,superblocks_iq,dp4a,dequant}.wgsl
const BLK_READ = wgslFn(WGSL_MODULES.superblocks_helpers, "blk_byte");
const BLK_WORD = wgslFn(WGSL_MODULES.superblocks_helpers, "blk_word");
const BLK_DOT = wgslFn(WGSL_MODULES.dp4a, "blk_sum", "blk_dot", "BLK");
const BLOCK_COMMON = BLK_READ + BLK_DOT;
const BLK_F16 = wgslFn(WGSL_MODULES.superblocks_helpers, "blk_u16", "blk_f16");
const K_BITS = BLK_WORD + wgslFn(WGSL_MODULES.superblocks_helpers, "blk_bits");
const sbFn = (name: string, asName?: string): string => {
  const fn = wgslFn(WGSL_MODULES.superblocks_helpers, name);
  return asName ? fn.replace(`fn ${name}(`, `fn ${asName}(`) : fn;
};
const sbCode = (valuesFn: string, scalesFn: string, extraFns: readonly string[] = []): string =>
  (extraFns.length ? wgslFn(WGSL_MODULES.superblocks_helpers, ...extraFns) : "") +
  sbFn(valuesFn, "blk_values") +
  sbFn(scalesFn, "blk_scales");
export const IQ_WORDS = { IQ2XXS: 0, IQ2XS: 512, IQ2S: 1536, IQ3XXS: 3584, IQ3S: 3840, IQ1S: 4352, IQ4NL: 8448 };
export const CODEBOOK_BYTES = 33808;
const IQ_SEVEN = wgslFn(WGSL_MODULES.dequant, "iq_seven");
const IQ_BIND = /* wgsl */ `
@group(0) @binding(1) var<storage, read> grid: array<u32>;`;
const IQ_SIGNS = wgslFn(WGSL_MODULES.dequant, "iq_signs");
const IQ_EIGHT = wgslFn(WGSL_MODULES.superblocks_iq, "iq_eight");
const IQ_GRID = IQ_BIND + IQ_SIGNS + IQ_EIGHT;
const IQ_FOUR = wgslFn(WGSL_MODULES.superblocks_iq, "iq_four");
const IQ_SHIFTED = wgslFn(WGSL_MODULES.superblocks_iq, "iq_shifted");
const IQ_NL = wgslFn(WGSL_MODULES.superblocks_iq, "iq_nl").replace(/\b8448u\b/, `${IQ_WORDS.IQ4NL}u`);
// T547.3.3: JavaScript's reading of each type's blocks (the checks' answer, tests/kernels/blocks-model.ts's read(): the weights,
// float32 at each step), and where its float16 scales are (d and dmin: where a check draws them small)
const halfAt = (bytes: Uint8Array, at: number) => floatOfHalf(bytes[at] | (bytes[at + 1] << 8));
// (T547.3.4: of the IQ types of 8 values an entry: entryOf(p, entry) -> [the entry's first byte in the codebooks, its
// signs, its scale s], for each of a block's 32 entries)
const word = (bytes: Uint8Array, at: number) => (bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16) | (bytes[at + 3] << 24)) >>> 0;
const seven = (bits: number) => {
  let ones = 0;
  for (let b = bits; b; b >>= 1) ones += b & 1;
  return bits | ((ones & 1) << 7);
};
function iqWeights(blocks: Uint8Array, bytes: number, entryOf: (p: number, entry: number) => [number, number, number], codebooks: Uint8Array) {
  if (blocks.length % bytes !== 0) throw new Error(`iqWeights: blocks length (${blocks.length}) must be a multiple of ${bytes}`);
  if (blocks.length > 0 && codebooks.length < CODEBOOK_BYTES) throw new Error(`iqWeights: codebooks length (${codebooks.length}) < ${CODEBOOK_BYTES}`);
  const out = new Float32Array((blocks.length / bytes) * 256), grid = new Int8Array(codebooks.buffer, codebooks.byteOffset, codebooks.length);
  for (let p = 0, t0 = 0; p < blocks.length; p += bytes, t0 += 256) {
    const d = halfAt(blocks, p);
    for (let entry = 0; entry < 32; entry++) {
      const [at, signs, s] = entryOf(p, entry), scale = f(f(d * (0.5 + s)) * 0.25);
      for (let j = 0; j < 8; j++) out[t0 + 8 * entry + j] = f(scale * grid[at + j] * (signs & (1 << j) ? -1 : 1));
    }
  }
  return out;
}
// (scale(block, at, bits): a check's drawn float16 bits put where the block at `at` has its float16 scales: at16(the
// bytes' offsets))
const at16 = (...offsets: number[]) => (block: Uint8Array, at: number, bits: number) => {
  for (const offset of offsets) {
    block[at + offset] = bits & 255;
    block[at + offset + 1] = bits >> 8;
  }
};
// (T547.3.5: the weights of blocks of `bytes` each, a block's 256 by read(p, the codebooks as int8, its 256 of out))
const f = Math.fround;
function readBlocks(blocks: Uint8Array, bytes: number, codebooks: Uint8Array, read: (p: number, grid: Int8Array, out: Float32Array) => void) {
  if (blocks.length % bytes !== 0) throw new Error(`readBlocks: blocks length (${blocks.length}) must be a multiple of ${bytes}`);
  if (blocks.length > 0 && codebooks.length < CODEBOOK_BYTES) throw new Error(`readBlocks: codebooks length (${codebooks.length}) < ${CODEBOOK_BYTES}`);
  const out = new Float32Array((blocks.length / bytes) * 256), grid = new Int8Array(codebooks.buffer, codebooks.byteOffset, codebooks.length);
  for (let p = 0, t0 = 0; p < blocks.length; p += bytes, t0 += 256) read(p, grid, out.subarray(t0, t0 + 256));
  return out;
}
// a type of llama.cpp's blocks the GPU reads: its bytes, its WGSL and JavaScript's reading of it (scale: a check's
// drawn float16 bits put where a block has its float16 scales; weights: the blocks' weights, float32 at each step)
type Superblock = { bytes: number; helpers: string; codebooks: boolean; code: string;
  scale(block: Uint8Array, at: number, bits: number): void; weights(blocks: Uint8Array, codebooks?: Uint8Array): Float32Array };

export const SUPERBLOCKS = {
  Q4_K: { bytes: 144, helpers: BLK_F16 + K_BITS, codebooks: false, code: sbCode("q4_k_blk_values", "k_blk_scales"),
    scale: at16(0, 2),
    weights(blocks: Uint8Array) {
      if (blocks.length % 144 !== 0) throw new Error(`superblock weights: blocks length (${blocks.length}) must be a multiple of 144`);
      const out = new Float32Array((blocks.length / 144) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 144, t0 += 256) {
        const d = halfAt(blocks, p), dmin = halfAt(blocks, p + 2), h = p + 4;
        for (let g = 0; g < 8; g++) {
          const s = g < 4 ? blocks[h + g] & 63 : (blocks[h + 4 + g] & 15) | ((blocks[h + g - 4] >> 6) << 4);
          const m = g < 4 ? blocks[h + 4 + g] & 63 : (blocks[h + 4 + g] >> 4) | ((blocks[h + g] >> 6) << 4);
          for (let j = 0; j < 32; j++) {
            const q = (blocks[p + 16 + 32 * (g >> 1) + j] >> (4 * (g & 1))) & 15;
            out[t0 + 32 * g + j] = f(f(f(d * s) * q) - f(dmin * m));
          }
        }
      }
      return out;
    },
  },
  Q2_K: { bytes: 84, helpers: BLK_F16 + K_BITS, codebooks: false, code: sbCode("q2_k_blk_values", "q2_k_blk_scales"),
    scale: at16(80, 82),
    weights(blocks: Uint8Array) {
      if (blocks.length % 84 !== 0) throw new Error(`superblock weights: blocks length (${blocks.length}) must be a multiple of 84`);
      const out = new Float32Array((blocks.length / 84) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 84, t0 += 256) {
        const d = halfAt(blocks, p + 80), dmin = halfAt(blocks, p + 82);
        for (let i = 0; i < 256; i++) {
          const g = i >> 5, l = i & 31, sc = blocks[p + 2 * g + (l >> 4)];
          const q = (blocks[p + 16 + 32 * (g >> 2) + l] >> (2 * (g & 3))) & 3;
          out[t0 + i] = f(f(f(d * (sc & 15)) * q) - f(dmin * (sc >> 4)));
        }
      }
      return out;
    },
  },
  // T693.2: Q3_K, 110 bytes: hmask[32], qs[64], scales[12], d. Sixteen groups of 16, each a signed 6-bit scale (s - 32)
  // times d; a weight is its 3-bit value less 4 (in -4 to 3, packed as signed int8 so min is 0).
  Q3_K: { bytes: 110, helpers: BLK_F16 + K_BITS, codebooks: false, code: sbCode("q3_k_blk_values", "q3_k_blk_scales", ["q3_scale"]),
    scale: at16(108),
    weights(blocks: Uint8Array) {
      if (blocks.length % 110 !== 0) throw new Error(`superblock weights: blocks length (${blocks.length}) must be a multiple of 110`);
      const out = new Float32Array((blocks.length / 110) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 110, t0 += 256) {
        const d = halfAt(blocks, p + 108);
        for (let k = 0; k < 16; k++) {
          const low = k < 8 ? blocks[p + 96 + k] & 15 : blocks[p + 96 + k - 8] >> 4;
          const high = (blocks[p + 104 + (k & 3)] >> (2 * (k >> 2))) & 3;
          const scale = f(d * ((low | (high << 4)) - 32));
          const g = k >> 1, col = k & 1;
          for (let j = 0; j < 16; j++) {
            const l = 16 * col + j;
            const q = ((blocks[p + 32 + 32 * (g >> 2) + l] >> (2 * (g & 3))) & 3) | (((blocks[p + l] >> g) & 1) << 2);
            out[t0 + 16 * k + j] = f(scale * (q - 4));
          }
        }
      }
      return out;
    },
  },
  // T693.2: Q5_K, 176 bytes: d, dmin, scales[12], qh[32], qs[128]. Q4_K with a fifth bit in qh[32].
  Q5_K: { bytes: 176, helpers: BLK_F16 + K_BITS, codebooks: false, code: sbCode("q5_k_blk_values", "k_blk_scales"),
    scale: at16(0, 2),
    weights(blocks: Uint8Array) {
      if (blocks.length % 176 !== 0) throw new Error(`superblock weights: blocks length (${blocks.length}) must be a multiple of 176`);
      const out = new Float32Array((blocks.length / 176) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 176, t0 += 256) {
        const d = halfAt(blocks, p), dmin = halfAt(blocks, p + 2), h = p + 4;
        for (let g = 0; g < 8; g++) {
          const s = g < 4 ? blocks[h + g] & 63 : (blocks[h + 4 + g] & 15) | ((blocks[h + g - 4] >> 6) << 4);
          const m = g < 4 ? blocks[h + 4 + g] & 63 : (blocks[h + 4 + g] >> 4) | ((blocks[h + g] >> 6) << 4);
          for (let j = 0; j < 32; j++) {
            const q = ((blocks[p + 48 + 32 * (g >> 1) + j] >> (4 * (g & 1))) & 15) | (((blocks[p + 16 + j] >> g) & 1) << 4);
            out[t0 + 32 * g + j] = f(f(f(d * s) * q) - f(dmin * m));
          }
        }
      }
      return out;
    },
  },
  // T693.2: Q6_K, 210 bytes: ql[128], qh[64], scales[16], d. Sixteen groups of 16, each a signed int8 scale times d;
  // a weight is its 6-bit value less 32 (in -32 to 31, packed as signed int8 so min is 0).
  Q6_K: { bytes: 210, helpers: BLK_F16 + K_BITS, codebooks: false, code: sbCode("q6_k_blk_values", "q6_k_blk_scales"),
    scale: at16(208),
    weights(blocks: Uint8Array) {
      if (blocks.length % 210 !== 0) throw new Error(`superblock weights: blocks length (${blocks.length}) must be a multiple of 210`);
      const out = new Float32Array((blocks.length / 210) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 210, t0 += 256) {
        const d = halfAt(blocks, p + 208);
        for (let k = 0; k < 16; k++) {
          const s = (blocks[p + 192 + k] << 24) >> 24;
          const scale = f(d * s);
          const g = k >> 1, col = k & 1, h = g >> 2, r = g & 3;
          for (let j = 0; j < 16; j++) {
            const l = 16 * col + j;
            const low = (blocks[p + 64 * h + 32 * (r & 1) + l] >> (4 * (r >> 1))) & 15;
            const high = (blocks[p + 128 + 32 * h + l] >> (2 * r)) & 3;
            out[t0 + 16 * k + j] = f(scale * ((low | (high << 4)) - 32));
          }
        }
      }
      return out;
    },
  },
  // T547.3.4: IQ2_XXS, 66 bytes: d, then 8 bytes for each group of 32: four indices of 8 bits into the grid IQ2XXS, each
  // 8 weights, and a word whose low 28 bits are their signs (7 bits each: IQ_GRID's iq_seven) and whose top four the
  // group's scale s; a weight is d (s + 1/2) / 4 times the grid's value, with its sign
  IQ2_XXS: { bytes: 66, helpers: BLK_WORD + BLK_F16 + IQ_GRID + IQ_SEVEN, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 2u + 8u * g;
  let aux = blk_word(at + 4u) >> (14u * col);
  let first = iq_eight(${IQ_WORDS.IQ2XXS}u + 2u * blk_byte(at + 2u * col), iq_seven(aux & 127u));
  let second = iq_eight(${IQ_WORDS.IQ2XXS}u + 2u * blk_byte(at + 2u * col + 1u), iq_seven((aux >> 7u) & 127u));
  return vec4<u32>(first.x, first.y, second.x, second.y);
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let scale = blk_f16(block) * (0.5 + f32(blk_word(block + 6u + 8u * g) >> 28u)) * 0.25;
  return vec4<f32>(scale, 0.0, scale, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => iqWeights(blocks, 66, (p, entry) => {
      const g = entry >> 2, j = entry & 3, at = p + 2 + 8 * g, aux = word(blocks, at + 4);
      return [IQ_WORDS.IQ2XXS * 4 + 8 * blocks[at + j], seven((aux >>> (7 * j)) & 127), (aux >>> 28) & 15];
    }, codebooks ?? new Uint8Array(0)),
  },
  // IQ2_XS, 74 bytes: d, 32 words of 16 bits (each 8 weights: an index of 9 bits into the grid IQ2XS and 7 bits of
  // signs), a byte of scales for each group of 32 (the low four bits the first half's s, the high four the second's)
  IQ2_XS: { bytes: 74, helpers: BLK_WORD + BLK_F16 + IQ_GRID + IQ_SEVEN, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let words = blk_word(block + 2u + 8u * g + 4u * col);
  let first = iq_eight(${IQ_WORDS.IQ2XS}u + 2u * (words & 511u), iq_seven((words >> 9u) & 127u));
  let second = iq_eight(${IQ_WORDS.IQ2XS}u + 2u * ((words >> 16u) & 511u), iq_seven(words >> 25u));
  return vec4<u32>(first.x, first.y, second.x, second.y);
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block);
  let scales = blk_byte(block + 66u + g);
  return vec4<f32>(d * (0.5 + f32(scales & 15u)) * 0.25, 0.0, d * (0.5 + f32(scales >> 4u)) * 0.25, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => iqWeights(blocks, 74, (p, entry) => {
      const q = blocks[p + 2 + 2 * entry] | (blocks[p + 3 + 2 * entry] << 8), scales = blocks[p + 66 + (entry >> 2)];
      return [IQ_WORDS.IQ2XS * 4 + 8 * (q & 511), seven(q >> 9), entry & 2 ? scales >> 4 : scales & 15];
    }, codebooks ?? new Uint8Array(0)),
  },
  // IQ2_S, 82 bytes: d, qs[32], signs[32], qh[8], scales[8]: 8 weights are an index of 10 bits into the grid IQ2S (its
  // low 8 in qs, its high 2 in qh: a byte for each group, bits 2 l and 2 l + 1 for its l-th index) and a byte of signs;
  // the scales as IQ2_XS's
  IQ2_S: { bytes: 82, helpers: BLK_F16 + IQ_GRID, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let entry = 4u * g + 2u * col;
  let high = blk_byte(block + 66u + g) >> (4u * col);
  let first = iq_eight(${IQ_WORDS.IQ2S}u + 2u * (blk_byte(block + 2u + entry) | ((high & 3u) << 8u)), blk_byte(block + 34u + entry));
  let second = iq_eight(${IQ_WORDS.IQ2S}u + 2u * (blk_byte(block + 3u + entry) | (((high >> 2u) & 3u) << 8u)), blk_byte(block + 35u + entry));
  return vec4<u32>(first.x, first.y, second.x, second.y);
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let d = blk_f16(block);
  let scales = blk_byte(block + 74u + g);
  return vec4<f32>(d * (0.5 + f32(scales & 15u)) * 0.25, 0.0, d * (0.5 + f32(scales >> 4u)) * 0.25, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => iqWeights(blocks, 82, (p, entry) => {
      const index = blocks[p + 2 + entry] | (((blocks[p + 66 + (entry >> 2)] >> (2 * (entry & 3))) & 3) << 8), scales = blocks[p + 74 + (entry >> 2)];
      return [IQ_WORDS.IQ2S * 4 + 8 * index, blocks[p + 34 + entry], entry & 2 ? scales >> 4 : scales & 15];
    }, codebooks ?? new Uint8Array(0)),
  },
  // T547.3.5: IQ3_XXS, 98 bytes: d, qs[64] (a byte an index into the grid IQ3XXS, 4 weights), 8 words for the groups
  // of 32 as IQ2_XXS's (the signs of four groups of 8, the scale s); a weight is d (s + 1/2) / 2 times the grid's value,
  // with its sign
  IQ3_XXS: { bytes: 98, helpers: BLK_WORD + BLK_F16 + IQ_BIND + IQ_SIGNS + IQ_FOUR + IQ_SEVEN, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 2u + 8u * g + 4u * col;
  let aux = blk_word(block + 66u + 4u * g) >> (14u * col);
  let first = iq_seven(aux & 127u);
  let second = iq_seven((aux >> 7u) & 127u);
  return vec4<u32>(iq_four(${IQ_WORDS.IQ3XXS}u + blk_byte(at), first), iq_four(${IQ_WORDS.IQ3XXS}u + blk_byte(at + 1u), first >> 4u),
    iq_four(${IQ_WORDS.IQ3XXS}u + blk_byte(at + 2u), second), iq_four(${IQ_WORDS.IQ3XXS}u + blk_byte(at + 3u), second >> 4u));
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let scale = blk_f16(block) * (0.5 + f32(blk_word(block + 66u + 4u * g) >> 28u)) * 0.5;
  return vec4<f32>(scale, 0.0, scale, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => readBlocks(blocks, 98, codebooks ?? new Uint8Array(0), (p, grid, out) => {
      const d = halfAt(blocks, p);
      for (let g = 0; g < 8; g++) {
        const aux = word(blocks, p + 66 + 4 * g), scale = f(f(d * (0.5 + (aux >>> 28))) * 0.5);
        for (let e = 0; e < 8; e++) {
          const signs = seven((aux >>> (7 * (e >> 1))) & 127) >> (4 * (e & 1)), at = IQ_WORDS.IQ3XXS * 4 + 4 * blocks[p + 2 + 8 * g + e];
          for (let j = 0; j < 4; j++) out[32 * g + 4 * e + j] = f(f(scale * grid[at + j]) * (signs & (1 << j) ? -1 : 1));
        }
      }
    }),
  },
  // IQ3_S, 110 bytes: d, qs[64], qh[8], signs[32], scales[4]: 4 weights are an index of 9 bits into the grid IQ3S (a
  // byte of qs, and bit k of the byte of qh of its 32 weights for the k-th index of them), 8 a byte of signs; a byte of
  // scales for 64 weights (the low four bits the first 32's s); a weight is d (2 s + 1) times the grid's value, with its
  // sign
  IQ3_S: { bytes: 110, helpers: BLK_F16 + IQ_BIND + IQ_SIGNS + IQ_FOUR, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 2u + 8u * g + 4u * col;
  let high = blk_byte(block + 66u + g) >> (4u * col);
  let first = blk_byte(block + 74u + 4u * g + 2u * col);
  let second = blk_byte(block + 75u + 4u * g + 2u * col);
  return vec4<u32>(iq_four(${IQ_WORDS.IQ3S}u + (blk_byte(at) | ((high & 1u) << 8u)), first),
    iq_four(${IQ_WORDS.IQ3S}u + (blk_byte(at + 1u) | (((high >> 1u) & 1u) << 8u)), first >> 4u),
    iq_four(${IQ_WORDS.IQ3S}u + (blk_byte(at + 2u) | (((high >> 2u) & 1u) << 8u)), second),
    iq_four(${IQ_WORDS.IQ3S}u + (blk_byte(at + 3u) | (((high >> 3u) & 1u) << 8u)), second >> 4u));
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let scale = blk_f16(block) * f32(2u * ((blk_byte(block + 106u + g / 2u) >> (4u * (g % 2u))) & 15u) + 1u);
  return vec4<f32>(scale, 0.0, scale, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => readBlocks(blocks, 110, codebooks ?? new Uint8Array(0), (p, grid, out) => {
      const d = halfAt(blocks, p);
      for (let g = 0; g < 8; g++) {
        const scale = f(d * (2 * ((blocks[p + 106 + (g >> 1)] >> (4 * (g & 1))) & 15) + 1));
        for (let e = 0; e < 8; e++) {
          const index = blocks[p + 2 + 8 * g + e] | (((blocks[p + 66 + g] >> e) & 1) << 8);
          const signs = blocks[p + 74 + 4 * g + (e >> 1)] >> (4 * (e & 1)), at = IQ_WORDS.IQ3S * 4 + 4 * index;
          for (let j = 0; j < 4; j++) out[32 * g + 4 * e + j] = f(f(scale * grid[at + j]) * (signs & (1 << j) ? -1 : 1));
        }
      }
    }),
  },
  // IQ1_S, 50 bytes: d, qs[32], 8 words of 16 bits: 8 weights are an index of 11 bits into the grid IQ1S (a byte of qs,
  // and bits 3 l to 3 l + 2 of its 32 weights' word for the l-th index); the word's bits 12 to 14 the scale s and its
  // top bit the sign of the shift (IQ_SHIFTED)
  IQ1_S: { bytes: 50, helpers: BLK_F16 + IQ_BIND + IQ_SHIFTED, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let qh = blk_u16(block + 34u + 2u * g);
  let at = block + 2u + 4u * g + 2u * col;
  let first = iq_shifted(${IQ_WORDS.IQ1S}u + 2u * (blk_byte(at) | (((qh >> (6u * col)) & 7u) << 8u)), qh >> 15u);
  let second = iq_shifted(${IQ_WORDS.IQ1S}u + 2u * (blk_byte(at + 1u) | (((qh >> (6u * col + 3u)) & 7u) << 8u)), qh >> 15u);
  return vec4<u32>(first.x, first.y, second.x, second.y);
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let scale = blk_f16(block) * f32(2u * ((blk_u16(block + 34u + 2u * g) >> 12u) & 7u) + 1u) * 0.125;
  return vec4<f32>(scale, 0.0, scale, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => readBlocks(blocks, 50, codebooks ?? new Uint8Array(0), (p, grid, out) => {
      const d = halfAt(blocks, p);
      for (let g = 0; g < 8; g++) {
        const qh = blocks[p + 34 + 2 * g] | (blocks[p + 35 + 2 * g] << 8), scale = f(d * (2 * ((qh >> 12) & 7) + 1)), shift = qh & 0x8000 ? -0.125 : 0.125;
        for (let l = 0; l < 4; l++) {
          const at = IQ_WORDS.IQ1S * 4 + 8 * (blocks[p + 2 + 4 * g + l] | (((qh >> (3 * l)) & 7) << 8));
          for (let j = 0; j < 8; j++) out[32 * g + 8 * l + j] = f(scale * (grid[at + j] + shift));
        }
      }
    }),
  },
  // IQ1_M, 56 bytes: qs[32], qh[16], 4 words of 16 bits, and no d of its own (the top four bits of the four words, the
  // first word's the lowest): 8 weights are an index of 11 bits into the grid IQ1S (a byte of qs and the low three bits
  // of its four of qh: a byte for 16 weights, the low half the first 8), whose fourth bit is the sign of its shift
  // (IQ_SHIFTED); a word's low 12 bits the scales s of its four groups of 16
  IQ1_M: { bytes: 56, helpers: BLK_WORD + IQ_BIND + IQ_SHIFTED, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let four = blk_byte(block + 32u + 2u * g + col);
  let at = block + 4u * g + 2u * col;
  let first = iq_shifted(${IQ_WORDS.IQ1S}u + 2u * (blk_byte(at) | ((four & 7u) << 8u)), (four >> 3u) & 1u);
  let second = iq_shifted(${IQ_WORDS.IQ1S}u + 2u * (blk_byte(at + 1u) | (((four >> 4u) & 7u) << 8u)), four >> 7u);
  return vec4<u32>(first.x, first.y, second.x, second.y);
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let low = blk_word(block + 48u);
  let high = blk_word(block + 52u);
  let bits = ((low & 65535u) >> 12u) | ((low >> 24u) & 0xf0u) | (((high & 65535u) >> 4u) & 0xf00u) | ((high >> 16u) & 0xf000u);
  let d = unpack2x16float(bits).x * 0.125;
  let word = (select(low, high, g >= 4u) >> (16u * ((g / 2u) % 2u))) & 65535u;
  let shift = 6u * (g % 2u);
  return vec4<f32>(d * f32(2u * ((word >> shift) & 7u) + 1u), 0.0, d * f32(2u * ((word >> (shift + 3u)) & 7u) + 1u), 0.0);
}`,
    scale: (block: Uint8Array, at: number, bits: number) => {
      for (let i = 0; i < 4; i++) block[at + 49 + 2 * i] = (block[at + 49 + 2 * i] & 15) | (((bits >> (4 * i)) & 15) << 4);
    },
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => readBlocks(blocks, 56, codebooks ?? new Uint8Array(0), (p, grid, out) => {
      const w = [0, 1, 2, 3].map((i) => blocks[p + 48 + 2 * i] | (blocks[p + 49 + 2 * i] << 8));
      const bits = (w[0] >> 12) | ((w[1] >> 8) & 0xf0) | ((w[2] >> 4) & 0xf00) | (w[3] & 0xf000);
      const d = floatOfHalf(bits);
      for (let h = 0; h < 16; h++) {
        const scale = f(d * (2 * ((w[h >> 2] >> (3 * (h & 3))) & 7) + 1));
        for (let k = 0; k < 2; k++) {
          const four = (blocks[p + 32 + h] >> (4 * k)) & 15, shift = four & 8 ? -0.125 : 0.125;
          const at = IQ_WORDS.IQ1S * 4 + 8 * (blocks[p + 2 * h + k] | ((four & 7) << 8));
          for (let j = 0; j < 8; j++) out[16 * h + 8 * k + j] = f(scale * (grid[at + j] + shift));
        }
      }
    }),
  },
  // IQ4_XS, 136 bytes: d, a word of 16 bits (the top two bits of the groups' scales: bits 2 g and 2 g + 1), scales_l[4]
  // (their low four, a byte for two groups, the low half first), qs[128] (a group's 16 bytes: the low halves its first 16
  // weights, the high its last); a weight is d (ls - 32) times IQ4NL's value of its four bits
  IQ4_XS: { bytes: 136, helpers: BLK_WORD + BLK_F16 + IQ_BIND + IQ_NL, codebooks: true, code: /* wgsl */ `
fn blk_values(block: u32, g: u32, col: u32) -> vec4<u32> {
  let at = block + 8u + 16u * g;
  let shift = 4u * col;
  return vec4<u32>(iq_nl((blk_word(at) >> shift) & 0x0F0F0F0Fu), iq_nl((blk_word(at + 4u) >> shift) & 0x0F0F0F0Fu),
    iq_nl((blk_word(at + 8u) >> shift) & 0x0F0F0F0Fu), iq_nl((blk_word(at + 12u) >> shift) & 0x0F0F0F0Fu));
}
fn blk_scales(block: u32, g: u32) -> vec4<f32> {
  let low = (blk_byte(block + 4u + g / 2u) >> (4u * (g % 2u))) & 15u;
  let high = (blk_word(block + 2u) >> (2u * g)) & 3u;
  let scale = blk_f16(block) * (f32(low | (high << 4u)) - 32.0);
  return vec4<f32>(scale, 0.0, scale, 0.0);
}`,
    scale: at16(0),
    weights: (blocks: Uint8Array, codebooks?: Uint8Array) => readBlocks(blocks, 136, codebooks ?? new Uint8Array(0), (p, grid, out) => {
      const d = halfAt(blocks, p), high = blocks[p + 2] | (blocks[p + 3] << 8);
      for (let g = 0; g < 8; g++) {
        const ls = ((blocks[p + 4 + (g >> 1)] >> (4 * (g & 1))) & 15) | (((high >> (2 * g)) & 3) << 4), scale = f(d * (ls - 32));
        for (let i = 0; i < 32; i++) {
          const byte = blocks[p + 8 + 16 * g + (i & 15)], code = i < 16 ? byte & 15 : byte >> 4;
          out[32 * g + i] = f(scale * grid[IQ_WORDS.IQ4NL * 4 + code]);
        }
      }
    }),
  },
} satisfies Record<BlockPacking, Superblock>;

// ---- T3131: auxiliary/widened GGML dequantization definitions (TQ1_0, TQ2_0, Q8_1, Q8_K) matching
// src/python/convert/superblocks.py (WIDENED) and src/python/convert/readers.py (Q8_1) bit-for-bit.
export type ExtendedBlockName = "TQ1_0" | "TQ2_0" | "Q8_1" | "Q8_K";
type ExtendedBlock = {
  values: number;
  bytes: number;
  helpers: string;
  code: string;
  scale(block: Uint8Array, at: number, bits: number): void;
  weights(blocks: Uint8Array): Float32Array;
};

const f32At = (bytes: Uint8Array, at: number) => {
  const view = new DataView(bytes.buffer, bytes.byteOffset + at, 4);
  return view.getFloat32(0, true);
};

const atF32FromHalf = (offset: number) => (block: Uint8Array, at: number, bits: number) => {
  const view = new DataView(block.buffer, block.byteOffset + at + offset, 4);
  view.setFloat32(0, floatOfHalf(bits), true);
};

const base3Trit = (byte: number, digit: number): number => {
  let left = byte & 255;
  for (let i = 0; i < digit; i++) left = (left * 3) & 255;
  return ((left * 3) >> 8) & 255;
};

export const EXTENDED_BLOCKS = {
  // TQ1_0 (ggml type 34): 54 bytes, 256 ternary weights (-d, 0, +d).
  TQ1_0: {
    values: 256,
    bytes: 54,
    helpers: BLK_F16 + BLK_READ,
    code: sbCode("tq1_0_blk_values", "tq1_0_blk_scales", ["blk_trit", "tq1_0_value"]),
    scale: at16(52),
    weights(blocks: Uint8Array) {
      if (blocks.length % 54 !== 0) throw new Error(`extended block weights: blocks length (${blocks.length}) must be a multiple of 54`);
      const out = new Float32Array((blocks.length / 54) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 54, t0 += 256) {
        const d = halfAt(blocks, p + 52);
        for (let n = 0; n < 5; n++) {
          for (let m = 0; m < 32; m++) out[t0 + 32 * n + m] = f((base3Trit(blocks[p + m], n) - 1) * d);
        }
        for (let n = 0; n < 5; n++) {
          for (let m = 0; m < 16; m++) out[t0 + 160 + 16 * n + m] = f((base3Trit(blocks[p + 32 + m], n) - 1) * d);
        }
        for (let n = 0; n < 4; n++) {
          for (let m = 0; m < 4; m++) out[t0 + 240 + 4 * n + m] = f((base3Trit(blocks[p + 48 + m], n) - 1) * d);
        }
      }
      return out;
    },
  },
  // TQ2_0 (ggml type 35): 66 bytes, 256 weights from 2-bit codes (q - 1) * d.
  TQ2_0: {
    values: 256,
    bytes: 66,
    helpers: BLK_F16 + K_BITS,
    code: sbCode("tq2_0_blk_values", "tq2_0_blk_scales"),
    scale: at16(64),
    weights(blocks: Uint8Array) {
      if (blocks.length % 66 !== 0) throw new Error(`extended block weights: blocks length (${blocks.length}) must be a multiple of 66`);
      const out = new Float32Array((blocks.length / 66) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 66, t0 += 256) {
        const d = halfAt(blocks, p + 64);
        for (let h = 0; h < 2; h++) {
          for (let l = 0; l < 4; l++) {
            const shift = 2 * l;
            for (let m = 0; m < 32; m++) {
              const q = (blocks[p + 32 * h + m] >> shift) & 3;
              out[t0 + 128 * h + 32 * l + m] = f((q - 1) * d);
            }
          }
        }
      }
      return out;
    },
  },
  // Q8_1 (ggml type 9): 36 bytes, 32 weights: d (float16), s (float16 = d * sum(qs)), qs[32] (int8).
  Q8_1: {
    values: 32,
    bytes: 36,
    helpers: BLK_F16 + BLK_WORD,
    code: sbCode("q8_1_blk_values", "q8_1_blk_scales"),
    scale: at16(0),
    weights(blocks: Uint8Array) {
      if (blocks.length % 36 !== 0) throw new Error(`extended block weights: blocks length (${blocks.length}) must be a multiple of 36`);
      const out = new Float32Array((blocks.length / 36) * 32);
      for (let p = 0, t0 = 0; p < blocks.length; p += 36, t0 += 32) {
        const d = halfAt(blocks, p);
        for (let i = 0; i < 32; i++) {
          const q = (blocks[p + 4 + i] << 24) >> 24;
          out[t0 + i] = f(d * q);
        }
      }
      return out;
    },
  },
  // Q8_K (ggml type 15): 292 bytes, 256 weights: d (float32), qs[256] (int8), bsums[16] (int16).
  Q8_K: {
    values: 256,
    bytes: 292,
    helpers: BLK_WORD,
    code: sbCode("q8_k_blk_values", "q8_k_blk_scales"),
    scale: atF32FromHalf(0),
    weights(blocks: Uint8Array) {
      if (blocks.length % 292 !== 0) throw new Error(`extended block weights: blocks length (${blocks.length}) must be a multiple of 292`);
      const out = new Float32Array((blocks.length / 292) * 256);
      for (let p = 0, t0 = 0; p < blocks.length; p += 292, t0 += 256) {
        const d = f32At(blocks, p);
        for (let i = 0; i < 256; i++) {
          const q = (blocks[p + 4 + i] << 24) >> 24;
          out[t0 + i] = f(d * q);
        }
      }
      return out;
    },
  },
} satisfies Record<ExtendedBlockName, ExtendedBlock>;

export { BLOCK_COMMON, BLK_READ };
