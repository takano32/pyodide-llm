// jobs-packed.ts (T3162.2.3): quantized weight packing registry (PACKED) and weightBytes/packingOf helpers
// split out of src/runtime/jobs.ts. Imports only BLOCK/BLOCK_TYPES from jobs-work.ts (zero cycles with jobs.ts).

import { BLOCK, BLOCK_TYPES } from "./jobs-work.ts";
import type { Kind } from "./jobs-work.ts";

/** Structural subset of Kernels invoked by PACKED entries (Kernels in jobs.ts satisfies this interface). */
export type PackingKernels = {
  sb_row(out: number, w: number, tab: number, n: number, type: number): unknown;
  quantize_x(xq: number, xs: number, x: number, n: number, bias: number): unknown;
  sums_x(xs: number, xq: number, n: number): unknown;
  interleave(xq: number, xs: number, n: number): unknown;
  mxfp4_row(out: number, w: number, n: number): unknown;
};

// ---- T375.4: how the weights of a matrix are packed in a checkpoint, as the kernels take them: one line for each
// way a quantized tensor is stored (contracts/plan.ts's Stored; float32 is no packing: the engine multiplies by it as
// it is, a job of the kind matmul_f32).
export type Ready = (xq: number, xs: number, x: number, n: number) => void;
export type Packing<Name extends string = string> = {
  rowBytes(n: number): number; scale: number; value?(U: Uint8Array, at: number, i: number): number;
  row?(k: PackingKernels, tables: number): (out: number, w: number, n: number) => void;
  jobs: { relaxed: number; plain: number; signed?: number; unrounded?: number; pairs?: number }; tabled?: number; takes: string;
  sums: "int8_sums" | "six_sums" | null; ready(k: PackingKernels, relaxed: boolean): Ready; xs: number;
  group: number; gpu: { as: Name; alone: boolean; dot: boolean } | null;
};

const signed = (byte: number) => (byte << 24) >> 24;
// (int8 and int6: relaxed SIMD multiplies by 7-bit unsigned activations with a bias of 64, plain by signed 8-bit ones)
const biased = (k: PackingKernels, relaxed: boolean): Ready => {
  const bias = relaxed ? 64 : 0;
  return (xq, xs, x, n) => { k.quantize_x(xq, xs, x, n, bias); };
};
const packings = <Name extends string>(table: Record<Name, Packing<NoInfer<Name>>>) => table;

/** Build the T375.4 PACKED weight-packing table from the KIND dispatch registry. */
export function createPacked(KIND: Record<Kind, number>) {
  // T363.5: llama.cpp's blocks, a line each, alike but for the type: the activations signed in all 8 bits (-127 to 127),
  // and after the scales of their groups the int16 sums of each 16 and each 8 of them (sums_x: 16 bytes a group of 32 in
  // all). No corrections (a group's sum is an exact integer before it meets a float), and none of it on the GPU but
  // (T547.2.3) Q4_K's, as it is (the GPU's worker keeps its blocks: gpu/packings.ts), by the packed int8 dot
  const blocks = ([type, bytes]: readonly [number, number]): Packing<never> => ({
    rowBytes: (n) => (n / BLOCK) * bytes, scale: 0,
    row: (k, tables) => (out, w, n) => { k.sb_row(out, w, tables, n, type); },
    jobs: { relaxed: KIND.matmul_sbr, plain: KIND.matmul_sb, signed: KIND.matmul_sbw }, tabled: type, takes: "summed",
    sums: null, xs: 16,
    ready: (k) => (xq, xs, x, n) => {
      k.quantize_x(xq, xs, x, n, 0);
      k.sums_x(xs, xq, n);
    },
    group: BLOCK, gpu: null,
  });

  return packings({
    int8: {
      rowBytes: (n) => n, scale: 4, value: (U, at, i) => signed(U[at + i]), takes: "biased",
      jobs: { relaxed: KIND.matmul_q8r, plain: KIND.matmul_q8, unrounded: KIND.matmul_q8f }, sums: "int8_sums", ready: biased, xs: 4,
      group: 32, gpu: { as: "int8", alone: true, dot: false },
    },
    // T98: six bits a weight, 32 of them in 24 bytes, the layout of llm.pack6 (six bits, then two zero bits)
    int6: {
      rowBytes: (n) => n / 32 * 24, scale: 4, takes: "biased",
      value: (U, at, i) => {
        const group = at + ((i / 32) | 0) * 24, j = i % 32;
        const low = j < 16 ? U[group + j] & 15 : U[group + j - 16] >> 4;
        const top = (U[group + 16 + (j % 8)] >> (2 * ((j / 8) | 0))) & 3;
        return signed((low | (top << 4)) << 2);
      },
      jobs: { relaxed: KIND.matmul_q6r, plain: KIND.matmul_q6 }, sums: "six_sums", ready: biased, xs: 4,
      group: 32, gpu: { as: "int8", alone: false, dot: false },
    },
    // T230: two bits a weight less one, the layout of llm.pack_ternary. T231: its kernels take the activations
    // signed, in all 8 bits, and laid out as the weights' planes are; after the scales of the activations' groups come
    // as many int32, minus each group's sum (interleave), so they take no corrections. T533: its scales are float16s
    // (scale: 2), PQ2_0's own
    ternary: {
      rowBytes: (n) => n / 4, scale: 2, value: (U, at, i) => ((U[at + (i >> 2)] >> (2 * (i & 3))) & 3) - 1, takes: "interleaved",
      jobs: { relaxed: KIND.matmul_t2r, plain: KIND.matmul_t2, pairs: KIND.matmul_t2x }, sums: null, xs: 8,
      ready: (k) => (xq, xs, x, n) => {
        k.quantize_x(xq, xs, x, n, 0);
        k.interleave(xq, xs, n);
      },
      group: 128, gpu: { as: "ternary", alone: true, dot: true },
    },
    // T634: one bit a weight, set for +1, the layout of llm.pack_binary (weight 64 h + 4 c + p of a group of
    // 128 at bit 4 h + p of its byte c), a float16 scale a group: its kernels take the activations as ternary's do (the
    // same ready, so a matrix of each in one model reads one). T634.3: on the GPU as ternary's codes, spread as they go
    // up (gpu/packings.ts), which ternary's shaders multiply; on the GPU alone too, as ternary
    binary: {
      rowBytes: (n) => n / 8, scale: 2, takes: "interleaved",
      value: (U, at, i) => (((U[at + ((i >> 7) << 4) + ((i >> 2) & 15)] >> ((((i >> 6) & 1) << 2) | (i & 3))) & 1) << 1) - 1,
      jobs: { relaxed: KIND.matmul_b1r, plain: KIND.matmul_b1 }, sums: null, xs: 8,
      ready: (k) => (xq, xs, x, n) => {
        k.quantize_x(xq, xs, x, n, 0);
        k.interleave(xq, xs, n);
      },
      group: 128, gpu: { as: "ternary", alone: true, dot: true },
    },
    Q2_K: { ...blocks(BLOCK_TYPES.Q2_K), gpu: { as: "Q2_K", alone: false, dot: true } },
    Q3_K: { ...blocks(BLOCK_TYPES.Q3_K), gpu: { as: "Q3_K", alone: false, dot: true } },
    Q4_K: { ...blocks(BLOCK_TYPES.Q4_K), gpu: { as: "Q4_K", alone: false, dot: true } },
    Q5_K: { ...blocks(BLOCK_TYPES.Q5_K), gpu: { as: "Q5_K", alone: false, dot: true } },
    Q6_K: { ...blocks(BLOCK_TYPES.Q6_K), gpu: { as: "Q6_K", alone: false, dot: true } },
    IQ2_XXS: { ...blocks(BLOCK_TYPES.IQ2_XXS), gpu: { as: "IQ2_XXS", alone: false, dot: true } },
    IQ2_XS: { ...blocks(BLOCK_TYPES.IQ2_XS), gpu: { as: "IQ2_XS", alone: false, dot: true } },
    IQ3_XXS: { ...blocks(BLOCK_TYPES.IQ3_XXS), gpu: { as: "IQ3_XXS", alone: false, dot: true } },
    IQ1_S: { ...blocks(BLOCK_TYPES.IQ1_S), gpu: { as: "IQ1_S", alone: false, dot: true } },
    IQ3_S: { ...blocks(BLOCK_TYPES.IQ3_S), gpu: { as: "IQ3_S", alone: false, dot: true } },
    IQ2_S: { ...blocks(BLOCK_TYPES.IQ2_S), gpu: { as: "IQ2_S", alone: false, dot: true } },
    IQ4_XS: { ...blocks(BLOCK_TYPES.IQ4_XS), gpu: { as: "IQ4_XS", alone: false, dot: true } },
    IQ1_M: { ...blocks(BLOCK_TYPES.IQ1_M), gpu: { as: "IQ1_M", alone: false, dot: true } },
    // T3007.3: GGML type 39 interleaved MXFP4 (32 weights = 17 bytes: 1-byte E8M0 + 16-byte FP4 E2M1 nibbles)
    MXFP4: {
      rowBytes: (n) => (n / 32) * 17, scale: 0,
      row: (k) => (out, w, n) => { k.mxfp4_row(out, w, n); },
      jobs: { relaxed: KIND.matmul_mxfp4_interleaved_r, plain: KIND.matmul_mxfp4_interleaved },
      takes: "f32", sums: null, ready: () => () => {}, xs: 0,
      group: 32, gpu: null,
    },
  });
}

export type PackedTable = ReturnType<typeof createPacked>;
export type Packed = keyof PackedTable;

/** (T375.5) the bytes a weight takes in a checkpoint so packed: a group's values and its scale, over the
 * group's weights (int8 1.125, int6 0.875, ternary 0.265625; T363.5: a block's bytes over its 256) */
export const weightBytes = ({ rowBytes, scale, group }: Packing) => {
  if (!Number.isFinite(group) || group <= 0) throw new Error(`weightBytes group must be positive and finite, got ${group}`);
  return (rowBytes(group) + scale) / group;
};
