// jobs.ts (T109): what a job of a phase is, for the one that hands them out (forward.ts, in the model's worker) and
// for the software threads that take them (helper.ts). One place for the layout of the control area at the start of
// a shared memory, the kinds of kernel calls, and how the rows of a job are run, so that the two never drift apart.
//
// TypeScript of which only the types are erased (T368.1: what runs is these lines). forward.ts and helper.ts import it,
// and a bundler links it into each (T367.3: the two then hold the same text because they are of one build).

import {
  BLOCK, BLOCK_TABLES, BLOCK_TYPES, SPREAD_THREADS, blocksTile, buildWorkRegistry, createWork, spreadBytes,
  validateRegistryTables,
} from "./jobs-work.ts";
import type { Call, JobRegistration, Kind, Tile, Work, WorkKernels } from "./jobs-work.ts";
import { createPacked, weightBytes } from "./jobs-packed.ts";
import type { Packed, Packing, Ready } from "./jobs-packed.ts";

/** the control area: the first bytes of a shared memory, as 32-bit words (the helpers', then the GPU's: GPU_DONE) */
export const CONTROL_BYTES = 8192;
// GEN: the generation of the phase (odd while the coordinator rewrites the jobs); QUIT: the helpers end; COUNTER:
// the next chunk to take; FINISHED: chunks done; ACTIVE: helpers inside a phase; TOTAL: chunks in all
export const GEN = 0, QUIT = 1, COUNTER = 2, FINISHED = 3, ACTIVE = 4, TOTAL = 5;
// WAKE + share: each helper's own word. The coordinator writes the generation there and wakes exactly the helpers it
// wants, always the same ones. (With one word for all, Atomics.notify wakes whoever has slept longest, so a
// different, cold helper took every phase.)
export const WAKE = 256;
// JOBS: the word that says how many jobs the phase has. The jobs themselves are a table of float64 from byte
// JOB_TABLE, JOB numbers each: a double holds an address exactly up to 2^53, where an int32 cut the addresses of a
// model past 4 GiB of a 64-bit memory (T101: every helper computed on the wrong bytes, only the coordinator right)
export const JOBS = 512, JOB = 16, JOB_TABLE = 2056;
/** T108: the most tokens that go through the layers together, and so the most jobs a phase has */
export const BATCH = 16;
/** scratch for a helper's warm-up, after the last job */
export const SCRATCH = 4608;
// T135: the words of the GPU's worker (gpu.ts), which runs the blocks of a prompt that forward.ts hands it while
// forward.ts waits: GPU_DONE, the number of the last request it finished; GPU_FAILED, whether that one failed;
// GPU_BEAT, counted up while it works (a worker that stopped counting has stopped); GPU_WANTED, the request forward.ts
// waits for (T147: 0 once it gave the GPU up, and the GPU's worker writes nothing for a request no longer wanted)
export const GPU_DONE = 1280, GPU_FAILED = 1281, GPU_BEAT = 1282, GPU_WANTED = 1283;
if (JOB_TABLE <= JOBS * 4 || JOB_TABLE % 8 || JOB_TABLE + BATCH * JOB * 8 > SCRATCH || SCRATCH + 448 > GPU_DONE * 4 ||
    (GPU_WANTED + 1) * 4 > CONTROL_BYTES) {
  throw new Error("the control area does not hold its jobs, the scratch and the GPU's words: see jobs.ts");
}

// A job: [kind, eight arguments, rows, count, out stride, a stride, b stride], and the control area holds it as it
// is, then the size of its chunks and the number of its first chunk. The kind is the number of a line of WORK below,
// which says what the eight arguments are to it and how its rows are run.
export const ROWS = 9, COUNT = 10, SIZE = 14, FIRST = 15;
const CHUNK_BYTES = 16384;

/** T101: which arguments of each kernel are addresses (usize in kernels/*.ts; tests/runtime/forward-check.ts holds this
 * table to the source). On a 64-bit memory the kernels take them as BigInt. */
export const ADDRESSES = {
  mul_mat_vec_f32: [0, 1, 2], quantize_x: [0, 1, 2], quantize6_x: [0, 1, 2], ternary_x: [0, 1, 2], interleave: [0, 1],
  mul_mat_vec_t2: [0, 1, 2, 3, 4], six_sums: [0, 1], int8_sums: [0, 1], widen_bf16: [0, 1], widen_q8_0: [0, 1], widen_pq2_0: [0, 1], widen_ptq1_0: [0, 1], mul_mat_vec_q8: [0, 1, 2, 3, 4],
  mul_mat_vec_q6: [0, 1, 2, 3, 4], rms_norm: [0, 1, 2], rope: [0, 1, 2], flash_attn: [0, 1, 2, 3, 4], flash_attn_f16: [0, 1, 2, 3, 4],
  flash_attn_capped: [0, 1, 2, 3, 4], flash_attn_f16_capped: [0, 1, 2, 3, 4],
  flash_attn_sinks: [0, 1, 2, 3, 4, 12], flash_attn_f16_sinks: [0, 1, 2, 3, 4, 12],
  to_f16: [0, 1], from_f16: [0, 1], finite_f16: [0], norm: [0, 1, 2, 3], gelu: [0, 1, 2], swiglu: [0, 1, 2], geglu: [0, 1, 2], geglu_erf: [0, 1, 2], reglu2: [0, 1, 2], add_columns: [0, 1, 2], add: [0, 1],
  gate: [0, 1, 2], convolve: [0, 1, 2], short_conv: [0, 1, 2, 3], delta_rule: [0, 1, 2, 3, 4], rotate: [0, 1, 2], unrotate: [0, 1, 2],
  argmax: [0], penalize: [0, 1], dry: [0, 1, 3, 8, 9], sample: [0, 5, 6],
  mul_mat_q8: [0, 1, 2, 3, 4, 5], mul_mat_t2: [0, 1, 2, 3, 4],
  sb_tables: [0, 1], sums_x: [0, 1], sb_row: [0, 1, 2], mul_mat_vec_sb: [0, 1, 2, 3, 4],
  mul_mat_sb: [0, 1, 2, 3, 4], mul_mat_sb_wide: [0, 1, 2, 3, 4, 12], signed_dots: [0, 1, 2],
  binary_x: [0, 1, 2], mul_mat_vec_b1: [0, 1, 2, 3, 4], mul_mat_b1: [0, 1, 2, 3, 4],
  affine_q8: [0, 1, 2, 5, 8, 10],
  mul_mat_vec_q8_f32: [0, 1, 2, 3],
  mul_mat_vec_t2_i16: [0, 1, 2, 3, 4], mul_mat_t2_i16: [0, 1, 2, 3, 4],
  mul_mat_vec_mxfp4: [0, 1, 2, 3], mul_mat_vec_mxfp4_interleaved: [0, 1, 2], mxfp4_row: [0, 1],
  sparse_block_mean: [0, 1], sparse_block_scores: [0, 1, 2], gated_residual_mix: [0, 1, 2, 3, 4], ergo_sigmoid_probs: [0, 1],
  to_q8_0_kv: [0, 1], from_q8_0_kv: [0, 1], flash_attn_q8_0: [0, 1, 2, 3, 4],
  rwkv7_wkv: [0, 1, 2, 3, 4, 5, 6, 7, 8],
  quick_gelu: [0, 1], xielu: [0, 1], mamba2_scan: [0, 1, 2, 3, 4, 5, 6, 7, 8], alibi_bias: [0, 1],
} satisfies Record<keyof Arguments, number[]>;
// T170: relaxed-module exports that share a ggml name with plain but take a 6th address (wc corrections)
export const RELAXED_ADDRESSES: Partial<Record<keyof typeof ADDRESSES, number[]>> = {
  mul_mat_vec_q8: [0, 1, 2, 3, 4, 5],
  mul_mat_vec_q6: [0, 1, 2, 3, 4, 5],
};
// (T368.1, the types. A kernel takes numbers, its addresses as BigInt on a 64-bit memory, and what it returns is for
// its caller to know: most return nothing. The kernels are the names of ADDRESSES and no other: a kernel that is
// called and is not in that table is a type error, where it was a Number for an address on a 64-bit memory.)
export type Kernel = (...args: (number | bigint)[]) => unknown;
// T477: each kernel's arguments by their names in kernels/*.ts (an address a Number here: addressed() makes it a BigInt
// on a 64-bit memory). A second copy of the source's, which tests/runtime/forward-check.ts holds to it name by name; a call
// of a kernel with an argument too many or too few is a type error
type Arguments = {
  rms_norm: [out: number, x: number, w: number, n: number, eps: number];
  norm: [out: number, x: number, w: number, b: number, n: number];
  gelu: [out: number, x: number, b: number, n: number];
  swiglu: [out: number, h1: number, h3: number, n: number];
  geglu: [out: number, h1: number, h3: number, n: number];
  geglu_erf: [out: number, h1: number, h3: number, n: number];
  reglu2: [out: number, h1: number, h3: number, n: number];
  add: [x: number, y: number, n: number];
  rotate: [out: number, x: number, signs: number, n: number, block: number];
  unrotate: [out: number, z: number, signs: number, n: number, block: number];
  rope: [v: number, fcr: number, fci: number, nh: number, hs: number, rot: number];
  flash_attn: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number];
  flash_attn_f16: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number];
  flash_attn_capped: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number];
  flash_attn_f16_capped: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number];
  flash_attn_sinks: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number, sinks: number];
  flash_attn_f16_sinks: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number, sinks: number];
  to_f16: [out: number, x: number, n: number];
  from_f16: [out: number, x: number, n: number];
  finite_f16: [x: number, n: number];
  mul_mat_vec_f32: [xout: number, x: number, w: number, n: number, r0: number, r1: number];
  six_sums: [out: number, w: number, groups: number];
  int8_sums: [out: number, w: number, groups: number];
  mul_mat_vec_q8: [xout: number, xq: number, xs: number, wq: number, ws: number, a6: number, a7: number, a8: number, a9?: number];
  interleave: [xq: number, xs: number, n: number];
  mul_mat_vec_t2: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number];
  mul_mat_vec_q6: [xout: number, xq: number, xs: number, wq: number, ws: number, a6: number, a7: number, a8: number, a9?: number];
  add_columns: [y: number, rows: number, a: number, count: number, n: number];
  widen_bf16: [out: number, raw: number, n: number];
  widen_q8_0: [out: number, raw: number, n: number];
  widen_pq2_0: [out: number, raw: number, n: number];
  widen_ptq1_0: [out: number, raw: number, n: number];
  quantize_x: [xq: number, xs: number, x: number, n: number, bias: number];
  quantize6_x: [out: number, xs: number, x: number, n: number];
  ternary_x: [out: number, xs: number, x: number, n: number];
  argmax: [x: number, n: number];
  penalize: [logits: number, tokens: number, count: number, penalty: number, presence: number];
  dry: [logits: number, tokens: number, count: number, breaking: number, multiplier: number, base: number, allowed: number, most: number, repeats: number, longest: number];
  sample: [logits: number, n: number, temperature: number, topp: number, random: number, probs: number, index: number, topk: number, minp: number];
  gate: [out: number, x: number, g: number, n: number];
  convolve: [out: number, taps: number, rows: number, n: number, count: number];
  short_conv: [out: number, taps: number, rows: number, b: number, n: number, count: number];
  delta_rule: [out: number, state: number, next: number, c: number, work: number, kh: number, kd: number, vd: number, vh: number, h0: number, h1: number];
  mul_mat_q8: [xout: number, xq: number, xs: number, wq: number, ws: number, wc: number, n: number, r0: number, r1: number, count: number, os: number, frame: number];
  mul_mat_t2: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, three: number];
  sb_row: [out: number, w: number, tab: number, n: number, type: number];
  mul_mat_sb: [xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, type: number];
  signed_dots: [out: number, a: number, b: number];
  mul_mat_sb_wide: [xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, type: number, scratch: number];
  mul_mat_vec_sb: [xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, type: number];
  sums_x: [xs: number, xq: number, n: number];
  sb_tables: [area: number, codebooks: number];
  binary_x: [out: number, xs: number, x: number, n: number];
  mul_mat_vec_b1: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, two: number];
  mul_mat_b1: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, two: number];
  affine_q8: [out: number, x: number, xq: number, m: number, k: number, w: number, n: number, alpha: number, shifts: number, unquant: number, bias: number];
  mul_mat_vec_q8_f32: [xout: number, x: number, wq: number, ws: number, n: number, r0: number, r1: number];
  mul_mat_vec_t2_i16: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number];
  mul_mat_t2_i16: [xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, three: number];
  mul_mat_vec_mxfp4: [out: number, x: number, w: number, scales: number, n: number, row0: number, row1: number];
  mul_mat_vec_mxfp4_interleaved: [out: number, x: number, w: number, n: number, row0: number, row1: number];
  mxfp4_row: [out: number, w: number, n: number];
  sparse_block_mean: [outBlocks: number, kIndex: number, len: number, indexDim: number, blockSize: number];
  sparse_block_scores: [outScores: number, qIndex: number, kBlocks: number, numBlocks: number, indexHeads: number, indexDim: number];
  gated_residual_mix: [streamsOut: number, streamsIn: number, sublayerOut: number, beta: number, mix: number, numStreams: number, dim: number];
  ergo_sigmoid_probs: [outProbs: number, logits: number, n: number];
  to_q8_0_kv: [dst: number, src: number, n: number];
  from_q8_0_kv: [dst: number, src: number, n: number];
  flash_attn_q8_0: [out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number];
  rwkv7_wkv: [out: number, state: number, next: number, r: number, w: number, k: number, v: number, kk: number, a: number, n_heads: number, head_dim: number];
  quick_gelu: [out: number, x: number, n: number];
  xielu: [out: number, x: number, n: number, alpha_p: number, alpha_n: number, beta: number, eps: number];
  mamba2_scan: [out: number, state: number, next: number, x: number, b: number, c: number, dt: number, a: number, d_skip: number, n_heads: number, head_dim: number, state_size: number, n_groups: number];
  alibi_bias: [scores: number, slopes: number, q_pos: number, count: number, h0: number, h1: number];
};
export type KernelName = keyof typeof ADDRESSES;
// T1326: bi-directional compile-time exhaustiveness guard ensuring ADDRESSES and Arguments stay 1-to-1.
export type KernelRegistryParityCheck =
  [Exclude<keyof typeof ADDRESSES, keyof Arguments>, Exclude<keyof Arguments, keyof typeof ADDRESSES>] extends [never, never] ? true : never;
export const KERNEL_REGISTRY_EXHAUSTIVE: KernelRegistryParityCheck = true;
export type Kernels = { [name in keyof typeof ADDRESSES]: (...args: Arguments[name]) => unknown };
// a job as it is run: an array, or its view of the control area's table
export type Job = Iterable<number>;

function isKernels(record: Record<string, unknown>): record is Kernels {
  return typeof record === "object" && record !== null;
}

/** A kernel module's exports as they are, or on a 64-bit memory (wide) with the addresses made BigInt on the way
 * in: the rest of the code keeps its addresses in Numbers (exact up to 2^53). */
export function addressed(exports: WebAssembly.Exports, wide: boolean, relaxed = false): Kernels {
  if (!wide) {
    if (!isKernels(exports)) throw new Error("addressed: invalid WebAssembly exports");
    return exports;
  }
  const out: Record<string, unknown> = { ...exports };
  for (const [name, plainAt] of Object.entries(ADDRESSES)) {
    const kernel = exports[name];
    if (typeof kernel === "function") {
      const relaxedAt = Object.entries(RELAXED_ADDRESSES).find(([k]) => k === name)?.[1];
      const at = relaxedAt && (relaxed || kernel.length === 9) ? relaxedAt : plainAt;
      out[name] = (...args: Array<number | bigint>) => {
        for (const i of at) args[i] = BigInt(args[i]);
        return kernel(...args);
      };
    }
  }
  if (!isKernels(out)) throw new Error("addressed: invalid wrapped WebAssembly exports");
  return out;
}

// Per-thread scratch-indexed matmul_sbw tile (falls back to blocksTile when thread >= SPREAD_THREADS).
const sbwTile = (k: WorkKernels, thread: number): Tile => (thread < SPREAD_THREADS
  ? (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as, a8) => k.mul_mat_sb_wide(out, a, b, a4, a5, a7, r0, r1, count, os, as, a6, a8 + thread * spreadBytes(a7))
  : blocksTile(k));

export const WORK = createWork(sbwTile);
export const { KIND, TILE_ROWS, JOB_REGISTRY } = buildWorkRegistry(WORK);
export const PACKED = createPacked(KIND);

/** T1326: Runtime integrity check for ADDRESSES, RELAXED_ADDRESSES, WORK, KIND, and TILE_ROWS parity. */
export function validateJobRegistry(): { kernels: number; kinds: number } {
  return validateRegistryTables(ADDRESSES, RELAXED_ADDRESSES, KIND, TILE_ROWS, JOB_REGISTRY);
}

/** T1326: Explicitly verify that a numeric job kind index is registered in WORK. */
export function assertValidKind(kind: number): void {
  if (!Number.isInteger(kind) || kind < 0 || kind >= JOB_REGISTRY.length) {
    throw new Error(`Unknown job kind: ${kind} (registered: 0..${JOB_REGISTRY.length - 1})`);
  }
}

/** the packing of a tensor stored as stored, or null: float32 and float16 are not packed */
export const packingOf = (stored: string | undefined): Packing<Packed> | null => (stored !== undefined ? Object.entries(PACKED).find(([k]) => k === stored)?.[1] ?? null : null);

/** runRows(job, r0, r1) on these kernels: k, the plain module's exports; r, the relaxed module's or null. job is
 * an array or a view of the control area. Every kind of WORK is read here once: a job is run by its number.
 * thread (T363.5): which of the threads of a memory this one is (the coordinator 0, a helper its share), for a kind
 * whose tile keeps bytes of the calling thread's own. */
export function runner(k: Kernels, r: Kernels | null, thread = 0) {
  const works: [string, Work][] = Object.entries(WORK);
  const none = (name: string): Call => () => { throw new Error(`A job of the kind ${name} takes the relaxed kernels, and this thread has none.`); };
  const ones = works.map(([name, { from, one }]) => (from === "plain" ? one(k) : r ? one(r) : none(name)));
  const tiles = works.map(([, { from, tile }]) => {
    const kernels = from === "plain" ? k : r;
    return tile && kernels ? tile(kernels, thread) : null;
  });
  const bytes = works.map(([, { rowBytes }]) => rowBytes ?? null);
  return (job: Job, r0: number, r1: number) => {
    const [kind, out, a, b, a4, a5, a6, a7, a8, rows, count, os, as, bs] = job;
    const one = ones[kind];
    if (count === 1) return one(out, a, b, a4, a5, a6, a7, a8, rows, r0, r1, os, as);
    const tile = tiles[kind];
    if (tile) return tile(out, a, b, a4, a5, a6, a7, r0, r1, count, os, as, a8);
    const byteFn = bytes[kind];
    const rb = byteFn ? byteFn(a7, a6) : 1;
    const step = rb > 0 && Number.isFinite(rb) ? Math.max(1, Math.floor(CHUNK_BYTES / rb)) : Math.max(1, r1 - r0);
    for (let r = r0; r < r1; r += step) {
      const end = Math.min(r + step, r1);
      for (let t = 0; t < count; t++) one(out + t * os, a + t * as, b + t * bs, a4, a5, a6, a7, a8, rows, r, end, 0);
    }
  };
}

/** the kernels warmed up: a new thread runs them unoptimized at first, and a measurement would take that for the
 * speed of the count (T93). Tiny calls on the scratch, many times; what they compute is thrown away. */
export function warmUp(k: Kernels, r: Kernels | null) {
  const at = { xq: SCRATCH, xs: SCRATCH + 64, w: SCRATCH + 128, s: SCRATCH + 192, c: SCRATCH + 256, out: SCRATCH + 320 };
  const warms = Object.values(WORK).flatMap(({ from, warm }) => {
    const kernels = from === "plain" ? k : r;
    return kernels ? [() => warm(kernels, at)] : [];
  });
  for (let i = 0; i < 4000; i++) for (const warm of warms) warm();
}

export { BLOCK_TYPES, BLOCK, BLOCK_TABLES, SPREAD_THREADS, spreadBytes, weightBytes };
export type { Work, Kind, JobRegistration, Ready, Packing, Packed };
