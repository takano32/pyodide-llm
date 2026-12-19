// jobs-work.ts (T3162.2.3): block geometry constants, the WORK job-kind dispatch table factory, and registry validation
// split out of src/runtime/jobs.ts. Leaf module: imports only built/facts/blocks.ts (zero cycles with jobs.ts).

import { PYTHON_BLOCKS } from "./built/facts/blocks.ts";

// T231: the mask the ternary kernels take as an argument (kernels/ternary.ts: a constant written there would be made
// again at every use)
const THREE = 3;
// T634: and the binary kernels' (kernels/binary.ts)
const TWO = 2;

/** Structural subset of Kernels invoked by WORK entries (Kernels in jobs.ts satisfies this interface). */
export type WorkKernels = {
  mul_mat_vec_q8(xout: number, xq: number, xs: number, wq: number, ws: number, a6: number, a7: number, a8: number, a9?: number): unknown;
  mul_mat_q8(xout: number, xq: number, xs: number, wq: number, ws: number, wc: number, n: number, r0: number, r1: number, count: number, os: number, frame: number): unknown;
  mul_mat_vec_f32(xout: number, x: number, w: number, n: number, r0: number, r1: number): unknown;
  flash_attn(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number): unknown;
  flash_attn_f16(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number): unknown;
  mul_mat_vec_q6(xout: number, xq: number, xs: number, wq: number, ws: number, a6: number, a7: number, a8: number, a9?: number): unknown;
  delta_rule(out: number, state: number, next: number, c: number, work: number, kh: number, kd: number, vd: number, vh: number, h0: number, h1: number): unknown;
  mul_mat_vec_t2(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number): unknown;
  mul_mat_t2(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, three: number): unknown;
  mul_mat_vec_sb(xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, type: number): unknown;
  mul_mat_sb(xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, type: number): unknown;
  mul_mat_sb_wide(xout: number, xq: number, xs: number, w: number, tab: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, type: number, scratch: number): unknown;
  mul_mat_vec_b1(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, two: number): unknown;
  mul_mat_b1(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, two: number): unknown;
  flash_attn_capped(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number): unknown;
  flash_attn_f16_capped(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number): unknown;
  mul_mat_vec_q8_f32(xout: number, x: number, wq: number, ws: number, n: number, r0: number, r1: number): unknown;
  mul_mat_vec_t2_i16(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, three: number): unknown;
  mul_mat_t2_i16(xout: number, xq: number, xs: number, wq: number, ws: number, n: number, r0: number, r1: number, count: number, os: number, frame: number, three: number): unknown;
  mul_mat_vec_mxfp4(out: number, x: number, w: number, scales: number, n: number, row0: number, row1: number): unknown;
  flash_attn_sinks(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number, sinks: number): unknown;
  flash_attn_f16_sinks(out: number, q: number, kc: number, vc: number, att: number, pos: number, nh: number, nkv: number, hs: number, h0: number, h1: number, cap: number, sinks: number): unknown;
  mul_mat_vec_mxfp4_interleaved(out: number, x: number, w: number, n: number, row0: number, row1: number): unknown;
};

export type Call = (out: number, a: number, b: number, a4: number, a5: number, a6: number, a7: number, a8: number, rows: number, r0: number, r1: number, a9: number, a10?: number) => unknown;
export type Tile = (out: number, a: number, b: number, a4: number, a5: number, a6: number, a7: number, r0: number, r1: number, count: number, os: number, as: number, a8: number) => unknown;
export type Scratch = { xq: number; xs: number; w: number; s: number; c: number; out: number };
export type Work = {
  from: "plain" | "relaxed"; one(k: WorkKernels): Call; tile?(k: WorkKernels, thread: number): Tile; rowBytes?(n: number, a6: number): number;
  tileRows?: number; warm(k: WorkKernels, at: Scratch): void;
};
const kinds = <Name extends string>(table: Record<Name, Work>) => table;

// ---- T363.5: llama.cpp's blocks (kernels/blocks.ts; kernels/README.md, "llama.cpp's blocks"): 256 weights of a row in
// a block of its type's bytes, the scales inside. A type is its number in a GGUF, which the kernels take as an argument:
// BLOCK_TYPES has each by its name, with a block's bytes.
// (T628.3: Python's, convert/superblocks.py's SUPERBLOCKS, written by scripts/python_facts.py)
export const BLOCK_TYPES = PYTHON_BLOCKS;
/** the weights of a block */
export const BLOCK = 256;
/** the bytes of the tables the blocks' kernels read (sb_tables() writes them, of the checkpoint's codebooks) */
export const BLOCK_TABLES = 34992;
// a block's bytes by its type's number
const blockBytes: number[] = [];
for (const [type, bytes] of Object.values(BLOCK_TYPES)) blockBytes[type] = bytes;
const blockRow = (n: number, type: number) => (n / BLOCK) * blockBytes[type];

/** matmul_sbw_tile spreads a row once, as signed weights, into bytes of the calling thread's own: so many for a row n
 * wide, and room for this many threads (a thread past them takes matmul_sbr_tile, whose numbers are the same) */
export const spreadBytes = (n: number) => {
  if (!Number.isFinite(n) || n < 0) throw new Error(`spreadBytes n must be non-negative and finite, got ${n}`);
  return Math.ceil((n + n / 4 + n / 64) / 64) * 64;
};
export const SPREAD_THREADS = 64;

// (the blocks' kernels are not warmed: the tables they read are an engine's, made of its model's codebooks)
const unwarmed = () => {};
export const blocksTile = (k: WorkKernels): Tile => (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as) => k.mul_mat_sb(out, a, b, a4, a5, a7, r0, r1, count, os, as, a6);

function createCoreWork(sbwTile: (k: WorkKernels, thread: number) => Tile) {
  return kinds({
    matmul_q8r: {
      from: "relaxed", rowBytes: (n) => n, tileRows: 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_q8(out, a, b, a4, a5, a6, a7, r0, r1),
      tile: (k) => (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as) => k.mul_mat_q8(out, a, b, a4, a5, a6, a7, r0, r1, count, os, as),
      warm: (k, { xq, xs, w, s, c, out }) => {
        k.mul_mat_vec_q8(out, xq, xs, w, s, c, 32, 0, 1);
        k.mul_mat_q8(out, xq, xs, w, s, c, 32, 0, 4, 4, 0, 0);
      },
    },
    matmul_q8: {
      from: "plain", rowBytes: (n) => n,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_q8(out, a, b, a4, a5, a7, r0, r1),
      warm: (k, { xq, xs, w, s, out }) => { k.mul_mat_vec_q8(out, xq, xs, w, s, 32, 0, 1); },
    },
    matmul_f32: {
      from: "plain", rowBytes: (n) => 4 * n,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_f32(out, a, a4, a7, r0, r1),
      warm: (k, { w, out }) => { k.mul_mat_vec_f32(out, out + 64, w, 8, 0, 1); },
    },
    attention: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.flash_attn(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1),
      warm: (k, { xq, w, c, out }) => { k.flash_attn(out, xq, w, w, c, 0, 1, 1, 4, 0, 1); },
    },
    attention_f16: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.flash_attn_f16(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1),
      warm: (k, { xq, w, c, out }) => { k.flash_attn_f16(out, xq, w, w, c, 0, 1, 1, 4, 0, 1); },
    },
    matmul_q6r: {
      from: "relaxed", rowBytes: (n) => (n * 3) / 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_q6(out, a, b, a4, a5, a6, a7, r0, r1),
      warm: (k, { xq, xs, w, s, c, out }) => { k.mul_mat_vec_q6(out, xq, xs, w, s, c, 32, 0, 1); },
    },
    matmul_q6: {
      from: "plain", rowBytes: (n) => (n * 3) / 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_q6(out, a, b, a4, a5, a7, r0, r1),
      warm: (k, { xq, xs, w, s, out }) => { k.mul_mat_vec_q6(out, xq, xs, w, s, 32, 0, 1); },
    },
    delta_rule: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.delta_rule(out, a, b, a4, a5, a6, a7, a8, rows, r0, r1),
      warm: (k, { xq, w, s, c, out }) => { k.delta_rule(out, w, s, xq, c, 1, 4, 4, 1, 0, 1); },
    },
    matmul_t2r: {
      from: "relaxed", rowBytes: (n) => n / 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_t2(out, a, b, a4, a5, a7, r0, r1, THREE),
      tile: (k) => (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as) => k.mul_mat_t2(out, a, b, a4, a5, a7, r0, r1, count, os, as, THREE),
      warm: (k, { xq, xs, w, s, out }) => {
        k.mul_mat_vec_t2(out, xq, xs, w, s, 128, 0, 1, THREE);
        k.mul_mat_t2(out, xq, xs, w, s, 128, 0, 1, 4, 0, 0, THREE);
      },
    },
    matmul_t2: {
      from: "plain", rowBytes: (n) => n / 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_t2(out, a, b, a4, a5, a7, r0, r1, THREE),
      warm: (k, { xq, xs, w, s, out }) => { k.mul_mat_vec_t2(out, xq, xs, w, s, 128, 0, 1, THREE); },
    },
    matmul_sbr: {
      from: "relaxed", rowBytes: blockRow,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_sb(out, a, b, a4, a5, a7, r0, r1, a6),
      tile: blocksTile, warm: unwarmed,
    },
    matmul_sb: {
      from: "plain", rowBytes: blockRow,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_sb(out, a, b, a4, a5, a7, r0, r1, a6),
      warm: unwarmed,
    },
    matmul_sbw: {
      from: "relaxed", rowBytes: blockRow,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_sb(out, a, b, a4, a5, a7, r0, r1, a6),
      tile: sbwTile,
      warm: unwarmed,
    },
  });
}

function createExtendedWork() {
  return kinds({
    matmul_b1r: {
      from: "relaxed", rowBytes: (n) => n / 8,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_b1(out, a, b, a4, a5, a7, r0, r1, TWO),
      tile: (k) => (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as) => k.mul_mat_b1(out, a, b, a4, a5, a7, r0, r1, count, os, as, TWO),
      warm: (k, { xq, xs, w, s, out }) => {
        k.mul_mat_vec_b1(out, xq, xs, w, s, 128, 0, 1, TWO);
        k.mul_mat_b1(out, xq, xs, w, s, 128, 0, 1, 4, 0, 0, TWO);
      },
    },
    matmul_b1: {
      from: "plain", rowBytes: (n) => n / 8,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_b1(out, a, b, a4, a5, a7, r0, r1, TWO),
      warm: (k, { xq, xs, w, s, out }) => { k.mul_mat_vec_b1(out, xq, xs, w, s, 128, 0, 1, TWO); },
    },
    attention_capped: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1, a9) => k.flash_attn_capped(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1, a9),
      warm: (k, { xq, w, c, out }) => { k.flash_attn_capped(out, xq, w, w, c, 0, 1, 1, 4, 0, 1, 50); },
    },
    attention_f16_capped: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1, a9) => k.flash_attn_f16_capped(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1, a9),
      warm: (k, { xq, w, c, out }) => { k.flash_attn_f16_capped(out, xq, w, w, c, 0, 1, 1, 4, 0, 1, 50); },
    },
    matmul_q8f: {
      from: "plain", rowBytes: (n) => n,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_q8_f32(out, a, a4, a5, a7, r0, r1),
      warm: (k, { xq, w, s, out }) => { k.mul_mat_vec_q8_f32(out, xq, w, s, 32, 0, 1); },
    },
    matmul_t2x: {
      from: "relaxed", rowBytes: (n) => n / 4,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_t2_i16(out, a, b, a4, a5, a7, r0, r1, THREE),
      tile: (k) => (out, a, b, a4, a5, a6, a7, r0, r1, count, os, as) => k.mul_mat_t2_i16(out, a, b, a4, a5, a7, r0, r1, count, os, as, THREE),
      warm: (k, { xq, xs, w, s, out }) => {
        k.mul_mat_vec_t2_i16(out, xq, xs, w, s, 128, 0, 1, THREE);
        k.mul_mat_t2_i16(out, xq, xs, w, s, 128, 0, 1, 4, 0, 0, THREE);
      },
    },
    matmul_mxfp4: {
      from: "plain", rowBytes: (n) => n / 2,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_mxfp4(out, a, a4, a5, a7, r0, r1),
      warm: unwarmed,
    },
    attention_sinks: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1, a9, a10) => k.flash_attn_sinks(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1, a9, a10 ?? 0),
      warm: (k, { xq, w, c, out }) => { k.flash_attn_sinks(out, xq, w, w, c, 0, 1, 1, 4, 0, 1, 0, w); },
    },
    attention_f16_sinks: {
      from: "plain",
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1, a9, a10) => k.flash_attn_f16_sinks(out, a, b, a4, a5, a6, rows, a7, a8, r0, r1, a9, a10 ?? 0),
      warm: (k, { xq, w, c, out }) => { k.flash_attn_f16_sinks(out, xq, w, w, c, 0, 1, 1, 4, 0, 1, 0, w); },
    },
    matmul_mxfp4_interleaved: {
      from: "plain", rowBytes: (n) => (n / 32) * 17,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_mxfp4_interleaved(out, a, a4, a7, r0, r1),
      warm: unwarmed,
    },
    matmul_mxfp4_interleaved_r: {
      from: "relaxed", rowBytes: (n) => (n / 32) * 17,
      one: (k) => (out, a, b, a4, a5, a6, a7, a8, rows, r0, r1) => k.mul_mat_vec_mxfp4_interleaved(out, a, a4, a7, r0, r1),
      warm: unwarmed,
    },
  });
}

/** Build the T375.4 WORK dispatch table preserving exact insertion order for KIND indices. */
export function createWork(sbwTile: (k: WorkKernels, thread: number) => Tile) {
  return { ...createCoreWork(sbwTile), ...createExtendedWork() };
}

export type WorkTable = ReturnType<typeof createWork>;
export type Kind = keyof WorkTable;

/** T1326: Declarative job-kind registration table derived from WORK for exhaustive inspection and validation. */
export type JobRegistration = { kind: number; name: string; source: Work["from"]; hasTile: boolean; tileRows: number };

function isKindRecord(work: WorkTable, record: Record<string, number>): record is Record<Kind, number> {
  return Object.keys(work).every((name) => typeof record[name] === "number");
}

/** Derive KIND, TILE_ROWS, and JOB_REGISTRY from a constructed WORK table. */
export function buildWorkRegistry(work: WorkTable): {
  KIND: Record<Kind, number>;
  TILE_ROWS: number[];
  JOB_REGISTRY: readonly JobRegistration[];
} {
  const rawKind = Object.fromEntries(Object.keys(work).map((name, number) => [name, number] as const));
  if (!isKindRecord(work, rawKind)) throw new Error("KIND registry is missing one or more WORK entries");
  const TILE_ROWS = Object.values(work).map((entry: Work) => entry.tileRows ?? 1);
  const JOB_REGISTRY: readonly JobRegistration[] = Object.entries(work).map(([name, entry], kind) => ({
    kind,
    name,
    source: entry.from,
    hasTile: Boolean(entry.tile),
    tileRows: entry.tileRows ?? 1,
  }));
  return { KIND: rawKind, TILE_ROWS, JOB_REGISTRY };
}

/** T1326: Runtime integrity check for ADDRESSES, RELAXED_ADDRESSES, WORK, KIND, and TILE_ROWS parity. */
export function validateRegistryTables(
  addresses: Record<string, number[]>,
  relaxedAddresses: Partial<Record<string, number[]>>,
  kind: Record<Kind, number>,
  tileRows: number[],
  jobRegistry: readonly JobRegistration[],
): { kernels: number; kinds: number } {
  const addrEntries = Object.entries(addresses);
  for (const [name, indices] of addrEntries) {
    for (const idx of indices) {
      if (!Number.isInteger(idx) || idx < 0) throw new Error(`Invalid pointer index ${idx} for kernel ${name}`);
    }
  }
  const addrKeys = new Set(addrEntries.map(([name]) => name));
  for (const [name, indices] of Object.entries(relaxedAddresses)) {
    if (!addrKeys.has(name)) throw new Error(`RELAXED_ADDRESSES references unregistered kernel: ${name}`);
    for (const idx of indices ?? []) {
      if (!Number.isInteger(idx) || idx < 0) throw new Error(`Invalid relaxed pointer index ${idx} for kernel ${name}`);
    }
  }
  if (jobRegistry.length !== tileRows.length) {
    throw new Error(`JOB_REGISTRY (${jobRegistry.length}) and TILE_ROWS (${tileRows.length}) length mismatch`);
  }
  const kindMap = new Map<string, number>(Object.entries(kind));
  for (const entry of jobRegistry) {
    if (kindMap.get(entry.name) !== entry.kind) {
      throw new Error(`KIND[${entry.name}] = ${kindMap.get(entry.name)} does not match JOB_REGISTRY index ${entry.kind}`);
    }
    if (tileRows[entry.kind] !== entry.tileRows) {
      throw new Error(`TILE_ROWS[${entry.kind}] = ${tileRows[entry.kind]} does not match ${entry.tileRows}`);
    }
  }
  return { kernels: addrEntries.length, kinds: jobRegistry.length };
}
