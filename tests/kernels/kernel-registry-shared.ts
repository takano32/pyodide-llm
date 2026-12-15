// T760: shared helpers split from tests/kernels/kernel-registry-check.ts
// node tests/kernels/kernel-registry-check.ts
// T375.4: the two tables of src/runtime/jobs.ts by themselves, with stand-ins for the kernels (they write down what
// they are called with and compute nothing): no wasm, no model, no thread. About a second.
//
//   WORK    the kinds of jobs. Each kind's one call, its tile and its blocks against a second copy of what the kind is
//           (KINDS below: which module, which kernel, which of a job's arguments in which place; the blocks as
//           blockRows() cut them before the table); a kind of the relaxed module on a thread without one; that every
//           kernel a line calls is one of ADDRESSES, and takes its addresses as BigInt on a 64-bit memory; that warmUp()
//           calls every kernel of every line, on the scratch and nowhere else.
//   PACKED  how a matrix's weights are packed. Each packing's bytes of a row and every weight as the int8 it is against
//           Python's registry of the dtypes (engine/dtypes.py: what it packs, read back here); the kinds of its jobs;
//           its corrections' kernel; what makes the activations ready, with relaxed SIMD and without; and that its
//           names are the quantized kinds Python's plan says (contracts/plan.ts's Stored).
//
// And the engine on them (createForward() with kernels that write down their calls, Python's plans of a small model
// in each packing): what it asks is what the model's packing says.
//
// What it does not see: what the kernels compute (smoke, forward-check, kernels-in-browser).
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";


const J = await import(runtimeUrl("jobs.ts"));
const { WORK, KIND, PACKED, ADDRESSES, RELAXED_ADDRESSES, SCRATCH, CONTROL_BYTES, BLOCK_TYPES, BLOCK_TABLES, SPREAD_THREADS, spreadBytes, packingOf, weightBytes, runner, warmUp, addressed } = J;
const { gpuWeightBytes, aloneTakes, cpuReadBytes, keyKindOf } = await import(runtimeUrl("forward/alone.js"));

// kernels that write down their calls: [module, name, arguments]
const standIn = (module: string, said: any[]) => new Proxy({}, {
  get: (_, name) => {
    if (typeof name !== "string") return undefined;
    assert.ok(Object.hasOwn(ADDRESSES, name), `${name} is called, and ADDRESSES has no kernel of that name`);
    return (...args: any[]) => { said.push([module, name, args]); };
  },
});
const both = () => {
  const said: any[] = [];
  return { said, k: standIn("plain", said), r: standIn("relaxed", said) };
};

// ---- WORK
// the second copy: every kind in the order of its number, the module it calls, and of a job
// [kind, 1, 2, 3, 4, 5, 6, 7, 8, rows 9] and rows 20 to 30 what its kernel is handed. tile: of count 4 tokens, strides
// 100 and 200. rowBytes: the bytes of a row n wide as the blocks count it (blockRows() before the table: float32 4 n,
// ternary n / 4, any other n; T620: int6 3 n / 4, 24 bytes a group of 32). tileRows: the rows a tile takes at once
// (T620: a prompt's chunks are cut in as many; 1 where not said). T: the ternary kernels' mask; W: the binary ones'
// (T634: binary n / 8).
const T = 3, B = 16, W = 2;
type KindMeta = { kernel?: string; tile?: [string, number[]]; rowBytes?: (n: number) => number; tileRows?: number; a6?: number; cold?: boolean };
const KINDS: Array<[string, string, number[], KindMeta]> = [
  ["matmul_q8r", "relaxed", [1, 2, 3, 4, 5, 6, 7, 20, 30], { kernel: "mul_mat_vec_q8", tile: ["mul_mat_q8", [1, 2, 3, 4, 5, 6, 7, 20, 30, 4, 100, 200]], rowBytes: (n: number) => n, tileRows: 4 }],
  ["matmul_q8", "plain", [1, 2, 3, 4, 5, 7, 20, 30], { kernel: "mul_mat_vec_q8", rowBytes: (n: number) => n }],
  ["matmul_f32", "plain", [1, 2, 4, 7, 20, 30], { kernel: "mul_mat_vec_f32", rowBytes: (n: number) => 4 * n }],
  ["attention", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30], { kernel: "flash_attn" }],
  ["attention_f16", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30], { kernel: "flash_attn_f16" }],
  ["matmul_q6r", "relaxed", [1, 2, 3, 4, 5, 6, 7, 20, 30], { kernel: "mul_mat_vec_q6", rowBytes: (n: number) => (n * 3) / 4 }],
  ["matmul_q6", "plain", [1, 2, 3, 4, 5, 7, 20, 30], { kernel: "mul_mat_vec_q6", rowBytes: (n: number) => (n * 3) / 4 }],
  ["delta_rule", "plain", [1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 30], {}],
  ["matmul_t2r", "relaxed", [1, 2, 3, 4, 5, 7, 20, 30, T], { kernel: "mul_mat_vec_t2", tile: ["mul_mat_t2", [1, 2, 3, 4, 5, 7, 20, 30, 4, 100, 200, T]], rowBytes: (n: number) => n / 4 }],
  ["matmul_t2", "plain", [1, 2, 3, 4, 5, 7, 20, 30, T], { kernel: "mul_mat_vec_t2", rowBytes: (n: number) => n / 4 }],
  // T363.5: llama.cpp's blocks. The job's sixth argument is the type's number (B: IQ2_XXS's, 66 bytes a block of 256),
  // which the kernels take last; kernel: the kernel of a token's rows where it has another name than the kind; cold:
  // not warmed (the tables its kernels read are an engine's). The signed tile takes, last, the calling thread's own
  // bytes of the scratch at the job's last argument (the coordinator's: the scratch itself)
  ["matmul_sbr", "relaxed", [1, 2, 3, 4, 5, 7, 20, 30, B], { kernel: "mul_mat_vec_sb", tile: ["mul_mat_sb", [1, 2, 3, 4, 5, 7, 20, 30, 4, 100, 200, B]], rowBytes: (n: number) => (n / 256) * 66, a6: B, cold: true }],
  ["matmul_sb", "plain", [1, 2, 3, 4, 5, 7, 20, 30, B], { kernel: "mul_mat_vec_sb", rowBytes: (n: number) => (n / 256) * 66, a6: B, cold: true }],
  ["matmul_sbw", "relaxed", [1, 2, 3, 4, 5, 7, 20, 30, B], { kernel: "mul_mat_vec_sb", tile: ["mul_mat_sb_wide", [1, 2, 3, 4, 5, 7, 20, 30, 4, 100, 200, B, 8]], rowBytes: (n: number) => (n / 256) * 66, a6: B, cold: true }],
  ["matmul_b1r", "relaxed", [1, 2, 3, 4, 5, 7, 20, 30, W], { kernel: "mul_mat_vec_b1", tile: ["mul_mat_b1", [1, 2, 3, 4, 5, 7, 20, 30, 4, 100, 200, W]], rowBytes: (n: number) => n / 8 }],
  ["matmul_b1", "plain", [1, 2, 3, 4, 5, 7, 20, 30, W], { kernel: "mul_mat_vec_b1", rowBytes: (n: number) => n / 8 }],
  // T612: attention with its scores capped, the job's out stride (100: a job of one token has no use for it) the cap
  ["attention_capped", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30, 100], { kernel: "flash_attn_capped" }],
  ["attention_f16_capped", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30, 100], { kernel: "flash_attn_f16_capped" }],
  // T314: int8 weights by float32 activations as they are (the first position's), the job's input and scales as a
  // float32 matrix's input and its weights are
  ["matmul_q8f", "plain", [1, 2, 4, 5, 7, 20, 30], { kernel: "mul_mat_vec_q8_f32", rowBytes: (n: number) => n }],
  // T686: the ternary products with the sums in int16, as matmul_t2r's
  ["matmul_t2x", "relaxed", [1, 2, 3, 4, 5, 7, 20, 30, T], { kernel: "mul_mat_vec_t2_i16", tile: ["mul_mat_t2_i16", [1, 2, 3, 4, 5, 7, 20, 30, 4, 100, 200, T]], rowBytes: (n: number) => n / 4 }],
  ["matmul_mxfp4", "plain", [1, 2, 4, 5, 7, 20, 30], { kernel: "mul_mat_vec_mxfp4", rowBytes: (n: number) => n / 2, cold: true }],
  ["attention_sinks", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30, 100, 200], { kernel: "flash_attn_sinks" }],
  ["attention_f16_sinks", "plain", [1, 2, 3, 4, 5, 6, 9, 7, 8, 20, 30, 100, 200], { kernel: "flash_attn_f16_sinks" }],
  ["matmul_mxfp4_interleaved", "plain", [1, 2, 4, 7, 20, 30], { kernel: "mul_mat_vec_mxfp4_interleaved", rowBytes: (n: number) => (n / 32) * 17, cold: true }],
  ["matmul_mxfp4_interleaved_r", "relaxed", [1, 2, 4, 7, 20, 30], { kernel: "mul_mat_vec_mxfp4_interleaved", rowBytes: (n: number) => (n / 32) * 17, cold: true }],
];
const more = (name: string): KindMeta => KINDS.find(([kind]) => kind === name)![3];

export { J, WORK, KIND, PACKED, ADDRESSES, RELAXED_ADDRESSES, SCRATCH, CONTROL_BYTES, BLOCK_TYPES, BLOCK_TABLES, SPREAD_THREADS, spreadBytes, packingOf, weightBytes, runner, warmUp, addressed, gpuWeightBytes, aloneTakes, cpuReadBytes, keyKindOf, standIn, both, T, B, W, KINDS, more };
