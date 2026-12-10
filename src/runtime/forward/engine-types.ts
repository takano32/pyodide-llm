// T759: exported configuration types and constants split from forward/engine.ts.
import type { Kernels } from "../jobs.ts";
import type { Direct } from "./alone.ts";
import type { GpuWorker } from "./gpuside.ts";
import type { Spawn } from "./threads.ts";
import type { Force, Remembered } from "../contracts/gpu/protocol.ts";
import type { Plan } from "../contracts/plan.ts";
import type { Rows } from "./perlayer.ts";
import type { Kinds, Room } from "./kinds.ts";
import type { NgramPleReader } from "./ngram-ple.ts";
import type { ExpertLruCache } from "./expert-cache.ts";

export type SparseAttnHook = {
  qIndex: (layer: number, xb: Float32Array) => Float32Array;
  kIndex: (layer: number, pos: number) => Float32Array;
};

export type GatedResidualWeights = {
  wDown: Float32Array[];
  wRead: Float32Array[];
  wWrite: Float32Array[];
  wMix: Float32Array[];
};

export type ErgoWeights = {
  routerBias?: (Float32Array | null)[];
  expertNorms?: (Float32Array | null)[];
  residualNorms?: (Float32Array | null)[];
  residualGates?: (Float32Array | null)[];
  useSigmoid?: boolean;
};

export type ForwardExtensions = {
  ngramPle?: NgramPleReader | null;
  expertCache?: ExpertLruCache | null;
  expertCacheFactory?: ((room: Room) => ExpertLruCache) | null;
  sparseAttn?: SparseAttnHook | null;
  gatedResidual?: GatedResidualWeights | null;
  ergo?: ErgoWeights | null;
};

export const STACKED_VECTORS = ["q_norm", "k_norm", "q_norm_wide", "k_norm_wide"] as const;

// ---- (T368.4, the types)
// The kernels of one build as modules (forward.ts's compileKernels()): relaxed: null where the browser has no relaxed
// SIMD; wide: the build for a 64-bit memory; blocks (T363.5): the same build of the kernels of llama.cpp's blocks
// (blockkernel_*.wasm), which an engine has only for a model with such rows (forward.ts's blockKernels())
export type Compiled = { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null; wide?: boolean; blocks?: Blocks | null };
export type Blocks = { plain: WebAssembly.Module; relaxed: WebAssembly.Module | null };
// what createForward() is made with for the tests alone, to hold every form of a kernel to the others: signed, whether
// the tile of the signed dot product is taken (left out: where the engine's relaxed SIMD multiplies so, signed_dots);
// pairs (T686), whether the ternary matrices take the kernels with the sums in int16 (left out: where they time faster
// on x86, pairs.ts)
export type Trying = { signed?: boolean; pairs?: boolean };
// What an engine is made of (the comments above createForward() say each)
export type Made = {
  memory: WebAssembly.Memory; base: number; size: number; kernels: Compiled; plan: Plan;
  spawn?: Spawn | null; gpu?: () => GpuWorker; gpuRoom?: number; deviceMemory?: number; maxBufferSize?: number; gpuRemembered?: Remembered; gpuForce?: Force;
  halfKeys?: boolean; direct?: Direct; rows?: Rows; oneThread?: boolean;
  wrap?: (exports: Kernels) => Kernels; stalledMs?: number; clock?: () => number; kinds?: Kinds; trying?: Trying;
  extensions?: ForwardExtensions;
};

// T120: no phase comes near this without progress (the longest token measured, Qwen2.5 7B's on CI, took 286 ms in
// all): a count that has not moved for so long means a software thread the browser stopped in the middle of its chunk
export const STALLED_MS = 10000;

/** spawn (stage 2, a shared memory only): starts one helper thread with { memory, plain, relaxed } and resolves once
 * it is ready; the result has terminate(). Without it, or on a memory that is not shared, everything runs here. */
/** gpu (T135; T148: wherever the worker has WebGPU): makes the GPU's worker (gpu.ts, not started: a Worker, or what
 * posts and listens as one). A prompt's blocks then go through the layers there where the model allows it and the GPU
 * is faster; see forwardMany. gpuRoom (T148): the bytes this device can give the GPU's copy of the layers (the
 * worker's reckoning from navigator.deviceMemory, 4 GB where the browser does not say; none handed in: no limit).
 * gpuRemembered: what the page kept of the GPU's shaders on an earlier visit ({ key, matrices, attention, tokens,
 * tokenAttention }: gpu/forms.ts, tokenforms.ts, tokenattention.ts). */
/** wrap (tests/bench/profile.ts only): gets the kernels' exports and returns what to call instead, to time the forward
 * pass with some kernels replaced by functions that do nothing. */
/** stalledMs (tests only): how long a phase may make no progress before its software threads are given up (T120) */
/** clock (tests only, T199): the time the engine reads, in ms (a made-up one slows a block of its choice): the threads'
 * search, and (T455) the GPU's side, its blocks and steps and the CPU's steps timed against them */
/** halfKeys (T160): keysInHalf's answer for this model on the memory it got (T130: a shared one refused, the
 * worker asks again for the plain one). Left out (the tests, the benchmark's own model): float16 on a shared memory
 * where every head has keys of its own, which keysInHalf answers for every model that fits a 32-bit memory with
 * float32 keys and values. */
/** gpuForce (tests only, T147): { matrices, attention }, the names of the GPU's shaders to take (shaders/prompt.ts's
 * promptForms, gpu/forms.ts's chooseAttention()), without timing the others. T148: fallback, a fallback adapter taken as a GPU
 * (SwiftShader and lavapipe: the only WebGPU of CI and the development machine); always, every block the GPU can take
 * goes there, whatever the CPU's time (a fallback adapter is far slower than the CPU); quick (the page's tests), the
 * first right shader of the matrices untimed, and no block timed (SwiftShader timing Llama 3.2 1B's took more than
 * gpu/device.ts's STEP_MS in CI, T147); pieceBytes (T155), the most bytes of a piece of a matrix on the GPU, so that a small
 * model goes in pieces as a matrix past a buffer of the device does */
/** kinds (tests only, T375.3): the table of the kinds of layers there is a step for (forward/kinds.ts's LAYER_KINDS):
 * a test hands in one with a kind of its own */
/** trying (tests only, T363.5): the forms of a kernel to take whatever the engine would choose (Trying) */
/** rows (T329.2): what reads a token's row of a table every layer has an input of (a Gemma 4's embedding of every
 * layer: perlayer.ts's Rows), at once. Left out, the row is copied from the checkpoint in this memory; the worker hands
 * in one that reads it from the kept checkpoint where the memory holds no table (T329.2.2) */
/** oneThread (T371): the page asked for one thread (?threads=1), which is why an isolated page's memory is not shared:
 * the GPU's side says so, not that the page is not isolated */
/** direct (T156, external()): the layers' matrices (T210: and the tables) are on the GPU alone: nothing runs on the CPU,
 * every block and step goes to the GPU (as gpuForce.always), and one the GPU cannot take throws (the worker loads the
 * model again on the CPU). T210: no cache of keys and values here either; the GPU embeds a prompt's tokens itself */
