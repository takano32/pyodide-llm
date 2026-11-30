// forward/engine.ts (T349): createForward(), one model's forward pass: its memory after the checkpoint, its tensors,
// the frames of the activations, the round of the layers, and the object Python and the worker call. The software
// threads are threads.ts's and the GPU's side gpuside.ts's: each is handed what it reads of this function. T375.3:
// what a layer does is its kind's (kinds.ts's table: attention.ts, linear.ts, convolution.ts), the FFN is ffn.ts's and
// the cache of the keys and values cache.ts's: each is chosen or made here once, and a token's path calls what it gave.
// A module of src/runtime/forward.ts.

import { BATCH, addressed, packingOf, runner } from "../jobs.ts";
import { GPU_BLOCK, GPU_TOKENS } from "./choice.ts";
import { growMemory, PAGE, align, frameArrays, frameBytes } from "./memory.ts";
import { LAYER_KINDS } from "./kinds.ts";
import { kindsHad, sizesOfPlan } from "./sizes.ts";
import { keyValueCache } from "./cache.ts";
import { gatedFfn, plainFfn } from "./ffn.ts";
import { perLayer } from "./perlayer.ts";
import { controlArea } from "./control.ts";
import { softwareThreads, shortWords } from "./threads.ts";
import { gpuFit, lastKept } from "./gpufit.ts";
import { stackPlacesOf } from "./alone.ts";
import { gpuSide } from "./gpuside.ts";
import { cpuBackend, firstTimer, gpuBackend, toIds } from "./backend.ts";
import type { Bound, Ids } from "./backend.ts";
import { blockTables } from "./blocks.ts";
import { pairsChosen } from "./pairs.ts";
import { stagingReader } from "./staging.ts";
import { partsOf, tensorsOf } from "./tensors.ts";
import type { Kernels } from "../jobs.ts";
import type { Direct } from "./alone.ts";
import type { Placed, Shape, Taken } from "./gpufit.ts";
import type { CpuSide, GpuWorker, Side } from "./gpuside.ts";
import type { Spawn } from "./threads.ts";
import type { Rows } from "./perlayer.ts";
import type { Force, Remembered } from "../contracts/gpu/protocol.ts";
import type { Core, Held, Kinds, Product, Room } from "./kinds.ts";
import type { Derived, LayerKind, Plan, TensorName } from "../contracts/plan.ts";

// T334.1: the norms of the heads whose stacks are of some of the layers alone (a Gemma 4's narrow and wide ones), whose
// layers the GPU's plan counts as it counts a stack of matrices
const STACKED_VECTORS = ["q_norm", "k_norm", "q_norm_wide", "k_norm_wide"] as const;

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
  spawn?: Spawn | null; gpu?: () => GpuWorker; gpuRoom?: number; gpuRemembered?: Remembered; gpuForce?: Force;
  halfKeys?: boolean; direct?: Direct; rows?: Rows; oneThread?: boolean;
  wrap?: (exports: Kernels) => Kernels; stalledMs?: number; clock?: () => number; kinds?: Kinds; trying?: Trying;
};

// T120: no phase comes near this without progress (the longest token measured, Qwen2.5 7B's on CI, took 286 ms in
// all): a count that has not moved for so long means a software thread the browser stopped in the middle of its chunk
const STALLED_MS = 10000;

/** spawn (stage 2, a shared memory only): starts one helper thread with { memory, plain, relaxed } and resolves once
 * it is ready; the result has terminate(). Without it, or on a memory that is not shared, everything runs here. */
/** gpu (T135; T148: wherever the worker has WebGPU): makes the GPU's worker (gpu.ts, not started: a Worker, or what
 * posts and listens as one). A prompt's blocks then go through the layers there where the model allows it and the GPU
 * is faster; see forwardMany. gpuRoom (T148): the bytes this device can give the GPU's copy of the layers (the
 * worker's reckoning from navigator.deviceMemory, 4 GB where the browser does not say; none handed in: no limit).
 * gpuRemembered: what the page kept of the GPU's shaders on an earlier visit ({ key, matrices, attention, tokens,
 * tokenAttention }: gpu/forms.ts, tokenforms.ts, tokenattention.ts). */
/** wrap (tests/profile.ts only): gets the kernels' exports and returns what to call instead, to time the forward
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
export function createForward({ memory, base, size, kernels, plan, spawn, gpu, gpuRoom, gpuRemembered, gpuForce = {},
  halfKeys, direct, rows, oneThread = false, wrap = (exports) => exports, stalledMs = STALLED_MS, clock = () => performance.now(), kinds = LAYER_KINDS, trying = {} }: Made) {
  const { dim, n_layers: layers, n_heads: heads, n_kv_heads: kvHeads, head_size: headSize, vocab_size: vocab,
    seq_len: seqLen } = plan;
  // T375.2: what the layers of one architecture differ from another's by is read here once, as the facts Python's plan
  // says (engine/plan.py, from engine/layout.py's table of the architectures): nothing below compares an
  // architecture's name, and nothing here works out again what the plan holds. What a tensor's presence says is read
  // off the tensors (a bias, the norms of a head, a gate, the table of positions: floats() and matrix() answer 0 and
  // null for one the model has not).
  // The widths that are not in the header: q and the attention's output (the heads together), k and v
  const hidden = plan.hidden_dim, { q: qDim, kv: kvDim } = plan.widths;
  // the kind of the norms (LayerNorms, else RMSNorms) and of the FFN (gated, else GPT-2's) are two facts, though every
  // architecture so far has LayerNorms with GPT-2's FFN or RMSNorms with a gated one; and GPT-NeoX's parallel residual
  const layerNorm = plan.layer_norm, parallel = plan.parallel_residual;
  // every layer's facts: its kind (one that attends, and keeps keys and values; or one that keeps a state: T229, a
  // Qwen3.5's linear-attention layer; T260, an LFM2's convolution layer), its place among the layers of its kind (the
  // layer itself where all attend), and whether RoPE turns its q and k (T255: none of a GPT-2's, not the ones a
  // SmolLM3 leaves alone). A plan that says nothing of its layers is no plan of this engine's, and a kind this engine
  // has no step for is said here, before a token runs.
  // T375.3: what a kind of layer is, is in the table of the kinds (forward/kinds.ts) and nowhere here: the kinds this
  // model has, in the table's order, each with the number of its layers
  const facts = plan.layers;
  if (!Array.isArray(facts) || facts.length !== layers) throw new Error(`The plan says the facts of ${Array.isArray(facts) ? facts.length : "no"} layers, and the model has ${layers}.`);
  const strange = facts.find(({ kind }) => !Object.hasOwn(kinds, kind));
  if (strange) throw new Error(`This engine has no layer of the kind ${JSON.stringify(strange.kind)}.`);
  // T375.5: what sizes the model, as the plan says it (sizes.ts): the kinds are asked with it for what they put in a
  // token's frame and keep besides, as footprint() asks them before a model is loaded
  const sizes = sizesOfPlan(plan), had = kindsHad(sizes, kinds);
  // T237: the block of a rotated basis (0: the model's own basis). llm.py has the definition above hadamard()
  const rotated = plan.rotated || 0;
  const imports = { env: { memory } };
  const wide = Boolean(kernels.wide);  // T101: a 64-bit memory, whose kernels take their addresses as BigInt
  // a page that is not cross-origin isolated has no SharedArrayBuffer to ask about: its memory is not shared
  const sharedMemory = typeof SharedArrayBuffer !== "undefined" && memory.buffer instanceof SharedArrayBuffer;
  const T = plan.tensors, derived: Derived = plan.derived ?? {};
  // T363.5: how every tensor of the file is packed, a stack's layers each: the packings there are (jobs.ts's PACKED)
  const packings = Object.values(T).flatMap(partsOf).map(({ kind }) => packingOf(kind)).filter((packing) => packing !== null);
  // the kernels of llama.cpp's blocks, of modules of their own, on this memory beside the others where the model has
  // rows of such a type; nowhere else
  const blocked = packings.find(({ tabled }) => tabled !== undefined);
  if (blocked && !kernels.blocks) throw new Error("This engine was made without the kernels of llama.cpp's blocks, and the model has rows of them.");
  const blocks = blocked ? kernels.blocks! : null;
  const instance = (module: WebAssembly.Module) => new WebAssembly.Instance(module, imports).exports;
  const k = wrap(addressed(blocks ? { ...instance(kernels.plain), ...instance(blocks.plain) } : instance(kernels.plain), wide));
  const runsRelaxed = plan.int8 && plan.relaxed && kernels.relaxed;
  const relaxed = runsRelaxed ? wrap(addressed(blocks?.relaxed ? { ...instance(kernels.relaxed!), ...instance(blocks.relaxed) } : instance(kernels.relaxed!), wide, true)) : null;

  // ---- memory: the checkpoint at base, everything else after it; views are made again after the memory grows
  let top = align(base + size);
  // (F!: of the four, F alone is read outside a function, after views() made them)
  let buffer: ArrayBufferLike | undefined, F!: Float32Array, U: Uint8Array, H: Uint16Array;
  const views = () => {
    if (buffer !== memory.buffer) {
      buffer = memory.buffer;
      F = new Float32Array(buffer); U = new Uint8Array(buffer); H = new Uint16Array(buffer);
    }
  };
  const alloc = (bytes: number) => {
    const at = top;
    top = align(at + bytes);
    if (top > memory.buffer.byteLength) growMemory(memory, Math.ceil((top - memory.buffer.byteLength) / PAGE), wide);
    views();
    return at;
  };
  views();

  // (T375.3) the memory as the parts are handed it: the views as they are now, read where they are used
  const room: Room = {
    alloc,
    get F() { return F; },
    get U() { return U; },
    get H() { return H; },
  };

  // T363.5: the tables of the kernels of llama.cpp's blocks and the scratch of their signed tile (blocks.ts; 0 where the
  // model has no such rows)
  const { tables, spread } = blocked ? blockTables({ k, relaxed, alloc, memory, base, tensors: T, partsOf, signed: trying.signed }) : { tables: 0, spread: 0 };
  // T641.2: the model's tensors by their names (tensors.ts): the address of a float32 copy, a matrix as the kernels
  // multiply by it
  // T686: the ternary products with the sums in int16 where this device runs them faster (pairs.ts). What it takes of
  // the memory is for its timing alone, and given back: the memory after it is where it was without
  const untimed = top;
  const pairs = pairsChosen({ relaxed, memory, alloc, base, tensors: T, direct: Boolean(direct), clock, pairs: trying.pairs });
  top = untimed;
  const { floats, matrix, embedder, outlierColumns, unrounds } = tensorsOf({ plan, base, room, k, relaxed, direct, tables, spread, pairs });

  // ---- the activations: one frame per token, BATCH of them for a prompt (T108). A frame holds what one token needs,
  // in the order it always had, and the next token's frame follows: every array of token t is t * S bytes after token
  // 0's. (One block per array, BATCH tokens long, put token 0's arrays 32 KB apart for tiny-lm, and they fought for
  // the same lines of the cache: 3% slower on one token at a time.)
  // T110: an int8 model keeps its keys and values in float16 (half the bytes attention reads) where the memory is
  // shared, that is where there are software threads: several threads wait on the memory, and reading half of it
  // made a long context 1.2 times as fast with 4; one thread waits on the arithmetic, and widening every key and
  // value made it 1.6 to 1.8 times as slow. A float32 model, the one held to NumPy's numbers, stays in float32.
  // T160: a grouped-query model's too, unless that alone would not fit a 32-bit memory (keysInHalf, halfKeys). T130: and
  // on a memory that is not shared, float16 where float32 would not fit (halfKeys). The GPU's keys and values stay
  // float16 either way: the cache's putHalves() widens them into a float32 cache.
  const halfKV = Boolean(plan.half_kv) && (halfKeys ?? (sharedMemory && kvHeads >= heads));
  const D = dim * 4;
  // T375.3: a frame is the arrays every model has, what each kind of its layers puts there, and a rotated basis's
  // (memory.ts's frameArrays()); what a kind keeps of a token apart from its frame follows the frames, BATCH of each
  const framed = had.map(({ kind }) => kinds[kind].frame(sizes));
  // (xs: the most a group of 32 activations takes there by any packing of the model's)
  // (T331: as wide as the widest FFN, sizes.hidden)
  const inFrame = frameArrays(dim, sizes.hidden, kvDim, qDim, framed, rotated, packings.length ? Math.max(...packings.map(({ xs }) => xs)) : undefined), S = frameBytes(inFrame);
  const named = [...inFrame, ...framed.flatMap(({ apart = [] }) => apart)].map(([name]) => name);
  const twice = named.find((name, i) => named.indexOf(name) !== i);
  if (twice) throw new Error(`Two kinds of this model's layers keep an array called ${JSON.stringify(twice)} for a token.`);
  const frames = alloc(BATCH * S), at: Record<string, number> = {};
  inFrame.reduce((offset, [name, bytes]) => { at[name] = frames + offset; return offset + align(bytes); }, 0);
  for (const { apart = [] } of framed) for (const [name, bytes] of apart) at[name] = alloc(BATCH * bytes);
  const { x, xb, xb2, before, xq, xs, xr } = at;
  const logits = alloc(vocab * 4);
  // the tensors the layers and the GPU's side read, by their names (T375.3: in the order they were always asked for,
  // which is the order of what they take of the memory: a kind of layer and the FFN then take theirs by the same names)
  const wq = matrix("wq"), wk = matrix("wk"), wv = matrix("wv"), wo = matrix("wo");
  const w1 = matrix("w1"), w2 = matrix("w2"), w3 = matrix("w3"), wcls = matrix("wcls");
  const attW = floats("rms_att_weight"), ffnW = floats("rms_ffn_weight"), finalW = floats("rms_final_weight");
  // T261: the norms behind the attention and behind the FFN (0: the model has none; the FFN's is ffn.ts's to read)
  const attPost = floats("rms_att_post_weight"), ffnPost = floats("rms_ffn_post_weight");
  const attB = floats("ln_att_bias"), ffnB = floats("ln_ffn_bias"), finalB = floats("ln_final_bias");
  const bo = floats("bo"), b1 = floats("b1"), b2 = floats("b2"), bq = floats("bq"), bk = floats("bk"), bv = floats("bv");
  const qNorm = floats("q_norm"), kNorm = floats("k_norm");  // T124: Qwen3 normalizes every head of q and k
  const eps = plan.rms_norm_eps ?? 1e-5;  // the epsilon of every RMSNorm (T124: Qwen3's is 1e-6)
  // T331: the number every layer ends by multiplying the stream by (0: the model has none), and the cap of the logits
  // (softcap * tanh(logits / softcap); 0: none)
  const layerScale = floats("layer_scale"), softcap = plan.softcap;
  const cosTable = floats("freq_cis_real"), sinTable = floats("freq_cis_imag");
  const positions = floats("positions");  // GPT-2's learned table of positions (0: the model has none)
  const embedding = T.token_embedding_table!;
  // a token's row of the embedding table, written as float32 (tensors.ts: T641.2)
  const embedRow = embedder();
  // T375.3: the norm of a layer's input, of the FFN's and the last one, chosen once: LayerNorms (GPT-2, GPT-NeoX; b:
  // their biases) or RMSNorms
  const norm: (out: number, input: number, w: number, b: number) => void = layerNorm
    ? (out, input, w, b) => { k.norm(out, input, w, b, dim); }
    : (out, input, w) => { k.rms_norm(out, input, w, dim, eps); };

  const runRows = runner(k, relaxed);

  // T378.2: the control area of this memory (forward/control.ts), through which this thread meets the software threads
  // and the GPU's worker: it is neither's, and both parts below are handed it
  const control = controlArea({ memory, sharedMemory, stalledMs });
  // T349: the phases and the software threads (forward/threads.ts): their functions by name. T378.1: their state is
  // theirs alone: what happens here is told through those functions, and threads.count, .lost and .searching are read.
  // No software thread where the model is on the GPU alone (T156: nothing runs on the CPU). T378.2: the two kernels a
  // thread is started with are chosen here, as this thread's are (relaxed above)
  const threads = softwareThreads({ memory, wide, kernels: { plain: kernels.plain, relaxed: plan.int8 && plan.relaxed ? kernels.relaxed : null, blocks },
    spawn: direct ? null : spawn, control, runRows,
    // (a function: the GPU's side is made after the threads, which it reads)
    gpuGettingReady: () => onGpu.gettingReady() });
  const { phase, searchLog, use, find, generationBegan, tokenBegan, tokenEnded, stop } = threads;

  // T375.3: the cache of the keys and values (forward/cache.ts): the layers that keep theirs there say so as they are
  // made, and it takes its room last, below. T210: none on the GPU alone, whose keys and values are the GPU's alone
  // (no step runs here, and one that fails is loaded again on the CPU)
  const cache = keyValueCache({ room, k, kvDim, half: halfKV, start: direct ? 0 : Math.min(plan.kv_start, seqLen), seqLen });
  // T375.3: the layers, made by their kinds (the table's order), and the FFN: what each is handed is core (kinds.ts
  // says what is in it). Every layer's step is then in steps, which run() calls; the kinds that keep a state from
  // token to token are in keeping (follow())
  // (T363.5: how the matmuls of one input go out is chosen here once: a model whose rows are all of the file's dtype,
  // every model before T363, takes the one it always did)
  const matmuls = plan.own_kinds ? matmulsByKind : matmulsAlike;
  const core: Core = { plan, sizes, eps, k, room, floats, matrix, at, S, matmuls, phase, cache };
  const parts = Object.fromEntries(had.map(({ kind, count }) => [kind, kinds[kind].make(core, count, facts.filter((fact) => fact.kind === kind))] as const));
  const steps = facts.map((fact) => parts[fact.kind].layer(fact.place, fact));
  const keeping = Object.values(parts).filter((part) => part.clear);
  // T545: the state the GPU's worker goes on from, of the kinds whose layers it has a step for (an LFM2's convolution
  // layers, T271.2 a Qwen3.5's linear-attention layers: none where the model has none), one after another in the
  // table's order, and how many layers keep keys and values in the cache (the GPU's own and what comes back from it are
  // theirs: every layer, but for the layers of such a kind)
  const gpuStates = Object.values(parts).flatMap((part) => (part.staging ? [part.staging] : []));
  const stateBytes = gpuStates.reduce((sum, { bytes }) => sum + bytes, 0);
  const attending = had.filter(({ kind }) => kinds[kind].cached).reduce((sum, { count }) => sum + count, 0);
  const ffn = (plan.gated_ffn ? gatedFfn : plainFfn)(core);
  // T329.2: every layer's input of a table of its own (null: the model has none), its rows read by rows, or copied from
  // the checkpoint here
  const perLayered = perLayer(core, rows ?? ((offset, bytes, to) => { U.copyWithin(to, base + offset, base + offset + bytes); }));
  // the position that comes next for the layers that keep a state, -1 once a run stopped half way
  let stateAt = 0;
  // T314: the first position's run multiplies the layers' matrices by the input as it is (float32) where they have a
  // job for that (int8's): unroundedFirst, one has (asked once they are made); unrounding, the run is so
  const unroundedFirst = unrounds();
  let unrounding = false;

  // T237: the signs of a rotated basis for every width a matrix reads (Python's, each times 1 / sqrt(block))
  const signs: Record<number, number> | null = rotated ? Object.fromEntries(plan.widths.rotated.map((width) => {
    if (!(`signs.${width}` in derived)) throw new Error(`The rotated basis has no signs for an input ${width} wide.`);
    return [width, floats(`signs.${width}`)] as const;
  })) : null;

  // the outlier channels of the classifier's input (T92): their columns in float32, multiplied apart (tensors.ts)
  const channels = plan.outliers ?? [];
  const { columns, picked } = outlierColumns(channels);
  // T378.2: what the GPU's side (forward/gpuside.ts) reads of this model, as two things made once: the model's facts,
  // and where its tensors are in the memory (addresses, and the matrices as matrix() made them)
  const shape: Shape = { dim, hidden, layers, heads, kvHeads, headSize, kvDim, qDim, vocab, seqLen, D, halfKV, eps, rotary: plan.rotary, kvStart: plan.kv_start,
    turning: facts.some(({ rope }) => rope), layerNorm, gatedFfn: plan.gated_ffn, activation: plan.activation,
    local: facts.some(({ window, local }) => window > 0 || local), parallel,
    // T568.4: what the GPU's side reads of each kind of the model's layers that the GPU's worker has a step for (kinds.ts's
    // gpu: the names of its tensors, why the GPU would not take its layers, its numbers in the GPU's plan)
    gpuKinds: had.flatMap(({ kind }) => { const gpu = kinds[kind].gpu; return gpu ? [{ kind: kind as LayerKind, names: gpu.names, unfit: gpu.unfit?.(sizes) ?? null, plan: gpu.plan?.(sizes) ?? {} }] : []; }),
    // (T545: a kind that keeps a state the GPU's worker has no step for; T568.4: or that says nothing of the GPU's side)
    stateful: had.some(({ kind }) => parts[kind].clear && (!parts[kind].staging || !kinds[kind].gpu)), rotated, sharedClassifier: plan.shared_classifier,
    // T545: every layer's kind and its place among the layers of its kind, the layers that keep keys and values in the
    // cache, and the state the GPU's worker goes on from
    kinds: facts.map(({ kind }) => kind), places: facts.map(({ place }) => place), attending, stateBytes,
    // T261.4: every layer's window and the layers the local tables turn (the GPU's plan has them), and what a Gemma 4's
    // layers have besides, which the GPU's have not
    windows: facts.map(({ window }) => window), locals: facts.flatMap(({ local }, l) => (local ? [l] : [])),
    // (T283: a BitNet's norms in front of wo and w2, which the GPU's layers have not; T334.1: what a Gemma 4 has besides
    // is said below, one fact each)
    extras: Boolean(floats("rms_att_sub_weight") || floats("rms_ffn_sub_weight")),
    // T334.1: every layer's heads and its places in its stacks, and the values of a head RoPE turns in it (T255: none
    // where it turns none; GPT-NeoX's first rotary, T154; a Gemma 4's local layers all of theirs, the others a part)
    layerShapes: facts.map(({ head, kv_heads, wide, stack, kept, reads, double, rope, rotary }) => ({ head, kvHeads: kv_heads ?? kvHeads, wide, stack, kept, reads, double,
      turned: !rope ? 0 : rotary > 0 && rotary < head ? rotary : head })),
    valueNorm: Boolean(plan.value_norm), softcap: softcap || 0,
    perLayer: perLayered ? { width: perLayered.width } : null,
    // (T334.1: every layer's place in a Gemma 4's stacks of its narrow and wide heads and of its narrower and wider FFN,
    // and of the projection of its embedded rows into the inputs of every layer: alone.ts's stackPlacesOf())
    stackPlaces: stackPlacesOf(facts, Boolean(perLayered)),
    // (the layers of every stack of matrices, and of the norms of the heads: a Gemma 4's are some of its layers)
    counts: { ...Object.fromEntries(Object.entries(T).flatMap(([name, t]) =>
      (t && (t.shape.length === 3 || (STACKED_VECTORS as readonly string[]).includes(name)) ? [[name, t.shape[0]] as const] : []))),
      ...(perLayered ? { per_layer_projection: 1 } : {}) },
    // T612: a Gemma 2's cap of the scores
    scoresCapped: Boolean(plan.score_softcap) };
  // (T547.3.4: and the codebooks of llama.cpp's blocks, which the GPU reads its IQ types by)
  const weights: Placed = { base, embedding, wq, wk, wv, wo, w1, w2, w3, wcls, attW, ffnW, attB, ffnB, finalW, finalB, bo, b1, b2, bq, bk, bv, qNorm, kNorm, signs,
    codebooks: T.codebooks ? base + T.codebooks.offset : 0,
    cosTable, sinTable, positions, channels, attPost, ffnPost, localCos: floats("local_cis_real"), localSin: floats("local_cis_imag"),
    // T568.4: the matrices and vectors the kinds of its layers have of their own on the GPU (kinds.ts's gpu, in the
    // table's order: T545 an LFM2's matrices in and out and its taps; T271.2 a Qwen3.5's linear-attention layers' matrices
    // and their gates' vectors, and its attending layers' gate of the output), where the model has them
    // T334.1: the number every layer ends by multiplying the stream by (0: none), and the tensors of a Gemma 4's that no
    // other model has: the attention of its layers of wide heads (the stacks named _wide), and what every layer makes of
    // its input of a table of its own (perLayer.ts: the gate, the projection back and its norm), where it has them
    layerScale,
    sized: {
      // (T334.2: and its wider FFN's, which a token's steps read)
      matrices: Object.fromEntries((["wq_wide", "wk_wide", "wv_wide", "wo_wide", "per_layer_projection", "ple_gate", "ple_proj", "w1_double", "w2_double", "w3_double"] satisfies TensorName[])
        .flatMap((name) => (matrix(name) ? [[name, matrix(name)!] as const] : []))),
      qNormWide: floats("q_norm_wide"), kNormWide: floats("k_norm_wide"), perLayerNorm: floats("per_layer_norm"), plePost: floats("ple_post"),
    },
    own: {
      matrices: Object.fromEntries(had.flatMap(({ kind }) => kinds[kind].gpu?.matrices ?? []).flatMap((name) => (matrix(name) ? [[name, matrix(name)!] as const] : []))),
      vectors: Object.fromEntries(had.flatMap(({ kind }) => Object.entries(kinds[kind].gpu?.vectors?.(sizes) ?? {}))
        .flatMap(([name, [tensor, size]]) => (floats(tensor) ? [[name, { at: floats(tensor), size }] as const] : []))),
    } };
  // T673: the layers a token without logits runs: up to the last that keeps keys and values of its own or a state
  // (gpufit.ts's lastKept(), where the GPU's block stops too). A Gemma 4's layers after it read another layer's keys
  // and values and leave nothing a later position reads; every other model's last layer keeps its own
  const promptLayers = lastKept(shape) + 1;
  // T349: what the GPU would hold of this model, and why it would not take it
  const fit = gpuFit({ shape, weights, device: { gpuRoom, sharedMemory, oneThread }, direct });

  // T135: where the GPU's worker puts the keys and values of a prompt's block (float16, T147: the keys
  // [layers][GPU_BLOCK][kvDim], then the values the same), for the cache below, and where it reads the block's rows
  // (dense). Only where the page asked for the GPU and it can take this model
  const gpuWhyNot = gpu ? fit.unfit() : null;
  // (T210: a model on the GPU alone has its keys and values read back there only for the tests, keysAndValues; and the
  // GPU embeds its rows itself)
  // (T545: the attending layers' alone, and after them the state the GPU's worker leaves of a block, where it has one)
  const stagingKeys = 2 * attending * GPU_BLOCK * kvDim * 2;
  const staging = gpu && !gpuWhyNot ? alloc(stagingKeys + stateBytes) : 0;
  // T147, T243: the keys and values the GPU's worker put there, looked at and written into the cache (staging.ts)
  const { fromStaging, stagingFinite } = stagingReader({ k, cache, staging, attending, kvDim });
  const gpuRows = staging && !direct ? alloc(GPU_BLOCK * D) : 0;
  // (T334.1: and a Gemma 4's inputs of every layer of a block's tokens, [token][layer][width] floats, layersInputs(); T334.3:
  // on the GPU alone too, whose table of them stays where the CPU reads its rows: the GPU's worker embeds the tokens, not
  // their rows of that table)
  const gpuInputs = staging && perLayered ? alloc(GPU_BLOCK * layers * perLayered.width * 4) : 0;
  // T152: why a generation's steps stay on the CPU where the prompt's blocks may go to the GPU (else null), and where
  // the GPU's worker writes the ids of the steps it took ([sampled, id, ...])
  const tokensWhyNot = staging ? fit.tokensUnfit() : null;
  // (T219: and after the ids, the word that says the step after them was refused: its logits were not finite)
  const gpuIds = staging && !tokensWhyNot ? alloc((2 + GPU_TOKENS) * 4) : 0;

  // the cache of the keys and values takes its room: last in the memory, where it grows (forward/cache.ts)
  cache.place();
  // the job (jobs.ts) of a matrix by count tokens of an input: what phase() shares out. Its kind is the matrix's (made());
  // a packed matrix reads the activations made ready in xq and xs, a float32 one the input as it is
  // (T621: last, a layer of llama.cpp's blocks' fourth word: its spread, matmulsByKind()'s; 0 of any other)
  const jobOf = (m: Held, out: number, outStride: number, input: number, l: number, count: number) => {
    const [w, s, c, last = 0] = m.layer(l);
    if (unrounding && m.unrounded !== undefined) return [m.unrounded, out, input, 0, w, s, 0, m.n, 0, m.rows, count, outStride, S, 0];
    return m.ready ? [m.job!, out, xq, xs, w, s, c, m.n, last, m.rows, count, outStride, S, S] : [m.job!, out, input, 0, w, 0, 0, m.n, 0, m.rows, count, outStride, S, 0];
  };
  // what makes a matrix's input ready (null: it reads it as it is, a float32 matrix's, T314 the first position's)
  const readyOf = (m: Held) => (unrounding && m.unrounded !== undefined ? null : m.ready ?? null);
  // T363.5: the same of a model whose rows have kinds of their own (the plan's own_kinds): a stack may be its layers,
  // each a matrix of a kind of its own, and the matrices of one input may take their activations in different forms.
  // Those that take them alike go out as one phase, after the activations are made ready for them; then the next
  function matmulsByKind(input: number, count: number, list: Product[]) {
    const helds = list.map(([m, out, outStride, l]): [Held, number, number, number] => (m!.layers ? [m!.layers[l], out, outStride, 0] : [m!, out, outStride, l]));
    const { n } = helds[0][0];
    if (rotated) {
      for (let t = 0; t < count; t++) k.rotate(xr + t * S, input + t * S, signs![n], n, rotated);
      input = xr;
    }
    const readied = helds.map(([m]) => readyOf(m));
    readied.forEach((ready, first) => {
      if (readied.indexOf(ready) !== first) return;
      if (ready) for (let t = 0; t < count; t++) ready(xq + t * S, xs + t * S, input + t * S, n);
      phase(helds.filter((_, i) => readied[i] === ready).map(([m, out, outStride, l]) => jobOf(m, out, outStride, input, l, count)));
    });
  }
  // matmuls of one input (count tokens of it, a frame apart): [matrix, output, output stride, layer] each
  // T237: in a rotated basis the matrices read R of the input, turned here once for all of them (a kernel on this
  // thread: 5 blocks of 1024 take a few microseconds, a thousandth of the rows they are multiplied by)
  function matmulsAlike(input: number, count: number, list: Product[]) {
    const { n } = list[0][0]!, ready = readyOf(list[0][0]!);
    if (rotated) {
      for (let t = 0; t < count; t++) k.rotate(xr + t * S, input + t * S, signs![n], n, rotated);
      input = xr;
    }
    // the activations as the first matrix's kernels take them (the matrices of one input are packed alike)
    if (ready) for (let t = 0; t < count; t++) ready(xq + t * S, xs + t * S, input + t * S, n);
    phase(list.map(([m, out, outStride, l]) => jobOf(m!, out, outStride, input, l, count)));
  }

  // the embedding rows of tokens at positions pos0, pos0 + 1, ... into x, a frame apart (or into rows, stride apart)
  function embed(tokens: number[], pos0: number, rows = x, stride = S) {
    for (let t = 0; t < tokens.length; t++) {
      embedRow(tokens[t], rows + t * stride);
      if (positions) k.add(rows + t * stride, positions + (pos0 + t) * D, dim);
      // T237: the table of a rotated basis holds rotated rows
      if (rotated) k.unrotate(rows + t * stride, rows + t * stride, signs![dim], dim, rotated);
    }
  }
  // one token (count 1) or up to BATCH tokens of a prompt at positions pos0, pos0 + 1, ... (T108). Every token is
  // computed as it would be alone: the same kernels on the same numbers, only the matmuls of a layer go out once for
  // all of them. The logits, if asked for, are the last token's.
  // T314: the first position alone where it is unrounded, a block from there from position 1 (the same numbers)
  let onCpuWrite: ((pos0: number) => void) | null = null;
  function runCpu(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array) {
    if (pos0 > 0 || !unroundedFirst || tokens.length === 1) return through(tokens, pos0, needLogits, hiddenOut);
    through(tokens.slice(0, 1), 0, false, hiddenOut ? hiddenOut.subarray(0, dim) : undefined);
    through(tokens.slice(1), 1, needLogits, hiddenOut ? hiddenOut.subarray(dim) : undefined);
  }
  function through(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array, embeds?: Float32Array) {
    const count = embeds ? embeds.length / dim : tokens.length;
    unrounding = pos0 === 0 && unroundedFirst;
    if (pos0 + count - 1 >= cache.capacity) cache.grow(pos0 + count - 1);
    views();
    onCpuWrite?.(pos0);  // T135, T171: notifies any external backend that the CPU cache moved on
    cache.written(pos0);
    if (keeping.length) follow(pos0);
    if (embeds) {
      for (let t = 0; t < count; t++) {
        F.set(embeds.subarray(t * dim, (t + 1) * dim), (x + t * S) / 4);
      }
    } else {
      embed(tokens, pos0);
    }
    if (perLayered) perLayered.inputs(tokens, count);
    // (T673: a token without logits stops at the last layer that leaves something a later position reads)
    for (let l = 0, stop = needLogits || hiddenOut ? layers : promptLayers; l < stop; l++) {
      for (let t = 0; t < count; t++) {
        norm(xb + t * S, x + t * S, attW + l * D, attB + l * D);
        if (parallel) F.copyWithin((before + t * S) / 4, (x + t * S) / 4, (x + t * S) / 4 + dim);  // GPT-NeoX reads this layer's input twice
      }
      // the layer itself, whatever its kind: from xb into xb2
      steps[l](count, pos0);
      for (let t = 0; t < count; t++) {
        if (attPost) k.rms_norm(xb2 + t * S, xb2 + t * S, attPost + l * D, dim, eps);  // T261: a Gemma normalizes what joins the stream
        k.add(x + t * S, xb2 + t * S, dim);
      }
      // the FFN reads the norm of x (GPT-NeoX's parallel residual: of this layer's input), after the bias of the
      // output projection where the model has one (GPT-2 and GPT-NeoX)
      for (let t = 0; t < count; t++) {
        if (bo) k.add(x + t * S, bo + l * D, dim);
        norm(xb + t * S, (parallel ? before : x) + t * S, ffnW + l * D, ffnB + l * D);
      }
      ffn(l, count);
      if (perLayered) perLayered.layer(l, count);
      if (layerScale) {
        const scale = F[layerScale / 4 + l];
        for (let t = 0; t < count; t++) for (let i = (x + t * S) / 4, end = i + dim; i < end; i++) F[i] *= scale;
      }
    }
    if (keeping.length) stateAt = pos0 + count;
    // T318: all-position final-normed hidden states (skips the classifier matmul)
    if (hiddenOut) {
      for (let t = 0; t < count; t++) {
        norm(xb, x + t * S, finalW, finalB);
        hiddenOut.set(F.subarray(xb / 4, xb / 4 + dim), t * dim);
      }
      return;
    }
    if (!needLogits) return;
    const last = x + (count - 1) * S;
    norm(xb, last, finalW, finalB);
    channels.forEach((c, i) => {  // T92: the outlier channels are multiplied apart
      F[picked / 4 + i] = F[xb / 4 + c];
      F[xb / 4 + c] = 0;
    });
    matmuls(xb, 1, [[wcls, logits, 0, 0]]);
    if (channels.length) k.add_columns(logits, columns, picked, channels.length, vocab);
    if (softcap) {
      // (in float32, as NumPy: the quotient, its tanh and the product each rounded)
      for (let i = logits / 4, end = i + vocab; i < end; i++) F[i] = Math.fround(softcap * Math.fround(Math.tanh(Math.fround(F[i] / softcap))));
    }
    // T244: a float16 cache read keys or values here that were no finite numbers as 65536: a float32 one would have
    // kept them, and these logits would not be finite either. So they are made not finite, and Python stops on them
    // (T195's NOT_FINITE)
    if (cache.unfiniteBy(pos0 + count - 1)) F.fill(NaN, logits / 4, logits / 4 + vocab);
  }
  // T156, T171: guard CPU execution when the weights live on the GPU alone; the pure CPU path stays in runCpu()
  function run(tokens: number[], pos0: number, needLogits: boolean, hiddenOut?: Float32Array) {
    if (direct) throw onGpu.notHere();
    return runCpu(tokens, pos0, needLogits, hiddenOut);
  }

  // T229: the state of the layers that keep one is what the tokens before this position left: position 0 clears it
  // (every kind its own), and any other has to be the one that comes next (llm's follow()). Keys and values
  // could be written again at any position; a state cannot, and tokens out of turn would compute on the wrong one
  // without a word. A run that stopped half way leaves it no token's: only position 0 goes on from there.
  function follow(pos: number) {
    if (pos === 0) {
      for (const part of keeping) part.clear!();
    } else if (pos !== stateAt) {
      throw new Error(`This model keeps a state from token to token: position ${stateAt < 0 ? 0 : stateAt} comes next ` +
        `(or 0, to begin again), not ${pos}.`);
    }
    stateAt = -1;
  }
  // T378.2: what the GPU's side is handed of the CPU's side: the memory and its views, the cache of the keys and values as
  // it is now (T349: getters, read each time: the cache moves as it grows) and grown, and what the CPU does for a block
  const cpuSide: CpuSide = {
    memory, views, grow: cache.grow, embed, fromStaging, stagingFinite, run, unfiniteBy: cache.unfiniteBy,
    // T334.1: a Gemma 4's rows of the table of every layer's inputs of a block's tokens, where the GPU's worker reads them
    // (it projects the embedded rows itself, norms them and adds these, as perLayer.ts's inputs())
    layersInputs(tokens: number[]) {
      perLayered!.rowsOf(tokens, tokens.length, gpuInputs);
    },
    // T545: whether a block at pos may go on from the state the layers that keep one have (follow()'s rule: position 0,
    // or the one that comes next), and that state taken from what the GPU's worker left of a block after its keys and
    // values, the tokens up to next there now. T271.2: put there first for the GPU's worker to take it up (it goes on
    // from it), and gone (next null: the GPU's left none to take, a generation's steps that stopped before their last,
    // whose state is no position's; only position 0 goes on from there, as after a run that stopped half way). taken
    // false: the position alone (T156, a model on the GPU alone, whose state is the GPU's alone)
    follows: (pos: number) => !keeping.length || pos === 0 || pos === stateAt,
    stateToStaging() {
      let at = staging + stagingKeys;
      for (const each of gpuStates) {
        each.put(at);
        at += each.bytes;
      }
    },
    stateFromStaging(next: number | null, taken = true) {
      if (next === null) {
        if (keeping.length) stateAt = -1;
        return;
      }
      let at = staging + stagingKeys;
      for (const each of taken ? gpuStates : []) {
        each.take(at);
        at += each.bytes;
      }
      if (keeping.length) stateAt = next;
    },
    get H() { return H; },
    get capacity() { return cache.capacity; },
    // T261.4.2: a ring's (T510.1), or the layer's block among those that keep every position (as fromStaging finds them)
    // (T334.2: and each one's bytes of a position, a Gemma 4's of its own width)
    places: () => Array.from({ length: attending }, (_, l) => {
      const ring = cache.ring(l), offset = ring ? 0 : cache.capacity * cache.offset(cache.index(l)), row = cache.row(l);
      return ring ? { keys: ring.keys, values: ring.values, ring: ring.size, row } : { keys: cache.keys + offset, values: cache.values + offset, ring: 0, row };
    }),
  };
  // what the GPU is to take of this model (gpuFit()'s answers), and the places above where it answers
  const taken: Taken = { matrices: fit.matrices, vectors: fit.vectors, whyNot: gpuWhyNot, tokensWhyNot, staging, rows: gpuRows, ids: gpuIds, inputs: gpuInputs };

  // T349: the GPU's side (forward/gpuside.ts): its functions by name. T378.2: its state is its own: what happens here is
  // told through those functions, and what the page is shown of it is read (onGpu.status, .ready, ...)
  const onGpu = gpuSide({ shape, weights, taken, cpuSide, control, threads,
    options: { gpu, remembered: gpuRemembered, force: gpuForce, direct, stalledMs, now: clock } });
  const { cpuWrote, cpuStepBegan, cpuStepEnded, generateMany, promptBlock, tokenBlock } = onGpu;
  onCpuWrite = cpuWrote;

  const logitsView = () => new Float32Array(memory.buffer, logits, vocab);
  const cpuKeysAndValues = (from: number, count: number) => {
    views();
    return cache.read(from, count);
  };
  // T171: CPU WASM backend and GPU backend share the same ForwardBackend boundary (forward, forwardMany, bind,
  // release, keysAndValues, places); runtime CPU-vs-GPU selection sits above the pure CPU backend.
  const cpu = cpuBackend({
    run,
    logits: logitsView,
    keysAndValues: cpuKeysAndValues,
    places: cpuSide.places,
    stopThreads: stop,
    clock,
    timer: firstTimer(
      { began: tokenBegan, ended: tokenEnded },
      { began: cpuStepBegan, ended: cpuStepEnded },
    ),
  });
  const active = gpu ? gpuBackend({ cpu, gpu: onGpu, direct: Boolean(direct) }) : cpu;
  // (T364.3: a model with rows of llama.cpp's blocks is said by those, the owner's words, whatever its other rows are)
  const said = blocked ? "llama.cpp's blocks" : wo && !wo.layers && wo.kind !== "f32" ? wo.kind : "int8";
  const backend = (plan.int8 ? `SIMD kernels, ${said}${relaxed ? ", relaxed SIMD" : ""}` : "SIMD kernels, float32") +
    (wide ? ", 64-bit memory" : "");  // T101: the status line says so, as it says every other way the model runs
  return {
    backend,
    /** Use n threads from the next token on (stage 2): starts the helpers that are missing. 1 on a memory that is
     * not shared. Resolves to the number in use. */
    setThreads: use,
    /** Find the number of threads while generating (see threads.ts): from a hint, or from a count remembered from an
     * earlier visit, which is then only checked against its neighbours now and then (every recheck generations).
     * chose(count) is told the answer, compared(verdict) every comparison on the way. The helpers of the starting count are started (and warmed) before this
     * resolves, so the first tokens do not wait for them. */
    findThreads: find,
    /** the page starts a generation: now and then the remembered count is checked against its neighbours again (T223:
     * and first on the first generation of a load with no GPU getting ready, where the count in use is remembered from
     * an earlier visit or was found while the GPU got ready) */
    newGeneration() {
      generationBegan();
      onGpu.generationBegan();
    },
    get searching() {
      return threads.searching;
    },
    searchLog,
    get threads() {
      return threads.count;
    },
    /** the helper threads end; this engine runs on its own again */
    stopThreads: stop,
    /** T120: whether a software thread stopped under this engine, which then went on with one */
    get lostThreads() {
      return threads.lost;
    },
    /** T661: why the count setThreads() or findThreads() was last asked for is not the count in use, or null
     * (threads.ts's Short), in words (shortWords) */
    get threadsShort() {
      return shortWords(threads.short);
    },
    /** the float32 array of Python's that forward() fills with the logits */
    bind(array: Bound) {
      active.bind(array);
    },
    /** T108: tokens of a prompt at positions pos, pos + 1, ...: the same as forward() for each of them in turn without
     * logits, BATCH at a time through the layers. T135: on the GPU where it is on (see gpuside.ts), GPU_BLOCK at a time */
    forwardMany(tokens: Ids, pos: number) {
      active.forwardMany(tokens, pos);
    },
    /** T318: final-normed hidden states for every token in tokens at pos, pos + 1, ... (skips the classifier). */
    forwardHidden(tokens: Ids, pos = 0, out?: Float32Array) {
      const ids = toIds(tokens);
      const dest = out ?? new Float32Array(ids.length * dim);
      for (let at = 0; at < ids.length; at += BATCH) {
        const chunk = ids.slice(at, at + BATCH);
        run(chunk, pos + at, false, dest.subarray(at * dim, (at + chunk.length) * dim));
      }
      return dest;
    },
    /** T284: feed precomputed float32 embeddings (N * dim) at positions pos .. pos + N - 1 through the WASM layers. */
    forwardEmbeddings(embeddings: Float32Array | { toJs?(): Float32Array }, pos = 0, needLogits = false) {
      const flat = embeddings instanceof Float32Array ? embeddings : embeddings.toJs!();
      const total = flat.length / dim;
      for (let at = 0; at < total; at += BATCH) {
        const take = Math.min(BATCH, total - at);
        const lastChunk = needLogits && at + take === total;
        through([], pos + at, lastChunk, undefined, flat.subarray(at * dim, (at + take) * dim));
      }
    },
    /** T147: how many tokens of a prompt Python hands forwardMany() at once: GPU_BLOCK where the GPU takes a whole
     * block (T148: where it is faster), else BATCH (a longer call keeps the worker from answering for longer, and the
     * CPU gains nothing from it) */
    get promptBlock() {
      return promptBlock();
    },
    /** T622: a token's frame as this engine laid it out (frameArrays(): each array's name and bytes; tests: memory.ts's
     * frameOf() counts the same from the header and the form) */
    get frame() {
      return inFrame;
    },
    /** T147: the shaders the GPU multiplies a prompt's matrices and runs its attention with (tests) */
    get gpuForm() {
      return onGpu.chosen?.matrices;
    },
    get gpuAttention() {
      return onGpu.chosen?.attention;
    },
    /** T135: where the worker has WebGPU, a promise of what the status line says of the GPU (gpuLine: "WebGPU where it
     * is faster than the CPU", or on the CPU and why), settled once the layers are on the GPU or it is known that they
     * will not be. T148: nothing waits for it */
    gpu: onGpu.note,
    /** T148: what the status line says of the GPU now (it changes with the times of the prompts), and what the GPU
     * chose as it started ({ matrices, attention, key, remembered, seconds }: the page shows it and remembers it) */
    get gpuStatus() {
      return onGpu.status;
    },
    get gpuReady() {
      return onGpu.ready;
    },
    /** T184: why the prompts stay on the CPU (no WebGPU, a fallback adapter, a model the GPU does not take yet, a
     * failure), or null while none is known */
    get gpuWhyNot() {
      return onGpu.whyNot;
    },
    /** T184 (the benchmark's page path): every block of a prompt on "cpu" or on "gpu" (where the GPU is on and holds
     * the keys and values before it, as gpuForce.always), or null: each where it is faster (promptTimes) */
    set gpuSide(side: Side) {
      onGpu.put(side);
    },
    /** T135: the tokens of a prompt that went through the GPU since the generation began */
    get gpuTokens() {
      return onGpu.promptTokens;
    },
    /** T152: the steps of a generation the GPU took since it began */
    get gpuSampled() {
      return onGpu.sampled;
    },
    /** T152: why a generation's steps stay on the CPU (as gpuWhyNot, and the model's layer of a token, or the device's
     * memory for the classifier), or null */
    get gpuTokensWhyNot() {
      return onGpu.stepsWhyNot;
    },
    /** T152: whether this model's steps were asked of the GPU (the model and the memory allow them: tests) */
    get gpuTokensPlanned() {
      return Boolean(gpuIds);
    },
    /** T152: how many steps of a generation Python hands generateMany() at once now: GPU_TOKENS where the GPU takes
     * them (it is faster, or it is timed again), 0 where the CPU takes the step (the forward pass, and the sampling in
     * Python). Not while the threads are searched: that times the CPU's tokens */
    get tokenBlock() {
      return tokenBlock();
    },
    /** T152: count steps of generate() on the GPU, or undefined where it did not take them (gpuside.ts's generateMany) */
    generateMany,
    forward(token: number, pos: number, needLogits = true): number | undefined {
      return active.forward(token, pos, needLogits);
    },
    /** Python's array goes back (Llama.release()), the helper threads end, and the GPU's worker (T135). T205: resolves
     * once the GPU's worker has let go of its buffers and its device, or after GPU_END_MS (the worker is terminated
     * then), true where it said so: the next model is read after it (an iPhone's tab went down where the GPU of the
     * one before still held up to 189 MB as the next came from the cache) */
    release() {
      return active.release();
    },
    /** the logits in this memory, for callers without Python (tests) */
    logits: logitsView,
    /** the keys and values in the cache at positions from .. from + count - 1, in float32, [layers][count][kvDim] each
     * (T229: the layers that attend)
     * (tests: T135 holds what the GPU wrote back to what the CPU computes). T210: on the GPU alone, the GPU's own, read
     * back from it (GPU_BLOCK positions a request) */
    keysAndValues(from: number, count: number) {
      return active.keysAndValues(from, count);
    },
    memoryBytes: () => memory.buffer.byteLength,
    /** T686: whether the ternary matrices multiply with the sums in int16 (matmul_t2x: pairs.ts chose it) */
    pairs,
  };
}
// (T368.4) the engine of one model, as Python and the worker call it
export type Engine = ReturnType<typeof createForward>;
