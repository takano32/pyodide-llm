// forward/memory.ts (T349): the memory a model takes: what the forward pass puts after a checkpoint (footprint, with
// the frame of a token and the states of the layers that keep one), the type of the keys and values (keysInHalf),
// whether it fits a 32-bit or a 64-bit memory, and the WebAssembly memory itself (weightsMemory).
// A module of src/runtime/forward.ts, which exports its names as before.

import { CONTROL_BYTES, BATCH, BLOCK_TABLES, SPREAD_THREADS, packingOf, spreadBytes } from "../jobs.ts";
import { GPU_BLOCK } from "./choice.ts";
import { architectureOf } from "./architectures.ts";
import { LAYER_KINDS } from "./kinds.ts";
import { kindsHad, sizesOfForm } from "./sizes.ts";
import type { Kinds } from "./kinds.ts";
import type { Arch, Dtype, Form, Rotated, Stateful } from "../contracts/form.ts";

// (T368.4, the types) a checkpoint's header: the 7 ints of the legacy format
export type Header = number[];
// A memory weightsMemory() made: a shared one says the pages it may grow to, and whether the browser gave fewer than
// were asked for (T96)
export type Memory = WebAssembly.Memory & { maximum?: number; limited?: boolean };
// what a 64-bit memory is made with (T101), which the WebAssembly types of TypeScript's lib do not know yet
type Wide = { initial: bigint; maximum?: bigint; address: "i64" };
// What sizes the forward pass besides the header (footprint(), keysInHalf()): the dtype and the form's part of it, and
// how the engine is to run (footprint() below says each)
export type Footprint = {
  dtype?: Dtype;
  arch?: Arch;
  int8?: boolean;
  relaxed?: boolean;
  halfKV?: boolean;
  shared?: boolean;
  outliers?: number;
  head_dim?: number;
  gpu?: boolean;
  direct?: boolean; hidden?: boolean;
  rotated?: Rotated | null;
  kinds?: Form["kinds"];
  weights?: number;
  local?: Local | null;
  // T331: the form's layers of wide heads, and of an FFN twice as wide (sizes.ts reads them); T330: those that read
  // another's keys and values, and keep none
  wide?: Form["wide"];
  double?: Form["double"];
  kv_shared?: Form["kv_shared"];
  // T329.2: the width of every layer's input of a table of its own (0: none)
  per_layer?: Form["per_layer"];
  moe?: Form["moe"];
  sparse_attn?: Form["sparse_attn"];
  gated_residual?: Form["gated_residual"];
  ngram_ple?: Form["ngram_ple"];
  // T454: the options' RoPE scaling, of which the engine makes a float32 file's tables too where they say one
  rope_scaling?: Record<string, unknown> | null;
} & Stateful;
// T510.1: what a model's options say of its local layers (Python's engine/layout.py's local_layers(): which they are,
// and how many of the last positions they attend)
export type Local = { layers: number[]; window: number };

/** T510.1: the positions of the ring a layer that attends the last window positions keeps its keys and values in
 * (forward/cache.ts): twice its period, the window and a prompt's block (BATCH); 0 where it would not be shorter than
 * the context (the layer then keeps every position, as one without a window) */
export const ringPositions = (window: number, seqLen: number) => (window > 0 && 2 * (window + BATCH) < seqLen ? 2 * (window + BATCH) : 0);

const PAGE = 65536;

const align = (n: number, to = 64) => Math.ceil(n / to) * to;

// T101: a 64-bit memory (Memory64) holds more than 4 GiB. Chrome and Firefox have it, shipping Safari not. Its sizes
// are BigInt; the pages of a 32-bit memory stop at 65536, those of a 64-bit one here at 262144 (16 GiB, Chrome's).
const PAGES_32 = 65536, PAGES_64 = 262144;
function createWideMemory(desc: Wide & { shared?: boolean }): WebAssembly.Memory {
  const mem: unknown = Reflect.construct(WebAssembly.Memory, [desc]);
  if (!(mem instanceof WebAssembly.Memory)) {
    throw new Error("WebAssembly.Memory did not return a Memory instance.");
  }
  return mem;
}

function isSplatFn(value: unknown): value is (at: bigint) => number {
  return typeof value === "function";
}

/** Whether this browser makes 64-bit memories. */
export function memory64() {
  try {
    createWideMemory({ initial: 1n, address: "i64" });
    return true;
  } catch {
    return false;
  }
}

// The arrays of one token's frame (see createForward), in their order, and the bytes of each. qDim: the width of q
// and of the attention's output (into xb), heads times the head size: dim, except where a head has another size (T124).
// T229, a Qwen3.5: the gate of a full-attention layer's output; of a linear-attention layer q, k and v before and
// after the convolution, z, and the delta rule's work (beta and decay of every value head, then its delta); xb holds
// what the delta rule reads (as wide as v)
// T237, a model in a rotated basis: xr, what a matrix reads of its input (the widest of them)
// scaleBytes: what a group of 32 activations takes in xs, as the packing of the weights says (jobs.ts's PACKED: 4, a
// float32 scale; ternary's 8, T231: after the scales come as many int32, minus each group's sum, kernels' interleave)
// T260, an LFM2: what a convolution layer's matrix in gives (mixed: the gates B and C and what B multiplies, 3 dim)
// (rotated: the form's rotated basis or the plan's block of one: whether there is one is all that is read. Framed: an
// array of a token's frame, its name and its bytes)
// T375.3: the frame is the arrays every model has, then what each kind of the model's layers puts in it (in the
// order of the table of the kinds: forward/kinds.ts), then a rotated basis's. A kind says its arrays and the widest
// input its matrices read where that is wider than the model's own (widest: xb and xq hold it); the engine hands in
// what the kinds say (each asked with what sizes the model, sizes.ts): the engine of the plan, footprint() below of the
// header and the form
export type Framed = [string, number];
export type KindFrame = { arrays: Framed[]; widest?: number };
const frameArrays = (dim: number, hidden: number, kvDim: number, qDim = dim, kinds: KindFrame[] = [], rotated: Rotated | number | null = null, scaleBytes = 4, moe: Form["moe"] = null, sparseAttn: Form["sparse_attn"] = null, gatedResidual: Form["gated_residual"] = null): Framed[] => {
  const read = Math.max(0, ...kinds.map(({ widest = 0 }) => widest));
  const hcDim = gatedResidual?.hyper_connections ? gatedResidual.streams * dim : 0;
  const hcRank = gatedResidual?.hyper_connections ? gatedResidual.rank : 0;
  const D = dim * 4, HD = hidden * 4, KF = kvDim * 4, QD = Math.max(dim, qDim, read) * 4, XQ = Math.max(dim, hidden, qDim, read, hcDim, hcRank);
  return [["x", D], ["xb", QD], ["xb2", D], ["q", qDim * 4], ["kNow", KF], ["vNow", KF], ["before", D], ["hb", HD],
    ["hb2", HD], ["xq", XQ], ["xs", Math.ceil(XQ / 32) * scaleBytes],
    ...kinds.flatMap(({ arrays }) => arrays),
    ...(rotated ? [["xr", XQ * 4]] satisfies Framed[] : []),
    ...(moe ? [["moeLogits", moe.experts * 4], ["moeOut", D]] satisfies Framed[] : []),
    ...(sparseAttn ? [["sparseQIndex", sparseAttn.index_heads * sparseAttn.index_dim * 4], ["sparseSelected", sparseAttn.top_blocks * 4]] satisfies Framed[] : []),
    ...(gatedResidual ? [["residualStreams", gatedResidual.streams * D], ["residualGateH", gatedResidual.rank * 4]] satisfies Framed[] : []),
    ...(gatedResidual?.hyper_connections ? [["hcNormed", hcDim * 4], ["hcDown", (gatedResidual.rank + gatedResidual.streams) * 4], ["hcGate", hcDim * 4]] satisfies Framed[] : [])];
};
const frameBytes = (arrays: Framed[]) => arrays.reduce((size, [, bytes]) => size + align(bytes), 0);

/** T622: a token's frame (frameArrays()) as footprint() counts it from the header and the form: the kinds' arrays, a
 * rotated basis's, and the scales of a group of 32 activations by the most any packing of the model's takes (the
 * dtype's, and those of the kinds its form gives rows). The engine makes its own from the plan (createForward()'s
 * frame): tests/runtime/frame-check.ts holds the two to each other, array by array */
export function frameOf(header: Header, options: Footprint = {}, kinds: Kinds = LAYER_KINDS): Framed[] {
  const { dtype = "float32", rotated = null } = options;
  const sizes = sizesOfForm(header, options, kinds), { q: qDim, kv: kvDim } = sizes.widths;
  const packing = packingOf(dtype), own = Object.values(options.kinds ?? {}).flat().map((kind) => packingOf(kind)).filter((one) => one !== null);
  const packings = packing ? [packing, ...own] : own;
  const frames = kindsHad(sizes, kinds).map(({ kind }) => kinds[kind].frame(sizes));
  return frameArrays(header[0], sizes.hidden, kvDim, qDim, frames, rotated, packings.length ? Math.max(...packings.map(({ xs }) => xs)) : undefined, options.moe ?? null, options.sparse_attn ?? null, options.gated_residual ?? null);
}
/** T115: the most bytes the forward pass puts after a checkpoint of size bytes: at the end of its whole context,
 * the KV cache grown to it in place (T130). An upper bound, a little above what createForward allocates
 * (tests/runtime/forward-check.ts holds the two together).
 * header: the 7 ints of the legacy format. dtype: the file's ("float32", "float16", "int8", "int6", "ternary"). int8: the int8
 * kernels compute on the weights (not with ?without=int8, which widens them to float32); relaxed: with relaxed SIMD
 * (an int32 correction a group, T197); halfKV: the keys and values may be float16 (an int8 model, not ?without=kv16;
 * whether they are is keysInHalf's, T160); shared: on a shared memory (T110, where there are software threads).
 * outliers is llm's OUTLIER_CHANNELS. arch and head_dim are of the form
 * (llm.FORM, which a model's options carry: the caller passes them in as they are, T144): head_dim is the
 * size of a head where it is not dim / heads (T124), 0 where it is. gpu (T135): the page asked for the prompt on the
 * GPU, whose keys and values of a block come back through a place of their own. direct (T156, T210): a model on the
 * GPU alone, whose matrices, tables and keys and values are all there. rotated (T237): the form's, a rotated basis
 * (its signs for every width, and a place in the frame for a rotated input). And the form's numbers of the layers that
 * keep a state and no keys and values, each under its kind's name (linear, T229: the linear-attention layers of a
 * Qwen3.5; convolution, T260: the convolution layers of an LFM2), which the kinds read.
 * T363.5: kinds, the form's: the rows the file stores otherwise than its dtype does (a kind's name, or one for each
 * layer of a stack). What their kernels need beside them is counted by their lines of PACKED (the tables and the
 * scratch of llama.cpp's blocks, the room their activations take). weights: of a file with kinds, how many weights of
 * its matrices are still the dtype's own (Python counts them of the rows: llm's dtype_weights(); there are no
 * rows here): what relaxed SIMD's corrections are for. Left out, every weight of the file is taken for one: an upper
 * bound, a ninth of the file too high where all the matrices are blocks.
 * T375.5: nothing here names an architecture, a dtype or a kind of layer. What the layers put in a token's frame and
 * keep besides is their kinds' (kinds: forward/kinds.ts's table, the engine's own: frame(), state(), cached), asked
 * with what sizes the model as the form says it (sizes.ts's sizesOfForm()); what the architecture's name says is its
 * line of architectures.ts; how the weights are packed is the dtype's line of jobs.ts's PACKED. */
export function footprint(header: Header, size: number, options: Footprint = {}, kinds: Kinds = LAYER_KINDS) {
  const { dtype = "float32", arch = "llama", int8 = true, relaxed = true, halfKV = false, shared = false, outliers = 8, head_dim = 0, gpu = false,
    direct = false, rotated = null } = options;
  const [dim, , layers, heads, kvHeads, signedVocab, seqLen] = header;
  const vocab = Math.abs(signedVocab), headSize = head_dim || dim / heads;
  // (the options as the form: the numbers of the layers that keep a state are in them under their kinds' names, which
  // the kinds read and this does not)
  // (T331: hidden, the widest FFN's inside: a Gemma 4's twice as wide in some layers)
  const sizes = sizesOfForm(header, options, kinds), { q: qDim, kv: kvDim } = sizes.widths, { hidden } = sizes;
  const { positions, rope, local } = architectureOf(arch), packing = packingOf(dtype);
  // (T363.5) the packings the model's rows are in: the dtype's, and those of the kinds its form gives rows
  const own = Object.values(options.kinds ?? {}).flat().map((kind) => packingOf(kind)).filter((one) => one !== null);
  // the kinds of layers this model has, and what each puts in a token's frame
  const had = kindsHad(sizes, kinds), frames = had.map(({ kind }) => kinds[kind].frame(sizes));
  // the int8 kernels take rows of whole groups of 32 (llm widens the others; a ternary file's rows are whole
  // groups of 128): the model's own widths and the widest a kind's matrices read
  // (T329.2: and the width of every layer's input, which a layer's projection of it reads)
  const perLayer = options.per_layer || 0;
  const moeWidths = options.moe ? [options.moe.expert_dim, ...(options.moe.shared_dim ? [options.moe.shared_dim] : [])] : [];
  const onInt8 = int8 && [dim, qDim, kvDim, hidden, ...frames.map(({ widest = 0 }) => widest), ...(perLayer ? [perLayer] : []), ...moeWidths].every((width) => width % 32 === 0);
  let bytes = 0;
  // what the file holds in another form, for its matrices (not the tables that are no matrix multiplied: an
  // embedding apart from the classifier, a table of positions): the corrections of relaxed SIMD where the packing's
  // relaxed kernel takes them, one int32 a group, as many as the scales (a ninth of an int8 file, a seventh of an int6
  // one; T231: none of ternary weights, whose kernels take the activations signed), and the float32 columns of the
  // outlier channels (T92); or, off the int8 kernels, every weight widened to float32
  // (T329.2: and the table of every layer's input, read a row at a time and never widened)
  const tables = (signedVocab < 0 ? vocab * dim : 0) + (positions ? seqLen * dim : 0) + vocab * layers * perLayer;
  // (T156, direct: the layers' matrices are on the GPU alone; T210: so are the embedding and the classifier, and none
  // of their corrections or outlier columns is here)
  // (the weights of a packed file: its bytes, by the weights a byte holds: a group's values and its scale)
  if (packing && !direct) {
    const weights = options.weights ?? size * (packing.group / (packing.rowBytes(packing.group) + packing.scale)) - tables;
    // (T363.5: no outlier channels of a classifier in a kind of the form's that no weight is read of alone: plan.py)
    const classifier = options.kinds?.[signedVocab < 0 ? "wcls" : "token_embedding_table"];
    const columns = classifier === undefined || (typeof classifier === "string" && Boolean(packingOf(classifier)?.value)) ? Math.min(outliers, dim) * (vocab + 1) * 4 : 0;
    const float16InKinds = Object.values(options.kinds ?? {}).some((k) => (Array.isArray(k) ? k.includes("float16") : k === "float16"));
    bytes += onInt8 ? (relaxed && packing.sums ? (weights / packing.group) * 4 : 0) + columns + (float16InKinds ? size * 2 : 0) : weights * 4;
  } else if (dtype === "float16") bytes += (size - 2 * vocab * layers * perLayer) * 2;  // (no packing: the whole file widened to float32, T329.2: but a table read a row at a time)
  // what a packed file leaves out: the positions widened, and the RoPE tables Python computes (two of seqLen ×
  // headSize / 2 float32; a model without RoPE has them too, of zeros, at any dtype; T130's review)
  if (packing && positions) bytes += seqLen * dim * 4;
  // (T331: of the widest heads: a Gemma 4's tables are its full-attention layers', whose heads are the wide ones)
  // (T454: and a float32 file's where the options say a scaling, {} too: Python's engine/tensors.py's rope_tables()
  // makes them over the file's, which are then read by nobody; a float16 file's are in what it widens)
  const scaled = dtype === "float32" && options.rope_scaling !== undefined && options.rope_scaling !== null;
  if (packing || !rope || scaled) bytes += seqLen * Math.max(headSize, options.wide?.head_dim ?? 0) * 4;
  // T261: and the two tables of a model's local layers, which no file has (T510: not where the options say there are
  // none (null); but a form alone, which is all a conversion's sink.open() has, says nothing of local layers, and the
  // tables are counted then, as the keys and values of every layer of every position are (a Gemma 2's, whose window
  // is the whole context, has no ring to make up for them))
  if (local && options.local !== null && options.local?.layers.length !== 0) bytes += seqLen * headSize * 4;
  // the frames of BATCH tokens and what the kinds keep of a token apart from its frame (the scores of its
  // attention), the logits; the keys and values of a block from the GPU (in float16) and its rows
  const apart = frames.flatMap(({ apart = [] }) => apart).reduce((sum, [, each]) => sum + align(each), 0);
  const inFrame = frameOf(header, options, kinds);
  bytes += BATCH * (frameBytes(inFrame) + apart) + vocab * 4;
  // T329.2: the inputs of every layer of BATCH tokens and what a token's row of their table is read into
  if (perLayer) bytes += perLayerBytes(layers, perLayer, packing ? dtype : dtype === "float16" ? "f16" : "f32", packing?.group ?? 0).slice(0, 2).reduce((sum, each) => sum + align(each), 0);
  // T363.5: the tables of the kernels of llama.cpp's blocks, the bytes the engine asks its relaxed SIMD with, and the
  // scratch a thread spreads a row into (as wide as the widest input: an upper bound, taken where the engine's relaxed
  // SIMD multiplies signed bytes)
  if (own.some(({ tabled }) => tabled !== undefined) && onInt8) {
    bytes += align(BLOCK_TABLES) + (relaxed ? 64 + SPREAD_THREADS * spreadBytes((inFrame.find(([name]) => name === "xq")?.[1] ?? 0)) : 0);
  }
  // T237: the signs of a rotated basis, a float32 for every value of every width
  if (rotated) bytes += sizes.widths.rotated.reduce((sum, width) => sum + align(width * 4), 0);
  // (T545: the attending layers' keys and values of a block, and the state that goes up and comes back with them where
  // the GPU's worker has a kind's layers that keep one: an LFM2's convolution layers' rows, T271.2 a Qwen3.5's linear-
  // attention layers' states and rows)
  if (gpu) {
    bytes += 2 * had.filter(({ kind }) => kinds[kind].cached).reduce((sum, { count }) => sum + count, 0) * GPU_BLOCK * kvDim * 2 + GPU_BLOCK * dim * 4 +
      had.reduce((sum, { kind, count }) => sum + (kinds[kind].staged?.(sizes, count) ?? 0), 0) +
      // (T334.1: and a Gemma 4's inputs of every layer of a block)
      (perLayer ? GPU_BLOCK * layers * perLayer * 4 : 0);
  }
  // what the kinds' layers keep besides, whatever the context (T229: a linear-attention layer's state; T260: a
  // convolution layer's rows), each as the engine takes it of the memory
  bytes += had.flatMap(({ kind, count }) => kinds[kind].state?.(sizes, count) ?? []).reduce((sum, each) => sum + align(each), 0);
  // the layers that keep keys and values (all of them where none keeps a state in their place), each where its kind
  // says it does (T641.6: the kind's cached(), of the form: the width of its own heads' keys and values, T331, and none
  // where it reads another's, T330), the whole context or (T510.1) the ring of its window's positions, taken whole at once
  // (the positions of every width there is: one, kvDim, but where some layers' heads are wider; summed by the width, so
  // that a width that is no whole number, of a header whose heads do not divide dim, comes out as it did to the bit)
  const widths = new Map<number, number>();
  for (const { kind } of had) {
    const { widths: own = [], windows = [] } = kinds[kind].cached?.(sizes, options, sizes.kinds.flatMap((its, l) => (its === kind ? [l] : []))) ?? {};
    own.forEach((width, place) => width && widths.set(width, (widths.get(width) ?? 0) + (ringPositions(windows[place], seqLen) || seqLen)));
  }
  // the KV cache, doubled in place up to the whole context (T130: createForward's grow() moves the blocks up into the
  // room it adds; before, the smaller blocks were still there next to the larger ones at each step, 1.5 times the
  // context at the last), and a megabyte for the alignment of every array (T210, direct: the keys and values are the
  // GPU's alone)
  // T318: all-position final hidden states buffer (seqLen x dim float32)
  if (options.hidden) bytes += seqLen * dim * 4;
  const others = Math.ceil(bytes) + 2 ** 20, keys = direct ? 0 : [...widths].reduce((sum, [width, count]) => sum + count * 2 * width, 0);
  // The type of the keys and values: float16 on a shared memory where every head has keys of its own (T110: several
  // threads wait on the memory, and read half of it). T160: a grouped-query model's are widened for every head of
  // their group, g = heads / kvHeads times, which float16 saves nothing of (Qwen2.5 0.5B, g = 7: float32 1.42 to 1.44
  // times as fast on one thread at position 2000, 1.15 to 1.26 on four, CI's x86-64 and arm64; TASKS.md's T160), and
  // one thread waits on the arithmetic of the widening (T110): float32 there. But float16 on a shared memory wherever
  // float32 would not fit a 32-bit one (the owner, 2026-09-27: Llama 3.2 3B and the 7B models, on a 64-bit memory,
  // keep their memory), and T130, on a memory that is not shared (a page not cross-origin isolated, or a shared one
  // refused) only where float16 keeps on a 32-bit memory a model that float32 would take past 4 GiB (Llama 3.2 3B's
  // int8 on Safari, without relaxed SIMD: 3.82 GiB, 4.26 in float32). A model past 4 GiB either way keeps float32
  // there (the owner, 2026-09-28: one thread's long contexts stay fast), unless float32 would not fit even a 64-bit
  // memory (16 GiB) where float16 does: the plain memory that a refused shared one leaves must hold what the worker sized
  // the shared one for, which pastWide() was asked with (T130's review: Pythia 12B's int8 of ?hf= is 15.2 GiB with
  // float16 keys and values and 16.6 with float32). keysInHalf tells which.
  const past = needsWide(size, others + 4 * keys);
  // (and only where the int8 kernels run on packed weights, as the engine's half_kv says: a file whose rows are not
  // whole groups of 32 is widened to float32 and keeps float32 keys and values, T130's review; T375.5: and a float
  // model's are float32, which the caller had to know before)
  const half = halfKV && Boolean(packing) && onInt8 &&
    (shared ? kvHeads >= heads || past : past && (!needsWide(size, others + 2 * keys) || pastWide(size, others + 4 * keys)));
  return others + keys * (half ? 2 : 4);
}
/** T363.5: whether a form's kinds (the options of a model) have rows of llama.cpp's blocks: such a model runs on the
 * kernels of those, which the worker fetches for it (and for no other) */
export const takesBlocks = (kinds: Form["kinds"] | undefined) => Object.values(kinds ?? {}).flat().some((kind) => packingOf(kind)?.tabled !== undefined);

/** T160: whether the keys and values of a model that may keep them in float16 (footprint's halfKV) do, as footprint
 * counts them. The worker hands this to createForward: what it sized the memory for. */
export const keysInHalf = (header: Header, size: number, options: Footprint = {}) =>
  Boolean(options.halfKV) && footprint(header, size, options) < footprint(header, size, { ...options, halfKV: false });

/** Whether a checkpoint of size bytes and the forward pass after it (footprint) pass the 4 GiB of a 32-bit memory.
 * A model that fits stays there: a 64-bit memory runs the kernels about a tenth slower (T101, measured). */
export const needsWide = (size: number, after: number) =>
  !Number.isFinite(size) || !Number.isFinite(after) || size < 0 || after < 0 || CONTROL_BYTES + size + after > PAGES_32 * PAGE;
/** T129 (7): whether they pass even a 64-bit memory (16 GiB here, Chrome's): no memory holds such a model. */
export const pastWide = (size: number, after: number) =>
  !Number.isFinite(size) || !Number.isFinite(after) || size < 0 || after < 0 || CONTROL_BYTES + size + after > PAGES_64 * PAGE;
/** T281: the longest context of a checkpoint of size bytes, of its header's (seq_len) down to floor and no further, at
 * which it and its forward pass (footprint(), with options) fit the most memory a page has: a 64-bit memory's where the
 * browser has one (wide: pastWide()), else a 32-bit one's (needsWide()). floor where even that does not fit (the
 * worker then refuses the model in the words it always did). A file that is laid out by its context stays at its
 * header's: a float one (no PACKED line: its RoPE tables), one of an architecture with a learned table of positions. */
export function longestFitting(header: Header, size: number, options: Footprint, wide: boolean, floor: number) {
  const own = header[6];
  if (own <= floor || !packingOf(options.dtype ?? "float32") || architectureOf(options.arch ?? "llama").positions) return own;
  const past = wide ? pastWide : needsWide;
  const fits = (context: number) => !past(size, footprint([...header.slice(0, 6), context], size, options));
  if (fits(own)) return own;
  // (low fits or is floor, high does not fit)
  let low = floor, high = own;
  while (high - low > 1) {
    const middle = Math.floor((low + high) / 2);
    if (fits(middle)) low = middle;
    else high = middle;
  }
  return low;
}
/** T133: the dtype of a model converted with none asked for, from its int8 size and what the forward pass puts after
 * it (footprint, as int8): int8 where that fits a 32-bit memory, or where the browser has a 64-bit one (wide: Chrome
 * and Firefox; about a tenth slower, against six bits' half the speed and +1.4 to 1.7% of perplexity, T98); else six
 * bits (7/9 of int8's memory: Safari). */
export const automaticDtype = (int8: number, after: number, wide: boolean) => (wide || !needsWide(int8, after) ? "int8" : "int6");
export type MemoryGrowFallbackPlan = {
  readonly currentThreads: number;
  readonly nextThreads: number;
  readonly canReduceThreads: boolean;
  readonly currentMiB: number;
  readonly requestedMiB: number;
  readonly exceedsMaximum: boolean;
  readonly notice: string;
};

/** T1103: Compute safe thread-count reduction and diagnostic message when WebAssembly.Memory.grow fails with OOM. */
export function planMemoryGrowFallback(input: {
  currentThreads: number;
  currentPages: number;
  requestedPages: number;
  maxPages?: number;
  wide?: boolean;
}): MemoryGrowFallbackPlan {
  const curThreads = Math.max(1, Math.floor(input.currentThreads));
  const nextThreads = curThreads > 1 ? Math.max(1, Math.floor(curThreads / 2)) : 1;
  const canReduceThreads = curThreads > 1;
  const currentMiB = Math.round(((input.currentPages * PAGE) / (1024 * 1024)) * 10) / 10;
  const requestedMiB = Math.round(((input.requestedPages * PAGE) / (1024 * 1024)) * 10) / 10;
  const exceedsMaximum = input.maxPages !== undefined && input.currentPages + input.requestedPages > input.maxPages;
  const mode = input.wide ? "wasm64" : "wasm32";
  const action = canReduceThreads
    ? `reducing helper threads ${curThreads} -> ${nextThreads}`
    : "running single-threaded; close other tabs or choose a smaller model/context";
  const notice = `WebAssembly memory.grow (${mode}) failed at ${currentMiB} MiB (+${requestedMiB} MiB requested): ${action}.`;
  return {
    currentThreads: curThreads,
    nextThreads,
    canReduceThreads,
    currentMiB,
    requestedMiB,
    exceedsMaximum,
    notice,
  };
}

/** memory.grow(pages), in the number type of the memory (wide: 64-bit), with structured OOM diagnostics (T1103). */
export function growMemory(
  memory: WebAssembly.Memory,
  pages: number,
  wide: boolean,
  onOom?: (info: { currentPages: number; requestedPages: number; wide: boolean; cause: unknown }) => void,
) {
  if (!Number.isInteger(pages) || pages < 0) throw new Error(`growMemory: invalid pages (${pages})`);
  const currentPages = Math.floor(memory.buffer.byteLength / PAGE);
  try {
    if (wide) Reflect.apply(memory.grow, memory, [BigInt(pages)]);
    else memory.grow(pages);
  } catch (cause) {
    onOom?.({ currentPages, requestedPages: pages, wide, cause });
    const currentMiB = ((currentPages * PAGE) / (1024 * 1024)).toFixed(1);
    const requestedMiB = ((pages * PAGE) / (1024 * 1024)).toFixed(1);
    const reason = cause instanceof Error ? cause.message : String(cause);
    const err = new Error(
      `WebAssembly.Memory.grow (${wide ? "wasm64" : "wasm32"}) failed at ${currentMiB} MiB (+${requestedMiB} MiB): ${reason}`,
      { cause },
    );
    err.name = "RangeError";
    throw err;
  }
}

// T327: V8 14.2 and earlier (Chrome <= 142) on arm64 Liftoff miscompiled v128.load32_splat above 4 GiB by truncating
// the address to 32 bits. Run a 76-byte wasm canary once on a freshly allocated >4 GiB memory before loading weights;
// shared memories require the shared+maximum import flags (7, min=1, max=PAGES_64=262144).
const SPLAT_CANARY_PLAIN = Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 126, 1, 125, 2, 15, 1, 3, 101, 110, 118, 6, 109, 101, 109, 111, 114, 121, 2, 4, 1,
  3, 2, 1, 0, 7, 9, 1, 5, 115, 112, 108, 97, 116, 0, 0, 10, 13, 1, 11, 0, 32, 0, 253, 9, 2, 0, 253, 31, 0, 11]);
const SPLAT_CANARY_SHARED = Uint8Array.from([0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 126, 1, 125, 2, 18, 1, 3, 101, 110, 118, 6, 109, 101, 109, 111, 114, 121, 2, 7, 1, 128, 128, 16,
  3, 2, 1, 0, 7, 9, 1, 5, 115, 112, 108, 97, 116, 0, 0, 10, 13, 1, 11, 0, 32, 0, 253, 9, 2, 0, 253, 31, 0, 11]);
const HIGH_SPLAT_AT = 2 ** 32 + 4096;
export function checkHighSplats(memory: WebAssembly.Memory, shared: boolean, probe?: (at: bigint) => number) {
  if (memory.buffer.byteLength < HIGH_SPLAT_AT + 4) return;
  const F = new Float32Array(memory.buffer);
  const hi = HIGH_SPLAT_AT / 4, lo = (HIGH_SPLAT_AT - 2 ** 32) / 4;
  const savedHi = F[hi], savedLo = F[lo];
  try {
    F[hi] = 1.5;
    F[lo] = 2.5;
    const splat = probe ?? new WebAssembly.Instance(new WebAssembly.Module(shared ? SPLAT_CANARY_SHARED : SPLAT_CANARY_PLAIN), { env: { memory } }).exports.splat;
    if (!isSplatFn(splat)) {
      throw new Error("High-splat canary missing exported splat function.");
    }
    if (splat(BigInt(HIGH_SPLAT_AT)) !== 1.5) {
      throw new Error("This browser reads memory above 4 GB wrongly: update it.");
    }
  } finally {
    F[hi] = savedHi;
    F[lo] = savedLo;
  }
}

/** A memory with room for a checkpoint of size bytes at base; the forward pass allocates after it. shared (stage 2):
 * a SharedArrayBuffer for the helper threads, only where the page is cross-origin isolated; its first 8 KiB are the
 * control area of the helpers. A shared memory needs a maximum: as much as the browser grants, less if it refuses.
 * maximum (pages): what to ask for first; else what this model needs (after: what the forward pass puts after the
 * checkpoint, footprint(); three times the file where it is not said) and a gigabyte more. The worker keeps the
 * memory for the models that fit under that maximum (T96): a browser reserves address space for each WebAssembly
 * memory whatever its maximum, and Chromium refused the third one of a page. spare (bytes): what is asked for besides
 * the model, the gigabyte for the next one unless it is said (T242: no model follows in /benchmark/'s worker). */
export function weightsMemory(size: number, { shared = false, maximum, wide = false, after = 3 * size, spare = 2 ** 30 }:
  { shared?: boolean; maximum?: number; wide?: boolean; after?: number; spare?: number } = {}): { memory: Memory; base: number } {
  if (!Number.isFinite(size) || size < 0) throw new Error(`weightsMemory: invalid checkpoint size (${size})`);
  if (!Number.isFinite(after) || after < 0) throw new Error(`weightsMemory: invalid forward footprint (${after})`);
  if (!Number.isFinite(spare) || spare < 0) throw new Error(`weightsMemory: invalid spare bytes (${spare})`);
  const base = shared ? CONTROL_BYTES : 64;
  const initial = Math.ceil((base + size) / PAGE) + 1;
  // a 64-bit memory (T101) says its sizes in BigInt
  const makeMemory = (pages?: number, isShared = false): WebAssembly.Memory => {
    if (!wide) return new WebAssembly.Memory({ initial, ...(pages ? { maximum: pages } : {}), ...(isShared ? { shared: true } : {}) });
    return createWideMemory({ initial: BigInt(initial), ...(pages ? { maximum: BigInt(pages) } : {}), ...(isShared ? { shared: true } : {}), address: "i64" });
  };
  if (!shared) {
    const memory = makeMemory();
    if (wide) checkHighSplats(memory, false);
    return { memory, base };
  }
  // what the model needs, and a gigabyte for the next one to fit as well (T96); less if the browser refuses, never more
  // (T242's review: where no gigabyte is asked for, the model alone may be under both of the others, and a browser that
  // refused it would be asked for a gigabyte: the reservation a Windows WebKit's page went down in)
  const most = maximum ?? Math.min(wide ? PAGES_64 : PAGES_32, Math.ceil((base + size + after + spare) / PAGE));
  for (const pages of [most, ...[initial + 16384, initial + 4096].filter((fewer) => fewer < most)]) {
    let memory: Memory;
    try {
      memory = makeMemory(Math.max(pages, initial), true);
    } catch {
      // too much address space for this browser: ask for less
      continue;
    }
    memory.maximum = Math.max(pages, initial);  // the worker keeps the memory as long as the next model fits (T96)
    memory.limited = pages < most;  // the browser gave less than was asked for: a new memory would not get more
    if (wide) checkHighSplats(memory, true);
    return { memory, base };
  }
  throw new Error("This browser gives no shared WebAssembly memory for this model.");
}

/** The arrays this takes besides the frames, in the order it takes them (T329.2: of perlayer.ts, as it takes them; footprint() counts them by the same): the
 * inputs of BATCH tokens (every layer's width wide), and what a token's row is read into: its values, then its scales
 * (kind: how the table is stored, as a plan says it: "f32", "f16", or a packing's name; group: the values of a scale) */
function perLayerBytes(layers: number, width: number, kind: string, group: number) {
  const values = layers * width, packing = packingOf(kind);
  const row = packing ? [packing.rowBytes(values), (values / group) * packing.scale] : [values * (kind === "f16" ? 2 : 4), 0];
  return [BATCH * values * 4, align(row[0]) + row[1], row[0]];
}

// (T349) what forward.ts and the other modules read besides, which was not exported where it was one file
// half to float, exactly (the same as NumPy's astype(float32))
function halfToFloat(h: number) {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

export { PAGE, align, frameArrays, frameBytes, halfToFloat, perLayerBytes };

/** T840.2: resident Wasm RAM bytes when inactive MoE experts stay on OPFS and active experts use an LRU cache. */
export function moeOffloadResidentBytes(totalBytes: number, expertBytes: number, cacheBudgetBytes: number): number {
  const clampedExpert = Math.max(0, Math.min(expertBytes, totalBytes));
  return Math.max(0, totalBytes - clampedExpert) + Math.max(0, cacheBudgetBytes);
}

/**
 * T909.2.3: Low-memory device & long-context automatic Q8_0 KV cache enablement policy.
 * Grounded in iPhone Safari constraints (maxBufferSize 683 MiB, 2-3 GB tab limit) where
 * Q8_0 KV (34 B / 32 elems = 1.0625 B/elem) cuts KV memory by 46.875% vs FP16 (2 B/elem).
 */
export type KvCacheMode = "fp32" | "fp16" | "q8_0";

export type KvQ8Thresholds = {
  /** WebGPU maxBufferSize below this (1024 MiB) triggers low-memory Q8_0 KV preference. */
  readonly lowMaxBufferBytes: number;
  /** navigator.deviceMemory (GiB) at or below this triggers low-memory Q8_0 KV preference. */
  readonly lowDeviceMemoryGiB: number;
  /** Context length at or above this triggers long-context Q8_0 KV preference. */
  readonly longContextSeqLen: number;
  /** Projected FP16 KV cache bytes at or above this (128 MiB) triggers Q8_0 KV preference. */
  readonly highFp16KvBytes: number;
};

export const KV_Q8_THRESHOLDS: KvQ8Thresholds = {
  lowMaxBufferBytes: 1024 * 1024 * 1024,
  lowDeviceMemoryGiB: 4,
  longContextSeqLen: 4096,
  highFp16KvBytes: 128 * 1024 * 1024,
};

export type KvQ8PolicyInput = {
  nLayers: number;
  nKvHeads: number;
  headSize: number;
  seqLen: number;
  maxBufferSize?: number | null;
  deviceMemoryGiB?: number | null;
  forceKvMode?: KvCacheMode;
  thresholds?: Partial<KvQ8Thresholds>;
};

export type KvQ8Decision = {
  useQ8: boolean;
  mode: KvCacheMode;
  reason: string;
  fp16Bytes: number;
  q8Bytes: number;
  savedBytes: number;
};

/** Exact K+V bytes for a model configuration under FP32, FP16, or block-32 Q8_0. */
export function kvBytesForMode(
  nLayers: number,
  nKvHeads: number,
  headSize: number,
  seqLen: number,
  mode: KvCacheMode,
): number {
  for (const [name, v] of [["nLayers", nLayers], ["nKvHeads", nKvHeads], ["headSize", headSize], ["seqLen", seqLen]] as const) {
    if (!Number.isFinite(v) || v < 0) throw new Error(`kvBytesForMode: invalid ${name} (${v})`);
  }
  const perVec = mode === "fp32" ? headSize * 4 : mode === "fp16" ? headSize * 2 : Math.ceil(headSize / 32) * 34;
  return 2 * nLayers * nKvHeads * seqLen * perVec;
}

export type HybridKvMemorySpec = {
  layerKinds: readonly string[];
  nKvHeads: number;
  headSize: number;
  seqLen: number;
  mode: KvCacheMode;
  layerWindows?: readonly number[];
  recurrentStateBytes?: number;
};

export type HybridKvMemoryBreakdown = {
  totalLayers: number;
  attendingLayers: number;
  constantMemoryLayers: number;
  kvBytes: number;
  kvBytesPerToken: number;
  recurrentStateBytes: number;
  totalBytes: number;
};

/** Exact KV cache + O(1) recurrent state bytes for hybrid Attention + RNN/SSM/Conv models (T1190). */
export function hybridKvMemoryBytes(spec: HybridKvMemorySpec): HybridKvMemoryBreakdown {
  const recurrentStateBytes = spec.recurrentStateBytes ?? 0;
  for (const [name, v] of [
    ["nKvHeads", spec.nKvHeads],
    ["headSize", spec.headSize],
    ["seqLen", spec.seqLen],
    ["recurrentStateBytes", recurrentStateBytes],
  ] as const) {
    if (!Number.isFinite(v) || v < 0) throw new Error(`hybridKvMemoryBytes: invalid ${name} (${v})`);
  }
  if (spec.layerWindows && spec.layerWindows.length !== spec.layerKinds.length) {
    throw new Error("hybridKvMemoryBytes: layerWindows length must match layerKinds");
  }
  const perVec =
    spec.mode === "fp32"
      ? spec.headSize * 4
      : spec.mode === "fp16"
        ? spec.headSize * 2
        : spec.headSize > 0
          ? Math.ceil(spec.headSize / 32) * 34
          : 0;
  const bytesPerLayerToken = 2 * spec.nKvHeads * perVec;
  let attendingLayers = 0;
  let constantMemoryLayers = 0;
  let kvBytes = 0;
  let unboundedAttendingLayers = 0;

  for (let i = 0; i < spec.layerKinds.length; i++) {
    if (spec.layerKinds[i] === "attention") {
      attendingLayers++;
      const win = spec.layerWindows ? spec.layerWindows[i] : 0;
      if (!Number.isFinite(win) || win < 0) {
        throw new Error(`hybridKvMemoryBytes: invalid window (${win}) at layer ${i}`);
      }
      const effectiveLen = win > 0 ? Math.min(spec.seqLen, win) : spec.seqLen;
      if (win === 0) unboundedAttendingLayers++;
      kvBytes += bytesPerLayerToken * effectiveLen;
    } else {
      constantMemoryLayers++;
    }
  }

  return {
    totalLayers: spec.layerKinds.length,
    attendingLayers,
    constantMemoryLayers,
    kvBytes,
    kvBytesPerToken: unboundedAttendingLayers * bytesPerLayerToken,
    recurrentStateBytes,
    totalBytes: kvBytes + recurrentStateBytes,
  };
}

/** Decide whether to automatically enable Q8_0 KV cache for low-memory devices or long contexts. */
export function shouldUseKvQ8_0(opts: KvQ8PolicyInput): KvQ8Decision {
  const fp16Bytes = kvBytesForMode(opts.nLayers, opts.nKvHeads, opts.headSize, opts.seqLen, "fp16");
  const q8Bytes = kvBytesForMode(opts.nLayers, opts.nKvHeads, opts.headSize, opts.seqLen, "q8_0");
  const savedBytes = Math.max(0, fp16Bytes - q8Bytes);

  if (opts.forceKvMode === "q8_0") {
    return { useQ8: true, mode: "q8_0", reason: "forced-q8_0", fp16Bytes, q8Bytes, savedBytes };
  }
  if (opts.forceKvMode === "fp16" || opts.forceKvMode === "fp32") {
    return { useQ8: false, mode: opts.forceKvMode, reason: `forced-${opts.forceKvMode}`, fp16Bytes, q8Bytes, savedBytes };
  }

  const lowMaxBufferBytes = opts.thresholds?.lowMaxBufferBytes ?? KV_Q8_THRESHOLDS.lowMaxBufferBytes;
  const lowDeviceMemoryGiB = opts.thresholds?.lowDeviceMemoryGiB ?? KV_Q8_THRESHOLDS.lowDeviceMemoryGiB;
  const longContextSeqLen = opts.thresholds?.longContextSeqLen ?? KV_Q8_THRESHOLDS.longContextSeqLen;
  const highFp16KvBytes = opts.thresholds?.highFp16KvBytes ?? KV_Q8_THRESHOLDS.highFp16KvBytes;

  if (opts.headSize < 32 || opts.headSize % 32 !== 0) {
    return { useQ8: false, mode: "fp16", reason: `head-size-not-block32 (${opts.headSize})`, fp16Bytes, q8Bytes, savedBytes };
  }
  if (typeof opts.maxBufferSize === "number" && Number.isFinite(opts.maxBufferSize) && opts.maxBufferSize > 0 && opts.maxBufferSize < lowMaxBufferBytes) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `low-max-buffer (${Math.round(opts.maxBufferSize / (1024 * 1024))} MiB < ${Math.round(lowMaxBufferBytes / (1024 * 1024))} MiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (typeof opts.deviceMemoryGiB === "number" && Number.isFinite(opts.deviceMemoryGiB) && opts.deviceMemoryGiB > 0 && opts.deviceMemoryGiB <= lowDeviceMemoryGiB) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `low-device-memory (${opts.deviceMemoryGiB} GiB <= ${lowDeviceMemoryGiB} GiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (opts.seqLen >= longContextSeqLen) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `long-context (${opts.seqLen} >= ${longContextSeqLen})`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  if (fp16Bytes >= highFp16KvBytes) {
    return {
      useQ8: true,
      mode: "q8_0",
      reason: `high-kv-footprint (${Math.round(fp16Bytes / (1024 * 1024))} MiB >= ${Math.round(highFp16KvBytes / (1024 * 1024))} MiB)`,
      fp16Bytes,
      q8Bytes,
      savedBytes,
    };
  }
  return { useQ8: false, mode: "fp16", reason: "within-fp16-budget", fp16Bytes, q8Bytes, savedBytes };
}

/** T1325: Deterministic memory allocation plan for a checkpoint + forward-pass footprint. */
export type AllocationPlan = {
  baseBytes: number;
  checkpointBytes: number;
  afterBytes: number;
  totalBytes: number;
  pages: number;
  needsWide: boolean;
  pastWide: boolean;
};

/** T1325: Compute a validated memory allocation plan for a model checkpoint and forward pass. */
export function planAllocation(header: Header, size: number, options: Footprint = {}): AllocationPlan {
  if (!Number.isFinite(size) || size < 0) throw new Error(`planAllocation: invalid checkpoint size (${size})`);
  const baseBytes = options.shared ? CONTROL_BYTES : 64;
  const afterBytes = footprint(header, size, options);
  const totalBytes = baseBytes + size + afterBytes;
  return {
    baseBytes,
    checkpointBytes: size,
    afterBytes,
    totalBytes,
    pages: Math.ceil(totalBytes / PAGE) + 1,
    needsWide: needsWide(size, afterBytes),
    pastWide: pastWide(size, afterBytes),
  };
}

/** T1325: Resource kind tracked during model-switch allocation/release leak checks. */
export type MemoryResourceKind = "wasm" | "sab" | "gpu";

export type ResourceLeakSnapshot = {
  liveCount: number;
  liveBytes: number;
  peakBytes: number;
  peakLiveCount: number;
  releasedBeforeReallocViolations: number;
  byKind: Record<MemoryResourceKind, number>;
};

/**
 * T1325: Deterministic allocation & release sequence tracker for verifying zero resource leaks
 * and bounded peak memory across repeated model switches (e.g. 10 consecutive switches).
 */
export function createMemoryLeakTracker() {
  const live = new Map<string, { kind: MemoryResourceKind; bytes: number }>();
  let liveBytes = 0;
  let peakBytes = 0;
  let peakLiveCount = 0;
  let releasedBeforeReallocViolations = 0;

  return {
    allocate(id: string, kind: MemoryResourceKind, bytes: number) {
      if (!Number.isFinite(bytes) || bytes < 0) throw new Error(`allocate: invalid bytes (${bytes})`);
      if (live.has(id)) releasedBeforeReallocViolations += 1;
      live.set(id, { kind, bytes });
      liveBytes = 0;
      for (const entry of live.values()) liveBytes += entry.bytes;
      if (liveBytes > peakBytes) peakBytes = liveBytes;
      if (live.size > peakLiveCount) peakLiveCount = live.size;
    },
    release(id: string): boolean {
      const existing = live.get(id);
      if (!existing) return false;
      live.delete(id);
      liveBytes -= existing.bytes;
      return true;
    },
    snapshot(): ResourceLeakSnapshot {
      const byKind: Record<MemoryResourceKind, number> = { wasm: 0, sab: 0, gpu: 0 };
      for (const entry of live.values()) byKind[entry.kind] += 1;
      return {
        liveCount: live.size,
        liveBytes,
        peakBytes,
        peakLiveCount,
        releasedBeforeReallocViolations,
        byKind,
      };
    },
  };
}

/** T1782: Common 32-bit WASM heap ceilings (2 GiB mobile/restricted tabs, 4 GiB spec max) and safety headroom. */
export const WASM32_HEAP_LIMIT_2G = 2 * 1024 * 1024 * 1024;
export const WASM32_HEAP_LIMIT_4G = PAGES_32 * PAGE;
export const WASM32_SAFETY_HEADROOM = 128 * 1024 * 1024;

export type Wasm32FitStatus = "ok" | "near_limit" | "exceeds_limit";

export type Wasm32FitOptions = {
  limitBytes?: number;
  headroomBytes?: number;
  hasMemory64?: boolean;
  shared?: boolean;
};

export type Wasm32FitResult = {
  status: Wasm32FitStatus;
  fits: boolean;
  requiredBytes: number;
  limitBytes: number;
  remainingBytes: number;
  headroomBytes: number;
  message: string | null;
};

/**
 * T1782: Pre-flight 32-bit WASM heap accommodation check near 2 GiB / 4 GiB ceilings.
 * Returns a deterministic fit verdict and safe user-facing message before allocation to avoid sudden tab OOM crashes.
 */
export function checkWasm32HeapFit(size: number, after: number, opts: Wasm32FitOptions = {}): Wasm32FitResult {
  if (!Number.isFinite(size) || size < 0) throw new Error(`checkWasm32HeapFit: invalid checkpoint size (${size})`);
  if (!Number.isFinite(after) || after < 0) throw new Error(`checkWasm32HeapFit: invalid forward footprint (${after})`);
  const limitBytes = opts.limitBytes ?? WASM32_HEAP_LIMIT_4G;
  const headroomBytes = opts.headroomBytes ?? WASM32_SAFETY_HEADROOM;
  if (!Number.isFinite(limitBytes) || limitBytes <= 0) throw new Error(`checkWasm32HeapFit: invalid limitBytes (${limitBytes})`);
  if (!Number.isFinite(headroomBytes) || headroomBytes < 0) throw new Error(`checkWasm32HeapFit: invalid headroomBytes (${headroomBytes})`);
  const baseBytes = opts.shared ? CONTROL_BYTES : 64;
  const requiredBytes = baseBytes + size + after;
  const remainingBytes = limitBytes - requiredBytes;
  const gib = (bytes: number) => (bytes / (1024 ** 3)).toFixed(2);
  const mib = (bytes: number) => Math.max(0, Math.round(bytes / (1024 ** 2)));

  if (requiredBytes > limitBytes) {
    const hint = opts.hasMemory64
      ? "Use a 64-bit WebAssembly memory or choose a smaller / more quantized model."
      : "Choose a smaller or more quantized model (such as int6/Q4_K), or switch to a browser with 64-bit WebAssembly memory (Chrome or Firefox).";
    return {
      status: "exceeds_limit",
      fits: false,
      requiredBytes,
      limitBytes,
      remainingBytes,
      headroomBytes,
      message: `This model needs ${gib(requiredBytes)} GiB, which exceeds the ${gib(limitBytes)} GiB 32-bit WebAssembly heap limit. ${hint}`,
    };
  }
  if (remainingBytes < headroomBytes) {
    return {
      status: "near_limit",
      fits: true,
      requiredBytes,
      limitBytes,
      remainingBytes,
      headroomBytes,
      message: `memory: ${gib(requiredBytes)} GiB is within ${mib(remainingBytes)} MiB of the ${gib(limitBytes)} GiB 32-bit WebAssembly heap limit (recommended safety margin: ${mib(headroomBytes)} MiB); tab instability or OOM may occur.`,
    };
  }
  return {
    status: "ok",
    fits: true,
    requiredBytes,
    limitBytes,
    remainingBytes,
    headroomBytes,
    message: null,
  };
}

/** T1783: 64-bit WASM (memory64) OS physical RAM pressure thresholds and safety warnings. */
export const WASM64_HEAP_LIMIT = PAGES_64 * PAGE;
export const WASM64_RAM_WARN_RATIO = 0.65;
export const WASM64_RAM_CRITICAL_RATIO = 0.85;
export const WASM64_MIN_OS_RESERVE = 1536 * 1024 * 1024;

export type Wasm64PressureLevel = "safe" | "warn" | "critical" | "exceeds_limit";

export type Wasm64PressureOptions = {
  deviceMemoryGiB?: number | null;
  shared?: boolean;
  warnRatio?: number;
  criticalRatio?: number;
  minOsReserveBytes?: number;
};

export type Wasm64PressureResult = {
  level: Wasm64PressureLevel;
  requiredBytes: number;
  deviceMemoryBytes: number | null;
  ratio: number | null;
  headroomBytes: number | null;
  message: string | null;
};

/**
 * T1783: Evaluate OS physical memory pressure when loading a model on 64-bit WASM (memory64).
 * Prevents accidental OOM/swap thrashing when running >4 GiB models on low-RAM devices.
 */
export function checkWasm64MemoryPressure(size: number, after: number, opts: Wasm64PressureOptions = {}): Wasm64PressureResult {
  if (!Number.isFinite(size) || size < 0) throw new Error(`checkWasm64MemoryPressure: invalid checkpoint size (${size})`);
  if (!Number.isFinite(after) || after < 0) throw new Error(`checkWasm64MemoryPressure: invalid forward footprint (${after})`);
  const warnRatio = opts.warnRatio ?? WASM64_RAM_WARN_RATIO;
  const criticalRatio = opts.criticalRatio ?? WASM64_RAM_CRITICAL_RATIO;
  const minOsReserveBytes = opts.minOsReserveBytes ?? WASM64_MIN_OS_RESERVE;
  if (!Number.isFinite(warnRatio) || warnRatio <= 0 || warnRatio > 1) {
    throw new Error(`checkWasm64MemoryPressure: invalid warnRatio (${warnRatio})`);
  }
  if (!Number.isFinite(criticalRatio) || criticalRatio < warnRatio || criticalRatio > 1) {
    throw new Error(`checkWasm64MemoryPressure: invalid criticalRatio (${criticalRatio})`);
  }
  if (!Number.isFinite(minOsReserveBytes) || minOsReserveBytes < 0) {
    throw new Error(`checkWasm64MemoryPressure: invalid minOsReserveBytes (${minOsReserveBytes})`);
  }

  const baseBytes = opts.shared ? CONTROL_BYTES : 64;
  const requiredBytes = baseBytes + size + after;
  const gib = (bytes: number) => (bytes / (1024 ** 3)).toFixed(2);
  const rawDev = opts.deviceMemoryGiB;
  const hasDev = typeof rawDev === "number" && Number.isFinite(rawDev) && rawDev > 0;
  const deviceMemoryBytes = hasDev ? rawDev * (1024 ** 3) : null;
  const ratio = deviceMemoryBytes !== null ? requiredBytes / deviceMemoryBytes : null;
  const headroomBytes = deviceMemoryBytes !== null ? deviceMemoryBytes - requiredBytes : null;

  if (requiredBytes > WASM64_HEAP_LIMIT) {
    return {
      level: "exceeds_limit",
      requiredBytes,
      deviceMemoryBytes,
      ratio,
      headroomBytes,
      message: `memory64: ${gib(requiredBytes)} GiB exceeds the ${gib(WASM64_HEAP_LIMIT)} GiB 64-bit WebAssembly page limit.`,
    };
  }
  if (deviceMemoryBytes !== null && ratio !== null && headroomBytes !== null) {
    const pct = Math.round(ratio * 100);
    if (ratio >= criticalRatio || headroomBytes < minOsReserveBytes) {
      return {
        level: "critical",
        requiredBytes,
        deviceMemoryBytes,
        ratio,
        headroomBytes,
        message: `memory64: critical OS RAM pressure — model needs ${gib(requiredBytes)} GiB (${pct}% of reported ${gib(deviceMemoryBytes)} GiB RAM, leaving ${gib(Math.max(0, headroomBytes))} GiB); high risk of OS swap thrashing or tab OOM kill.`,
      };
    }
    if (ratio >= warnRatio) {
      return {
        level: "warn",
        requiredBytes,
        deviceMemoryBytes,
        ratio,
        headroomBytes,
        message: `memory64: model needs ${gib(requiredBytes)} GiB (${pct}% of reported ${gib(deviceMemoryBytes)} GiB RAM); close other tabs or use a smaller quantized model if the device slows down.`,
      };
    }
    return { level: "safe", requiredBytes, deviceMemoryBytes, ratio, headroomBytes, message: null };
  }
  if (requiredBytes > WASM32_HEAP_LIMIT_4G) {
    return {
      level: "warn",
      requiredBytes,
      deviceMemoryBytes: null,
      ratio: null,
      headroomBytes: null,
      message: `memory64: model needs ${gib(requiredBytes)} GiB (>4 GiB) and device RAM is unreported; at least 8 GiB physical RAM is recommended.`,
    };
  }
  return { level: "safe", requiredBytes, deviceMemoryBytes: null, ratio: null, headroomBytes: null, message: null };
}
