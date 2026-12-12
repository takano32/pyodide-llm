// A generated token's steps (T152): the forms of a layer this device can make, a token's buffers and uniforms, the
// dispatches of a step, and a run of steps as one submission with its ids, state, keys and values read back.
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3)

import { STORAGE, COPY_DST, COPY_SRC, MAP_READ, UNIFORM, within, buffer, uniform, normShape, validated,
  pipelineOf, widestHead } from "./device.ts";
import { tablesOf } from "./weights.ts";
import { bindGroupCacheFor } from "./pipeline-cache.ts";
import { GROUP, BLOCK_PACKINGS } from "../shaders/common.ts";
import { fusedParams } from "../shaders/fused.ts";
import { STATE_BYTES, SAMPLING_BYTES, OUTLIERS_MOST, outliersOf } from "../shaders/run.ts";
import { perLayerParams, softcapParams } from "../shaders/steps.ts";
import { ENGINE } from "../shaders/engine.ts";
import { PACKINGS, isBlock, packingsOf, asTernary } from "./packings.ts";
import { PYTHON_TOKENFORMS } from "../built/facts/tokenforms.ts";
import type { Model, Bound, Pass } from "./device.ts";
import { GPU_KINDS, kindsOf, attendingOf } from "./kinds.ts";
import { gatedBy } from "./activations.ts";
import type { Kept } from "./block.ts";
import type { Steps } from "./kinds.ts";
import type { LayerKind, TensorName } from "../contracts/plan.ts";
import type { FusedOutput } from "../shaders/fused.ts";
import type { Gated } from "../forward/alone.ts";
import type { GpuPacking } from "../contracts/gpu/protocol.ts";

// T368.6: a form of a token's layer: one of TOKEN_FORMS (Candidate), and, once tokenforms.ts's choose() tries it, its
// pipelines by their keys (tokenCodes()'s: normQuantize and the roles, TokenRole) and its steps' dispatches, made
// for the cache they bind and kept by the attention's parts a head (tokenStep())
type Candidate = { name: string; dp4a: boolean; subgroups: boolean; normApart?: boolean };
// (T547.2.4: a matrix of llama.cpp's blocks takes the pipeline of its role's key with ":" and its type after it; T579:
// a role's keys are those of the packings of its matrices alone, tokenShape's roles)
type TokenForm = Candidate & { pipes: { [key: string]: GPUComputePipeline }; steps?: { cache: Kept | null; lists: Map<string, Pass[]> } };
// T579: the roles of a token's matrices, by the fused output each writes: q, k and v (qkv), a matrix whose output adds
// to the stream (add), gate and up (glu), a matrix of a vector written as it is (write; a Gemma 3's o and down where
// their norms behind come after), a matrix of the normed stream written as it is (mix), the classifier
type TokenRole = "qkv" | "add" | "glu" | "write" | "mix" | "classifier";
const TOKEN_ROLES: ReadonlySet<string> = new Set<TokenRole>(["qkv", "add", "glu", "write", "mix", "classifier"]);
const isTokenRole = (role: string): role is TokenRole => TOKEN_ROLES.has(role);
// a binding and what is bound there (bindAt()), and what a matrix reads: the dispatches before it and its bindings
type Entry = [number, Bound];
// (T547.3.3: a matrix as a token's step reads it: its values, its scales, and its packing where it is one of llama.cpp's
// blocks, which takes its type's pipeline: weights.ts's Piece and Joined; a table has none)
type Held = [Bound, Bound | null, GpuPacking?];
type Feed = { norm: Pass[]; quantize: Pass[]; input: Entry[] };
// A token's uniforms: every model's, and what only some have (Qwen2's biases of q, k and v as one, Qwen3's norms of
// the heads, GPT-2's and GPT-NeoX's biases and positions, a ternary classifier's outlier channels; hidden is GELU's
// size, set for every model and read where the FFN has no gate)
// (T261.4.2: flash a layer, the tiles' Params with the layer's window in them)
// (T568.2: what a kind of layers has of its own, an attending layer's q, k and v and its attention's among them, is
// the kind's: kinds)
// (T334.2: down, quantizeGate and hidden by the FFN's width, a Gemma 4's wider one's too)
type Uniforms = {
  embed: GPUBuffer[];
  down: Record<number, GPUBuffer>;
  gateUp: GPUBuffer[];
  norm: GPUBuffer[];
  final: GPUBuffer;
  classifier: GPUBuffer[];
  quantizeGate: Record<number, GPUBuffer>;
  quantizeNormed: GPUBuffer;
  biases?: { [name: string]: GPUBuffer }[];
  positions?: GPUBuffer;
  take?: GPUBuffer;
  columns?: GPUBuffer[];
  hidden: Record<number, GPUBuffer>;
  // T334.2: the cap of a Gemma 4's logits (SOFTCAP's), and the number of each layer (SCALE's: none without)
  softcap?: GPUBuffer;
  scales?: GPUBuffer[];
  // T271.1: a rotated basis's Shape of each width (ROTATE_QUANTIZE's and UNROTATE's: n, xStride, block)
  rotate?: Record<number, GPUBuffer>;
};
// What tokenBuffers() makes, the model's record of a token's buffers (tokenforms.ts sets it as m.tokens, T466): the
// pipelines every form shares, the buffers, the uniforms, and what only some models have (null without)
type TokenBuffers = {
  embed: GPUComputePipeline;
  sample: GPUComputePipeline;
  most: number;
  vocab: number;
  h: GPUBuffer;
  q: GPUBuffer;
  att: GPUBuffer;
  gate: GPUBuffer;
  // (T547.3.2: up's rows where gate and up are apart, which the activation joins into gate's; null where they are one)
  up: GPUBuffer | null;
  logits: GPUBuffer;
  probs: GPUBuffer;
  order: GPUBuffer;
  state: GPUBuffer;
  chosen: GPUBuffer;
  randoms: GPUBuffer;
  step: GPUBuffer;
  settings: GPUBuffer;
  xq: GPUBuffer;
  xs: GPUBuffer;
  xb: GPUBuffer;
  readback: GPUBuffer;
  u: Uniforms;
  take: GPUComputePipeline | null;
  columns: GPUComputePipeline | null;
  picked: GPUBuffer | null;
  // T568.2: what each kind the model's layers are of made of a token (gpu/kinds.ts: its buffers and uniforms, its
  // layers' steps), by its name
  kinds: Partial<Record<LayerKind, Steps>>;
  // T334.2: SOFTCAP (null: logits as they are); a Gemma 4's inputs of every layer of the token (null: none)
  softcap: GPUComputePipeline | null;
  perLayer: PerLayerToken | null;
};
// T334.2: a Gemma 4's inputs of every layer of a token, as a block's (block.ts): the rows of the table the CPU read for
// the token fed ([layer][width]: requests.ts's generate() puts them up), the projection of the embedded row, the inputs
// PER_LAYER_INPUTS makes of the two (a layer's at stride × width floats: where a device binds a buffer, which GEGLU binds
// a layer's at), the gate of a layer's, and the uniforms: the matrices' Params (the projection, the gate, the
// projection back), PER_LAYER_INPUTS' Norm, QUANTIZE's of the gate and GEGLU's size
type PerLayerToken = { rows: GPUBuffer; projected: GPUBuffer; inputs: GPUBuffer; gate: GPUBuffer; width: number; stride: number;
  u: { project: GPUBuffer; gate: GPUBuffer; back: GPUBuffer; norm: GPUBuffer; quantize: GPUBuffer; size: GPUBuffer } };
// a run of steps: what runTokens() is given, and what it read back (kv where it was asked to keep them)
export type Run = { count: number; pos: number; state: GPUAllowSharedBufferSource; settings?: GPUAllowSharedBufferSource; randoms?: Float32Array<ArrayBuffer>; keep?: boolean;
  extra?: (encoder: GPUCommandEncoder) => void };
// (T545.2: state, the state of the layers that keep one as the last step left it, where kv is: T271.2, as it goes up)
export type Ran = { ids: Uint32Array<ArrayBuffer>; sampled: number; stopped: number; notFinite: number; kv?: Uint8Array<ArrayBuffer>[][]; state?: Uint8Array<ArrayBuffer> };

// ---- T152: tokens on the GPU. A step of the engine's generate() (the forward pass of the token fed, the sampling of
// the next) as one compute pass of shaders/run.ts's T151 run: EMBED of the state's token, every layer in a fused form, the
// final norm and the classifier, SAMPLE (the penalty, softmax, top-p and the draw, with the random number the CPU drew
// for the step), after which the state's first four words go to the Step uniform for the next pass (a uniform is not a
// shader's to write). plan.tokens.most steps a submission, their ids read back once (T151: the wait of a submission,
// 3 to 8.6 ms on the owner's Android, T134, is paid once for them), with the keys and values of their positions, which
// go into forward.ts's cache as the CPU would have written them: the CPU may take the next step, or the next
// generation, at any position. The keys and values the GPU does not hold (positions the CPU computed since) go up from
// forward.ts's cache first: float16 there as here (T110, T147).
//
// The form of a layer, from those this device can make: T150's fusedMatVec (llama.cpp's mul_mat_vec, with the norm on
// its read and RoPE, the residual's add or SwiGLU on its write) with the workgroup's reduction, the same with
// subgroupAdd where there are subgroups, and T175's fusedDp4aMatVec (ORT's DP4A for small M, the vector quantized
// before each matrix, NORM_QUANTIZE where a norm is) where there is the packed int8 dot. Each is checked against
// JavaScript on the model's own weights (checkTokens), and the right ones are timed, a run of plan.tokens.most steps
// each in turn: the fastest is taken (T150's and T175's tables left which is fastest to the device: the owner's
// Android read a layer at 18.5% of its buffer's reads with mul_mat_vec and a matrix at 96.8% with DP4A). The attention
// (T224, chooseTokenAttention) is llama.cpp's decode form, flash_attn_vec, split over the positions and reduced, or the
// prompt's tiles, whichever is right and faster here, on this pass's q. Where it came from: the run of T151 (src/runtime/benchmark/gpu/generate.ts's generate()), whose
// form is WebLLM's decode loop without its sync of every token (web-llm, src/llm_chat.ts; no line taken) and llama.cpp's
// WebGPU graph of a token, one command encoder for all of it (ggml-webgpu.cpp, commit 2145525a, MIT; no line taken).
// T226: Qwen2's and Qwen3's steps too. What they have between the matrix of q, k and v and RoPE (T153: a bias of each,
// a norm of every head of q and of k) is the prompt's dispatches, ADD and HEAD_NORM, as the CPU orders them, on the
// three as their matrix wrote them, and then shaders/fused.ts's TOKEN_ROPE (the fused write's own lines, as a dispatch):
// two dispatches a layer more with the biases, three with the norms of the heads, none for a model without either.
// (T175's fused DP4A with the norms apart as well, RMSNORM and QUANTIZE where NORM_QUANTIZE is one: the owner's
// Android ran a layer so in 3.36 ms against 3.67 fused, the fastest of its table, 2026-09-27; T175's condition to
// reverse NORM_QUANTIZE, here chosen on the device)
// T1072: Synchronized from Python fact table (scripts/python_facts.py -> built/facts/tokenforms.ts).
const TOKEN_FORMS: readonly Candidate[] = PYTHON_TOKENFORMS.forms.map((form) =>
  form.normApart
    ? { name: form.name, dp4a: form.dp4a, subgroups: form.subgroups, normApart: true }
    : { name: form.name, dp4a: form.dp4a, subgroups: form.subgroups },
);
function prioritizeTokenForms(
  candidates: readonly Candidate[],
  forceTokens?: string | null,
  rememberedTokens?: string | null,
): { forms: Candidate[]; kept: Candidate | undefined } {
  const filtered = forceTokens ? candidates.filter((form) => form.name === forceTokens) : [...candidates];
  const kept = !forceTokens ? filtered.find((form) => form.name === rememberedTokens) : undefined;
  const forms = kept ? [kept, ...filtered.filter((form) => form !== kept)] : filtered;
  return { forms, kept };
}
function tokenCandidates(m: Model) {
  const { subgroups, packed } = m.features;
  // (T226: NORM_QUANTIZE is RMSNorm's: a model with LayerNorm has its norms apart, and the form with them fused is
  // the same as the one with them apart)
  // (T271.1: a rotated basis turns every matrix's input as it quantizes it, ROTATE_QUANTIZE: the forms of DP4A with the
  // norms apart alone, where no norm is on a matrix's read)
  // (T547.2.4: a model of Q4_K blocks besides int8, the forms of DP4A alone: its blocks are read as packed int8 there;
  // T232, T642.14: a model of ternary weights too, whose matrices take their packing's text under the role's key)
  return TOKEN_FORMS.filter((form) => (!form.subgroups || subgroups) && (!form.dp4a || packed) && (form.dp4a || !m.own) &&
    (!m.plan.layerNorm || !form.dp4a || form.normApart) && (!m.plan.rotated || (form.dp4a && form.normApart)));
}
// T226: what of the model's form shapes a token's dispatches: apart, q, k and v are written as they are for what comes
// before RoPE (the biases, the norms of the heads); gated, the FFN has a gate (SwiGLU on the write of gate and up; else
// one matrix written as it is, then its bias and GELU); floatHead, the classifier multiplies floats on a DP4A form too
// (T92's outlier channels: a few of the final norm's weights are 12 to 17 times the others (GPT-2), and a group of 32
// quantized to 8 bits with one of them loses the other 31; the CPU multiplies their columns apart, and the GPU has
// T150's matrix of floats, which needs no such thing)
// (T232: a ternary classifier is no matrix of floats: its outlier channels are taken apart as the CPU takes them,
// shaders/run.ts's TAKE_OUTLIERS and TERNARY_COLUMNS)
// (T261.4.2: glu, the output of gate and up by the gate's activation: SwiGLU's, GEGLU (a Gemma 3's) or, T344, GEGLU of
// the exact GELU (a Spark-X2.5's); posts, the norms behind the attention and the FFN, so that o and down write their
// rows as they are, which RMSNORM_ADD norms into the stream)
const GLUS: Record<Gated, FusedOutput> = PYTHON_TOKENFORMS.glus;
const floatHead = (m: Model) => Boolean(m.plan.tokens?.outliers) && PACKINGS[m.plan.tokens?.classifier.packing ?? "int8"].on === "int8";
// T334.2: each layer's width of the FFN: the model's, or a Gemma 4's wider one's (the rows of its gate's stack _double)
const hiddensOf = (plan: Model["plan"]) => [...Array(plan.layers).keys()].map((l) => (plan.shapes[l]?.double ? (plan.matrices.w1_double?.rows ?? plan.hidden) : plan.hidden));
// (T568.2: what the kinds of the model's layers write besides (gpu/kinds.ts's writes()): mix, a matrix of the normed
// stream written as it is (T545.2: an LFM2's convolution layers' matrix in; T271.3: a Qwen3.5's gate of its attending
// layers' output); write, a matrix of a vector of the kind's own written as it is (a Qwen3.5's linear-attention layers')
// T226: apart, the biases or the norms of the heads that come between q, k and v and RoPE)
const tokenShape = (m: Model) => {
  // (T547.2.4: split, v apart from q and k (of two packings, weights.ts's tokensLayout), written as they are, as apart's;
  // blocks, matrices of Q4_K's among the int8 ones, whose shaders are the same forms' of Q4_K)
  // (T547.3.2: up, gate and up apart, each written as it is and joined by the activation's dispatch)
  const split = Boolean(m.weights.together?.vAt);
  // T579: roles, the packings of the matrices of each role (the kinds' matrices(), and every layer's FFN), the pipelines
  // a form compiles for them; what joins the stream is written as it is where a norm behind comes after (joining())
  const { plan } = m, roles = new Map<TokenRole, Set<GpuPacking>>();
  const take = (role: TokenRole, names: TensorName[]) => {
    for (const matrix of names.map((name) => plan.matrices[name]).filter((matrix) => matrix !== undefined)) {
      for (const packing of packingsOf(matrix)) roles.set(role, (roles.get(role) ?? new Set()).add(PACKINGS[packing].on));
    }
  };
  for (const kind of kindsOf(plan)) {
    const { join = [], ...rest } = GPU_KINDS[kind].matrices(plan);
    for (const [role, names] of Object.entries(rest)) {
      if (!isTokenRole(role)) throw new Error(`tokenShape: unknown token role ${role}`);
      take(role, names);
    }
    take(plan.vectors.attentionPost ? "write" : "add", join);
  }
  take("glu", ["w1", "w3", "w1_double", "w3_double"]);
  take(plan.vectors.ffnPost ? "write" : "add", ["w2", "w2_double"]);
  // (T334.2: a Gemma 4's matrices of its inputs of every layer, each of a vector as it is, written as it is)
  take("write", ["per_layer_projection", "ple_gate", "ple_proj"]);
  // (T547.3.6: and the classifier's type, a token's matrix too)
  if (plan.tokens) roles.set("classifier", new Set([PACKINGS[plan.tokens.classifier.packing].on]));
  return { apart: Boolean(plan.vectors.bq || plan.vectors.bk || plan.vectors.bv || plan.vectors.qNorm) || split, gated: Boolean(m.weights.matrices.w3), up: Boolean(m.weights.together?.up),
    glu: gatedBy(GLUS, plan.activation), layerNorm: plan.layerNorm, floatHead: floatHead(m), roles };
};
// a form's WGSL, [key, code] each (the pipelines every form shares are compiled apart: tokenBuffers); the same code
// under two keys is compiled once (chooseTokens). The norm is on the read of T150's matrices where it is RMSNorm
// (LayerNorm takes the mean out first, which no sum of the matrix's rows gives: a dispatch of its own before them)
// (T547.2.4: and each of the matrices' keys again with ":Q4_K" after it, fusedDp4aMatVec's text for Q4_K's blocks: a
// matrix of them dispatches its key's counterpart; T547.3.6: the classifier's too, where it is one)
// (T579: a role's key where a matrix of it is int8, and its keys of ternary (T642.14) and of blocks for the types its matrices have:
// no pipeline that no matrix takes)
const tokenCodes = ({ dp4a, subgroups, normApart }: Candidate, { apart, gated, up, glu: gatedGlu, layerNorm, floatHead, roles }: ReturnType<typeof tokenShape>): [string, string][] => {
  const floats = (output: FusedOutput) => ENGINE.fusedMatVec({ input: layerNorm ? "plain" : "norm", output, subgroups });
  const matrix = dp4a ? (output: FusedOutput) => ENGINE.fusedDp4aMatVec({ output, weights: "int8" }) : floats;
  // (a matrix whose input is no norm of the stream: the attention's output, the activation's)
  const plain = (output: FusedOutput) => (dp4a ? matrix(output) : ENGINE.fusedMatVec({ input: "plain", output, subgroups }));
  // (T547.3.2: gate and up apart are each written as they are)
  const glu: FusedOutput = !gated || up ? "write" : gatedGlu;
  // [role, its output, the text of its matrices of int8]
  const texts: [TokenRole, FusedOutput, () => string][] = [["qkv", apart ? "write" : "rope", () => matrix(apart ? "write" : "rope")], ["add", "add", () => plain("add")],
    ["glu", glu, () => matrix(glu)], ["classifier", "write", () => (floatHead ? floats : matrix)("write")], ["write", "write", () => plain("write")],
    ["mix", "write", () => matrix("write")]];
  return [...(dp4a && !normApart ? [["normQuantize", ENGINE.NORM_QUANTIZE]] satisfies [string, string][] : []),
    ...texts.flatMap(([role, output, text]): [string, string][] => {
      const packings = [...(roles.get(role) ?? [])];
      return [...(packings.includes("int8") ? [[role, text()]] satisfies [string, string][] : []),
        // (T547.3.6: the classifier's too, where it is a matrix of the form's: one of blocks takes its type's; T642.14:
        // one of ternary weights, binary's too, takes ternary's)
        ...(dp4a ? (["ternary", ...BLOCK_PACKINGS] as const).filter((weights) => packings.includes(weights)).map((weights): [string, string] => [`${role}:${weights}`, ENGINE.fusedDp4aMatVec({ output, weights })]) : [])];
    })];
};

// a bind group of the bindings given ([binding, a buffer or a range of one] each: the fused shaders skip binding 4
// where the norm is not on their read)
export const bindAt = (m: Model, pipeline: GPUComputePipeline, entries: Entry[]) =>
  bindGroupCacheFor(m.device).getOrCreate(
    pipeline,
    entries.map(([binding, entry]) => ({
      binding,
      buffer: entry.buffer ?? entry,
      offset: entry.buffer ? entry.offset : undefined,
      size: entry.buffer ? entry.size : undefined,
    })),
  );

// The buffers and uniforms of a token, and the pipelines every form shares (EMBED, SAMPLE; QUANTIZE and the attention
// are the prompt's). A token's vectors: the stream h, q, the attention's output, SwiGLU's; the logits and SAMPLE's two
// scratch arrays of the vocabulary; the state, the ids, the random numbers, the Step and the settings; the quantized
// vector (DP4A: one serves every quantization of a token, each read before the next is made: T175's (l)); what a
// submission reads back (the ids, the state, and the keys and values of its positions, [keys, values][layer][step])
// T378.4: what this makes is the model's record of a token's buffers, m.tokens, which tokenforms.ts's chooseTokens()
// sets (T466: the attention and the form chosen are records of their own); the functions below read it
async function tokenBuffers(m: Model): Promise<TokenBuffers> {
  // (T271.4: the state of the layers that keep one comes back where the CPU holds it too: not on the GPU alone)
  const { plan } = m, planned = plan.tokens;
  if (!planned) throw new Error("missing tokens plan");
  const tables = m.weights.tables;
  if (!tables) throw new Error("missing weight tables");
  const most = planned.most, vocab = planned.classifier.rows, attending = attendingOf(plan).length, stateBytes = plan.direct ? 0 : m.block.stateBytes;
  if (!Number.isInteger(most) || most < 1) throw new Error(`tokenBuffers: invalid step count (${most})`);
  if (!Number.isInteger(vocab) || vocab < 1) throw new Error(`tokenBuffers: invalid vocab size (${vocab})`);
  // (T568.2: and what a kind's layers quantize besides: T271.3, the read of a Qwen3.5's linear-attention layer, which z's
  // gate leaves for its matrix out)
  // (T334.2: of the widest heads and the widest FFN a layer has, a Gemma 4's; and its inputs of every layer)
  const qDim = plan.heads * widestHead(plan), kvDim = plan.kvHeads * widestHead(plan), present = kindsOf(plan), hiddens = hiddensOf(plan), hidden = Math.max(plan.hidden, ...hiddens);
  const widest = Math.max(plan.dim, qDim, hidden, plan.perLayer?.width ?? 0, ...present.map((kind) => GPU_KINDS[kind].widest?.(plan) ?? 0));
  // (one at a time: each in an error scope of its own)
  // (T232: from a table of ternary weights, EMBED_TERNARY)
  // (T547.3.6: from a table of llama.cpp's blocks, its type's embedBlocks)
  const embedded = tablesOf(plan).embedding.packing;
  const embedCode = isBlock(embedded) ? ENGINE.embedBlocks({ weights: embedded, rows: false }) : asTernary(embedded) ? ENGINE.EMBED_TERNARY : ENGINE.EMBED;
  const embed = await within(validated(m, () => pipelineOf(m, embedCode)), "compiling the embedding's row");
  const sample = await within(validated(m, () => pipelineOf(m, ENGINE.SAMPLE)), "compiling the sampling");
  const out = STORAGE | COPY_SRC;
  // fusedMatVec's Params (shaders/fused.ts's fusedParams; T334.2: of the layer's heads)
  const params = (rows: number, n: number, second = 0, normAt = 0, turned = plan.turned, head = plan.headSize, kvHeads = plan.kvHeads) =>
    uniform(m, fusedParams({ rows, n, second, eps: plan.eps, normAt, qRows: plan.heads * head, kvRows: kvHeads * head, headSize: head, turned }));
  // RMSNORM's, HEAD_NORM's and NORM_QUANTIZE's Norm with the model's epsilon (device.ts's normShape)
  const norm = (at: number, size = plan.dim, first = 0) => normShape(m, size, at, plan.eps, first);
  const layers = [...Array(plan.layers)].map((_, l) => l * plan.dim);
  // (T334.2: of each width of the FFN, a Gemma 4's two)
  const byHidden = (make: (width: number) => GPUBuffer) => Object.fromEntries([...new Set(hiddens)].map((width) => [width, make(width)] as const));
  const u: Uniforms = { embed: tables.embedding.map((piece) => uniform(m, new Uint32Array([plan.dim, piece.first, piece.rows, 0]))),
    down: byHidden((width) => params(plan.dim, width)), gateUp: layers.map((at, l) => params(hiddens[l], plan.dim, hiddens[l], at)),
    norm: layers.map((at) => norm(at)), final: norm(0), classifier: tables.classifier.map((piece) => params(piece.rows, plan.dim)),
    // QUANTIZE's (n, xStride): SwiGLU's, the normed stream's
    quantizeGate: byHidden((width) => uniform(m, new Uint32Array([width, width, 0, 0]))), quantizeNormed: uniform(m, new Uint32Array([plan.dim, plan.dim, 0, 0])),
    // (GELU's and GEGLU's size)
    hidden: byHidden((width) => uniform(m, new Uint32Array([width, 0, 0, 0]))) };
  const g: TokenBuffers = { embed, sample, most, vocab, h: buffer(m, plan.dim * 4, out | COPY_DST), q: buffer(m, qDim * 4), att: buffer(m, qDim * 4),
    gate: buffer(m, hidden * 4), up: m.weights.together?.up ? buffer(m, hidden * 4) : null, logits: buffer(m, vocab * 4, out), probs: buffer(m, vocab * 4), order: buffer(m, vocab * 4),
    state: buffer(m, STATE_BYTES, out | COPY_DST), chosen: buffer(m, most * 4, out), randoms: buffer(m, most * 4, STORAGE | COPY_DST),
    step: buffer(m, 16, UNIFORM | COPY_DST), settings: buffer(m, SAMPLING_BYTES, UNIFORM | COPY_DST),
    xq: buffer(m, widest), xs: buffer(m, Math.ceil(widest / GROUP) * 4), xb: buffer(m, plan.dim * 4),
    // (T545.2: the attending layers' keys and values, and the state of the layers that keep one after the last step)
    readback: buffer(m, idsBytesOf(most) + STATE_BYTES + 2 * attending * most * kvDim * 2 + stateBytes, MAP_READ | COPY_DST),
    // (below: what only some models have)
    u, take: null, columns: null, picked: null, kinds: {}, softcap: null, perLayer: null };
  // T568.2: what each kind of the model's layers makes of a token (gpu/kinds.ts: T226 an attending layer's q, k and v
  // and what comes before RoPE; T545.2 an LFM2's convolution layers'; T271.3 a Qwen3.5's linear-attention layers')
  for (const kind of present) {
    const kindBlock = m.block.kinds[kind];
    if (!kindBlock) throw new Error(`missing block kind ${kind}`);
    g.kinds[kind] = await kindBlock.tokens({ params, norm, layers });
  }
  // T226, GPT-2's and GPT-NeoX's (T154's dispatches of a prompt's block, on a token's vectors): ADD's shapes of the
  // biases after o, w1 and w2 (a layer's from its place in the vector) and of GPT-2's positions (a row a position), and
  // GELU's size
  const { bo, b1, b2 } = plan.vectors;
  const presentBiases: [string, { size: number }][] = [];
  if (bo) presentBiases.push(["bo", bo]);
  if (b1) presentBiases.push(["b1", b1]);
  if (b2) presentBiases.push(["b2", b2]);
  if (presentBiases.length) g.u.biases = layers.map((_, l) => Object.fromEntries(presentBiases.map(([name, { size }]): [string, GPUBuffer] =>
    [name, uniform(m, new Uint32Array([size, l * size, 0, 0]))])));
  if (m.weights.positions) g.u.positions = uniform(m, new Uint32Array([plan.dim, 0, plan.dim, 0]));
  // T232: a ternary classifier's outlier channels (plan.tokens.channels, T92): the two dispatches around its matrix
  // (shaders/run.ts's TAKE_OUTLIERS and TERNARY_COLUMNS), the values taken, and the Outliers of every piece of the table
  const channels = PACKINGS[planned.classifier.packing].on === "ternary" ? planned.channels ?? [] : [];
  if (channels.length) {
    g.take = await within(validated(m, () => pipelineOf(m, ENGINE.TAKE_OUTLIERS)), "compiling the outlier channels' taking");
    g.columns = await within(validated(m, () => pipelineOf(m, ENGINE.TERNARY_COLUMNS)), "compiling the outlier channels' columns");
    g.picked = buffer(m, OUTLIERS_MOST * 4);
    g.u.take = uniform(m, outliersOf(channels));
    g.u.columns = tables.classifier.map((piece) => uniform(m, outliersOf(channels, piece.rows, plan.dim)));
  }
  // T334.2: a Gemma 4's logits capped before SAMPLE (SOFTCAP, shaders/steps.ts), its number of every layer (the prompt's
  // SCALE), and its inputs of every layer (the prompt's PER_LAYER_INPUTS, a token's at a stride that GEGLU binds at)
  if (planned.softcap) {
    g.softcap = await within(validated(m, () => pipelineOf(m, ENGINE.SOFTCAP)), "compiling the cap of the logits");
    g.u.softcap = uniform(m, softcapParams(vocab, planned.softcap));
  }
  if (plan.vectors.layerScale) g.u.scales = layers.map((_, l) => uniform(m, new Uint32Array([plan.dim, l, 0, 0])));
  if (plan.perLayer) {
    const { width } = plan.perLayer, align = m.device.limits.minStorageBufferOffsetAlignment;
    if (!Number.isInteger(width) || width < 1) throw new Error(`tokenBuffers: invalid perLayer width (${width})`);
    if (!Number.isInteger(align) || align < 1) throw new Error(`tokenBuffers: invalid minStorageBufferOffsetAlignment (${align})`);
    let stride = 1;
    while ((stride * width * 4) % align) stride++;
    const all = plan.layers * width;
    g.perLayer = { rows: buffer(m, all * 4, STORAGE | COPY_DST), projected: buffer(m, all * 4), inputs: buffer(m, plan.layers * stride * width * 4), gate: buffer(m, width * 4),
      width, stride, u: { project: params(all, plan.dim), gate: params(width, plan.dim), back: params(plan.dim, width), norm: uniform(m, perLayerParams(width, stride, plan.eps)),
        quantize: uniform(m, new Uint32Array([width, width, 0, 0])), size: uniform(m, new Uint32Array([width, 0, 0, 0])) } };
  }
  const rotated = plan.rotated;
  if (rotated) g.u.rotate = Object.fromEntries(rotated.signs.map(({ width }) => [width, uniform(m, new Uint32Array([width, width, rotated.block, 0]))] as const));
  return g;
}

// T334.2: the bytes of a run's ids where it reads them back, before the state: a multiple of 8 (where a mapped range
// may start: the state and the keys and values are read from after them; a Gemma 4's run is of one step, 4 bytes)
export const idsBytesOf = (most: number) => {
  if (!Number.isInteger(most) || most < 0) throw new Error(`idsBytesOf: invalid step count (${most})`);
  return Math.ceil(most / 2) * 8;
};
export { TOKEN_FORMS, GLUS, tokenCandidates, prioritizeTokenForms, floatHead, tokenShape, tokenCodes, tokenBuffers };
export type { TokenBuffers, TokenForm, TokenRole, Entry, Feed, Held };
