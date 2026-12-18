// A block of a prompt: the small steps' pipelines and a block's buffers, every layer's bind groups, the GPU's own keys
// and values, the block itself as one submission with its keys and values read back, and what a whole block takes (T148).
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3)
// (T1056: per-layer bind-group assembly & input staging live in block-layers.ts; batch classifier logits live in block-logits.ts.)

import { STORAGE, COPY_DST, MAP_READ, UNIFORM, stopping, within, buffer, uniform, validated, pipelineOf, bind,
  dispatch, angleHeadsOf, widestHead } from "./device.ts";
import { tablesOf } from "./weights.ts";
import { multiply } from "./forms.ts";
import { GPU_KINDS, kindsOf, attendingOf } from "./kinds.ts";
import { moePasses, prepareMoe } from "./moe.ts";
import type { MoeGpuState } from "./moe.ts";
import { ergoResidualPass, gatedResidualPass, hyperConnectionCombinePass, hyperConnectionMixPass, llama4AttnPass, mamba2StepPass, mlaAttnPass, mlx4MatvecPass, ngramPleStepPass, prepareGpuExtensions, sparseAttnPasses, wkv7StepPass } from "./extensions.ts";
import { mxfp4InterleavedPass, mxfp4MatmulPass } from "./mxfp4.ts";
import type { GpuExtensionsState } from "./extensions.ts";
import { buildBlockCache, keysIn, keysOut, keysBack } from "./block-cache.ts";
import type { Kept } from "./block-cache.ts";
import { buildLayerBindings, stageBlockInputs, stateIn } from "./block-layers.ts";
import type { Layer } from "./block-layers.ts";
import { BATCH_CLASSIFIER_WGSL, prepareBatchLogits, runBatchClassifier, destroyBatchLogits, computeBatchLogitsCpu } from "./block-logits.ts";
import type { BatchLogitsState } from "./block-logits.ts";
import { GROUP } from "../shaders/common.ts";
import { ENGINE } from "../shaders/engine.ts";
import { perLayerParams } from "../shaders/steps.ts";
import { isBlock, asTernary } from "./packings.ts";
import { formatGpuScopeError } from "./pipeline-cache.ts";
import { roundsMs } from "./timing.ts";
import { gatedBy } from "./activations.ts";
import type { Model } from "./device.ts";
import type { Added, KindBlock, Product, Quantizing, State } from "./kinds.ts";
import type { LayerKind, TensorName } from "../contracts/plan.ts";
import type { Gated } from "../forward/alone.ts";

// T368.6: this module's record, m.block, as prepare() makes it (the layers' bind groups and the keys and values come
// later, bindLayers() and grow(): null until then, and read with a ! after).
type Block = {
  norm: GPUComputePipeline;
  headNorm: GPUComputePipeline;
  add: GPUComputePipeline;
  rope: GPUComputePipeline;
  activation: GPUComputePipeline;
  quantize: GPUComputePipeline;
  normAdd: GPUComputePipeline | null;
  x: GPUBuffer;
  xb: GPUBuffer;
  q: GPUBuffer;
  k: GPUBuffer;
  v: GPUBuffer;
  gate: GPUBuffer;
  up: GPUBuffer | null;
  ffnInput: GPUBuffer;
  xq: GPUBuffer;
  xs: GPUBuffer;
  angles: GPUBuffer;
  anglesLocal: GPUBuffer | null;
  step: GPUBuffer;
  readback: GPUBuffer;
  rows: Float32Array<ArrayBuffer>;
  turns: Float32Array<ArrayBuffer>;
  turnsLocal: Float32Array<ArrayBuffer> | null;
  // T334.1: the heads of the layers RoPE turns by each table (a Gemma 4's wide ones by the first, its narrow by the local),
  // which are the strides of a token's angles in angles and anglesLocal; and the RoPE's uniform of each layer
  angleHeads: [number, number];
  ropeOf(l: number): GPUBuffer;
  activationGroup: GPUBindGroup;
  quantizeXb: Quantizing;
  // T334.1: of the attention's output, the layers' of each size of heads (a Gemma 4's wide ones too)
  quantizeHeads: Record<number, Quantizing>;
  quantizeFfn: Quantizing;
  quantizeGate: Quantizing;
  // T271.1: what quantizes n values of a block's buffer for the packed matrices (the kinds' inputs too: QUANTIZE, or in a
  // rotated basis ROTATE_QUANTIZE), and the rotated basis's two shaders (null: the model's own basis), and the turning back
  // of the rows a model on the GPU alone embeds here (null: none)
  quantizing(from: GPUBuffer, n: number): Quantizing;
  rotate: { quantize: GPUComputePipeline; unrotate: GPUComputePipeline } | null;
  // T334.1: a Gemma 4's: the weights of ones the heads of v are normed by (null: no such norm); its inputs of every layer
  // of a block's tokens (null: none): the rows of their table as the CPU reads them ([token][layer][width]), the
  // projection of the embedded rows (the same), the inputs PER_LAYER_INPUTS makes of the two ([layer][batch][width]: a
  // layer's tokens together, so that GEGLU reads a layer's at an offset), the gate of a layer's, the stream quantized
  // for the projection and the gate, the gate quantized for the projection back, PER_LAYER_INPUTS's pipeline and bind
  // group, and the projection (bindLayers()); and SCALE (null: none)
  ones: GPUBuffer | null;
  perLayer: { rows: GPUBuffer; projected: GPUBuffer; inputs: GPUBuffer; gate: GPUBuffer; stride: number; quantizeStream: Quantizing; quantizeGate: Quantizing;
    pipeline: GPUComputePipeline; group: GPUBindGroup; project: Product | null } | null;
  scale: GPUComputePipeline | null;
  unrotateRows: Quantizing | null;
  embedRows: GPUComputePipeline | null;
  ids: GPUBuffer | null;
  embedGroups: GPUBindGroup[] | null;
  positionsBias: Added | undefined;
  layers: Layer[] | null;
  cache: Kept | null;
  // T568.2: what each kind the model's layers are of made of a block (gpu/kinds.ts: its shaders, its buffers, its
  // layers' steps, its own of a token), by its name
  kinds: Partial<Record<LayerKind, KindBlock>>;
  // the state of the layers that keep one, as the CPU stages it (the kinds' in their table's order: T545 an LFM2's rows;
  // T271.2 a Qwen3.5's states, then its rows), and its bytes
  states: State[];
  stateBytes: number;
  // T466: the matrices of a layer the model has, each with what it reads and writes (up is null where the FFN has no
  // gate, and then no w3 is there to multiply), whether it adds, and the quantization of its input where it is the
  // first to read it: forms.ts's timeForms() multiplies them so on the first layer, knowing none of the buffers
  products: Timed[];
  moe?: MoeGpuState;
  extensions?: GpuExtensionsState;
  batchLogits?: BatchLogitsState;
};
// a matrix of the layer as products holds it
type Timed = [TensorName, GPUBuffer, GPUBuffer | null, boolean?, Quantizing?];
// the pipelines of a layer's small steps and the buffers of a block's activations
// T378.4: they are this module's record, m.block, made here once and set by this module alone (bindLayers() puts the
// layers' bind groups in it once the forms are chosen, grow() the keys and values); forms.ts and tokens.ts read its
// pipelines and buffers for their own bind groups
// the shader of a gated FFN's activation, by its name (forward/gpufit.ts takes no other to the GPU: a BitNet's squared
// ReLU stays on the CPU; T344 review: gatedBy() refuses one outside forward/alone.ts's GATED)
const GATE_SHADERS: Record<Gated, string> = { silu: ENGINE.SWIGLU, gelu: ENGINE.GEGLU, gelu_erf: ENGINE.GEGLU_ERF };

async function prepare(m: Model) {
  const { plan, device } = m, B = plan.batch, gated = Boolean(plan.matrices.w3);
  // (T568.2: and what a kind's layers quantize besides: T271.2 a Qwen3.5's linear-attention layers' read, which z's gate
  // leaves for their matrix out)
  // (T334.1: of the widest heads, where the layers have heads of their own sizes: a Gemma 4's)
  const widest = widestHead(plan), qDim = plan.heads * widest, kvDim = plan.kvHeads * widest, present = kindsOf(plan);
  const quantized = Math.max(plan.dim, qDim, plan.hidden, plan.perLayer?.width ?? 0, ...present.map((kind) => GPU_KINDS[kind].widest?.(plan) ?? 0));
  // T154: LayerNorm and GELU where the model has them (GPT-2, GPT-NeoX), else RMSNorm and SwiGLU (T261.4: or GEGLU, a
  // Gemma 3's gate; T344: GEGLU_ERF, a Spark-X2.5's); and the norm added to the stream behind the attention and the FFN
  // where the model has those
  const posts = Boolean(plan.vectors.attentionPost || plan.vectors.ffnPost);
  const [norm, headNorm, add, rope, activation, quantize, normAdd] = await within(Promise.all([plan.layerNorm ? ENGINE.LAYER_NORM : ENGINE.RMSNORM,
    ENGINE.HEAD_NORM, ENGINE.ADD, ENGINE.ROPE, !gated ? ENGINE.GELU : gatedBy(GATE_SHADERS, plan.activation), ENGINE.QUANTIZE,
    ...(posts ? [ENGINE.RMSNORM_ADD] : [])].map((code) => pipelineOf(m, code))), "the small steps' shaders");
  // a block's tokens, each array dense: token t's row at t times its width
  const x = buffer(m, B * plan.dim * 4, STORAGE | COPY_DST);
  const xb = buffer(m, B * Math.max(plan.dim, qDim) * 4, STORAGE | COPY_DST);
  const q = buffer(m, B * qDim * 4);
  const k = buffer(m, B * kvDim * 4);
  const v = buffer(m, B * kvDim * 4);
  const gate = buffer(m, B * plan.hidden * 4, STORAGE | COPY_DST);
  const up = gated ? buffer(m, B * plan.hidden * 4) : null;
  // T154: GPT-NeoX's parallel residual: the FFN's norm of the layer's input, which xb cannot hold (the attention
  // writes there first)
  const ffnInput = plan.parallel ? buffer(m, B * plan.dim * 4) : xb;
  // the packed shaders' input: the activations of a matrix quantized, 8 bits a value and a float32 scale a group
  const xq = buffer(m, B * quantized);
  const xs = buffer(m, B * (quantized / GROUP) * 4);
  // (T334.1: a token's angles of each table are as many as the heads of its layers have: a Gemma 4's wide ones' and its
  // narrow ones')
  const angleHeads = angleHeadsOf(plan);
  const angles = buffer(m, B * angleHeads[0] * 4, STORAGE | COPY_DST);
  // (T261.4: and those of the local layers' tables, where the model has them)
  const anglesLocal = plan.localCos ? buffer(m, B * angleHeads[1] * 4, STORAGE | COPY_DST) : null;
  const step = buffer(m, 16, UNIFORM | COPY_DST);
  // T271.1: a rotated basis's shaders
  const rotate: Block["rotate"] = plan.rotated ? await within(Promise.all([ENGINE.ROTATE_QUANTIZE, ENGINE.UNROTATE].map((code) => pipelineOf(m, code))), "the rotated basis's shaders")
    .then(([turn, back]) => ({ quantize: turn, unrotate: back })) : null;
  // T568.2: what each kind of the model's layers makes of a block (T545: an LFM2's convolution layers'; T271.2: a
  // Qwen3.5's linear-attention layers', and the gate of its attending layers' output)
  const kinds: Block["kinds"] = {};
  const states: Block["states"] = [];
  for (const kind of present) {
    const made = await GPU_KINDS[kind].block(m);
    kinds[kind] = made;
    states.push(...made.states);
  }
  const stateBytes = states.reduce((sum, { bytes }) => sum + bytes, 0);
  // (the attending layers' keys and values, then the state of the layers that keep one: T545; T271.4: none of it on the
  // GPU alone, whose state stays here, and whose keys and values come back for the tests alone)
  const readback = buffer(m, 2 * attendingOf(plan).length * B * kvDim * 2 + (plan.direct ? 0 : stateBytes), MAP_READ | COPY_DST);
  // what a request writes into them, from the shared memory
  const rows = new Float32Array(B * plan.dim);
  const turns = new Float32Array(B * angleHeads[0]);
  const turnsLocal = plan.localCos ? new Float32Array(B * angleHeads[1]) : null;
  // (T255: a layer RoPE leaves alone turns none of a head, as every layer of a GPT-2; T334.1: each layer of its own heads
  // and turned values, one uniform for each such pair, made in the order of the layers)
  const ropes = new Map<string, GPUBuffer>();
  for (const { head, kvHeads = plan.kvHeads, turned } of plan.shapes) {
    if (!ropes.has(`${head} ${kvHeads} ${turned}`)) ropes.set(`${head} ${kvHeads} ${turned}`, uniform(m, new Uint32Array([plan.heads, kvHeads, head, turned])));
  }
  const ropeOf = (l: number) => {
    const shape = plan.shapes[l];
    if (!shape) throw new Error(`missing layer shape for layer ${l}`);
    const got = ropes.get(`${shape.head} ${(shape.kvHeads ?? plan.kvHeads)} ${shape.turned}`);
    if (!got) throw new Error(`missing rope uniform for layer ${l}`);
    return got;
  };
  const hidden = uniform(m, new Uint32Array([plan.hidden, 0, 0, 0]));
  const activationGroup = bind(m, activation, gated && up ? [gate, up, hidden, step] : [gate, hidden, step]);
  // QUANTIZE of the inputs the matrices read: xb (the norm's, dim wide; the attention's, heads × headSize wide, which
  // is not dim where the heads are of another size, T153) and gate (SwiGLU's)
  // (T271.1: in a rotated basis R of them, a workgroup a block of a token: the signs of their width)
  const quantizing = (from: GPUBuffer, n: number): Quantizing => {
    if (!Number.isInteger(n) || n <= 0) throw new Error(`quantizing: invalid width (${n})`);
    if (rotate && m.weights.signs && plan.rotated) {
      if (plan.rotated.block <= 0 || n % plan.rotated.block !== 0) {
        throw new Error(`quantizing: width ${n} is not divisible by rotated block ${plan.rotated.block}`);
      }
      return {
        pipeline: rotate.quantize,
        group: bind(m, rotate.quantize, [from, xq, xs, m.weights.signs[n], uniform(m, new Uint32Array([n, n, plan.rotated.block, 0]))]),
        x: n / plan.rotated.block,
      };
    }
    return {
      pipeline: quantize,
      group: bind(m, quantize, [from, xq, xs, uniform(m, new Uint32Array([n, n, 0, 0])), step]),
      x: Math.ceil(n / GROUP / 64),
    };
  };
  const quantizeXb = quantizing(xb, plan.dim);
  // (T334.1: of each size of heads the layers have)
  const quantizeHeads = Object.fromEntries([...new Set([plan.headSize, ...plan.shapes.map(({ head }) => head)])].map((head) => [head, quantizing(xb, plan.heads * head)] as const));
  const quantizeAttention = quantizeHeads[plan.headSize];
  const quantizeFfn = plan.parallel ? quantizing(ffnInput, plan.dim) : quantizeXb;
  const quantizeGate = quantizing(gate, plan.hidden);
  // T210: a model on the GPU alone embeds a block's tokens here (the CPU holds no embedding): EMBED_ROWS a piece of
  // the table (T209), from the block's ids into x
  let embedRows: GPUComputePipeline | null = null, ids: GPUBuffer | null = null, embedGroups: GPUBindGroup[] | null = null;
  if (plan.direct) {
    // (T232: from a table of ternary weights, EMBED_ROWS_TERNARY)
    // (T547.3.7: from a table of llama.cpp's blocks, its type's rows of embedBlocks, which bind no scales, or an IQ
    // type's codebooks there)
    const embedded = tablesOf(plan).embedding.packing;
    const rowsCode = isBlock(embedded) ? ENGINE.embedBlocks({ weights: embedded, rows: true }) : asTernary(embedded) ? ENGINE.EMBED_ROWS_TERNARY : ENGINE.EMBED_ROWS;
    const embedPipeline = await within(validated(m, () => pipelineOf(m, rowsCode)), "compiling the embedding's rows");
    const idsBuf = buffer(m, B * 4, STORAGE | COPY_DST);
    embedRows = embedPipeline;
    ids = idsBuf;
    const tables = m.weights.tables;
    if (!tables) throw new Error("missing embedding tables");
    embedGroups = tables.embedding.map((piece) => bind(m, embedPipeline,
      [piece.values, piece.scales, idsBuf, x, uniform(m, new Uint32Array([plan.dim, piece.first, piece.rows, 0]))]));
  }
  // T294: GPT-2's learned positions added to the embedded rows on the GPU alone (as tokens.ts adds a single token's)
  const positionsBias: Added | undefined = plan.direct && m.weights.positions
    ? { group: bind(m, add, [x, m.weights.positions, uniform(m, new Uint32Array([plan.dim, 0, plan.dim, 0])), step]), x: Math.ceil(plan.dim / 64) }
    : undefined;
  // (T271.1: the embedding of a rotated basis holds R^-1 of its rows: turned back here, where the GPU embeds them)
  const unrotateRows = plan.direct && rotate && m.weights.signs && plan.rotated ? { pipeline: rotate.unrotate, group: bind(m, rotate.unrotate, [x, m.weights.signs[plan.dim],
    uniform(m, new Uint32Array([plan.dim, plan.dim, plan.rotated.block, 0]))]), x: plan.dim / plan.rotated.block } : null;
  // T334.1: a Gemma 4's heads of v normed by weights of ones, its inputs of every layer and its number of a layer
  let ones: GPUBuffer | null = null;
  if (plan.valueNorm) {
    ones = buffer(m, widest * 4, STORAGE | COPY_DST);
    device.queue.writeBuffer(ones, 0, new Float32Array(widest).fill(1));
  }
  const width = plan.perLayer?.width ?? 0;
  let perLayer: Block["perLayer"] = null;
  if (width) {
    const perLayerNorm = m.weights.vectors?.perLayerNorm;
    if (!perLayerNorm) throw new Error("missing perLayerNorm vector");
    const align = device.limits.minStorageBufferOffsetAlignment;
    if (!Number.isInteger(align) || align < 1) throw new Error(`block: invalid minStorageBufferOffsetAlignment (${align})`);
    let stride = B;
    while ((stride * width * 4) % align) stride++;
    const rows = buffer(m, B * plan.layers * width * 4, STORAGE | COPY_DST), projected = buffer(m, B * plan.layers * width * 4);
    const inputs = buffer(m, plan.layers * stride * width * 4), gate = buffer(m, B * width * 4);
    const pipeline = await within(pipelineOf(m, ENGINE.PER_LAYER_INPUTS), "the inputs of every layer");
    const shape = perLayerParams(width, stride, plan.eps);
    perLayer = { rows, projected, inputs, gate, stride, quantizeStream: quantizing(x, plan.dim), quantizeGate: quantizing(gate, width), pipeline,
      group: bind(m, pipeline, [projected, perLayerNorm, rows, inputs, uniform(m, shape), step]), project: null };
  }
  const scale = plan.vectors.layerScale ? await within(pipelineOf(m, ENGINE.SCALE), "the layers' number") : null;
  const moeState = plan.moe ? await prepareMoe(m, plan.moe, B) : undefined;
  const extensionsState = await prepareGpuExtensions(m);
  m.block = { moe: moeState, extensions: extensionsState, norm, headNorm, add, rope, activation, quantize, normAdd: normAdd ?? null, x, xb, q, k, v, gate, up, ffnInput, xq, xs, angles, anglesLocal, step,
    readback, rows, turns, turnsLocal, angleHeads, ropeOf, activationGroup, quantizeXb, quantizeHeads, quantizeFfn, quantizeGate, quantizing, rotate, unrotateRows,
    ones, perLayer, scale,
    embedRows, ids, embedGroups, positionsBias,
    // (bindLayers() and grow())
    layers: null, cache: null, kinds, states, stateBytes,
    products: ([["wq", xb, q, false, quantizeXb], ["wk", xb, k], ["wv", xb, v], ["wo", xb, x, true, quantizeAttention],
      ["w1", ffnInput, gate, false, quantizeFfn], ["w3", ffnInput, up], ["w2", gate, x, true, quantizeGate]] satisfies Timed[])
      .filter(([name]) => m.weights.matrices[name]) };
}

function bindLayers(m: Model) {
  const { layers, perLayerProject } = buildLayerBindings(m);
  if (m.block.perLayer && perLayerProject) m.block.perLayer.project = perLayerProject;
  m.block.layers = layers;
}

function grow(m: Model, needed: number) {
  m.block.cache = buildBlockCache(m, needed);
}

// the cache grown where it does not hold positions yet (a block's, a step's, a check's)
function roomFor(m: Model, positions: number) {
  if (!Number.isInteger(positions) || positions < 0) throw new Error(`roomFor: invalid positions (${positions})`);
  const target = Math.min(positions, m.plan.seqLen);
  if (!m.block.cache || target > m.block.cache.capacity) grow(m, target);
}

// T148: what a whole block takes here, from the submission to its keys and values read back, for 16 and for 64 tokens
// (plan.batch) at position 0 of the GPU's own cache (which holds nothing of forward.ts's yet): forward.ts weighs a
// block of a prompt on the GPU against the same tokens on the CPU by it (a line through the two, scaled by the blocks
// it then times itself). The two in turn: timing.ts's roundsMs (a device that warms up or is loaded meanwhile
// falls on both alike); none if a stop came
async function timeBlocks(m: Model) {
  const { batch, seqLen } = m.plan, counts = [...new Set([Math.min(16, batch, seqLen), Math.min(batch, seqLen)])].filter((c) => c > 0);
  if (counts.length === 0) return [];
  const ms = await roundsMs(m, counts, (count) => block(m, count, 0, () => false, true));
  return stopping ? [] : counts.map((count, i) => ({ count, ms: ms[i] }));
}

// A block of count tokens at pos through the layers, its keys and values into plan.staging where wanted() still says
// so. timing (T148, timeBlocks): rows and angles of zeros instead of forward.ts's, and nothing written back. fresh
// (T271.2): the block goes on from the GPU's own state of the layers that keep one (stateIn)
async function block(m: Model, count: number, pos: number, wanted: () => boolean, timing = false, tokens?: number[], fresh = false) {
  const { device, plan } = m;
  if (!Number.isInteger(count) || count < 1 || count > plan.batch) {
    throw new Error(`block: invalid token count (${count}, batch=${plan.batch})`);
  }
  if (!Number.isInteger(pos) || pos < 0) {
    throw new Error(`block: invalid position (${pos})`);
  }
  // (T378.4: this module's record taken apart once: the layers' loop below reads locals. The cache after grow())
  const { norm, add, activation, normAdd, x, angles, anglesLocal, step, rows, turns, turnsLocal, activationGroup, quantizeXb,
    quantizeFfn, quantizeGate, unrotateRows, embedRows, embedGroups, positionsBias, layers, perLayer, scale, moe, extensions } = m.block;
  const perLayerPlan = plan.perLayer;
  const { head, headLocal, tableRows } = stageBlockInputs(m, count, pos, timing, tokens);
  const form = m.forms.form;
  if (!form || !layers) throw new Error("block form or layers not initialized");
  roomFor(m, pos + count);
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let invalid: GPUError | null = null, full: GPUError | null = null;
  try {
    if (!plan.direct) device.queue.writeBuffer(x, 0, rows, 0, count * plan.dim);
    device.queue.writeBuffer(angles, 0, turns, 0, count * head);
    if (anglesLocal && turnsLocal) device.queue.writeBuffer(anglesLocal, 0, turnsLocal, 0, count * headLocal);
    if (perLayer && tableRows) device.queue.writeBuffer(perLayer.rows, 0, tableRows);
    device.queue.writeBuffer(step, 0, new Uint32Array([count, pos, 0, 0]));
    const encoder = device.createCommandEncoder();
    // T545: the rows the convolution layers go on from (T271.2: and the linear-attention layers' states and rows)
    stateIn(m, encoder, pos, fresh);
    const pass = encoder.beginComputePass();
    const multiplied = (pieces: Product) => pieces.forEach((piece) => multiply(m, pass, form, piece.pipeline, piece.group, piece.rows, count));
    // a packed form reads its input quantized: once for the matrices that read the same one
    const quantized = (input: Quantizing) => form.packed && dispatch(pass, input.pipeline, input.group, input.x, count);
    // a bias added to a matrix's output (T153: Qwen2's q, k and v; T154: GPT-2's and GPT-NeoX's every matrix's)
    const biased = (bias: Added | undefined) => bias && dispatch(pass, add, bias.group, bias.x, count);
    if (embedRows) embedGroups?.forEach((group) => dispatch(pass, embedRows, group, 1, count));
    biased(positionsBias);
    if (unrotateRows) dispatch(pass, unrotateRows.pipeline, unrotateRows.group, unrotateRows.x, count);
    // (T334.1: a Gemma 4's inputs of every layer, of the embedded rows and the table's)
    if (perLayer && perLayer.project) {
      quantized(perLayer.quantizeStream);
      multiplied(perLayer.project);
      dispatch(pass, perLayer.pipeline, perLayer.group, plan.layers, count);
    }
    for (let l = 0; l < plan.blockLayers; l++) {
      const layer = layers[l];
      dispatch(pass, norm, layer.attentionNorm, 1, count);
      quantized(quantizeXb);
      // T568.2: the layer's kind's step (gpu/kinds.ts), which the last layer ends the block in
      const running = { pass, count, last: l === plan.blockLayers - 1, multiplied, quantized, biased, ffnNorm: () => dispatch(pass, norm, layer.ffnNorm, 1, count) };
      if (layer.step(running)) break;
      // T884.2.2: Sparse Attention block-level dispatch when bindings are attached
      if (extensions?.sparseAttn && extensions.bindings?.sparseAttn && m.block.cache && plan.kinds[l] === "attention") {
        const spPos = pos + count - 1;
        const numBlocks = Math.max(1, Math.ceil((spPos + 1) / extensions.sparseAttn.spec.block_size));
        for (const [pipe, group, dx, dy] of sparseAttnPasses(m, extensions.sparseAttn, {
          qIndexBuf: extensions.bindings.sparseAttn.qIndexBuf,
          kBlocksBuf: extensions.bindings.sparseAttn.kBlocksBuf,
          qBuf: m.block.q,
          kBuf: m.block.cache.keys[plan.places[l]],
          vBuf: m.block.cache.values[plan.places[l]],
          outBuf: m.block.xb,
          pos: spPos,
          numSelected: Math.min(extensions.sparseAttn.spec.top_blocks, numBlocks),
          selectedBuf: extensions.bindings.sparseAttn.selectedBuf,
          indexerWeights: extensions.bindings.sparseAttn.indexerWeights,
          autoRoute: extensions.bindings.sparseAttn.autoRoute,
          measuredGpuToCpuRatio: extensions.bindings.sparseAttn.measuredGpuToCpuRatio,
          forceBackend: extensions.bindings.sparseAttn.forceBackend,
          thresholds: extensions.bindings.sparseAttn.thresholds,
        })) {
          dispatch(pass, pipe, group, dx, dy);
        }
      }
      if (layer.attentionPost && normAdd) dispatch(pass, normAdd, layer.attentionPost, 1, count);
      if (!plan.parallel) dispatch(pass, norm, layer.ffnNorm, 1, count);
      const isDenseLayer = Boolean(moe?.moe.dense_layers?.includes(l));
      const mRouter = m.weights.matrices.moe_router?.pieces[0]?.layers[0]?.[0];
      const mw1 = m.weights.matrices.moe_w1?.pieces[0]?.layers[0]?.[0];
      const mw2 = m.weights.matrices.moe_w2?.pieces[0]?.layers[0]?.[0];
      const mw3 = m.weights.matrices.moe_w3?.pieces[0]?.layers[0]?.[0];
      if (moe && !isDenseLayer && mRouter && mw1 && mw2 && mw3) {
        const vecs = m.weights.vectors;
        const sw1 = m.weights.matrices.moe_shared_w1?.pieces[0]?.layers[0]?.[0];
        const sw2 = m.weights.matrices.moe_shared_w2?.pieces[0]?.layers[0]?.[0];
        const sw3 = m.weights.matrices.moe_shared_w3?.pieces[0]?.layers[0]?.[0];
        for (const [pipe, group, dx, dy] of moePasses(m, moe, {
          layer: l, tokens: count, xBuf: m.block.xb, routerBuf: mRouter,
          ...(vecs?.moeRouterBias ? { biasBuf: vecs.moeRouterBias } : {}),
          w1Buf: mw1, w2Buf: mw2, w3Buf: mw3,
          ...(vecs?.moeB1 ? { b1Buf: vecs.moeB1 } : {}),
          ...(vecs?.moeB2 ? { b2Buf: vecs.moeB2 } : {}),
          ...(vecs?.moeB3 ? { b3Buf: vecs.moeB3 } : {}),
          ...(sw1 && sw2 && sw3 ? { sharedW1Buf: sw1, sharedW2Buf: sw2, sharedW3Buf: sw3 } : {}),
          ...(vecs?.moeSharedGate ? { sharedGateBuf: vecs.moeSharedGate } : {}),
          outBuf: x, addResidual: true,
        })) {
          dispatch(pass, pipe, group, dx, dy);
        }
      } else {
        quantized(quantizeFfn);
        multiplied(layer.gate);
        if (layer.up) multiplied(layer.up);
        biased(layer.gateBias);
        dispatch(pass, activation, activationGroup, Math.ceil(plan.hidden / 64), count);
        quantized(quantizeGate);
        multiplied(layer.down);
        biased(layer.downBias);
      }
      if (layer.ffnPost && normAdd) dispatch(pass, normAdd, layer.ffnPost, 1, count);
      // T334.1: a Gemma 4's input of the layer (after the FFN, as the CPU's perLayer.ts), then its number
      if (layer.perLayer && perLayer && perLayerPlan && normAdd) {
        quantized(perLayer.quantizeStream);
        multiplied(layer.perLayer.gate);
        dispatch(pass, activation, layer.perLayer.activation, Math.ceil(perLayerPlan.width / 64), count);
        quantized(perLayer.quantizeGate);
        multiplied(layer.perLayer.projection);
        dispatch(pass, normAdd, layer.perLayer.post, 1, count);
      }
      // T884.2.2: MXFP4 prefill matmul, Gated Residuals, and Ergo per-dim gated residual dispatches
      if (extensions?.mxfp4 && extensions.bindings?.mxfp4) {
        const [pipe, group, dx, dy] = mxfp4MatmulPass(m, extensions.mxfp4, {
          blocksBuf: extensions.bindings.mxfp4.blocksBuf,
          scalesBuf: extensions.bindings.mxfp4.scalesBuf,
          xBuf: m.block.xb,
          yBuf: x,
          rows: extensions.bindings.mxfp4.rows,
          cols: extensions.bindings.mxfp4.cols,
          tokens: count,
          addResidual: extensions.bindings.mxfp4.addResidual ?? true,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.mxfp4 && extensions.bindings?.mxfp4Interleaved) {
        const [pipe, group, dx, dy] = mxfp4InterleavedPass(m, extensions.mxfp4, {
          rawBuf: extensions.bindings.mxfp4Interleaved.rawBuf,
          xBuf: m.block.xb,
          yBuf: x,
          rows: extensions.bindings.mxfp4Interleaved.rows,
          cols: extensions.bindings.mxfp4Interleaved.cols,
          tokens: count,
          expert: extensions.bindings.mxfp4Interleaved.expert,
          baseByteOffset: extensions.bindings.mxfp4Interleaved.baseByteOffset,
          addResidual: extensions.bindings.mxfp4Interleaved.addResidual ?? true,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.mlx4 && extensions.bindings?.mlx4) {
        const [pipe, group, dx, dy] = mlx4MatvecPass(m, extensions.mlx4, {
          wBuf: extensions.bindings.mlx4.wBuf,
          scalesBuf: extensions.bindings.mlx4.scalesBuf,
          biasesBuf: extensions.bindings.mlx4.biasesBuf,
          xBuf: m.block.xb,
          yBuf: x,
          rows: extensions.bindings.mlx4.rows,
          cols: extensions.bindings.mlx4.cols,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.mlaAttn && extensions.bindings?.mlaAttn && plan.kinds[l] === "attention") {
        const [pipe, group, dx, dy] = mlaAttnPass(m, extensions.mlaAttn, {
          qAbsBuf: extensions.bindings.mlaAttn.qAbsBuf,
          qRopeBuf: extensions.bindings.mlaAttn.qRopeBuf,
          kvCacheBuf: extensions.bindings.mlaAttn.kvCacheBuf,
          latentOutBuf: extensions.bindings.mlaAttn.latentOutBuf,
          nHeads: extensions.bindings.mlaAttn.nHeads,
          kvLoraRank: extensions.bindings.mlaAttn.kvLoraRank,
          qkRopeHeadDim: extensions.bindings.mlaAttn.qkRopeHeadDim,
          qkHeadDim: extensions.bindings.mlaAttn.qkHeadDim,
          pos: pos + count - 1,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.llama4Attn && extensions.bindings?.llama4Attn && plan.kinds[l] === "attention") {
        const [pipe, group, dx, dy] = llama4AttnPass(m, extensions.llama4Attn, {
          qBuf: m.block.q,
          kCacheBuf: extensions.bindings.llama4Attn.kCacheBuf,
          vCacheBuf: extensions.bindings.llama4Attn.vCacheBuf,
          outBuf: m.block.xb,
          pos: pos + count - 1,
          chunkSize: extensions.bindings.llama4Attn.chunkSize,
          isNope: extensions.bindings.llama4Attn.isNope,
          floorScale: extensions.bindings.llama4Attn.floorScale,
          attnScale: extensions.bindings.llama4Attn.attnScale,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.gatedResidual && extensions.bindings?.gatedResidual) {
        const [pipe, group, dx, dy] = gatedResidualPass(m, extensions.gatedResidual, {
          streamsIn: extensions.bindings.gatedResidual.streamsIn,
          sublayerOut: m.block.xb,
          betaBuf: extensions.bindings.gatedResidual.betaBuf,
          mixBuf: extensions.bindings.gatedResidual.mixBuf,
          streamsOut: extensions.bindings.gatedResidual.streamsOut,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.ergoResidual && extensions.bindings?.ergoResidual) {
        const [pipe, group, dx, dy] = ergoResidualPass(m, extensions.ergoResidual, {
          residualBuf: x,
          sublayerBuf: m.block.xb,
          normOutBuf: extensions.bindings.ergoResidual.normOutBuf,
          gateBuf: extensions.bindings.ergoResidual.gateBuf,
          useSigmoid: extensions.bindings.ergoResidual.useSigmoid,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.gatedResidual?.hcMixPipe && extensions.gatedResidual.hcCombinePipe && extensions.bindings?.hyperConnections) {
        const hc = extensions.bindings.hyperConnections;
        const [mixPipe, mixGroup, mixDx, mixDy] = hyperConnectionMixPass(m, extensions.gatedResidual, {
          streamsBuf: hc.streamsBuf,
          hcNormBuf: hc.hcNormBuf,
          hcDownInjectBuf: hc.hcDownInjectBuf,
          hcUpBuf: hc.hcUpBuf,
          hasInject: hc.hasInject,
          mixedOutBuf: hc.mixedOutBuf,
          injectOutBuf: hc.injectOutBuf,
        });
        dispatch(pass, mixPipe, mixGroup, mixDx, mixDy);
        const [combPipe, combGroup, combDx, combDy] = hyperConnectionCombinePass(m, extensions.gatedResidual, {
          streamsInBuf: hc.streamsBuf,
          sublayerOutBuf: m.block.xb,
          injectBuf: hc.injectOutBuf,
          streamsOutBuf: hc.streamsOutBuf,
        });
        dispatch(pass, combPipe, combGroup, combDx, combDy);
      }
      if (extensions?.ngramPle && extensions.bindings?.ngramPle) {
        const ple = extensions.bindings.ngramPle;
        const [pipe, group, dx, dy] = ngramPleStepPass(m, extensions.ngramPle, {
          hiddenBuf: x,
          pleEmbBuf: ple.pleEmbBuf,
          pleKvBuf: ple.pleKvBuf,
          pleConv1dBuf: ple.pleConv1dBuf,
          pleNormsBuf: ple.pleNormsBuf,
          convStateBuf: ple.convStateBuf,
          outBuf: ple.outBuf,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.mamba2 && extensions.bindings?.mamba2) {
        const mb = extensions.bindings.mamba2;
        const [pipe, group, dx, dy] = mamba2StepPass(m, extensions.mamba2, {
          xBuf: m.block.xb,
          bBuf: mb.bBuf,
          cBuf: mb.cBuf,
          dtBuf: mb.dtBuf,
          aLogBuf: mb.aLogBuf,
          skipDBuf: mb.skipDBuf,
          stateBuf: mb.stateBuf,
          outBuf: x,
          nHeads: mb.nHeads,
          headDim: mb.headDim,
          stateDim: mb.stateDim,
          nGroups: mb.nGroups,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (extensions?.extended?.wkv7Step && extensions.bindings?.rwkv7) {
        const rw = extensions.bindings.rwkv7;
        const [pipe, group, dx, dy] = wkv7StepPass(m, extensions.extended.wkv7Step, {
          stateBuf: rw.stateBuf,
          wBuf: rw.wBuf,
          kkBuf: rw.kkBuf,
          aBuf: rw.aBuf,
          vBuf: rw.vBuf,
          kTildeBuf: rw.kTildeBuf,
          rBuf: rw.rBuf,
          yBuf: x,
          nHeads: rw.nHeads,
          headDim: rw.headDim,
        });
        dispatch(pass, pipe, group, dx, dy);
      }
      if (layer.scale && scale) dispatch(pass, scale, layer.scale, Math.ceil(plan.dim / 64), count);
    }
    pass.end();
    // (T210: a model on the GPU alone keeps them there: nothing comes back)
    if (!plan.direct) keysOut(m, encoder, pos, count);
    device.queue.submit([encoder.finish()]);
  } finally {
    [invalid, full] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
  }
  const diag = formatGpuScopeError("block dispatch", invalid, full);
  if (diag) throw new Error(`the GPU refused a block (${diag})`);
  if (plan.direct) await device.queue.onSubmittedWorkDone();
  else await keysBack(m, () => !timing && wanted());
}

export {
  prepare, bindLayers, grow, roomFor, keysIn, timeBlocks, block, keysOut, keysBack, stateIn,
  BATCH_CLASSIFIER_WGSL, prepareBatchLogits, runBatchClassifier, destroyBatchLogits, computeBatchLogitsCpu,
};

export type { Block, Quantizing, Kept, BatchLogitsState };
