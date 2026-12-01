// tests/fakes/gpu-model.ts (T465.3, moved out of tests/gpu/gpu-forms-check.ts)
// A made-up model opened on the stand-in WebGPU (tests/fakes/webgpu.ts) as the model's GPU worker opens one (openDevice,
// handed, upload, block.ts's prepare), with the dispatches of the checks that choose its forms answered as the shaders
// would (tests/fakes/gpu-answers.ts, whose arithmetic is tests/gpu/gpu_answers.py's): the prompt's attention, the
// quantization, every tiled form and its texts of llama.cpp's blocks, and (T465.3) a token's attention. For the checks
// that run those parts: gpu-forms-check.ts, gpu-tokens-check.ts.
//
//   const { m, answers } = await opened({ model, features, spoil, weights })
//
// T642.4, costs: the ms a dispatch takes, by its pipeline (costs({ code, constants }): its WGSL and its override constants), read by a clock that goes on by the
// dispatches of each submission as it is submitted (made()'s now, which opened() hands to openDevice(): the clock of
// the worker's timings that choose a form, and start()'s). Without costs the worker reads performance.now. fallback:
// false, an adapter that is no fallback (forms.ts's and tokenattention.ts's n doubled and PAIRS pairs, BLOCK_ROUNDS
// rounds: every pass answered too, so the costs are best large). Simpler than a GPU: the same ms for every dispatch of a
// pipeline whatever its size, the dispatches recorded since the last submission are charged at the next one (a
// command buffer encoded and not submitted at once would be charged to another: the timings submit what they encode),
// no queue, no noise, no heat. overhead: ms a submission costs once for each pipeline it dispatches, whatever the
// number of its passes (a real submission has such a cost: timeForms' and tokenattention.ts' difference of n and 2n
// passes is there to cancel it, and a check of the difference gives the form it hurts a large one).
//
// The same as the worker's: the plan as forward/gpuside.ts hands one (tests/fakes/gpu-plans.ts's), the device's
// options of each form. Simpler: a fallback adapter that the plan allows (where fallback is not false) (forms.ts and tokenattention.ts time each right
// one by a pair of one pass there: every pass of a timing would be answered too), whose timing is no device's.
import { runtimeUrl } from "../tree.ts";
import { standIn } from "./webgpu.ts";
import { MODELS, planned, plausible } from "./gpu-plans.ts";
import { gpuAnswers } from "./gpu-answers.ts";

// (the worker's global, as a worker has it)
(globalThis as any).self = globalThis;
globalThis.postMessage = () => {};
const device_ = await import(runtimeUrl("gpu/device.ts"));
const { upload } = await import(runtimeUrl("gpu/weights.ts"));
const block_ = await import(runtimeUrl("gpu/block.ts"));
const { ENGINE } = await import(runtimeUrl("shaders/engine.ts"));
const { flashShape } = await import(runtimeUrl("shaders/attention.ts"));
const { flashVecShape } = await import(runtimeUrl("shaders/attentionvec.ts"));
const { devicePromptForms, deviceFeatures } = await import(runtimeUrl("shaders/key.ts"));
const { BLOCK_PACKINGS } = await import(runtimeUrl("shaders/common.ts"));
const { SUPERBLOCKS } = await import(runtimeUrl("shaders/superblocks.ts"));

// a made-up model on the stand-in (model: one of tests/fakes/gpu-plans.ts's MODELS, a Llama where not said), its forms answered; spoil: a model to put in place of one ("attention", "form",
// "quantize") or null. T465.2: weights, its matrices' own: "ternary" (all of them), or two types of llama.cpp's blocks,
// those of w2's two layers (the one matrix of rows of 256: dim is 128), the plan's codebooks the converter's after the
// checkpoint; spoil.block: a maker of a block type's model, given the right one and the type
// (a model in place of the right one: of the attention, of its f16 or subgroups texts alone (halves), of the quantization,
// of a token's attention by parts (vec) and of their reduce;
// form and block: makers given the right one, and the block's type)
type Answer = (entries: any[], x: number, y: number) => void;
type Spoil = { attention?: Answer; halves?: Answer; quantize?: Answer; vec?: Answer; reduce?: Answer; sample?: Answer; embed?: Answer; normQuantize?: Answer; headNorm?: Answer; normAdd?: Answer; bias?: Answer; layerNorm?: Answer; gelu?: Answer;
  SHORT_CONV?: Answer; CONV_STATE?: Answer; DELTA_GATES?: Answer; DELTA_CONV?: Answer; DELTA_CONV_STATE?: Answer; DELTA_NET?: Answer; SWIGLU?: Answer;
  OUTPUT_GATE?: Answer; TAKE_OUTLIERS?: Answer; TERNARY_COLUMNS?: Answer; embedBlocks?: Answer; fused?: (right: Answer, output: string) => Answer;
  dp4a?: (right: Answer, output: string) => Answer; form?: (right: Answer) => Answer; block?: (right: Answer, packing: string) => Answer };
// (T465.6.5, outliers: the final norm's outlier channels, T92's, 3, 40 and 77: a classifier multiplied apart)
// (T465.6.5, blocks: a type of llama.cpp's blocks by a matrix's name, or "classifier" for the table: the wide Llama's)
// (T465.6.5, direct: a model on the GPU alone, its plan as forward/alone.ts makes one: its tables the checkpoint's)
type Opened = { model?: string; features?: string[]; spoil?: Spoil; weights?: "ternary" | string[] | null; sane?: boolean; outliers?: boolean; blocks?: Record<string, string>;
  direct?: boolean; costs?: (pipeline: { code: string; constants?: Record<string, number> }) => number;
  overhead?: (pipeline: { code: string; constants?: Record<string, number> }) => number; fallback?: boolean;
  // (T296: what the page kept of an earlier visit, the plan's: the worker takes it where its key is this device's)
  remembered?: Record<string, string> };
// (T465.5) the stand-in device with a made-up model's plan and memory, and the answers of every form the device may
// check (registered before the worker makes its record: start.ts makes it in openDevice()); opened() and start's check
export async function made({ model = "llama", features = [], spoil = {}, weights = null, sane = false, outliers = false, blocks = {}, direct = false, costs, overhead, fallback = true, remembered }: Opened = {}) {
  const answers = await gpuAnswers();
  const { flashTile, quantize, tiled } = answers;
  // (a fallback adapter, which the plan allows as the tests' gpuForce does: forms.ts times each right form by one pair of
  // one pass there, and every pass of a timing would be answered too)
  const { device, adapter, lose, calls } = standIn({ fallback, language: ["packed_4x8_integer_dot_product", "subgroup_id"], answer: answers.answer });
  // (T642.4: the clock, its time the costs of the dispatches submitted so far; reads, how many times it was read)
  let time = 0, counted = 0;
  const clock = { reads: 0, now: costs ? () => (clock.reads++, time) : undefined };
  if (costs) {
    device.onSubmit = () => {
      // (overhead: a submission's own, once for each pipeline it dispatches, whatever the number of passes: what n and 2n passes cancel)
      const pipelines = new Set();
      for (; counted < calls.length; counted++) if (calls[counted][0] === "dispatch") { time += costs(calls[counted][1]); pipelines.add(calls[counted][1]); }
      for (const pipeline of pipelines) time += overhead?.(pipeline as any) ?? 0;
    };
  }
  for (const feature of features) device.features.add(feature);
  const { plan, bytes } = planned(MODELS[model], direct);
  plan.force = { fallback: true };
  if (remembered) plan.remembered = remembered;
  if (outliers) Object.assign(plan.tokens, { outliers: true, channels: [3, 40, 77] });
  // (a ternary matrix in the place of an int8 one, which has room for it: a quarter of the bytes and its scales)
  if (weights === "ternary") for (const matrix of Object.values(plan.matrices)) Object.assign(matrix as object, { packing: "ternary", ternary: true });
  // (T465.6.3: and its table, as a ternary checkpoint's: a token's classifier is read in the form's packing)
  if (weights === "ternary") Object.assign(plan.tokens.classifier, { packing: "ternary", ternary: true });
  // (no codebooks where no type is an IQ one: a Q4_K_M's plan has none, T465.2's review)
  if (Array.isArray(weights)) Object.assign(plan.matrices.w2, { packing: "layers", packings: weights });
  for (const [name, packing] of Object.entries(blocks)) Object.assign(name === "classifier" ? plan.tokens.classifier : plan.matrices[name], { packing });
  const types = [...(Array.isArray(weights) ? weights : []), ...Object.values(blocks)];
  const codebooks = types.some((type) => type.startsWith("IQ")) ? answers.codebooks() : null;
  const memory = { buffer: new SharedArrayBuffer(bytes + (codebooks?.length ?? 0)) };
  new Uint8Array(memory.buffer).forEach((_, i, all) => { all[i] = (i * 131 + 7 * (i >> 8) + 89) & 255; });
  if (codebooks) {
    new Uint8Array(memory.buffer).set(codebooks, bytes);
    plan.codebooks = bytes;
  }
  // (T465.4, sane: numbers a model could have where a check computes with the model's own: a token's layer; T465.6.3:
  // and each block of w2's its float16 scales drawn small, as forms.ts's check draws them: SUPERBLOCKS' scale())
  if (sane) {
    plausible(plan, memory);
    // (T465.6.5: the outlier channels of the final norm as large as a model's, 9 times the others: make_ternary.py's)
    if (outliers) for (const c of plan.tokens.channels) new Float32Array(memory.buffer, plan.tokens.final, plan.dim)[c] *= 9;
    // (each block of a matrix of blocks, of every layer, and of a table of blocks)
    const drawnScales = (packing: string, at: number, rows: number, n: number) => {
      const view = new Uint8Array(memory.buffer, at, (rows * n) / 256 * SUPERBLOCKS[packing].bytes);
      for (let byte = 0, i = 0; byte < view.length; byte += SUPERBLOCKS[packing].bytes, i++) SUPERBLOCKS[packing].scale(view, byte, 0x1400 | (i * 37 % 1024));
    };
    if (Array.isArray(weights)) weights.forEach((packing, l) => drawnScales(packing, plan.matrices.w2.layers[l][0], plan.matrices.w2.rows, plan.matrices.w2.n));
    for (const [name, packing] of Object.entries(blocks)) {
      if (name === "classifier") drawnScales(packing, plan.tokens.classifier.at[0], plan.tokens.classifier.rows, plan.tokens.classifier.n);
      else for (const [at] of plan.matrices[name].layers) drawnScales(packing, at, plan.matrices[name].rows, plan.matrices[name].n);
    }
  }
  // the attention's texts the device may make (forms.ts's options), the quantization, and every form's text (the model's
  // own forms: a copy of device.ts's ownOf, which is not exported, of the weights asked for)
  const own = weights === "ternary" ? "ternary" : types.length ? "blocks" : null;
  const { subgroupMinSize: subgroupMin, subgroupMaxSize: subgroupMax } = adapter.info;
  const limits = { memory: device.limits.maxComputeWorkgroupStorageSize, threads: Math.min(device.limits.maxComputeInvocationsPerWorkgroup, device.limits.maxComputeWorkgroupSizeX),
    subgroupMin, subgroupMax };
  for (const half of [false, true]) {
    for (const subgroups of [false, true]) {
      const shape = flashShape({ headSize: plan.headSize, half, subgroups, ...limits });
      // (spoil.halves: the f16 or subgroups texts alone, the device's first option)
      if (!shape.none) answers.add(ENGINE.flashTile(shape), ((half || subgroups) && spoil.halves) || spoil.attention || flashTile(plan.headSize));
    }
  }
  // (T465.3: a token's attention, llama.cpp's decode form with subgroups and without: tokenattention.ts's candidates)
  for (const subgroups of [false, true]) {
    const shape = flashVecShape({ headSize: plan.headSize, subgroups, threads: limits.threads, subgroupMin, subgroupMax });
    if (shape.none) continue;
    answers.add(ENGINE.flashVec(shape), spoil.vec ?? answers.flashVec(plan.headSize));
    answers.add(ENGINE.flashVecReduce(shape), spoil.reduce ?? answers.flashVecReduce);
  }
  // (T465.4: a token's step: its row of the embedding, every fused matrix's text, the sampler)
  answers.add(ENGINE.EMBED, spoil.embed ?? answers.embed);
  answers.add(ENGINE.EMBED_TERNARY, answers.embedTernary);
  // (T465.6.5: a prompt's rows of a model on the GPU alone, and a prompt's RoPE)
  answers.add(ENGINE.EMBED_ROWS, answers.embedRows);
  answers.add(ENGINE.ROPE, answers.rope);
  // (T465.6.5: a token's row of a table of each type of llama.cpp's blocks)
  for (const packing of BLOCK_PACKINGS) answers.add(ENGINE.embedBlocks({ weights: packing, rows: false }), spoil.embedBlocks ?? answers.embedBlocks({ weights: packing }));
  for (const input of ["norm", "plain"]) {
    for (const output of ["rope", "add", "swiglu", "write", "geglu", "geglu_erf"]) {
      for (const subgroups of [false, true]) {
        const right = answers.fusedMatVec({ norm: input === "norm", output });
        answers.add(ENGINE.fusedMatVec({ input, output, subgroups }), spoil.fused ? spoil.fused(right, output) : right);
      }
    }
  }
  answers.add(ENGINE.SAMPLE, spoil.sample ?? answers.sample);
  answers.add(ENGINE.RMSNORM, answers.rmsnorm());
  // (T465.6: a Qwen3's norms of the heads, a Gemma 3's norms behind, a Qwen2's biases, RoPE apart from the matrix)
  answers.add(ENGINE.HEAD_NORM, spoil.headNorm ?? answers.rmsnorm({ inPlace: true }));
  answers.add(ENGINE.RMSNORM_ADD, spoil.normAdd ?? answers.rmsnorm({ add: true }));
  answers.add(ENGINE.ADD, spoil.bias ?? answers.bias);
  answers.add(ENGINE.TOKEN_ROPE, answers.tokenRope);
  // (T465.6.4: an LFM2's convolution layers, a Qwen3.5's linear-attention layers, SwiGLU apart)
  for (const [name, model] of [["SHORT_CONV", answers.shortConv], ["CONV_STATE", answers.convState], ["DELTA_GATES", answers.deltaGates],
    ["DELTA_CONV", answers.deltaConv], ["DELTA_CONV_STATE", answers.deltaConvState], ["DELTA_NET", answers.deltaNet], ["SWIGLU", answers.swiglu], ["GEGLU", answers.geglu], ["OUTPUT_GATE", answers.outputGate],
    ["GEGLU_ERF", answers.gegluErf], ["HEAD_GATE", answers.headGate],
    ["TAKE_OUTLIERS", answers.takeOutliers], ["TERNARY_COLUMNS", answers.ternaryColumns]]) {
    answers.add((ENGINE as any)[name as any], (spoil as any)[name as any] ?? model);
  }
  // (T465.6.2: GPT-2's and GPT-NeoX's LayerNorms and GELU)
  answers.add(ENGINE.LAYER_NORM, spoil.layerNorm ?? answers.layerNorm);
  answers.add(ENGINE.GELU, spoil.gelu ?? answers.gelu);
  answers.add(ENGINE.NORM_QUANTIZE, spoil.normQuantize ?? answers.normQuantize);
  // (the prompt's and a token's quantization: block.ts's pipeline of this text. A rotated basis's ROTATE_QUANTIZE is not
  // answered: no check here runs one, and its codes would stay 0)
  answers.add(ENGINE.QUANTIZE, spoil.quantize ?? quantize);
  // (T465.6.3: and of ternary weights and of each type of llama.cpp's blocks)
  for (const packing of ["int8", "ternary", ...BLOCK_PACKINGS]) {
    for (const output of ["rope", "add", "swiglu", "write", "geglu", "geglu_erf"]) {
      const right = answers.dp4a({ output, weights: packing });
      answers.add(ENGINE.fusedDp4aMatVec({ output, weights: packing }), spoil.dp4a ? spoil.dp4a(right, output) : right);
    }
  }
  // (spoil.form: a maker of each form's model, given the right one)
  for (const form of devicePromptForms(deviceFeatures(device), device.limits, own)) {
    const right = tiled({ packed: form.packed, packing: form.ternary ? "ternary" : "int8", tile: form.tile });
    answers.add(form.code, spoil.form ? spoil.form(right) : right);
    // (T465.2: and each text of a type of llama.cpp's blocks beside it)
    for (const [packing, code] of Object.entries(form.blocks ?? {})) {
      const block = tiled({ packed: true, packing, tile: form.tile });
      answers.add(code as string, spoil.block ? spoil.block(block, packing) : block);
    }
  }
  return { answers, device, adapter, plan, memory, lose, clock, calls };
}
// (calls: what the device was asked, the stand-in's: T296 counts the pipelines compiled)
export async function opened(options: Opened = {}) {
  const { answers, plan, memory, clock, calls } = await made(options);
  const m = await device_.openDevice(plan, undefined, clock.now);
  device_.handed(memory, plan);
  await upload(m);
  await block_.prepare(m);
  return { m, answers, clock, calls };
}

// (T465.4) the block's layers bound with the prompt's form chosen, and its cache made, as start.ts has them before a
// token's forms are chosen
export function blockMade(m: { forms: unknown }) {
  block_.bindLayers(m);
  block_.grow(m, 16);
}
