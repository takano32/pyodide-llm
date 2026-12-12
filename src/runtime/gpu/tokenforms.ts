import { stagingPoolFor } from "./pipeline-cache.ts";
// The forms of a token's layer checked on the model's own weights against JavaScript (T152), timed and chosen.
// (T352: a module of the model's GPU worker, gpu.ts, which a bundler links it into: T367.3)

import { STORAGE, COPY_DST, COPY_SRC, MAP_READ, rowBytes, stopping, within, isLate, buffer, uniform, readBack, validated, pipelineOf, bind, dispatch, whyOf } from "./device.ts";
import { tablesOf } from "./weights.ts";
import { PACKINGS, packingAt, blocksOf } from "./packings.ts";
import { floatOfHalf } from "../shaders/halves.ts";
import { roomFor } from "./block.ts";
import { roundsMs } from "./timing.ts";
import { chooseTokenAttention } from "./tokenattention.ts";
import { tokenCandidates, prioritizeTokenForms, floatHead, tokenShape, tokenCodes, tokenBuffers } from "./tokens.ts";
import { tokenPass, tokenStep, runTokens } from "./tokenrun.ts";
import { GROUP } from "../shaders/common.ts";
import { quantizedLikeCpu } from "../shaders/prompt.ts";
import { CODEBOOK_BYTES, SUPERBLOCKS } from "../shaders/superblocks.ts";
import { ORT_DP4A_MATVEC_ROWS, fusedParams } from "../shaders/fused.ts";
import { ENGINE } from "../shaders/engine.ts";
import { samplingState, samplingSettings } from "../shaders/run.ts";
// T969.3: minimal local GPU-head sanity check (Python SSOT is src/python/engine/sampler.py)
function gpuCheckArgmax(logits: ArrayLike<number>): number {
  let best = -Infinity, first = 0;
  for (let i = 0; i < logits.length; i++) if (logits[i] > best) [best, first] = [logits[i], i];
  return first;
}
function gpuCheckFinite<L extends ArrayLike<number>>(logits: L): L {
  let best = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (Number.isNaN(logits[i])) best = NaN;
    else if (logits[i] > best) best = logits[i];
  }
  if (!Number.isFinite(best)) throw new Error(`the largest logit is ${best}: non-finite logits (T195)`);
  return logits;
}
function gpuCheckPenalize(logits: Float32Array, history: readonly number[], penalty: number, presence = 0, written = Infinity): void {
  if (penalty === 1 && !(presence > 0)) return;
  const f = Math.fround, p = f(penalty), less = presence > 0 ? f(presence) : 0;
  const win = history.slice(-64), sampled = new Set(written > 0 ? win.slice(-Math.min(written, 64)) : []);
  for (const token of new Set(win)) {
    if (!Number.isInteger(token) || token < 0 || token >= logits.length) continue;
    const v = logits[token];
    logits[token] = f((penalty === 1 ? v : v > 0 ? f(v / p) : f(v * p)) - (sampled.has(token) ? less : 0));
  }
}
function gpuCheckWalk(logits: ArrayLike<number>, temperature: number, topp: number, topk = 0, minp = 0) {
  if (!Number.isFinite(temperature) || temperature <= 0) throw new Error(`gpuCheckWalk: invalid temperature (${temperature})`);
  const f = Math.fround, best = logits[gpuCheckArgmax(gpuCheckFinite(logits))];
  const nucleus = topp > 0 && topp < 1, lowest = nucleus ? f(best - f(f(temperature) * f(16.118095))) : -3.4028234663852886e38, inv = f(1 / f(temperature));
  const probs: number[] = [], index: number[] = [];
  for (let i = 0; i < logits.length; i++) if (logits[i] >= lowest) { probs.push(f(f(logits[i] - best) * inv)); index.push(i); }
  const simd = probs.length - (probs.length % 4);
  for (let k = 0; k < probs.length; k++) probs[k] = probs[k] < -87 ? (k < simd ? f(Math.exp(-87)) : 0) : f(Math.exp(probs[k]));
  let total = 0, top = 0;
  for (const p of probs) { total += p; top = Math.max(top, p); }
  const cmp = (a: number, b: number) => probs[b] - probs[a] || index[a] - index[b];
  let order = probs.map((_, k) => k);
  const narrowed = topk > 0 && topk < probs.length;
  if (narrowed) { order = order.sort(cmp).slice(0, topk); total = order.reduce((s, k) => s + probs[k], 0); }
  const least = minp > 0 ? f(Math.min(f(minp), 1) * top) : 0;
  let last = order.length - 1;
  if (nucleus || narrowed) {
    const cutoff = nucleus ? Math.min(((1 - f(topp)) / (order.length > 1 ? order.length - 1 : 1)) * total, top) : 0;
    order = order.filter((k) => probs[k] >= cutoff && probs[k] >= least).sort(cmp);
    const limit = nucleus ? f(topp) * total : Infinity;
    let s = 0;
    last = order.length - 1;
    for (let k = 0; k < order.length; k++) { s += probs[order[k]]; if (s >= limit) { last = k; break; } }
  } else if (minp > 0) {
    order = order.filter((k) => probs[k] >= least);
    last = order.length - 1;
  }
  const tokens: number[] = [], cumulative: number[] = [];
  let s = 0;
  for (let k = 0; k <= last; k++) { s += probs[order[k]]; tokens.push(index[order[k]]); cumulative.push(s); }
  return { tokens, cumulative, mass: s };
}
import { referenceOf, heldFloats, largest, off, checkCandidates, checkRows } from "./reference.ts";
import type { Model } from "./device.ts";
import type { TablePiece } from "./weights.ts";
import type { TokenForm } from "./tokens.ts";
import type { Table, TokensChosen, Tried } from "../contracts/gpu/protocol.ts";

// T466: this module's two records: m.tokens, what tokens.ts's tokenBuffers() made, and m.tokenForm, the form of a
// token's layer chosen here with its ms a step and what each form came to (null until chooseTokens() has them, and
// where no form is right: T467, the record may also be unset then)
type TokenChoice = { form: TokenForm | null; ms: number | undefined; forms: Tried[] | null };
// T156, T210: what a model on the GPU alone reads back for the check (firstLayer(), tableRows()); nothing of another
type Back = { firstLayer?: Awaited<ReturnType<typeof firstLayer>>; tableRows?: Awaited<ReturnType<typeof tableRows>> };

// The forms of a token this device can make, compiled, checked and (where more than one is right) timed; the fastest
// taken (m.tokenForm.form), with what each came to (m.tokenForm.forms) and its ms a step (m.tokenForm.ms). plan.remembered.tokens: the
// one the page kept for this adapter, alone where it is still right here. plan.force.tokens (tests): that form alone;
// plan.force.quick: the first right one, untimed. Throws where none is right (the tokens then stay on the CPU)
// T378.4, T466: m.tokens and m.tokenForm are this module's to set, and no other's: a token's buffers and pipelines
// (tokens.ts's tokenBuffers() makes them) and the form of its layer chosen here (its attention is m.tokenAttention,
// tokenattention.ts's); no form where none is right (T467: a choice that throws leaves the record, or none, without
// a form, which every reader asks for: tokensSaid() says null, requests.ts's generate() refuses)

export function validateParallelResidualGpuTokens(plan: { parallel: boolean; layerNorm: boolean; vectors: { attentionPost?: unknown } }): void {
  if (!plan.parallel) return;
  if (!plan.layerNorm) throw new Error("a parallel residual without LayerNorm is not on the GPU's tokens");
  if (plan.vectors.attentionPost) {
    throw new Error("a parallel residual with post-attention norm cannot share xb on the GPU's tokens");
  }
}

async function chooseTokens(m: Model) {
  const { plan } = m;
  // T154/T1193: guard parallel residual GPU token dispatch order & xb buffer aliasing
  validateParallelResidualGpuTokens(plan);
  const made = await tokenBuffers(m);
  await chooseTokenAttention(m);
  if (stopping) return;
  m.tokens = { ...made };
  m.tokenForm = { form: null, ms: undefined, forms: null };
  // T156: the first layer's matrices of a model on the GPU alone are not in the shared memory: checkTokens reads them
  // back from the GPU (T210: and the rows of the tables it reads). (The review of T156: they go as this returns: the
  // first layer stayed in this worker for the whole visit, 113 MB of Llama 3.2 3B, 245 MB of Llama 3.1 Swallow 8B)
  const back: Back = plan.direct ? { firstLayer: await within(firstLayer(m), "reading the first layer back"),
    tableRows: await within(tableRows(m), "reading the tables' rows back") } : {};
  // (T547.3.6, T547.3.3's review: each type of llama.cpp's blocks of a token's matrices first, on random blocks: the
  // first layer's check below reads the types of the first layer alone)
  const blocksWrong = await within(checkTokenBlocks(m), "checking a token's matrices of llama.cpp's blocks");
  if (blocksWrong) throw new Error(`no layer of a token is right on this GPU (${blocksWrong})`);
  const { forms, kept } = prioritizeTokenForms(tokenCandidates(m), plan.force.tokens, m.remembered?.tokens);
  const right: TokenForm[] = [], tried: Tried[] = [];
  for (const candidate of forms) {
    // the remembered one right: no other is compiled or timed (as the matrices, T148)
    if ((plan.force.quick || (kept && right[0]?.name === kept.name)) && right.length) break;
    const form: TokenForm = { ...candidate, pipes: {} }, compiled = new Map<string, GPUComputePipeline>();
    try {
      for (const [key, code] of tokenCodes(form, tokenShape(m))) {
        let pipe = compiled.get(code);
        if (!pipe) {
          pipe = await within(validated(m, () => pipelineOf(m, code)), `compiling ${form.name}`);
          compiled.set(code, pipe);
        }
        form.pipes[key] = pipe;
      }
      const wrong = await within(checkTokens(m, form, back), `checking ${form.name}`);
      if (wrong) tried.push({ name: form.name, none: `wrong: ${wrong}` });
      else right.push(form);
    } catch (error) {
      if (isLate(error)) throw error;
      tried.push({ name: form.name, none: whyOf(error) });
    }
    if (stopping) return;
  }
  if (!right.length) {
    throw new Error(`no layer of a token is right on this GPU (${tried.map((f) => `${f.name}: ${f.none}`).join("; ") || `none named ${plan.force.tokens}`})`);
  }
  const ms: (number | undefined)[] = plan.force.quick ? right.map(() => undefined) : await within(timeTokens(m, right), "timing a token");
  const best = ms.reduce((b: number, t, i) => (t !== undefined && (ms[b] === undefined || t < ms[b]) ? i : b), 0);
  m.tokenForm.form = right[best];
  m.tokenForm.ms = ms[best];
  m.tokenForm.forms = [...tried, ...right.map((form, i) => ({ name: form.name, ms: ms[i], ...(kept && form.name === kept.name ? { remembered: true } : {}) }))];
}

// what "ready" says of a token here: the form of its layer chosen and its ms a step, what each form came to, the pieces
// of the classifier, the attention and what each of those came to; null where the tokens stay on the CPU
function tokensSaid(m: Model): TokensChosen | null {
  const chosen = m.tokenForm, tables = m.weights.tables, ta = m.tokenAttention;
  return chosen?.form && chosen.forms && tables && ta
    ? { form: chosen.form.name, ms: chosen.ms, forms: chosen.forms, remembered: chosen.forms.some((f) => f.remembered), pieces: tables.classifier.length,
      attention: ta.attention.name, attentions: ta.attentions } : null;
}

// ms a step of each form: runs of plan.tokens.most steps a submission from position 0 (a made-up state, the settings
// of the list's sampled models, T151's), the forms in turn (timing.ts's roundsMs), the median of each over its
// steps. The runs write the GPU's own keys
// and values of those positions, which hold nothing of forward.ts's yet (as timeBlocks)
async function timeTokens(m: Model, forms: TokenForm[]) {
  const g = m.tokens;
  if (!g) throw new Error("missing token buffers");
  const most = g.most;
  const state = samplingState({ token: 1, pos: 0, history: [1] });
  const settings = samplingSettings({ vocab: g.vocab, temperature: 0.7, topp: 0.9, penalty: 1.1 });
  const randoms = new Float32Array(most).map(() => Math.fround(Math.random()) % 1);
  roomFor(m, most);
  const ms = await roundsMs(m, forms, (form) =>
    runTokens(m, tokenStep(m, form, most), { count: most, pos: 0, state, settings, randoms }));
  return ms.map((each) => each / most);
}

// ---- T152's check of a form on the model's own weights, against JavaScript (the drivers, the subgroups and the
// packed dot differ from device to device, and only the device can say):
//   1. EMBED of a token of the second half of the vocabulary and the first layer at position 1 (the cache's row 0 of random
//      float16), the stream h and the keys and values of position 1 read back: against JavaScript's layer in float64
//      (the weights read from the shared memory as forward.ts holds them: int6 widened by shaders/steps.ts's sixValues; RoPE
//      from the CPU's tables; the keys and values rounded to float16 where the attention reads them (T225's review: the
//      device's own float16 where it is a neighbour of the float64 value, heldFloats; else the nearest); on DP4A each
//      matrix's input quantized as quantize_x quantizes it, in float32). The stream: no farther than LAYER_LINE of the
//      largest change the layer made; the keys and values no farther than it of their largest. A wrong row, group,
//      head, angle or scale is a tenth and more off; on DP4A a value quantized to the other side of a rounding moves
//      the layer by about 1e-3 (T175), and so its lines are DP4A_LINE.
//   2. the head on a made-up stream (±2), greedy: the logits of every 256th row (and the last) against JavaScript's,
//      no farther than LOGITS_LINE of their largest (DP4A: DP4A_LINE), and the id SAMPLE chose the first largest of the
//      GPU's own logits; then sampled (temperature 0.8, top-p 0.9, penalty 1.3 on a history that holds that id, a
//      random number of 0.7): the logits SAMPLE penalized in place as penalizeLikeCpu penalizes the greedy ones
//      (within 1e-6), and the id one that the CPU's walk (walkLikeCpu) over those logits reaches within 1e-4 of the
//      random number's share of the mass (T151's line: the GPU's exp and its float32 sums).
// The reason it is wrong, or null.
const LAYER_LINE = 2e-3, LOGITS_LINE = 1e-3, DP4A_LINE = 2e-2;
// (the reference takes the device's own float16 of a key or value where it is one of the value's neighbours: T225's
// review, reference.ts's heldFloats)
// T156: the first layer's matrices, { name: [values, scales] } as the bytes of their rows (rowBytes: int8, or T232
// ternary codes) and a Float32Array each, read back from their buffers (a piece after another: the rows in order)
async function firstLayer(m: Model) {
  const out: { [name: string]: [Uint8Array<ArrayBuffer>, Float32Array<ArrayBuffer>] } = {};
  for (const [name, matrix] of Object.entries(m.weights.matrices)) {
    // (T547.3.1: the first layer's packing, where each layer has its own)
    const held = { n: matrix.n, packing: packingAt(matrix, 0) }, row = rowBytes(held), perRow = PACKINGS[held.packing].scales(matrix.n), rows = matrix.pieces.reduce((sum, piece) => sum + piece.rows, 0);
    const values = new Uint8Array(rows * row), scales = new Float32Array(rows * perRow);
    for (const piece of matrix.pieces) {
      const [v, s] = piece.layers[0], valueBytes = piece.rows * row, scaleBytes = piece.rows * perRow * 4;
      values.set(new Uint8Array(await readBack(m, v.buffer ?? v, valueBytes, v.offset ?? 0)), piece.first * row);
      if (s && perRow) scales.set(new Float32Array(await readBack(m, s.buffer ?? s, scaleBytes, s.offset ?? 0)), piece.first * perRow);
    }
    out[name] = [values, scales];
  }
  return out;
}
// T210: those rows of the tables of a model on the GPU alone, which are there only: { embedding, classifier }, Maps of
// a row to [the bytes of its values (rowBytes: int8, or T232 ternary codes), its scales], read back in one copy each
// (a row of a piece at a time)
async function tableRows(m: Model) {
  const tokensPlan = m.plan.tokens, tables = m.weights.tables;
  if (!tokensPlan || !tables) throw new Error("missing token tables");
  const vocab = tokensPlan.classifier.rows, specs = tablesOf(m.plan);
  const read = async (pieces: TablePiece[], spec: Table, rows: number[]) => {
    if (rows.length === 0) return new Map<number, [Uint8Array<ArrayBuffer>, Float32Array<ArrayBuffer>]>();
    // (T547.3.7: a row of llama.cpp's blocks need not be whole words, which a copy moves: the words around it, a slot
    // each, and the row where it starts in them)
    const n = rowBytes(spec), perRow = PACKINGS[spec.packing].scales(spec.n) * 4, slot = Math.ceil(n / 4) * 4 + 4;
    const totalBytes = rows.length * (slot + perRow);
    const pool = stagingPoolFor(m.device);
    const { buffer: target, capacity } = pool.acquire(totalBytes);
    let reusable = false;
    try {
      const encoder = m.device.createCommandEncoder(), within: number[] = [];
      rows.forEach((r, j) => {
        const piece = pieces.find((p) => r >= p.first && r < p.first + p.rows);
        if (!piece) throw new Error(`row ${r} not in table pieces`);
        const from = (r - piece.first) * n, start = from - (from % 4);
        within.push(from - start);
        encoder.copyBufferToBuffer(piece.values, start, target, j * slot, Math.ceil((from + n - start) / 4) * 4);
        if (perRow && piece.scales) encoder.copyBufferToBuffer(piece.scales, (r - piece.first) * perRow, target, rows.length * slot + j * perRow, perRow);
      });
      m.device.queue.submit([encoder.finish()]);
      await target.mapAsync(MAP_READ);
      try {
        const bytes = target.getMappedRange(0, totalBytes).slice(0);
        reusable = true;
        return new Map(rows.map((r, j): [number, [Uint8Array<ArrayBuffer>, Float32Array<ArrayBuffer>]] =>
          [r, [new Uint8Array(bytes, j * slot + within[j], n), new Float32Array(bytes, rows.length * slot + j * perRow, perRow / 4)]]));
      } finally {
        target.unmap();
      }
    } finally {
      pool.release(target, capacity, reusable);
    }
  };
  return { embedding: await read(tables.embedding, specs.embedding, checkCandidates(vocab)),
    classifier: await read(tables.classifier, specs.classifier, checkRows(vocab)) };
}
// T547.3.6 (T547.3.3's review): a token's matrix of each type of llama.cpp's blocks the model has (its matrices' and its
// classifier's), the type's "write" text (fusedDp4aMatVec: every output's reads the weights alike) against JavaScript's
// on random blocks (each block's float16 scales drawn small, SUPERBLOCKS' scale, an IQ type's of the model's
// codebooks): 37 rows (a part of a workgroup's rows) of 768 weights (three blocks: every group of a block), a quantized
// vector given as the CPU quantizes it (quantizedLikeCpu). Why one is wrong, or null; the first layer's check (checkTokens)
// holds the rest of a layer
async function checkTokenBlocks(m: Model) {
  const types = m.plan.tokens ? blocksOf({ ...m.plan.matrices, classifier: m.plan.tokens.classifier }) : [];
  const codebooks = m.plan.codebooks && m.memory ? new Uint8Array(new Uint8Array(m.memory.buffer, m.plan.codebooks, CODEBOOK_BYTES)) : null;
  const rows = 37, n = 768, owned: GPUBuffer[] = [];
  const make = (data: Uint8Array | Int8Array | Float32Array) => {
    const made = buffer(m, Math.ceil(data.byteLength / 4) * 4, STORAGE | COPY_DST | COPY_SRC, owned);
    m.device.queue.writeBuffer(made, 0, data.buffer, data.byteOffset, Math.floor(data.byteLength / 4) * 4);
    const rest = data.byteLength % 4;
    if (rest) m.device.queue.writeBuffer(made, data.byteLength - rest, Uint8Array.from([...new Uint8Array(data.buffer, data.byteOffset + data.byteLength - rest, rest), 0, 0, 0].slice(0, 4)));
    return made;
  };
  try {
    for (const type of types) {
      const { bytes, scale, weights } = SUPERBLOCKS[type];
      const blocks = new Uint8Array((rows * n) / 256 * bytes).map(() => (Math.random() * 256) | 0);
      for (let at = 0; at < blocks.length; at += bytes) scale(blocks, at, ((Math.random() * 1024) | 0) | 0x0c00 | (Math.random() < 0.5 ? 0x8000 : 0));
      const w = weights(blocks, codebooks ?? undefined), x = Float32Array.from({ length: n }, () => Math.random() * 2 - 1), { xq, xs } = quantizedLikeCpu(x);
      const pipeline = await validated(m, () => pipelineOf(m, ENGINE.fusedDp4aMatVec({ output: "write", weights: type })));
      const y = buffer(m, rows * 4, STORAGE | COPY_SRC, owned);
      const group = await validated(m, () => bind(m, pipeline, [make(blocks), PACKINGS[type].grid && codebooks ? make(codebooks) : null, make(xq), uniform(m, fusedParams({ rows, n }), owned), make(xs), y]));
      const encoder = m.device.createCommandEncoder(), pass = encoder.beginComputePass();
      dispatch(pass, pipeline, group, Math.ceil(rows / ORT_DP4A_MATVEC_ROWS), 1);
      pass.end();
      m.device.queue.submit([encoder.finish()]);
      const got = new Float32Array(await readBack(m, y, rows * 4));
      let worst = 0, largest = 0;
      for (let r = 0; r < rows; r++) {
        let want = 0;
        for (let g = 0; g < n / GROUP; g++) {
          let part = 0;
          for (let i = g * GROUP; i < (g + 1) * GROUP; i++) part += w[r * n + i] * xq[i];
          want += part * xs[g];
        }
        largest = Math.max(largest, Math.abs(want));
        // (NaN is no number within the line: counted as past it)
        const off = Math.abs(got[r] - want);
        worst = Math.max(worst, off <= Infinity ? off : Infinity);
      }
      if (!(worst <= 1e-3 * largest)) return `the ${type} text of a token's matrix is ${(worst / largest).toExponential(2)} of the largest value from JavaScript's (line 1e-3)`;
      if (stopping) return null;
    }
    return null;
  } finally {
    for (const b of owned) {
      try { b.destroy(); } catch (err) { console.warn(`checkTokenBlocks cleanup failed: ${whyOf(err)}`); }
    }
  }
}
async function checkTokens(m: Model, form: TokenForm, back: Back = {}) {
  // (T334.2: the first layer's heads, a Gemma 4's narrow ones)
  const { plan, device } = m, g = m.tokens;
  if (!g) throw new Error("missing token buffers");
  const vocab = g.vocab, dim = plan.dim, headSize = plan.shapes[0]?.head ?? plan.headSize;
  const kvDim = plan.kvHeads * headSize, line = form.dp4a ? DP4A_LINE : LAYER_LINE;
  // JavaScript's layer and head, of the shared memory and what was read back (T642.11: reference.ts's)
  const reference = referenceOf({ plan, memory: () => m.memory.buffer, packed: form.dp4a, back }), { matmul, vectorOf, plus, rms, behind } = reference;
  const owned: GPUBuffer[] = [];
  try {
    // 1. the first layer at position 1
    // (a token of the second half of the vocabulary whose row is large: reference.ts's largestToken)
    const token = reference.largestToken(vocab);
    const pos = 1;
    const halfBits = () => (Math.random() < 0.5 ? 0x8000 : 0) | ((13 + ((Math.random() * 3) | 0)) << 10) | ((Math.random() * 1024) | 0);
    const row0 = [0, 1].map(() => new Uint16Array(kvDim).map(halfBits));
    roomFor(m, 2);
    const cache = m.block.cache, firstKind = m.block.kinds[plan.kinds[0]];
    if (!cache || !firstKind) throw new Error("missing cache or first layer kind");
    const { keys: cacheKeys, values: cacheValues } = cache;
    device.queue.writeBuffer(cacheKeys[0], 0, row0[0]);
    device.queue.writeBuffer(cacheValues[0], 0, row0[1]);
    // (T568.2: the first layer's kind writes what it goes on from, and copies out what it left: gpu/kinds.ts's first().
    // T545.2: an LFM2's first layer is a convolution layer, T271.3 a Qwen3.5's a linear-attention layer, which keep no
    // keys and values)
    const first = firstKind.first(owned);
    const readH = buffer(m, dim * 4, MAP_READ | COPY_DST, owned);
    // (T334.2: a Gemma 4's rows of its table of every layer's inputs, made up: the CPU reads the token's from the saved file)
    const layerRows = g.perLayer ? new Float32Array(plan.layers * g.perLayer.width).map(() => Math.random() - 0.5) : new Float32Array(0);
    if (g.perLayer) device.queue.writeBuffer(g.perLayer.rows, 0, layerRows);
    const { kv } = await runTokens(m, tokenPass(m, form, { to: 1, head: false, positions: pos + 1 }), { count: 1, pos, keep: true,
      state: samplingState({ token, pos, history: [token] }), extra: (encoder) => {
        encoder.copyBufferToBuffer(g.h, 0, readH, 0, dim * 4);
        first.copies(encoder);
      } });
    await readH.mapAsync(MAP_READ);
    let h: Float32Array;
    try {
      h = new Float32Array(readH.getMappedRange().slice(0));
    } finally {
      readH.unmap();
    }
    if (!kv) throw new Error("missing kv readback");
    const [gotK, gotV] = kv.map((layers) => Float64Array.from(new Uint16Array(layers[0].buffer, layers[0].byteOffset, kvDim), floatOfHalf));
    // JavaScript's layer
    const attentionNorm = vectorOf("attention");
    if (!attentionNorm) throw new Error("missing attention norm");
    const x0 = reference.embedded(token, pos), xn = reference.norm(x0, attentionNorm, vectorOf("attentionBias"));
    const { o, k, v, wrong } = await first.then({ x0, xn, pos, line, row0: [Float64Array.from(row0[0], floatOfHalf), Float64Array.from(row0[1], floatOfHalf)], got: [gotK, gotV],
      held: heldFloats, matmul, vectorOf, plus, rms, behind, largest, off });
    if (wrong) return wrong;
    const h2 = reference.ended(x0, reference.ffn(x0, o), layerRows);
    const stream = off(h, h2) / largest(h2.map((value, i) => value - x0[i]));
    if (!(stream <= line)) return `the first layer's stream is ${stream.toExponential(2)} of its change from JavaScript's (line ${line})`;
    const keyOff = k ? off(gotK, k) / largest(k) : 0, valueOff = v ? off(gotV, v) / largest(v) : 0;
    if (!(keyOff <= line && valueOff <= line)) {
      return `the first layer's keys are ${keyOff.toExponential(2)} and its values ${valueOff.toExponential(2)} from JavaScript's (line ${line})`;
    }
    // 2. the head: greedy, then sampled
    const stream2 = new Float32Array(dim).map(() => (Math.random() - 0.5) * 4);
    const rows = checkRows(vocab);
    const readLogits = buffer(m, vocab * 4, MAP_READ | COPY_DST, owned);
    const head = tokenPass(m, form, { to: 0, embed: false });
    const run = async (settings: ReturnType<typeof samplingSettings>, history: number[], random: number) => {
      device.queue.writeBuffer(g.h, 0, stream2);
      const { ids } = await runTokens(m, head, { count: 1, pos, state: samplingState({ token, pos, history }), settings,
        randoms: new Float32Array([random]), extra: (encoder) => encoder.copyBufferToBuffer(g.logits, 0, readLogits, 0, vocab * 4) });
      await readLogits.mapAsync(MAP_READ);
      let logits: Float32Array;
      try {
        // (T226: the vocabulary's logits and no more. A buffer is made in whole 16 bytes, and GPT-2's 50257 logits left
        // 3 zeros after them: where every logit of the made-up stream was negative, the check took one of those zeros
        // for the largest, and refused a form that was right: CI's run 36869126011, 2 runs of 16)
        logits = new Float32Array(readLogits.getMappedRange().slice(0, vocab * 4));
      } finally {
        readLogits.unmap();
      }
      return { id: ids[0], logits };
    };
    const greedy = await run(samplingSettings({ vocab, temperature: 0, topp: 0.9 }), [token], 0);
    // (T226: a classifier of floats on DP4A too where the model has outlier channels: tokenShape's floatHead)
    const packedHead = form.dp4a && !floatHead(m);
    const want = reference.logits(stream2, rows, packedHead, !!g.take);
    const logitsOff = off(rows.map((r) => greedy.logits[r]), want) / largest(want), logitsLine = packedHead ? DP4A_LINE : LOGITS_LINE;
    if (!(logitsOff <= logitsLine)) return `the logits are ${logitsOff.toExponential(2)} of their largest from JavaScript's (line ${logitsLine})`;
    if (greedy.id !== gpuCheckArgmax(greedy.logits)) return `the greedy token is ${greedy.id}, the largest logit's ${gpuCheckArgmax(greedy.logits)}`;
    const sampled = { temperature: 0.8, topp: 0.9, penalty: 1.3 }, history = [token, greedy.id, 0, 1];
    const drawn = await run(samplingSettings({ vocab, ...sampled }), history, 0.7);
    const penalized = greedy.logits.slice();
    gpuCheckPenalize(penalized, history, sampled.penalty);
    const penaltyOff = off(history.map((t) => drawn.logits[t]), history.map((t) => penalized[t])) / Math.max(largest(history.map((t) => penalized[t])), 1e-30);
    if (!(penaltyOff <= 1e-6)) return `the penalized logits are ${penaltyOff.toExponential(2)} from JavaScript's`;
    const walk = gpuCheckWalk(drawn.logits, sampled.temperature, sampled.topp), goal = 0.7 * walk.mass, band = 1e-4 * walk.mass;
    const reached = walk.tokens.filter((_, j) => walk.cumulative[j] > goal - band && (j ? walk.cumulative[j - 1] : 0) <= goal + band);
    if (!reached.includes(drawn.id)) return `the sampled token is ${drawn.id}, the CPU's walk reaches ${reached.join(" or ")}`;
    return null;
  } finally {
    for (const b of owned) {
      try { b.destroy(); } catch (err) { console.warn(`checkTokens cleanup failed: ${whyOf(err)}`); }
    }
  }
}

export { chooseTokens, tokensSaid, gpuCheckArgmax, gpuCheckFinite, gpuCheckPenalize, gpuCheckWalk };
export type { TokenChoice };
