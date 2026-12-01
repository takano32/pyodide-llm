// tests/gpu/gpu-part-check.ts (T378.2): the GPU's side of the engine (src/runtime/forward/gpuside.js's gpuSide() and,
// T457.1, gpufit.js's gpuFit()) by itself, with stand-ins for everything beside it: two pages of shared memory of its own, a "GPU's worker"
// on this very thread that answers a request in the control area as it is posted (so that the wait finds its answer
// there), a clock the test moves (a block on the stand-in GPU and a block on the stand-in CPU each take what the test
// says), a CPU's side that writes down what it was asked for, and the software threads as two numbers. No engine, no
// kernels, no model, no Pyodide, no GPU. What the part is still bound to: jobs.js (the words of the control area),
// control.js (the wait on one, the real one here), choice.js (the times of either side and what the status line says)
// and alone.js (a model on the GPU alone's verdict).
//
// The state has one owner (T378.2): the rest of the engine tells it what happened (generationBegan, prompt, cpuWrote,
// cpuStepBegan and cpuStepEnded, generateMany, put, notHere, release), asks it (gettingReady, promptBlock, tokenBlock,
// keysAndValues) and reads what the page is shown. Held here:
//   - each of those does what it says, seen in what the GPU's worker is posted, what the CPU's side is asked and what is
//     read of the part afterwards;
//   - which blocks of a prompt and which steps go to the GPU: none until the CPU is timed, then by the times, the side
//     not chosen again every GPU_RECHECK generations, never while the threads are searched;
//   - every way a request is refused (no answer, a failure, keys and values or logits that are no finite numbers, an id
//     outside the vocabulary) stops the GPU, says why, and leaves the block or step to the CPU;
//   - a model on the GPU alone: nothing of it runs on the CPU, and what the GPU does not take is lost, said once;
//   - what gpuFit() says of a model: why the GPU would not take it, and the vectors it reads.
//
//   node tests/gpu/gpu-part-check.ts        (Node only, about a second)
import assert from "node:assert/strict";
import { workers } from "../fakes/worker.ts";
import { runtimeUrl } from "../tree.ts";

export const { gpuSide } = await import(runtimeUrl("forward/gpuside.js"));
export const { gpuFit } = await import(runtimeUrl("forward/gpufit.js"));
export const { controlArea } = await import(runtimeUrl("forward/control.js"));
export const { BATCH, CONTROL_BYTES, GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED } = await import(runtimeUrl("jobs.ts"));
export const { GPU_BLOCK, GPU_TOKENS, GPU_RECHECK, TOKEN_RECHECK, STOPS_MOST, PROMPTS_UNTIMED, PROMPTS_GPU, PROMPTS_CPU } = await import(runtimeUrl("forward/choice.js"));
export const { OUTSIDE_VOCABULARY } = await import(runtimeUrl("forward/alone.js"));
export const { DELTA_THREADS } = await import(runtimeUrl("shaders.js"));
export const { LAYER_KINDS } = await import(runtimeUrl("forward/kinds.js"));
export const { halfToFloat } = await import(runtimeUrl("forward/memory.js"));
// T568.4: what createForward() (forward/engine.ts) hands the GPU's side of the kinds of a model's layers, a second copy of
// its lines over the kinds' own (forward/kinds.ts's gpu): of each kind (in the table's order), the names of its tensors,
// why the GPU would not take its layers and its numbers in the GPU's plan, of the sizes given (sizes.ts's: the numbers
// and widths of a stateful kind, and dim); and the matrices and vectors the kinds have of their own (the matrices of
// those given, the vectors at the addresses given by the plan's names)
export const kindsOf = (kinds: string[], sizes: Record<string, any> = {}) => kinds.map((kind) => {
  const gpu = LAYER_KINDS[kind].gpu;
  return { kind, names: gpu.names, unfit: gpu.unfit?.(sizes) ?? null, plan: gpu.plan?.(sizes) ?? {} };
});
export const ownOf = (kinds: string[], sizes: Record<string, any>, matrices: Record<string, any>, at: Record<string, number>) => ({
  matrices: Object.fromEntries(kinds.flatMap((kind) => (LAYER_KINDS[kind].gpu.matrices ?? [])).filter((name: string) => matrices[name]).map((name: string) => [name, matrices[name]])),
  vectors: Object.fromEntries(kinds.flatMap((kind) => Object.entries(LAYER_KINDS[kind].gpu.vectors?.(sizes) ?? {}) as [string, [string, number]][]).filter(([, [tensor]]) => at[tensor])
    .map(([name, [tensor, size]]) => [name, { at: at[tensor], size }])) });
// (a Qwen3.5's numbers as sizes.ts has them: its form's and its widths)
export const linearSizes = (linear: any, dim = 8) => ({ dim, numbers: { linear }, widths: { linear: LAYER_KINDS.linear.widths({ linear }).linear } });

export const PAGE = 65536;
// a made-up model: small, and no two of its sizes the same where one could stand for another
export const SHAPE = { dim: 8, hidden: 24, layers: 2, heads: 2, kvHeads: 1, headSize: 4, kvDim: 4, qDim: 8, vocab: 100, seqLen: 512, D: 32, halfKV: true,
  eps: 1e-5, rotary: 0, kvStart: 256, turning: true, layerNorm: false, gatedFfn: true, activation: "silu", local: false, windows: [0, 0], locals: [], extras: false, scoresCapped: false, parallel: false, gpuKinds: kindsOf(["attention"]), stateful: false, rotated: 0,
  sharedClassifier: true, kinds: ["attention", "attention"], places: [0, 1], attending: 2, stateBytes: 0,
  // (T334.1: every layer's heads and places, none of a Gemma 4's facts)
  layerShapes: [0, 1].map((l) => ({ head: 4, kvHeads: 1, wide: false, stack: l, kept: l, reads: l, double: false, turned: 4 })), valueNorm: false, softcap: 0, perLayer: null, counts: {}, stackPlaces: {} };
export const matrixOf = (rows: number, n: number, at: number, more: Record<string, any> = {}) => ({ rows, n, kind: "int8", group: 32, layer: (l: number) => [at + l * 1000, at + l * 1000 + 500, at + l * 1000 + 700], ...more });
export const WEIGHTS = { base: 8192, embedding: { kind: "int8", group: 32, offset: 100, scales: 200 },
  wq: matrixOf(8, 8, 30000), wk: matrixOf(4, 8, 32000), wv: matrixOf(4, 8, 34000), wo: matrixOf(8, 8, 36000),
  w1: matrixOf(24, 8, 38000), w2: matrixOf(8, 24, 40000), w3: matrixOf(24, 8, 42000), wcls: matrixOf(100, 8, 44000),
  attW: 50000, ffnW: 50100, attB: 0, ffnB: 0, finalW: 50200, finalB: 0, bo: 0, b1: 0, b2: 0, bq: 0, bk: 0, bv: 0, qNorm: 0, kNorm: 0,
  cosTable: 51000, sinTable: 52000, positions: 0, channels: [], attPost: 0, ffnPost: 0, localCos: 0, localSin: 0, own: { matrices: {}, vectors: {} },
  layerScale: 0, sized: { matrices: {}, qNormWide: 0, kNormWide: 0, plePost: 0 } };
export const STAGING = CONTROL_BYTES, ROWS = STAGING + 2 * SHAPE.layers * GPU_BLOCK * SHAPE.kvDim * 2, IDS = ROWS + GPU_BLOCK * SHAPE.D;
assert.ok(IDS + (2 + GPU_TOKENS) * 4 <= 2 * PAGE, "the places the GPU answers into fit this test's memory");

export const quiet: { info: string[]; warn: string[] } = { info: [], warn: [] };
console.info = (...words: unknown[]) => quiet.info.push(words.join(" "));
console.warn = (...words: unknown[]) => quiet.warn.push(words.join(" "));
export const said = () => [...quiet.info.splice(0), ...quiet.warn.splice(0)];
export const tick = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/** The part and its stand-ins. gpu: false for a worker without WebGPU. What the stand-in GPU does with a request is
 * beside.answer (see below); beside.cpuMs and beside.gpuMs are what a token of a block takes on either side. */
export function made({ gpu = true, direct, whyNot = null, tokensWhyNot = null, steps = true, stalledMs = 60, shape = {}, force, weights: other = {} }: any = {}): any {
  const memory = new WebAssembly.Memory({ initial: 2, maximum: 2, shared: true });
  const control = controlArea({ memory, sharedMemory: true, stalledMs });
  const words = new Int32Array(memory.buffer, IDS, 2 + GPU_TOKENS), halves = new Uint16Array(memory.buffer);
  // (T545: follows, whether a block goes on from the CPU's state: false holds the GPU off it; stated, the positions
  // that came next as a block's state came back)
  // (T271.2: put, how many times the CPU's state was put where the GPU's worker takes it up)
  const beside: any = { memory, ctl: control.ctl, now: 1000, ran: [], grown: [], embedded: [], staged: [], inputs: [], views: 0, follows: true, stated: [], put: 0, unfinite: Infinity,
    finite: true, capacity: 256, cpuMs: 1, gpuMs: (count: number) => 4 + count / 16, stepMs: 1, threads: { count: 1, searching: false },
    // what the stand-in GPU answers a request with: silent (no answer), failed, ended (says "ended" after a stop), and
    // for the steps: sampled (how many, by default all asked), ids (by default 500 + position), notFinite
    answer: { silent: false, failed: false, ended: true } };
  // the GPU's worker (tests/fakes/worker.ts): what it does with a request is below, on this very thread
  const gpus = workers({ answer(data, worker) {
    const { answer } = beside;
    if (data.type === "stop") {
      if (answer.ended) queueMicrotask(() => worker.say({ type: "ended" }));
      return;
    }
    if (data.type === "start" || answer.silent) return;
    assert.equal(Atomics.load(beside.ctl, GPU_WANTED), data.serial, "a request is posted with the serial the control area says is wanted");
    if (data.type === "prompt") beside.now += beside.gpuMs(data.count);
    if (data.type === "tokens") {
      const sampled = answer.sampled ?? data.count;
      words.fill(0);
      words[0] = sampled;
      for (let i = 0; i < Math.max(0, Math.min(sampled, GPU_TOKENS)); i++) words[1 + i] = answer.ids?.[i] ?? (500 + data.pos + i) % SHAPE.vocab;
      words[1 + GPU_TOKENS] = answer.notFinite ? 1 : 0;
      beside.now += beside.stepMs * data.count;
    }
    // (T334.3: or as the check says, answer.keys(halves, count): a model of layers of their own widths)
    if (data.type === "keys" && answer.keys) answer.keys(halves, data.count);
    else if (data.type === "keys") {
      // every half says where it is: 0x3c00 (1.0) + side, layer and position, read back below
      for (let side = 0; side < 2; side++) for (let l = 0; l < SHAPE.layers; l++) for (let t = 0; t < data.count; t++) for (let i = 0; i < SHAPE.kvDim; i++) {
        halves[(STAGING + ((side * SHAPE.layers + l) * GPU_BLOCK + t) * SHAPE.kvDim * 2) / 2 + i] = 0x4000 + side * 0x400;  // 2.0 and 4.0
      }
    }
    Atomics.store(beside.ctl, GPU_FAILED, answer.failed ? 1 : 0);
    Atomics.add(beside.ctl, GPU_BEAT, 1);
    Atomics.store(beside.ctl, GPU_DONE, data.serial);
  } });
  const factory = gpus.factory;
  Object.defineProperties(beside, { made: { get: () => gpus.made.length }, terminated: { get: () => gpus.made.filter((worker) => worker.terminated).length },
    worker: { get: () => gpus.made.at(-1) ?? null },
    // (a check forgets some of what was posted by putting a shorter list there)
    posted: { get: () => gpus.posted, set: (list) => { gpus.posted.splice(0, Infinity, ...list); } } });
  const cpuSide = { memory,
    views() { beside.views += 1; },
    grow(pos: number) { beside.grown.push(pos); beside.capacity = Math.max(2 * beside.capacity, pos + 1); },
    embed(tokens: number[], pos0: number, rows: number, stride: number) { beside.embedded.push([tokens.length, pos0, rows, stride]); },
    fromStaging(pos: number, count: number) { beside.staged.push([pos, count]); },
    // (T334.2's review: a Gemma 4's rows of the table of every layer's inputs, of the tokens of a block or a step)
    layersInputs(tokens: number[]) { beside.inputs.push(tokens.length); },
    stagingFinite(_count: number) { return beside.finite; },
    follows(_pos: number) { return beside.follows; },
    unfiniteBy(pos: number) { return beside.unfinite <= pos; },
    stateToStaging() { beside.put += 1; },
    stateFromStaging(next: number) { beside.stated.push(next); },
    // (as the engine's run(): it says the CPU wrote from there, or that a model on the GPU alone cannot run here)
    run(tokens: number[], pos0: number, needLogits: boolean) {
      if (direct) throw part.notHere();
      part.cpuWrote(pos0);
      beside.ran.push([tokens.length, pos0, needLogits]);
      beside.now += beside.cpuMs * tokens.length;
    },
    get H() { return halves; },
    get capacity() { return beside.capacity; },
    // (T261.4.2: where each attending layer's keys and values are: the first a ring's)
    places() { return [{ keys: 60000, values: 61000, ring: 21, row: 8 }, { keys: 62000 + beside.capacity, values: 63000, ring: 0, row: 8 }]; } };
  const model = { ...SHAPE, ...shape };
  const weights = { ...WEIGHTS, ...other };
  const fit = gpuFit({ shape: model, weights, device: { gpuRoom: undefined, sharedMemory: true }, direct });
  const taken = { matrices: fit.matrices, vectors: fit.vectors, whyNot, tokensWhyNot, staging: whyNot ? 0 : STAGING, rows: whyNot || direct ? 0 : ROWS,
    ids: whyNot || tokensWhyNot ? 0 : IDS };
  const part = gpuSide({ shape: model, weights, taken, cpuSide, control, threads: beside.threads,
    options: { gpu: gpu ? factory : undefined, remembered: { key: "kept" }, force, direct, stalledMs, now: () => beside.now } });
  // the GPU says it is ready: with its timed blocks (16 and 64 tokens), and the steps where it made them
  beside.ready = (more = {}) => beside.worker.say({ type: "ready", adapter: "a stand-in", bytes: 2e6, seconds: 1.5, form: "tiles", attention: "flash", key: "the key",
    remembered: false, forms: [{ name: "tiles", ms: 1 }], blocks: [{ count: 16, ms: beside.gpuMs(16) }, { count: 64, ms: beside.gpuMs(64) }],
    ...(steps ? { tokens: { form: "fused", attention: "vec", pieces: 1, ms: beside.stepMs, forms: [{ name: "fused", ms: 1 }], attentions: [] } } : {}), ...more });
  return { part, beside };
}
export const requests = (beside: any, type: string) => beside.posted.filter((data: any) => data.type === type);
export const tokensOf = (count: number, from = 0) => Array.from({ length: count }, (_, i) => (from + i) % SHAPE.vocab);
// a generation's prompt as Python hands it over: a block of promptBlock() at a time
export const feed = (part: any, count: number) => {
  part.generationBegan();
  const list = tokensOf(count);
  for (let at = 0; at < count;) {
    const block = list.slice(at, at + part.promptBlock());
    part.prompt(block, at);
    at += block.length;
  }
};
// what a generation's prompt went to: [tokens on the CPU, tokens on the GPU]
export const sides = (beside: any) => {
  const cpu = beside.ran.splice(0).reduce((sum: number, [count]: [number]) => sum + count, 0), gpu = requests(beside, "prompt").reduce((sum: number, data: any) => sum + data.count, 0);
  beside.posted = beside.posted.filter((data: any) => data.type !== "prompt");
  return [cpu, gpu];
};
// a step on the CPU as the engine's forward() runs one
export const cpuStep = (part: any, beside: any, ms?: any) => {
  if (!part.cpuStepBegan(true)) return false;
  part.cpuStepEnded(ms ?? beside.cpuMs);
  return true;
};
// (T546: a top-k, min-p, the presence penalty and the history's latest 2 sampled)
export const step = (part: any, pos: number, { count = GPU_TOKENS, stops = [] }: { count?: number; stops?: number[] } = {}) => part.generateMany(7, pos, [1, 2, 3], 3, count, 0.7, 0.9, 1.1, [0.1, 0.2, 0.3, 0.4].slice(0, count), stops, 20, 0.05, 1.5, 2);


export { assert, runtimeUrl };
