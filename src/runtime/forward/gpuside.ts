// forward/gpuside.ts (T349): the GPU's side of one engine (what the GPU would hold of the model and why it would not
// take it is gpufit.ts's, T457.1): the GPU's worker (src/runtime/gpu.ts) started and stopped, a prompt's blocks and a
// generation's steps through it, and which of them go there (T135, T148, T152, T156, T210).
// A module of src/runtime/forward.ts; it reads jobs.ts and its neighbours by static imports.

import { BATCH, GPU_DONE, GPU_FAILED, GPU_BEAT, GPU_WANTED } from "../jobs.ts";
import { GPU_END_MS, GPU_BLOCK, GPU_TOKENS, GPU_RECHECK, TOKEN_RECHECK, promptTimes, tokenTimes, PROMPTS_UNTIMED, PROMPTS_GPU, PROMPTS_CPU, gpuLine, STOPS_MOST } from "./choice.ts";
import { cpuReadBytes, cpuOf, aloneVerdict, OUTSIDE_VOCABULARY } from "./alone.ts";
import { REASONS } from "./reasons.ts";
import { gpuPacking } from "./alone.ts";
import { halfToFloat } from "./memory.ts";
import { kindOf, lastKept } from "./gpufit.ts";
import { NO_KIND_NUMBERS } from "./kinds.ts";
import type { Answers } from "./choice.ts";
import type { Control } from "./control.ts";
import type { Direct } from "./alone.ts";
import type { CachePlace, Force, FromGpu, KindNumbers, Matrix, Remembered, ToGpu, Tokens, Tried } from "../contracts/gpu/protocol.ts";
import type { GpuChose } from "../contracts/messages.ts";
import type { Shape, Placed, Taken } from "./gpufit.ts";
import type { TensorName } from "../contracts/plan.ts";

// the CPU's side: the memory and its views made anew, the cache of the keys and values as it is now and grown, and what
// the CPU does for a block
export type CpuSide = {
  memory: WebAssembly.Memory;
  views(): void;
  grow(pos: number): void;
  embed(tokens: number[], pos0: number, rows?: number, stride?: number): void;
  // T334.1: a Gemma 4's rows of the table of every layer's inputs of tokens, where perLayer says
  layersInputs(tokens: number[]): void;
  fromStaging(pos: number, count: number): void;
  stagingFinite(count: number): boolean;
  run(tokens: number[], pos0: number, needLogits: boolean): void;
  // T244: whether a token at pos reads keys or values of the CPU's that were no finite numbers (a float16 cache's)
  unfiniteBy(pos: number): boolean;
  // T545: whether a block at pos goes on from the state of the layers that keep one, and that state taken from what the
  // GPU's worker left of a block (next: the position that comes after it)
  follows(pos: number): boolean;
  stateToStaging(): void;
  stateFromStaging(next: number | null, taken?: boolean): void;
  // T261.4.2: where each attending layer's keys and values are now (a block, or a ring: a step's go up from there)
  places(): CachePlace[];
  readonly H: Uint16Array; readonly capacity: number;
};
// The GPU's worker as this side has it: a Worker (gpu.ts's), or what posts and listens as one
export type GpuWorker = { postMessage(message: ToGpu): void; onmessage: ((event: MessageEvent<FromGpu>) => void) | null; onerror: ((event: ErrorEvent) => void) | null; terminate?(): void };
// what the GPU chose as it started, as the page is shown it and keeps it
export type Chosen = Omit<GpuChose, "type" | "load" | "note">;
// ids as Python hands them (a PyProxy of a list, which toJs() copies) or as JavaScript does; none: an empty list
type Listed = (Iterable<number> & { toJs?(): number[] }) | null | undefined;
// (the control area's words and the GPU's worker are read where the GPU is on and nowhere else: ctl! and gpuWorker! below)

// T135: the GPU's worker says something at least this often while it puts a model on the GPU: after every step, each
// of which it gives up itself after 180 s (gpu.ts's STEP_MS, T147: SwiftShader compiles a shader in up to 90 s). A
// worker quiet for longer than that is one the browser ended
const GPU_QUIET_MS = 200000;
// T147: the number of the GPU's requests, for this worker and every model it loads (the memory and its control area
// are kept from model to model, T96): a request of an engine let go is never one of the next engine's
let gpuRequests = 0;
// T147: the forms a device timed as the GPU's worker started, as the console says them (digits: of their ms)
function triedSaid(forms: Tried[], digits: number) {
  return forms.map((f) => `${f.name} ${f.none ?? (f.remembered ? "remembered" : f.ms ? `${f.ms.toFixed(digits)} ms` : "untimed")}`).join("; ");
}


/** T349: the GPU's side of one engine (createForward(), which hands in what it reads of it): the GPU's worker started
 * and stopped, a prompt's blocks and a generation's steps through it, and which of them it takes (T135, T148, T152,
 * T156). Returns what the rest of the engine tells it and asks it (the end of this function has the list).
 * T378.2: what it is handed is seven things, each taken apart here once (the names in the functions below are locals):
 *   shape    the model's facts: its sizes, its kind of norm and of residual, what RoPE turns
 *   weights  where the model's tensors are in the memory: addresses, and the matrices as createForward() made them
 *   taken    what the GPU is to take of this model: gpuFit()'s matrices and vectors, why it would take none (whyNot)
 *            or no steps (tokensWhyNot), and the places in the memory it answers into (staging, rows, ids: 0 for none)
 *   cpuSide  the CPU's side: the memory, its views made anew (views), the cache of the keys and values as it is now
 *            (cpuSide.H, .capacity and .places(): read each time, they move as the cache grows) and grown (grow),
 *            and what the CPU does for a block (embed, fromStaging, stagingFinite, run)
 *   control  the control area (control.ts): the words the GPU's worker answers in, and the wait on one
 *   threads  the software threads' (threads.ts): threads.count and threads.searching are read
 *   options  { gpu: makes the GPU's worker (none: no WebGPU here), remembered, force (gpuForce), direct (T156),
 *            stalledMs, now (T455: the engine's clock, createForward()'s, the blocks and steps are timed by) } */
/** T456: the side the benchmark puts every block of a prompt and every step on, or null: the page's choice */
export type Side = "cpu" | "gpu" | null;

export function gpuSide({ shape, weights, taken, cpuSide, control, threads, options }: {
  shape: Shape; weights: Placed; taken: Taken; cpuSide: CpuSide; control: Control; threads: { readonly count: number; readonly searching: boolean };
  options: { gpu: (() => GpuWorker) | undefined; remembered: Remembered | undefined; force?: Force; direct: Direct | undefined; stalledMs: number; now: () => number } }) {
  const { dim, hidden, layers, heads, kvHeads, headSize, kvDim, vocab, seqLen, D, halfKV, eps, rotary, kvStart, turning, layerNorm, parallel,
    sharedClassifier, activation, windows, locals, gpuKinds, kinds, places, attending, stateBytes, rotated, layerShapes, valueNorm, softcap, perLayer, counts, stackPlaces } = shape;
  const { base, embedding, wo, wcls, finalW, finalB, cosTable, sinTable, positions, channels, localCos, localSin, signs, codebooks } = weights;
  const { matrices: gpuMatrices, vectors: gpuVectors, whyNot: gpuWhyNot, tokensWhyNot, staging, rows: gpuRows, ids: gpuIds, inputs: gpuInputs } = taken;
  const { memory, views, grow, embed, layersInputs, fromStaging, stagingFinite, run, unfiniteBy, follows, stateToStaging, stateFromStaging } = cpuSide;
  const { ctl, waitUntil } = control;
  const { gpu, remembered: gpuRemembered, force: gpuForce = {}, direct, stalledMs, now } = options;
  // every block and step the GPU can take goes there, whatever the CPU's time: the tests' fallback adapter, and a model
  // on the GPU alone (T156)
  const always = Boolean(gpuForce.always || direct);
  // T334.2: the most steps of a request: GPU_TOKENS, or one where the GPU's step reads the token's rows of a table the
  // CPU keeps (a Gemma 4's inputs of every layer, which it reads from the saved file a token at a time: the token a step
  // feeds is the step before's, which the GPU samples, so that a request of more would need the table on the GPU, 2.6 GB
  // of the E2B's in int8). T334.3: on the GPU alone too, whose table stays with the CPU (the E4B's is 3.2 GB: on the GPU
  // it would be 8.7 GB there, past what a phone of 8 GB has; TASKS.md's T334.3 weighs the two)
  const tokensMost = perLayer ? 1 : GPU_TOKENS;
  // T243: what the status line says of a GPU stopped for keys or values that are no finite numbers (where: the request)
  // ---- T135: a prompt on the GPU. gpu() makes the GPU's worker (gpu.ts), which puts this model's layers on the GPU
  // once (a second copy of them: the CPU keeps its own, for the tokens after the prompt), and then runs each block of a
  // prompt that forwardMany() hands it through all the layers in one submission, while this thread waits for its
  // answer in the control area (Python calls forwardMany() and cannot wait for a promise; the GPU's answer is one). The
  // GPU multiplies a block's tokens by each weight it reads once (a matrix by a matrix: T134's "A prompt"). It writes the
  // keys and values of the block back (staging), and they go into the cache here as if the CPU had computed them: the
  // prompt's last token, with its logits, and every token after it stay the CPU's (T94: one token at a time the GPU was
  // slower on the owner's three devices). A model it does not take, or any failure, leaves the prompt on the CPU, said
  // once. gpuEnd: the positions up to which the GPU's own keys and values are the cache's (a block that begins after it
  // goes to the CPU; run() ends it where the CPU writes).
  // T148: by default (AGENTS.md's policy 9), and without waiting for it: the model is ready on the CPU at once, and the
  // GPU takes the blocks of a prompt from the first one after it is ready (a block past gpuEnd stays on the CPU, so a
  // GPU that is ready in the middle of a prompt changes nothing of it). Which blocks it takes: promptTimes (choice.ts).
  // T205: gpuEnded, settled once the last GPU's worker made has let go of its buffers and its device (or never began)
  let gpuEnded: Promise<void> = Promise.resolve(), gpuLast: GpuWorker | null = null, quietTimer: ReturnType<typeof setTimeout> | undefined;
  let gpuWorker: GpuWorker | null = null, gpuOn = false, gpuEnd = 0, gpuTokens = 0, settleGpu: ((note: string) => void) | null = null,
    gpuChosen: Chosen | null = null;
  const gpuGettingReady = () => settleGpu !== null;
  // T148: what the status line says of the GPU now, and whether this generation checks the side not chosen again
  // recheck: the side not chosen that a part of the next long prompt goes to, to time it again ("cpu": the last
  // 2 × BATCH tokens of the prompt, "gpu": its first GPU_BLOCK; a GPU, then the CPU, is the order a prompt may take),
  // every GPU_RECHECK generations after the first verdict (sinceCheck), until it is timed (the review of T148: every
  // block on the other side put a GPU faster from 17 to 64 tokens on blocks of 16, 1.47 times as long, and never
  // timed the CPU). written: the positions this generation has filled
  let gpuStatus: string | null | undefined = gpu ? null : undefined, recheck: "cpu" | "gpu" | null = null, sinceCheck = 0, written = 0;
  // T184: why the prompts stay on the CPU (the model, the device, a failure), once it is known; and the side the
  // benchmark puts every block of a prompt on ("cpu", "gpu"), or null: the choice above (T641.11: not gpuSide, the
  // name of the function around it)
  let gpuReason: string | null = null, forcedSide: Side = null;
  // T156: why the GPU stopped under a model on the GPU alone, once it has
  let directLost: string | null = null;
  // T271.2: the position the GPU's own state of the layers that keep one is at, where it is the one the CPU's goes on
  // from (-1: it is not: the GPU's worker takes the CPU's up first, staged). A request that goes on from it puts nothing
  // up (fresh); the CPU writing anything, a request refused or given up, or a GPU's state that is no position's (steps
  // that stopped before their last) makes it -1. The GPU's worker clears its own at position 0 whatever this says
  let gpuStateAt = -1;
  // whether a request at pos goes on from the GPU's own state (else the CPU's is put where the GPU's worker takes it up)
  function stateUp(pos: number) {
    const fresh = direct ? true : !stateBytes || pos === 0 || gpuStateAt === pos;
    gpuStateAt = -1;
    if (!fresh) stateToStaging();
    return fresh;
  }
  const times = promptTimes();
  // T152: a generation's steps. tokensOn: the GPU takes them where it is faster (steps: their times); tokenStatus: what
  // the status line says of them (gpuLine's answers); tokenRecheck, cpuRecheck, sinceTokens: the side not chosen timed again now and then
  // (the CPU's first TOKEN_RECHECK steps of a generation, or the GPU's first run), every GPU_RECHECK generations after
  // the first verdict, as a prompt's; gpuSampled: the steps the GPU took since the generation began
  let tokensOn = false, tokenStatus: Answers | null = null, tokensReason: string | null | undefined = tokensWhyNot, tokenRecheck: "cpu" | "gpu" | null = null,
    cpuRecheck = 0, sinceTokens = 0, gpuSampled = 0;
  const steps = tokenTimes();
  // what the status line says of the GPU: of the prompts, and of the answers where there is something to say (gpuLine)
  const statusNow = () => gpuLine(gpuStatus, tokenStatus);
  const gpuNote = !gpu ? undefined : new Promise<string>((resolve) => {
    settleGpu = (note) => {
      settleGpu = null;
      gpuStatus = note;
      resolve(statusNow()!);
    };
    // (T156: a model on the GPU alone that the GPU cannot take, or whose steps it cannot, is lost at once)
    const why = gpuWhyNot ?? (direct ? tokensWhyNot : null);
    if (why) stopGpu(why);
    else startGpu();
  });
  // T152: what gpu.ts takes for a generation's steps: the classifier and (where it is another table) the embedding,
  // { rows, n, packing (T547.1), at: [values, scales] }, the final norm's weights, where the ids go, and the steps a submission.
  // T226: the final LayerNorm's bias and GPT-2's positions (float32, a row a position), 0 where the model has none; and
  // whether its classifier has outlier channels (T92), and (T232) which they are
  function gpuTokensPlan(): Tokens {
    return { classifier: { rows: wcls!.rows, n: wcls!.n, packing: gpuPacking(wcls!.kind), at: wcls!.layer(0).slice(0, 2) as [number, number] },
      embedding: sharedClassifier ? null
        : { rows: vocab, n: dim, packing: gpuPacking(embedding.kind), at: [base + embedding.offset, base + embedding.scales] },
      final: finalW, finalBias: finalB, positions, outliers: channels.length > 0, channels, ids: gpuIds, most: tokensMost, softcap };
  }
  function startGpu() {
    // the values of a head RoPE turns: all of them, GPT-NeoX's first rotary (T154), none of GPT-2's
    const turned = !turning ? 0 : rotary > 0 && rotary < headSize ? rotary : headSize;
    // (T547.1: packing, the checkpoint's: int6, T155, as llama2_numpy.pack6 packs them; ternary, T232, two bits a
    // weight, as llama2_numpy.pack_ternary packs them, which the GPU takes as they are)
    // (T545: a matrix of some of the layers, an LFM2's attending or convolution layers', is theirs alone: of says whose)
    // (T547.3.1: a stack whose layers are each of a kind of their own, packing "layers" and each layer's packing, its
    // values where its own matrix has them)
    // (T334.2: and what only a generation's steps read, where they go to the GPU)
    const matrices = Object.fromEntries(Object.entries(gpuMatrices(!tokensWhyNot)).map(([name, m]): [string, Matrix] => {
      // (T334.1: of the layers of its stack, where those are some of the layers whatever their kinds: a Gemma 4's)
      const of = kindOf(name, shape), count = counts[name as TensorName] ?? (of ? kinds.filter((kind) => kind === of).length : layers);
      const at = (l: number) => (m.layers ? m.layers[l].layer(0) : m.layer(l)).slice(0, 2) as [number, number];
      // (T547.3.1's review: a packing a layer, said here where a short list would be an undefined packing on the GPU)
      if (m.layers && m.layers.length !== count) throw new Error(`The matrix ${name} has ${m.layers.length} layers of their own kinds, and the GPU's plan ${count}.`);
      return [name, { rows: m.rows, n: m.n, ...(m.layers ? { packing: "layers", packings: m.layers.map((layer) => gpuPacking(layer.kind)) } : { packing: gpuPacking(m.kind) }),
        layers: Array.from({ length: count }, (_, l) => at(l)), ...(of ? { of } : {}),
        // (T334.1: and every layer's place in it, where it is of some layers whatever their kinds: a Gemma 4's)
        ...(stackPlaces[name as TensorName] ? { at: stackPlaces[name as TensorName] } : {}) }];
    }));
    const listen = () => {
      clearTimeout(quietTimer);
      quietTimer = setTimeout(() => stopGpu(REASONS.quiet(GPU_QUIET_MS)), GPU_QUIET_MS);
    };
    const worker = gpuLast = gpuWorker = gpu!();
    let ended: () => void;
    gpuEnded = new Promise<void>((resolve) => { ended = resolve; });
    gpuStatus = "prompts on the CPU while the GPU gets ready";
    worker.onmessage = ({ data }) => {
      // T205: its buffers and its device let go (gpu.ts's end()), and nothing more from it after a stop
      if (data.type === "ended") return ended();
      if (worker !== gpuWorker) return;
      if (data.type === "progress") return listen();
      clearTimeout(quietTimer);
      if (data.type === "ready") {
        gpuOn = true;
        if (data.blocks.length) times.started(data.blocks);
        gpuChosen = { matrices: data.form, attention: data.attention, key: data.key, remembered: data.remembered, seconds: data.seconds };
        console.info(`gpu: ${data.adapter}: ${Math.round(data.bytes / 1e6)} MB of layers on it in ${data.seconds.toFixed(1)} s`);
        // T147: the matrices' shader this device runs fastest of those that are right here, and what the others came to
        const forms = triedSaid(data.forms, 1);
        const blocks = data.blocks.map(({ count, ms }) => `${count} tokens ${ms.toFixed(1)} ms`).join(", ");
        console.info(`gpu: the matrices by ${data.form}, the attention by ${data.attention} (a pass of the first layer by ${GPU_BLOCK} tokens: ${forms}; a whole block: ${blocks})`);
        // T152: a generation's steps, where gpu.ts made them (else why not)
        if (data.tokens) {
          tokensOn = true;
          gpuChosen.tokens = data.tokens.form;
          gpuChosen.tokenAttention = data.tokens.attention;  // T224: the attention of a token chosen here (T296: the page remembers it)
          gpuChosen.tablePieces = data.tokens.pieces;  // T209: the classifier in pieces past what the device binds
          if (data.tokens.ms !== undefined) steps.gpu(data.tokens.ms);
          tokenStatus = always ? "gpu" : "untimed";
          const kinds = triedSaid(data.tokens.forms, 2);
          const attentions = (data.tokens.attentions ?? []).map((a) => `${a.name} ${a.none ?? (a.ms ? `${a.ms.toFixed(2)} ms` : "untimed")}`).join("; ");
          console.info(`gpu: a token by ${data.tokens.form} (a step of a run of ${tokensMost}: ${kinds}), its attention by ${data.tokens.attention} (${attentions})`);
        } else if (data.tokensWhy) {
          tokensReason = data.tokensWhy;
          tokenStatus = "why";
          console.info(`gpu: answers on the CPU (${tokensReason})`);
        } else if (tokensReason) {
          // (T152's review: a model whose steps were not asked of the GPU says why too, in the console alone: the
          // owner's words have the status line say no reason for the answers)
          tokenStatus = "why";
          console.info(`gpu: answers on the CPU (${tokensReason})`);
        }
        // T156: a model on the GPU alone needs its steps there too; and where /benchmark/ measured the CPU here, its
        // step (the checkpoint read once at the CPU section's fastest, T157's estimate) must not be faster by more
        // than BETTER's margin (the owner's B: the CPU's side estimated, not measured, for a model that does not fit twice)
        if (direct && !data.tokens) return stopGpu(data.tokensWhy ?? tokensReason ?? REASONS.noSteps);
        // (the owner, 2026-09-27: the prompts as well, which the GPU runs about five times as fast, weighed by use)
        if (direct) {
          const block = data.blocks.find((b) => b.count === GPU_BLOCK);
          // (T313's review: the reason's GB/s is the one weighed, the ternary kernels' ratio on it)
          const cpu = cpuOf(direct.cpu, wo!.kind);
          const verdict = aloneVerdict({ size: cpuReadBytes(direct.size, wo!.kind), layerWeights: direct.layerWeights, cpu, usage: direct.usage,
            gpu: { stepMs: data.tokens!.ms, promptMs: block ? block.ms / block.count : undefined } });
          if (verdict.cpuFaster) {
            direct.verdict = { key: data.key, cpu: direct.cpu! };  // the page keeps it: the next load goes on the CPU at once
            return stopGpu(REASONS.cpuFaster(cpu!.GBps, verdict.cpu, verdict.gpu, direct.usage.prompt, direct.usage.written));
          }
        }
        settleGpu?.(always ? PROMPTS_GPU : PROMPTS_UNTIMED);
      } else if (data.type === "unusable") {
        stopGpu(data.reason);
      } else if (data.type === "failed") {
        console.warn(`gpu: ${data.reason}`);
      }
    };
    worker.onerror = (event) => {
      ended();  // a worker that did not start holds nothing
      if (worker === gpuWorker) stopGpu(REASONS.notStarted(event.message));
    };
    listen();
    // T154: LayerNorm's epsilon is the CPU's layernorm kernel's and NumPy's, 1e-5 (GPT-2's and GPT-NeoX's
    // layer_norm_epsilon); parallel: GPT-NeoX's parallel residual
    // (T568.4: the kinds' numbers, forward/kinds.ts's gpu.plan(): null for a kind the model has none of, every one of
    // KindNumbers's: the plan's literal stays typed whole. T641.3: those nulls are the table's, kinds.ts's NO_KIND_NUMBERS)
    const numbers = gpuKinds.reduce<KindNumbers>((all, { plan }) => ({ ...all, ...plan }), NO_KIND_NUMBERS);
    worker.postMessage({ type: "start", memory, plan: { dim, hidden, layers, heads, kvHeads, headSize, turned, seqLen,
      kvStart, eps: layerNorm ? 1e-5 : eps, layerNorm, parallel: Boolean(parallel), activation, windows, local: locals, localCos, localSin,
      kinds, places, ...numbers,
      // (T334.1: every layer's heads and places, a Gemma 4's heads of v normed and its inputs of every layer)
      shapes: layerShapes, blockLayers: lastKept(shape) + 1, valueNorm, perLayer: perLayer && { width: perLayer.width, inputs: gpuInputs },
      // (T271.1: a rotated basis, which the GPU's worker turns every matrix's input into and an embedded row back from)
      rotated: rotated ? { block: rotated, signs: Object.entries(signs!).map(([width, at]) => ({ width: Number(width), at })) } : null,
      batch: GPU_BLOCK,
      matrices, codebooks,
      vectors: gpuVectors(), rows: gpuRows, tokens: gpuIds ? gpuTokensPlan() : null,
      cos: cosTable, sin: sinTable, staging, force: gpuForce, remembered: gpuRemembered, direct: Boolean(direct),
      words: { done: GPU_DONE, failed: GPU_FAILED, beat: GPU_BEAT, wanted: GPU_WANTED } } });
  }
  // the prompt stays on the CPU from here on (why: what the console says, where it was on the GPU); the GPU's worker
  // lets go of the device and ends
  function stopGpu(why?: string) {
    clearTimeout(quietTimer);
    if (gpuOn && why) console.warn(`gpu: ${why}: the prompts and the tokens go on on the CPU`);
    // T156: the layers were on the GPU alone: the worker loads the model again on the CPU (not when it is let go)
    if (direct && why && !directLost) {
      directLost = why;
      direct.onLost?.(why);
    }
    gpuOn = false;
    tokensOn = false;
    tokenStatus = null;
    if (ctl) Atomics.store(ctl, GPU_WANTED, 0);  // T147: a request still under way writes nothing now
    gpuWorker?.postMessage({ type: "stop" });
    gpuWorker = null;
    gpuReason = why ?? REASONS.letGo;
    const note = `prompts on the CPU (${gpuReason})`;
    if (settleGpu) settleGpu(note);
    else if (gpu) gpuStatus = note;
  }
  // T148: whether a block of count tokens at pos0 goes to the GPU: where the GPU holds the keys and values before it,
  // and is faster for count tokens than the CPU on the threads in use now (promptTimes); and the first whole block of
  // a prompt where the GPU is to be timed again (recheck)
  function gpuTakes(count: number, pos0: number) {
    // (T545: and where the state of the layers that keep one is that of the position before it, as the CPU's would be:
    // else the CPU says it is not)
    if (!gpuOn || pos0 > gpuEnd || forcedSide === "cpu" || !follows(pos0)) return false;
    if (always || forcedSide === "gpu") return true;
    const known = times.of(count, threads.count);
    if (!known) return false;  // the CPU is timed first, on this prompt
    return known.faster || (recheck === "gpu" && pos0 === 0 && count === GPU_BLOCK);
  }
  // T148: the verdict for a whole block, as a prompt begins: the status line has it (the fewest tokens the GPU takes,
  // rounded up to a block of the CPU's, and none said up to one: the line does not move with every prompt), and the
  // console says it where it changes. Until the CPU is timed, the line stays as the GPU left it
  function verdict() {
    const most = times.of(GPU_BLOCK, threads.count), from = times.threshold(GPU_BLOCK, threads.count);
    if (!most || always) return;
    const status = from! > GPU_BLOCK ? PROMPTS_CPU
      : from! > BATCH ? `prompts of ${Math.ceil(from! / BATCH) * BATCH} tokens and more on WebGPU` : PROMPTS_GPU;
    if (status !== gpuStatus) {
      console.info(`gpu: a block of ${GPU_BLOCK} tokens: ${most.gpu.toFixed(1)} ms on the GPU, ${most.cpu.toFixed(1)} ms on the ` +
        `CPU (${threads.count} thread${threads.count > 1 ? "s" : ""}), the GPU from ${from! > GPU_BLOCK ? "no count" : `${from} tokens`}: ${status}`);
    }
    gpuStatus = status;
  }
  // T641.11: a request of the GPU's worker (made of its serial, the next of gpuRequests), waited for in the control
  // area: "done", "stalled" (no answer, nor a beat, within stalledMs: waitUntil's) or "failed" (GPU_FAILED: the GPU's
  // worker said why in the console). What follows each is the caller's
  function asked(request: (serial: number) => ToGpu): "done" | "stalled" | "failed" {
    const serial = ++gpuRequests;
    Atomics.store(ctl!, GPU_WANTED, serial);
    gpuWorker!.postMessage(request(serial));
    if (!waitUntil(GPU_DONE, (seen) => seen === serial, GPU_BEAT)) return "stalled";
    return Atomics.load(ctl!, GPU_FAILED) ? "failed" : "done";
  }
  // A block of a prompt (up to GPU_BLOCK tokens at pos0, pos0 + 1, ...) through the layers on the GPU: false where it
  // must go to the CPU instead (no GPU, keys and values the GPU does not have, a failure)
  function promptOnGpu(tokens: number[], pos0: number) {
    const count = tokens.length, began = now();
    if (!direct && pos0 + count - 1 >= cpuSide.capacity) grow(pos0 + count - 1);
    views();
    // the GPU reads the rows from there (T210: on the GPU alone, it embeds the tokens itself)
    if (!direct) embed(tokens, pos0, gpuRows, D);
    // (T334.1: and the rows of the table of every layer's inputs, which the CPU reads as for its own layers; T334.3: on
    // the GPU alone too, whose table stays with the CPU)
    if (perLayer) layersInputs(tokens);
    const fresh = stateUp(pos0);
    const answer = asked((serial) => ({ type: "prompt", serial, count, pos: pos0, fresh, ...(direct ? { tokens } : {}) }));
    if (answer !== "done") {
      stopGpu(answer === "stalled" ? REASONS.stalled(stalledMs) : REASONS.blockFailed);
      return false;
    }
    views();
    // T243: a key or a value that is no finite number: the block is refused as a step with an id outside the vocabulary
    // is (T219): nothing of it written, the GPU's positions not counted as the cache's, the GPU stopped, and the CPU
    // takes the block from its own keys and values (forwardMany). T210: a model on the GPU alone reads none back (its
    // keys and values stay on the GPU, where T219's flag on the logits of the steps is what guards them)
    if (!direct && !stagingFinite(count)) {
      stopGpu(REASONS.keysInBlock(pos0));
      return false;
    }
    if (!direct) fromStaging(pos0, count);
    // (T545: the state the convolution layers left, which the next block or token goes on from; T271.2: the GPU's own is
    // that position's too)
    stateFromStaging(pos0 + count, !direct);
    gpuStateAt = pos0 + count;
    gpuEnd = pos0 + count;
    gpuTokens += count;
    times.gpu(count, now() - began);
    if (recheck === "gpu") recheck = null;
    return true;
  }
  // T210: the GPU's own keys and values of count positions from pos (a model on the GPU alone keeps none here), read
  // back GPU_BLOCK positions a request through staging: in float32, [layers][count][width] each, as keysAndValues
  // (T545: the attending layers', by their places. T334.3: each of its own heads' width, a Gemma 4's narrow and wide
  // ones, and none of a layer that reads another's keys and values: as the CPU's cache reads its own, cache.ts's read();
  // in staging a layer's positions are of its own width, dense, in a place of the widest's, kvDim, as block.ts's keysOut()
  // puts them)
  const keptWidths = layerShapes.flatMap(({ head, kvHeads: lKvHeads, kept }, l) => (kinds[l] === "attention" ? [kept < 0 ? 0 : lKvHeads * head] : []));
  function gpuKeysAndValues(pos: number, count: number) {
    const starts = keptWidths.map((_, p) => keptWidths.slice(0, p).reduce((sum, width) => sum + width, 0) * count);
    const out = [0, 1].map(() => new Float32Array(keptWidths.reduce((sum, width) => sum + width, 0) * count));
    for (let at = 0; at < count; at += GPU_BLOCK) {
      const part = Math.min(GPU_BLOCK, count - at);
      if (!gpuOn) throw new Error(`The GPU stopped (${directLost ?? gpuReason}), and this model's keys and values were on it alone`);
      if (asked((serial) => ({ type: "keys", serial, count: part, pos: pos + at })) !== "done") {
        throw new Error("The GPU did not read its keys and values back");
      }
      views();
      for (let side = 0; side < 2; side++) {
        keptWidths.forEach((width, l) => {
          for (let t = 0; t < part; t++) {
            const from = (staging + (side * attending + l) * GPU_BLOCK * kvDim * 2 + t * width * 2) / 2, to = starts[l] + (at + t) * width;
            for (let i = 0; i < width; i++) out[side][to + i] = halfToFloat(cpuSide.H[from + i]);
          }
        });
      }
    }
    return { keys: out[0], values: out[1] };
  }
  // T148: a block of a prompt on the CPU, BATCH at a time (T108), each whole one timed where the GPU is there to
  // weigh against (not while it starts: its upload and compilation share the CPU and the memory)
  function promptOnCpu(tokens: number[], pos0: number) {
    for (let i = 0; i < tokens.length; i += BATCH) {
      const piece = tokens.slice(i, i + BATCH), began = now();
      run(piece, pos0 + i, false);
      if (gpuOn && piece.length === BATCH) {
        times.cpu(threads.count, (now() - began) / BATCH);
        if (recheck === "cpu") recheck = null;
      }
    }
  }

  // T152: the verdict for a generation's steps, as a generation begins: the status line has it (it changes only there),
  // and the console says it where it changes
  function tokenVerdict() {
    const known = tokensOn && !always ? steps.of(threads.count) : null;
    if (!known) return;
    const status = known.faster ? "gpu" : "cpu";
    if (status !== tokenStatus) {
      console.info(`gpu: a step of a generation: ${known.gpu.toFixed(2)} ms on the GPU, ${known.cpu.toFixed(2)} ms on the CPU ` +
        `(${threads.count} thread${threads.count > 1 ? "s" : ""}): answers on ${known.faster ? "WebGPU" : "the CPU"}`);
    }
    tokenStatus = status;
  }
  // T152: whether the steps of a generation go to the GPU now (see tokenBlock)
  function gpuSteps() {
    if (!tokensOn || !gpuOn || forcedSide === "cpu") return false;
    if (always || forcedSide === "gpu") return true;
    if (threads.searching) return false;
    if (tokenRecheck === "gpu") return true;
    if (tokenRecheck === "cpu") return false;
    return Boolean(steps.of(threads.count)?.faster);
  }
  /** T152: count steps of generate() on the GPU from token at pos: the forward pass of each token and the sampling of
   * the next (the penalty over the last of history, whose length is length; temperature, topp; randoms: a number for
   * each step, the CPU's generator's, none where greedy; stops: the stop tokens; T546: topK, minP, presence, and
   * written: how many of the history's latest were sampled, of which the presence penalty is). Returns the ids sampled (a stop
   * token last where one came), whose keys and values are in the cache then as the CPU would have written them; or
   * undefined where the GPU did not take them (the CPU takes the step instead: nothing of it was written). Not null:
   * Pyodide makes JavaScript's null jsnull, which is not None (T152's review), and undefined None */
  function generateMany(token: number, pos: number, history: Listed, length: number, count: number, temperature: number, topp: number, penalty: number,
    randoms: Listed, stops: Listed, topK = 0, minP = 0, presence = 0, written = 0) {
    const list = (x: Listed) => (x?.toJs ? x.toJs() : [...(x ?? [])]);
    // (T545.2: and steps that go on from the state of the layers that keep one, where the model has those: else the
    // CPU's step says why it cannot, follow()'s words)
    // (T244: and steps that would take up keys or values of the CPU's that were no finite numbers, which a float16
    // cache keeps as 65536: the CPU's step stops on its logits)
    if (!gpuSteps() || count < 1 || count > tokensMost || (!direct && (!follows(pos) || unfiniteBy(pos)))) return undefined;
    const stopList = list(stops);
    if (stopList.length > STOPS_MOST) {
      tokensOn = false;
      tokensReason = REASONS.stops(STOPS_MOST);
      tokenStatus = "why";
      console.info(`gpu: answers on the CPU (${tokensReason})`);
      return undefined;
    }
    const began = now();
    if (!direct && pos + count - 1 >= cpuSide.capacity) grow(pos + count - 1);
    views();
    const fresh = stateUp(pos);
    // (T334.2: and the rows of the table of every layer's inputs of the token fed, as a block's: the GPU's worker projects
    // its embedded row itself. T334.3: on the GPU alone too)
    if (perLayer) layersInputs([token]);
    // (T210: on the GPU alone, no cache here to go up from, nor any position the GPU does not hold)
    const answer = asked((serial) => ({ type: "tokens", serial, count, pos, fresh, from: direct ? pos : Math.min(gpuEnd, pos), token, history: list(history), length, written,
      cache: direct ? null : { places: cpuSide.places(), half: halfKV }, settings: { temperature, topp, penalty, topK, minP, presence, stops: stopList }, randoms: list(randoms) }));
    if (answer !== "done") {
      stopGpu(answer === "stalled" ? REASONS.stalled(stalledMs) : REASONS.tokenFailed);
      return undefined;
    }
    views();
    const words = new Int32Array(memory.buffer, gpuIds, 2 + tokensMost), sampled = words[0], notFinite = words[1 + tokensMost];
    if (notFinite) {
      // T219: the sampler refused the step after the `sampled` ones: its logits held a NaN or +inf, or none over
      // -3.4e38 (the State's not_finite word, set by the bits: WGSL lets a GPU take NaN and infinities as absent). The
      // whole request is refused as one with an id outside the vocabulary below is (nothing of it written, the ids
      // before it not taken), the GPU stops, and the CPU takes the step again and stops where its own logits are not
      // finite either (T195's NOT_FINITE). A model on the GPU alone cannot: it stops, said in words
      if (direct) throw new Error(OUTSIDE_VOCABULARY);
      stopGpu(REASONS.logits(pos + sampled));
      return undefined;
    }
    if (!(sampled >= 1 && sampled <= count)) {
      stopGpu(REASONS.sampledFew(sampled, count));
      return undefined;
    }
    // T219: an id outside the vocabulary is what SAMPLE gives for logits that are not finite numbers (NONE, -1: T195,
    // WGSL lets a GPU take NaN and infinities as absent). The step is refused, nothing of it written: the CPU takes it
    // again and stops where its own logits are not finite either (T195's NOT_FINITE), and the GPU, whose numbers are
    // no longer trusted, stops here. A model on the GPU alone cannot take the step on the CPU: it stops, said in words
    const ids = Array.from(words.subarray(1, 1 + sampled));
    const outside = ids.find((id) => !(id >= 0 && id < vocab));
    if (outside !== undefined) {
      if (direct) throw new Error(OUTSIDE_VOCABULARY);
      stopGpu(REASONS.sampledOutside(outside, vocab));
      return undefined;
    }
    // the keys and values of the positions sampled, float16 in the staging place as a prompt's block's (T147), into the
    // cache (T160's review of T152: a float32 cache, a grouped-query model's, widens them as a prompt's). T210: none
    // on the GPU alone. T243: where one of them is no finite number, the whole request is refused as above (nothing
    // written, none of its ids taken): the CPU takes the step, from keys and values that are its own
    if (!direct && !stagingFinite(sampled)) {
      stopGpu(REASONS.keysInStep(pos));
      return undefined;
    }
    // (T545.2: the state of the layers that keep one as the last step left it; T271.2: where a stop token came before the
    // last, the steps after it went on past the position the CPU is at, and no state of that position came back: only
    // position 0 goes on from there, as a generation that stopped does)
    const whole = sampled === count;
    if (!direct) fromStaging(pos, sampled);
    stateFromStaging(whole ? pos + count : null, !direct);
    gpuStateAt = whole ? pos + count : -1;
    gpuEnd = pos + sampled;
    gpuSampled += sampled;
    if (sampled === count) steps.gpu((now() - began) / count);
    if (tokenRecheck === "gpu") tokenRecheck = null;
    return ids;
  }
  // ---- T378.2: what happens to the GPU's side, as the rest of the engine tells it, and what it is asked
  /** the page began a generation (after the threads were told so: a search of theirs that begins with it is seen
   * here): the counts of the generation begin again, and now and then the side not chosen is to be timed again */
  function generationBegan() {
    gpuTokens = 0;
    // T148: halfway between the threads' checks, a prompt goes to the side not chosen, so that its time stays
    // today's (a device that heats up, a GPU timed while the CPU was busy)
    written = 0;
    const whole = gpuOn && !always ? times.of(GPU_BLOCK, threads.count) : null;
    if (whole && ++sinceCheck >= GPU_RECHECK && !recheck && !threads.searching) {
      recheck = whole.faster ? "cpu" : "gpu";
      sinceCheck = 0;
      console.info(`gpu: the ${recheck === "cpu" ? "CPU on the end" : "GPU on the beginning"} of the next long prompt, to time it again`);
    }
    // T152: the same for the steps of a generation, the side not chosen taking its first ones
    gpuSampled = 0;
    const stepsNow = tokensOn && !always ? steps.of(threads.count) : null;
    if (stepsNow && ++sinceTokens >= GPU_RECHECK && !tokenRecheck && !threads.searching) {
      tokenRecheck = stepsNow.faster ? "cpu" : "gpu";
      cpuRecheck = TOKEN_RECHECK;
      sinceTokens = 0;
      console.info(`gpu: the ${tokenRecheck === "cpu" ? `CPU on the first ${TOKEN_RECHECK} steps` : "GPU on the first steps"} of the next generation, to time it again`);
    }
    tokenVerdict();
  }
  /** T147: how many tokens of a prompt Python hands prompt() at once: GPU_BLOCK where the GPU takes a whole block
   * (T148: where it is faster), else BATCH (a longer call keeps the worker from answering for longer, and the CPU
   * gains nothing from it) */
  function promptBlock() {
    if (!gpuOn || forcedSide === "cpu") return BATCH;
    if (always || forcedSide === "gpu") return GPU_BLOCK;
    const whole = times.of(GPU_BLOCK, threads.count);
    return whole && (whole.faster || (recheck === "gpu" && written === 0)) ? GPU_BLOCK : BATCH;
  }
  /** T108, T135: the tokens of a prompt (list) at positions pos, pos + 1, ..., none of which makes logits: each block
   * on the GPU where it is on and takes it (GPU_BLOCK at a time), else on the CPU, BATCH at a time through the layers */
  function prompt(list: number[], pos: number) {
    for (let at = 0; at < list.length;) {
      const block = list.slice(at, at + (gpuOn ? GPU_BLOCK : BATCH)), from = pos + at;
      if (from === 0) verdict();
      // T148: the CPU timed again on the last 2 × BATCH tokens of a prompt (its last block is the short one), the
      // rest of that block where it goes
      const tail = recheck === "cpu" && block.length < GPU_BLOCK ? Math.min(block.length, 2 * BATCH) : 0;
      const head = block.slice(0, block.length - tail);
      if (head.length && (!gpuTakes(head.length, from) || !promptOnGpu(head, from))) promptOnCpu(head, from);
      if (tail) promptOnCpu(block.slice(head.length), from + head.length);
      at += block.length;
    }
    written = pos + list.length;
  }
  /** T135: the CPU is about to write the positions from pos on (run()): from there on the cache holds what the GPU's
   * own keys and values do not */
  function cpuWrote(pos: number) {
    gpuEnd = Math.min(gpuEnd, pos);
    gpuStateAt = -1;  // (T271.2: the CPU's state moves on: the GPU's is not the one to go on from)
  }
  /** T156: something was to run on the CPU of a model whose layers are on the GPU alone (a block or a step the GPU
   * did not take): the GPU's side is lost (the worker loads the model again on the CPU), and this is the error to throw */
  function notHere() {
    if (!directLost) stopGpu(REASONS.notTaken);
    return new Error(`The GPU stopped (${directLost}), and this model's weights were on it alone`);
  }
  // a step cpuStepBegan() said to time, until cpuStepEnded()
  let stepping = false;
  /** T152: a token is about to run on the CPU. Whether it is a step to time against the GPU's (one that makes logits,
   * where the GPU takes steps): the caller times it then and says cpuStepEnded(its milliseconds) */
  function cpuStepBegan(needLogits: boolean) {
    stepping = needLogits && tokensOn && gpuOn;
    return stepping;
  }
  /** the step cpuStepBegan() said to time took this long. Nothing where no such step began (T456: as the threads'
   * tokenEnded()) */
  function cpuStepEnded(milliseconds: number) {
    if (!stepping) return;
    stepping = false;
    steps.cpu(threads.count, milliseconds);
    if (tokenRecheck === "cpu" && --cpuRecheck <= 0) tokenRecheck = null;
  }
  /** T152: how many steps of a generation Python hands generateMany() at once now: GPU_TOKENS (T334.2: tokensMost) where the GPU takes
   * them (it is faster, or it is timed again), 0 where the CPU takes the step (the forward pass, and the sampling in
   * Python). Not while the threads are searched: that times the CPU's tokens */
  const tokenBlock = () => (gpuSteps() ? tokensMost : 0);
  /** T184 (the benchmark's page path): every block of a prompt on "cpu" or on "gpu" (where the GPU is on and holds
   * the keys and values before it, as gpuForce.always), or anything else: each where it is faster (promptTimes) */
  function put(side: Side) {
    forcedSide = side;
  }
  /** The engine is let go: the GPU's worker stops. T205: resolves once it has let go of its buffers and its device, or
   * after GPU_END_MS (the worker is terminated then), true where it said so: the next model is read after it (an
   * iPhone's tab went down where the GPU of the one before still held up to 189 MB as the next came from the cache) */
  function release() {
    if (gpuWorker) stopGpu();
    const worker = gpuLast;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const late = new Promise<boolean>((resolve) => { timer = setTimeout(() => resolve(false), GPU_END_MS); });
    return Promise.race([gpuEnded.then(() => true), late]).then((ended) => {
      clearTimeout(timer);
      if (!ended) {
        console.warn(`gpu: the GPU's worker did not end within ${GPU_END_MS / 1000} s: terminated`);
        worker?.terminate?.();
      }
      return ended;
    });
  }
  // T378.2: the state above has this one owner: the engine tells it what happened (generationBegan, prompt, cpuWrote,
  // cpuStepBegan and cpuStepEnded, generateMany, put, notHere, release), asks it (gettingReady, promptBlock, tokenBlock,
  // keysAndValues), and reads what the page is shown of it; nothing outside assigns a variable of it
  return {
    generationBegan, prompt, cpuWrote, cpuStepBegan, cpuStepEnded, generateMany, put, notHere, release,
    gettingReady: gpuGettingReady, promptBlock, tokenBlock, keysAndValues: gpuKeysAndValues,
    /** T135: where the worker has WebGPU, a promise of what the status line says of the GPU, settled once the layers
     * are on the GPU or it is known that they will not be (T148: nothing waits for it); undefined where it has none */
    note: gpuNote,
    /** T148: what the status line says of the GPU now (it changes with the times of the prompts) */
    // (T368.4: a line or, where the engine has no GPU, undefined: null, nothing to say yet, is only while this function
    // runs, which starts the GPU's worker or refuses it before it returns)
    get status() { return statusNow() as string | undefined; },
    /** what the GPU chose as it started ({ matrices, attention, key, remembered, seconds, ... }: the page shows it and
     * remembers it): once it did, and while it is on */
    get chosen() { return gpuChosen; },
    get ready() { return gpuOn ? gpuChosen : undefined; },
    /** T184: why the prompts stay on the CPU (no WebGPU, a fallback adapter, a model the GPU does not take yet, a
     * failure), or null while none is known; T152: and why a generation's steps do */
    get whyNot() { return gpu ? gpuReason : (typeof self !== "undefined" && self.navigator?.gpu ? REASONS.notUsedInRound : REASONS.noWebGpu); },
    get stepsWhyNot() { return gpu ? gpuReason ?? tokensReason : (typeof self !== "undefined" && self.navigator?.gpu ? REASONS.notUsedInRound : REASONS.noWebGpu); },
    /** T135, T152: the tokens of a prompt and the steps that went through the GPU since the generation began */
    get promptTokens() { return gpuTokens; },
    get sampled() { return gpuSampled; },
  };
}
