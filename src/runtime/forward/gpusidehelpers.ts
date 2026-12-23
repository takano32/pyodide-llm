// Extended design notes moved from gpuside.ts (T759):
// forward/gpuside.ts (T349): the GPU's side of one engine (what the GPU would hold of the model and why it would not
// take it is gpufit.ts's, T457.1): the GPU's worker (src/runtime/gpu.ts) started and stopped, a prompt's blocks and a
// generation's steps through it, and which of them go there (T135, T148, T152, T156, T210).
// A module of src/runtime/forward.ts; it reads jobs.ts and its neighbours by static imports.
// CPU keeps (a Gemma 4's inputs of every layer, which it reads from the saved file a token at a time: the token a step
// feeds is the step before's, which the GPU samples, so that a request of more would need the table on the GPU, 2.6 GB
// of the E2B's in int8). T334.3: on the GPU alone too, whose table stays with the CPU (the E4B's is 3.2 GB: on the GPU
// it would be 8.7 GB there, past what a phone of 8 GB has; TASKS.md's T334.3 weighs the two)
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
// recheck: the side not chosen that a part of the next long prompt goes to, to time it again ("cpu": the last
// 2 × BATCH tokens of the prompt, "gpu": its first GPU_BLOCK; a GPU, then the CPU, is the order a prompt may take),
// every GPU_RECHECK generations after the first verdict (sinceCheck), until it is timed (the review of T148: every
// block on the other side put a GPU faster from 17 to 64 tokens on blocks of 16, 1.47 times as long, and never
// timed the CPU). written: the positions this generation has filled
// from (-1: it is not: the GPU's worker takes the CPU's up first, staged). A request that goes on from it puts nothing
// up (fresh); the CPU writing anything, a request refused or given up, or a GPU's state that is no position's (steps
// that stopped before their last) makes it -1. The GPU's worker clears its own at position 0 whatever this says
// the status line says of them (gpuLine's answers); tokenRecheck, cpuRecheck, sinceTokens: the side not chosen timed again now and then
// (the CPU's first TOKEN_RECHECK steps of a generation, or the GPU's first run), every GPU_RECHECK generations after
// the first verdict, as a prompt's; gpuSampled: the steps the GPU took since the generation began
// { rows, n, packing (T547.1), at: [values, scales] }, the final norm's weights, where the ids go, and the steps a submission.
// T226: the final LayerNorm's bias and GPT-2's positions (float32, a row a position), 0 where the model has none; and
// whether its classifier has outlier channels (T92), and (T232) which they are
// weight, as llm.pack_ternary packs them, which the GPU takes as they are)
// (T545: a matrix of some of the layers, an LFM2's attending or convolution layers', is theirs alone: of says whose)
// (T547.3.1: a stack whose layers are each of a kind of their own, packing "layers" and each layer's packing, its
// values where its own matrix has them)
// (T334.2: and what only a generation's steps read, where they go to the GPU)
// layer_norm_epsilon); parallel: GPT-NeoX's parallel residual
// (T568.4: the kinds' numbers, forward/kinds.ts's gpu.plan(): null for a kind the model has none of, every one of
// KindNumbers's: the plan's literal stays typed whole. T641.3: those nulls are the table's, kinds.ts's NO_KIND_NUMBERS)
// is (T219): nothing of it written, the GPU's positions not counted as the cache's, the GPU stopped, and the CPU
// takes the block from its own keys and values (forwardMany). T210: a model on the GPU alone reads none back (its
// keys and values stay on the GPU, where T219's flag on the logits of the steps is what guards them)
// back GPU_BLOCK positions a request through staging: in float32, [layers][count][width] each, as keysAndValues
// (T545: the attending layers', by their places. T334.3: each of its own heads' width, a Gemma 4's narrow and wide
// ones, and none of a layer that reads another's keys and values: as the CPU's cache reads its own, cache.ts's read();
// in staging a layer's positions are of its own width, dense, in a place of the widest's, kvDim, as block.ts's keysOut()
// puts them)
// CPU's step says why it cannot, follow()'s words)
// (T244: and steps that would take up keys or values of the CPU's that were no finite numbers, which a float16
// cache keeps as 65536: the CPU's step stops on its logits)
// -3.4e38 (the State's not_finite word, set by the bits: WGSL lets a GPU take NaN and infinities as absent). The
// whole request is refused as one with an id outside the vocabulary below is (nothing of it written, the ids
// before it not taken), the GPU stops, and the CPU takes the step again and stops where its own logits are not
// finite either (T195's NOT_FINITE). A model on the GPU alone cannot: it stops, said in words
// WGSL lets a GPU take NaN and infinities as absent). The step is refused, nothing of it written: the CPU takes it
// again and stops where its own logits are not finite either (T195's NOT_FINITE), and the GPU, whose numbers are
// no longer trusted, stops here. A model on the GPU alone cannot take the step on the CPU: it stops, said in words
// cache (T160's review of T152: a float32 cache, a grouped-query model's, widens them as a prompt's). T210: none
// on the GPU alone. T243: where one of them is no finite number, the whole request is refused as above (nothing
// written, none of its ids taken): the CPU takes the step, from keys and values that are its own

// forward/gpusidehelpers.ts (T739): types and formatting helpers split from forward/gpuside.ts.
import type { CachePlace, Matrix, Tokens, Tried } from "../contracts/gpu/protocol.ts";
import type { GpuChose } from "../contracts/messages.ts";
import { FFN_MATRICES, gpuPacking } from "./alone.ts";
import type { Placed, Shape, Taken } from "./gpufit.ts";
import { kindOf } from "./gpufit.ts";
import { REASONS } from "./reasons.ts";

/** T456: the side the benchmark puts every block of a prompt and every step on, or null: the page's choice */
export type Side = "cpu" | "gpu" | null;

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
  readonly H: Uint16Array;
  readonly capacity: number;
};
import type { GpuWorker } from "./engine-types.ts";
export type { GpuWorker };
// what the GPU chose as it started, as the page is shown it and keeps it
export type Chosen = Omit<GpuChose, "type" | "load" | "note">;
// ids as Python hands them (a PyProxy of a list, which toJs() copies) or as JavaScript does; none: an empty list
export type Listed = (Iterable<number> & { toJs?(): number[] }) | null | undefined;
// (the control area's words and the GPU's worker are read where the GPU is on and nowhere else: ctl! and gpuWorker! below)

// T135: the GPU's worker says something at least this often while it puts a model on the GPU: after every step, each
// of which it gives up itself after 180 s (gpu.ts's STEP_MS, T147: SwiftShader compiles a shader in up to 90 s). A
// worker quiet for longer than that is one the browser ended
export const GPU_QUIET_MS = 200000;

function requireInt(value: number, name: string, min: number, max?: number): number {
  if (!Number.isInteger(value) || value < min || (max !== undefined && value > max)) {
    const bound = max !== undefined ? `[${min}, ${max}]` : `>= ${min}`;
    throw new Error(`${name} must be an integer ${bound}, got ${value}.`);
  }
  return value;
}

function requireNonNegativeFinite(value: number, name: string): number {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a non-negative finite number, got ${value}.`);
  }
  return value;
}

function requireAddressPair(pair: readonly number[], label: string): [number, number] {
  if (pair.length < 2) {
    throw new Error(`${label} must provide [values, scales] offsets, got length ${pair.length}.`);
  }
  const valuesOffset = requireInt(pair[0], `${label}[0]`, 0);
  const scalesOffset = requireInt(pair[1], `${label}[1]`, 0);
  return [valuesOffset, scalesOffset];
}

// T147: the forms a device timed as the GPU's worker started, as the console says them (digits: of their ms)
export function triedSaid(forms: readonly Tried[], digits: number): string {
  requireInt(digits, "digits", 0, 20);
  return forms
    .map((f) => {
      const timing =
        typeof f.ms === "number" && Number.isFinite(f.ms) && f.ms > 0 ? `${f.ms.toFixed(digits)} ms` : "untimed";
      return `${f.name} ${f.none ?? (f.remembered ? "remembered" : timing)}`;
    })
    .join("; ");
}

/** T1322: Shared contract between forward/gpuside.ts, forward/alone.ts, and forward/engine-facade.ts. */
export interface GpuSideController {
  generationBegan(): void;
  prompt(list: number[], pos: number): void;
  cpuWrote(pos: number): void;
  cpuStepBegan(needLogits: boolean): boolean;
  cpuStepEnded(milliseconds: number): void;
  generateMany(
    token: number,
    pos: number,
    history: Listed,
    length: number,
    count: number,
    temperature: number,
    topp: number,
    penalty: number,
    randoms: Listed,
    stops: Listed,
    topK?: number,
    minP?: number,
    presence?: number,
    written?: number,
  ): number[] | undefined;
  put(side: Side): void;
  notHere(): Error;
  release(): Promise<boolean>;
  gettingReady(): boolean;
  promptBlock(): number;
  tokenBlock(): number;
  keysAndValues(from: number, count: number): { keys: Float32Array; values: Float32Array };
  readonly note: Promise<string> | undefined;
  readonly status: string | undefined;
  readonly chosen: Chosen | null;
  readonly ready: Chosen | null | undefined;
  readonly whyNot: string | null;
  readonly stepsWhyNot: string | null | undefined;
  readonly promptTokens: number;
  readonly sampled: number;
}

/** T1322: Unified reason when GPU worker is inactive or unavailable. */
export function resolveNoGpuReason(hasNavigatorGpu: boolean): string {
  return hasNavigatorGpu ? REASONS.notUsedInRound : REASONS.noWebGpu;
}

/** T1322: Shared recheck scheduler for both prompt blocks and generation steps. */
export function nextRecheckSide(
  enabled: boolean,
  always: boolean,
  faster: boolean | null,
  since: number,
  threshold: number,
  activeRecheck: "cpu" | "gpu" | null,
  searching: boolean,
): { recheck: "cpu" | "gpu" | null; since: number; triggered: boolean } {
  requireNonNegativeFinite(since, "since");
  if (!Number.isFinite(threshold) || threshold < 1) {
    throw new Error(`threshold must be a finite number >= 1, got ${threshold}.`);
  }
  if (!enabled || always || faster === null) {
    return { recheck: activeRecheck, since, triggered: false };
  }
  const nextSince = since + 1;
  if (nextSince >= threshold && !activeRecheck && !searching) {
    return { recheck: faster ? "cpu" : "gpu", since: 0, triggered: true };
  }
  return { recheck: activeRecheck, since: nextSince, triggered: false };
}

/** T1322: Build GPU tokens plan using alone.ts gpuPacking contract. */
export function buildGpuTokensPlan(
  shape: Pick<Shape, "dim" | "vocab" | "sharedClassifier" | "softcap">,
  weights: Pick<Placed, "base" | "embedding" | "wcls" | "finalW" | "finalB" | "positions" | "channels">,
  gpuIds: number,
  tokensMost: number,
): Tokens {
  const { wcls, embedding, base, finalW, finalB, positions, channels } = weights;
  if (!wcls) throw new Error("missing classifier matrix");
  requireInt(shape.dim, "shape.dim", 1);
  requireInt(shape.vocab, "shape.vocab", 1);
  requireNonNegativeFinite(shape.softcap, "shape.softcap");
  requireInt(base, "weights.base", 0);
  requireInt(finalW, "weights.finalW", 0);
  requireInt(finalB, "weights.finalB", 0);
  requireInt(positions, "weights.positions", 0);
  requireInt(gpuIds, "gpuIds", 0);
  requireInt(tokensMost, "tokensMost", 1);
  requireInt(wcls.rows, "wcls.rows", 1);
  requireInt(wcls.n, "wcls.n", 1);
  const wclsAt = requireAddressPair(wcls.layer(0), "wcls.layer(0)");
  const embeddingPlan = shape.sharedClassifier
    ? null
    : {
        rows: shape.vocab,
        n: shape.dim,
        packing: gpuPacking(embedding.kind),
        at: requireAddressPair([base + embedding.offset, base + embedding.scales], "embedding.at"),
      };
  return {
    classifier: { rows: wcls.rows, n: wcls.n, packing: gpuPacking(wcls.kind), at: wclsAt },
    embedding: embeddingPlan,
    final: finalW,
    finalBias: finalB,
    positions,
    outliers: channels.length > 0,
    channels: [...channels],
    ids: gpuIds,
    most: tokensMost,
    softcap: shape.softcap,
  };
}

/** T1322: Build GPU matrices plan shared across standard and GPU-alone execution paths. */
export function buildGpuMatricesPlan(
  shape: Shape,
  gpuMatrices: Taken["matrices"],
  includeTokens: boolean,
  cpuFfnLayers?: readonly number[],
): Record<string, Matrix> {
  const { layers, kinds, counts, stackPlaces } = shape;
  requireInt(layers, "shape.layers", 0);
  const cpuFfnSet = cpuFfnLayers && cpuFfnLayers.length > 0 ? new Set(cpuFfnLayers) : null;
  const ffnNames = new Set<string>(FFN_MATRICES);
  const entries: [string, Matrix][] = [];
  for (const [name, m] of Object.entries(gpuMatrices(includeTokens))) {
    requireInt(m.rows, `${name}.rows`, 1);
    requireInt(m.n, `${name}.n`, 1);
    const of = kindOf(name, shape);
    const count =
      Object.entries(counts).find(([k]) => k === name)?.[1] ??
      (of ? kinds.filter((kind) => kind === of).length : layers);
    requireInt(count, `${name}.count`, 0);
    const at = (l: number): [number, number] => {
      const row = m.layers ? m.layers[l].layer(0) : m.layer(l);
      return requireAddressPair(row, `${name}.layer(${l})`);
    };
    if (m.layers && m.layers.length !== count) {
      throw new Error(
        `The matrix ${name} has ${m.layers.length} layers of their own kinds, and the GPU's plan ${count}.`,
      );
    }
    const stackAt = Object.entries(stackPlaces).find(([k]) => k === name)?.[1];
    const isOffloadedFfn = cpuFfnSet !== null && ffnNames.has(name);
    if (isOffloadedFfn) {
      const keptLayers: [number, number][] = [];
      const keptPackings: ReturnType<typeof gpuPacking>[] = [];
      const atMap = Array.from({ length: layers }, () => -1);
      for (let l = 0; l < layers; l++) {
        if (cpuFfnSet.has(l)) continue;
        const srcIdx = stackAt ? stackAt[l] : l;
        if (srcIdx === undefined || srcIdx < 0 || srcIdx >= count) continue;
        atMap[l] = keptLayers.length;
        keptLayers.push(at(srcIdx));
        if (m.layers) keptPackings.push(gpuPacking(m.layers[srcIdx].kind));
      }
      if (keptLayers.length === 0) continue;
      entries.push([
        name,
        {
          rows: m.rows,
          n: m.n,
          ...(m.layers ? { packing: "layers", packings: keptPackings } : { packing: gpuPacking(m.kind) }),
          layers: keptLayers,
          ...(of ? { of } : {}),
          at: atMap,
        },
      ]);
      continue;
    }
    entries.push([
      name,
      {
        rows: m.rows,
        n: m.n,
        ...(m.layers
          ? { packing: "layers", packings: m.layers.map((layer) => gpuPacking(layer.kind)) }
          : { packing: gpuPacking(m.kind) }),
        layers: Array.from({ length: count }, (_, l) => at(l)),
        ...(of ? { of } : {}),
        ...(stackAt ? { at: [...stackAt] } : {}),
      },
    ]);
  }
  return Object.fromEntries(entries);
}
