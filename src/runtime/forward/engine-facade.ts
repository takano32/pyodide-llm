// src/runtime/forward/engine-facade.ts (T1321):
// Public Engine lifecycle, state inspection, and inference facade returned by createForward().

import { BATCH } from "../jobs.ts";
import { shortWords } from "./threads.ts";
import { toIds } from "./backend.ts";
import type { Bound, ForwardBackend, Ids } from "./backend.ts";
import type { gpuSide, Side } from "./gpuside.ts";
import type { softwareThreads } from "./threads.ts";

export interface EngineFacadeDeps {
  memory: WebAssembly.Memory;
  dim: number;
  vocab: number;
  direct: boolean;
  backend: string;
  inFrame: readonly [string, number][];
  gpuIds: number;
  pairs: boolean;
  threads: ReturnType<typeof softwareThreads>;
  onGpu: ReturnType<typeof gpuSide>;
  active: ForwardBackend;
  logitsView: () => Float32Array;
  run: (tokens: number[], pos: number, needLogits: boolean, hiddenOut?: Float32Array) => void;
  through: (tokens: number[], pos: number, needLogits: boolean, hiddenOut?: Float32Array, preEmbedded?: Float32Array) => void;
}

export function createEngineFacade(deps: EngineFacadeDeps) {
  const {
    memory, dim, vocab, direct, backend, inFrame, gpuIds, pairs,
    threads, onGpu, active, logitsView, run, through,
  } = deps;
  const { searchLog, use, find, generationBegan, stop } = threads;
  const { generateMany, promptBlock, tokenBlock } = onGpu;

  return {
    backend,
    setThreads: use,
    findThreads: find,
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
    stopThreads: stop,
    get lostThreads() {
      return threads.lost;
    },
    get threadsShort() {
      return shortWords(threads.short);
    },
    bind(array: Bound) {
      active.bind(array);
    },
    forwardMany(tokens: Ids, pos: number) {
      active.forwardMany(tokens, pos);
    },
    forwardManyLogits(tokens: Ids, pos = 0, out?: Float32Array): Float32Array {
      const ids = toIds(tokens);
      const dest = out ?? new Float32Array(ids.length * vocab);
      for (let i = 0; i < ids.length; i++) {
        active.forward(ids[i] ?? 0, pos + i, true);
        dest.set(logitsView(), i * vocab);
      }
      return dest;
    },
    forwardHidden(tokens: Ids, pos = 0, out?: Float32Array) {
      const ids = toIds(tokens);
      const dest = out ?? new Float32Array(ids.length * dim);
      for (let at = 0; at < ids.length; at += BATCH) {
        const chunk = ids.slice(at, at + BATCH);
        run(chunk, pos + at, false, dest.subarray(at * dim, (at + chunk.length) * dim));
      }
      return dest;
    },
    forwardEmbeddings(
      embeddings: Float32Array | { getBuffer?(type: "f32"): { data: Float32Array; release(): void }; toJs?(): Float32Array },
      pos = 0,
      needLogits = false,
    ) {
      if (direct) throw onGpu.notHere();
      const view = embeddings instanceof Float32Array ? undefined : embeddings.getBuffer?.("f32");
      try {
        const flat = embeddings instanceof Float32Array ? embeddings : view ? view.data : embeddings.toJs?.() ?? new Float32Array(0);
        const total = flat.length / dim;
        for (let at = 0; at < total; at += BATCH) {
          const take = Math.min(BATCH, total - at);
          const lastChunk = needLogits && at + take === total;
          through([], pos + at, lastChunk, undefined, flat.subarray(at * dim, (at + take) * dim));
        }
      } finally {
        view?.release();
      }
    },
    get promptBlock() {
      return promptBlock();
    },
    get frame() {
      return inFrame;
    },
    get gpuForm() {
      return onGpu.chosen?.matrices;
    },
    get gpuAttention() {
      return onGpu.chosen?.attention;
    },
    gpu: onGpu.note,
    get gpuStatus() {
      return onGpu.status;
    },
    get gpuReady() {
      return onGpu.ready;
    },
    get gpuWhyNot() {
      return onGpu.whyNot;
    },
    set gpuSide(side: Side) {
      onGpu.put(side);
    },
    get gpuTokens() {
      return onGpu.promptTokens;
    },
    get gpuSampled() {
      return onGpu.sampled;
    },
    get gpuTokensWhyNot() {
      return onGpu.stepsWhyNot;
    },
    get gpuTokensPlanned() {
      return Boolean(gpuIds);
    },
    get tokenBlock() {
      return tokenBlock();
    },
    generateMany,
    forward(token: number, pos: number, needLogits = true): number | undefined {
      return active.forward(token, pos, needLogits);
    },
    release() {
      return active.release();
    },
    logits: logitsView,
    keysAndValues(from: number, count: number) {
      return active.keysAndValues(from, count);
    },
    memoryBytes: () => memory.buffer.byteLength,
    pairs,
  };
}
