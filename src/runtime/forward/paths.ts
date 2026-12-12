// forward/paths.ts (T349): what /benchmark/ times of the model page's own path through an engine: prompts as the
// page chooses, on the CPU only and on the GPU only (timePrompts, T184), and the threads' search run to its end (endSearch, T190).
// A module of src/runtime/forward.ts, which exports its names as before.

import { BETTER } from "./choice.ts";
import { REASONS } from "./reasons.ts";
import type { Side } from "./gpuside.ts";
import type { PathCell, PathRow } from "../contracts/messages.ts";

// (T368.4, the types) a run of one side: its ms, and the tokens of it the GPU took
export type Run = { ms: number; gpuTokens: number };

export type TimedEngine = {
  readonly gpuReady: unknown;
  readonly gpuWhyNot: string | null | undefined;
  gpuSide: Side;
  readonly gpuTokens: number;
  forwardMany(tokens: number[], pos: number): unknown;
};

export type SearchEngine = {
  readonly searching: boolean;
  readonly threads: number;
  setThreads(count: number): Promise<number>;
};

function yieldTurn(): Promise<void> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      clearTimeout(timer);
      resolve();
    }, 0);
  });
}

// T184: the model page's own path on /benchmark/ (worker/timing.ts's timedPaths, src/bench.ts's pathTable): prompts of counts
// tokens through forwardMany() at position 0 as the page chooses (T148), on the CPU only and on the GPU only
// (engine.gpuSide). The sides take turns, a warm-up round and then PATH_ROUNDS, so that a device that heats up or is
// busy for a while slows all of them alike; each cell is the median with the slowest and the fastest, unsteady where
// they are further apart than the choice's own margin (BETTER). Where the GPU is not on, the page's choice is the CPU:
// one side, timed once ("same" in the other). A GPU side a run of which the GPU did not take whole (it failed or was
// lost on the way: its time is the CPU's) is no GPU's time, and is said as such with why (as T157's lost device).
export const PATH_ROUNDS = 4;
export function timePrompts(
  engine: TimedEngine,
  { words, counts, rounds = PATH_ROUNDS }: { words: number[]; counts: number[]; rounds?: number },
): PathRow[] {
  if (!engine || typeof engine.forwardMany !== "function") {
    throw new Error("timePrompts requires an engine with forwardMany");
  }
  if (!Array.isArray(words) || words.length === 0) {
    throw new Error("timePrompts requires a non-empty words array");
  }
  if (!Array.isArray(counts)) {
    throw new Error("timePrompts requires a counts array");
  }
  if (typeof rounds !== "number" || !Number.isInteger(rounds) || rounds < 1) {
    throw new Error(`timePrompts rounds must be a positive integer, got ${rounds}`);
  }
  for (const count of counts) {
    if (typeof count !== "number" || !Number.isInteger(count) || count <= 0) {
      throw new Error(`timePrompts count must be a positive integer, got ${count}`);
    }
  }
  const gpu = Boolean(engine.gpuReady);
  const sides: Record<string, Side> = gpu ? { chosen: null, cpu: "cpu", gpu: "gpu" } : { cpu: "cpu" };
  const rows: PathRow[] = [];
  try {
    for (const count of counts) {
      const tokens = Array.from({ length: count }, (_, i) => words[i % words.length]);
      const runs: Record<string, Run[]> = {};
      for (const name of Object.keys(sides)) runs[name] = [];
      for (let round = 0; round <= rounds; round++) {
        for (const [name, side] of Object.entries(sides)) {
          engine.gpuSide = side;
          const before = engine.gpuTokens;
          const began = performance.now();
          engine.forwardMany(tokens, 0);
          if (round) {
            const elapsed = performance.now() - began;
            const ms = Number.isFinite(elapsed) && elapsed >= 0 ? elapsed : 0;
            const delta = engine.gpuTokens - before;
            const gpuTokens = Number.isFinite(delta) && delta >= 0 ? delta : 0;
            runs[name].push({ ms, gpuTokens });
          }
        }
      }
      const gpuCell = !gpu
        ? { skip: engine.gpuWhyNot ?? REASONS.notReady }
        : runs.gpu.some((run) => run.gpuTokens < count)
          ? { skip: engine.gpuWhyNot ?? REASONS.notEveryBlock }
          : timedCell(runs.gpu, count);
      rows.push({
        what: "prompt",
        tokens: count,
        chosen: runs.chosen ? timedCell(runs.chosen, count) : { same: "cpu" },
        cpu: timedCell(runs.cpu, count),
        gpu: gpuCell,
      });
    }
  } finally {
    engine.gpuSide = null;
  }
  return rows;
}

/** T184: runs of count tokens ({ ms, gpuTokens }) as a cell: tok/s of the median run, of the slowest and the fastest,
 * the median run's tokens on the GPU, and whether they spread more than BETTER's margin */
export function timedCell(runs: Run[], count: number): PathCell {
  if (!Array.isArray(runs) || runs.length === 0) {
    throw new Error("timedCell requires at least one run");
  }
  if (typeof count !== "number" || !Number.isFinite(count) || count <= 0) {
    throw new Error(`timedCell count must be a positive finite number, got ${count}`);
  }
  for (const run of runs) {
    if (!run || typeof run.ms !== "number" || !Number.isFinite(run.ms) || run.ms < 0) {
      throw new Error(`timedCell run.ms must be a non-negative finite number, got ${run?.ms}`);
    }
    if (typeof run.gpuTokens !== "number" || !Number.isFinite(run.gpuTokens) || run.gpuTokens < 0) {
      throw new Error(`timedCell run.gpuTokens must be a non-negative finite number, got ${run?.gpuTokens}`);
    }
  }
  const sorted = [...runs].sort((a, b) => a.ms - b.ms);
  const middle = sorted[(sorted.length - 1) >> 1];
  const speed = (run: Run) => count / (run.ms / 1000);
  const slowest = sorted[sorted.length - 1];
  return {
    speed: speed(middle),
    low: speed(slowest),
    high: speed(sorted[0]),
    gpuTokens: middle.gpuTokens,
    unsteady: slowest.ms * BETTER > sorted[0].ms,
  };
}

// T190: the number of threads the page path is timed on is the model page's own. findThreads() started from the count
// the model page remembers for this device and model (then there is no search), or from the logical cores; a search is
// run here to its end on generations (write(): one of them, synchronous), as the model page ends it on its first texts.
// T184 stopped it after 8 generations wherever it had come to: the owner's Android timed the path on 1 thread, where the
// model page runs 4. A turn of the event loop between generations: the helpers a larger count needs start meanwhile.
// SEARCH_SECONDS at most; ended says whether the search came to its end.
export const SEARCH_SECONDS = 120;
export async function endSearch(
  engine: SearchEngine,
  write: () => unknown,
  { seconds = SEARCH_SECONDS }: { seconds?: number } = {},
) {
  if (!engine || typeof engine.setThreads !== "function") {
    throw new Error("endSearch requires an engine with setThreads");
  }
  if (typeof write !== "function") {
    throw new Error("endSearch requires a write function");
  }
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    throw new Error(`endSearch seconds must be a non-negative finite number, got ${seconds}`);
  }
  const until = performance.now() + seconds * 1000;
  let generations = 0;
  while (engine.searching && performance.now() < until) {
    write();
    generations += 1;
    await yieldTurn();
  }
  const ended = !engine.searching;
  const found = engine.threads;
  return { threads: await engine.setThreads(found), found, ended, generations };
}
