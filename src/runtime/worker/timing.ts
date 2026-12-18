// worker/timing.ts (T350): what /benchmark/ has the worker time: a generation, and the model page's own path (T184).
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { forwardModule } from "./runtime.ts";
import { threadsRequest, threadsFound } from "./request.ts";
import { llama, engineNow } from "./loaded.ts";
import { memoryShared } from "./pool.ts";
import type { Paths, PathThreads, Status, ToWorker } from "../contracts/messages.ts";
import type { Answering, Llama } from "../contracts/python.ts";
import type { Side } from "../forward.ts";

// T368.3: a run of the writing: the ms of its tokens, and how many of them the GPU took
type Run = { ms: number; gpuTokens: number };

// T45: a warm-up, then the measured run: the prompt, greedy, steps tokens (fewer where the model ends it first). The
// warm-up runs its 8 steps (T184's review: return() on a generator that has not started runs none of it)
// (T476: python, the model loaded now, which the caller relies on being there)
export function timedGeneration(python: Answering, prompt: string, steps: number) {
  warmUp(python, prompt);
  const begin = performance.now();
  const pieces = python.generate.callKwargs(prompt, { steps, temperature: 0, echo: false });
  let tokens = 0;
  try {
    while (!pieces.next().done) tokens += 1;
  } finally {
    pieces.destroy();
  }
  return { tokens, speed: tokens / ((performance.now() - begin) / 1000) };
}
function warmUp(python: Answering, prompt: string) {
  const pieces = python.generate.callKwargs(prompt, { steps: 8, temperature: 0, echo: false });
  try {
    while (!pieces.next().done);
  } finally {
    pieces.destroy();
  }
}

// T184: the model page's own path on the model loaded now (src/bench.ts's pathTable() writes it). The GPU is waited for
// first, GPU_WAIT_S at most (the page does not wait: its first prompts go on the CPU meanwhile; a GPU not ready by then
// is said as such), then the number of threads is the model page's (T190: the count the model page remembers, which
// /benchmark/ passes as the model page does, or else the search run to its end: forward.ts's endSearch()), and every
// side is timed on it (the CPU's times, and so the choice, are per number of threads). The prompts:
// forward.ts's timePrompts(). The writing: sampled tokens after the prompt at the tok/s the page's status line says
// (the engine's stats); T152: where the GPU takes a generation's steps, as the page chooses, on the CPU only and on the
// GPU only (engine.gpuSide), the sides in turn, a run each after the warm-up.
function isLlama(answering: Answering): answering is Llama {
  return "tokenizer" in answering && "bos" in answering;
}

const GPU_WAIT_S = 240, WRITING_RUNS = 3;
export async function timedPaths({ prompt, counts, sampled }: Extract<ToWorker, { type: "paths" }>): Promise<Omit<Paths, "type" | "load">> {
  // (T476: the model loaded now and the forward module, which a load that made an engine has: taken once here)
  const answering = llama, forward = forwardModule;
  if (!answering || !forward) throw new Error("runtime not ready");
  const engine = engineNow();
  if (!engine) return { error: `${answering.backend} runs this model here: the page's path is the NumPy engine's` };
  // (T648.4: forward.ts's engine is a Llama's: a translator has none)
  if (!isLlama(answering)) return { error: `${answering.backend} runs this model here: the page's path is the NumPy engine's` };
  const python = answering;
  if (engine.gpu && !engine.gpuReady) {
    postMessage({ type: "status", text: "the GPU gets ready" } satisfies Status);
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.race([engine.gpu, new Promise((resolve) => (timer = setTimeout(resolve, GPU_WAIT_S * 1000)))]);
    clearTimeout(timer);
  }
  const chosen = engine.gpuReady;
  const gpu: NonNullable<Paths["gpu"]> = chosen ? { seconds: chosen.seconds, matrices: chosen.matrices, attention: chosen.attention }
    : { why: engine.gpuWhyNot ?? `not ready after ${GPU_WAIT_S} s` };
  postMessage({ type: "status", text: "the software threads" } satisfies Status);
  const { threads, found, ended } = await forward.endSearch(engine, () => timedGeneration(python, prompt, 64));
  // how the count came about, for the table's head (T190): src/bench.ts's pathTable() says it. A software thread that
  // stopped (T120: the engine gave its helpers up and runs on one) is said first: found is 1 then, and the search's
  // verdicts or the remembered count would name another count (T190's review)
  const remembered = threadsRequest?.remembered || 0;
  const how: PathThreads = !memoryShared() ? { alone: "no shared memory here" }
    : engine.lostThreads ? { alone: "a software thread stopped" }
    : threads < found ? { alone: `not the ${found} asked for: its software threads did not start` }
    : !ended ? { unfinished: forward.SEARCH_SECONDS }
    : remembered && threads !== remembered ? { alone: `not the ${remembered} the model page remembers: its software threads did not start` }
    : remembered ? { remembered: true }
    : { searched: engine.searchLog.map(({ best, candidate, faster }) => [best, candidate, faster ? candidate : best]) };
  const encoded = python.tokenizer.encode(prompt);
  const words = encoded.toJs();
  encoded.destroy();
  postMessage({ type: "status", text: `prompts of ${counts.join(" and ")} tokens` } satisfies Status);
  const rows = forward.timePrompts(engine, { words: words.length ? words : [python.bos], counts: counts.filter((n) => n <= python.seq_len) });
  const writes = Math.min(sampled, python.seq_len - words.length);  // steps counts the prompt's positions too
  postMessage({ type: "status", text: `writing ${writes} tokens` } satisfies Status);
  warmUp(python, prompt);
  let fewest = writes;  // a stop token may end a run first: its tok/s stands, and the row says the fewest
  // a run of the writing on side ("cpu", "gpu", or null: as the page chooses, T152); whether the GPU took every step
  const written = (side: Side = null): Run => {
    engine.gpuSide = side;
    const before = engine.gpuSampled;
    try {
      const pieces = python.generate.callKwargs(prompt, { steps: words.length + writes, temperature: 0, echo: false });
      try {
        while (!pieces.next().done);
      } finally {
        pieces.destroy();
      }
      const statsProxy = python.stats;
      let stats: ReturnType<typeof statsProxy.toJs>;
      try {
        stats = statsProxy.toJs({ dict_converter: Object.fromEntries });
      } finally {
        statsProxy.destroy?.();
      }
      fewest = Math.min(fewest, stats.sampled);
      const whole = engine.gpuSampled - before >= stats.sampled;
      // as if each had written them all, at its tok/s
      return { ms: (1000 * writes) / stats.tokens_per_second, gpuTokens: whole ? writes : engine.gpuSampled - before };
    } finally {
      engine.gpuSide = null;
    }
  };
  // T152: the sides, where the GPU takes a generation's steps (else the CPU's alone), in turn
  const tokens = Boolean(chosen?.tokens);
  const sides: Record<string, Side> = tokens ? { chosen: null, cpu: "cpu", gpu: "gpu" } : { cpu: "cpu" };
  const runs: Record<string, Run[]> = {};
  for (const name of Object.keys(sides)) runs[name] = [];
  for (let run = 0; run < WRITING_RUNS; run++) {
    for (const [name, side] of Object.entries(sides)) runs[name].push(written(side));
  }
  const row = { what: "generation", tokens: fewest, chosen: tokens ? forward.timedCell(runs.chosen, writes) : { same: "cpu" },
    cpu: forward.timedCell(runs.cpu, writes), gpu: tokens ? forward.timedCell(runs.gpu, writes) : { skip: chosen ? engine.gpuTokensWhyNot ?? "not on the GPU" : gpu.why } };
  // a GPU side the GPU did not take whole (it failed, or was lost, on the way: its time is the CPU's)
  if (tokens && runs.gpu.some((run) => run.gpuTokens < writes)) row.gpu = { skip: engine.gpuTokensWhyNot ?? "the GPU did not take every step" };
  rows.push(row);
  // T190's review: the writing on each number of threads the search goes through (1, 2, 4, ... up to the logical cores,
  // and the page's), in turn: the page's count against the others on this very model. A count the model page remembers
  // is not searched here, and the CPU section's made-up model (2 layers: 11 waits between phases a token) says little
  // of a model like llm-jp-3 150M (12 layers: 61 waits, most on a phase of about 1 MB)
  const hint = Math.max(1, threadsRequest?.hint || 1);
  const tried = [...new Set([1, ...Array.from({ length: Math.floor(Math.log2(hint)) }, (_, i) => 2 ** (i + 1)), hint, threads])].sort((a, b) => a - b);
  const byCount = new Map<number, Run[]>(tried.map((n) => [n, []]));
  if (memoryShared() && !engine.lostThreads && tried.length > 1) {
    for (let run = 0; run < WRITING_RUNS; run++) {
      for (const n of tried.filter((c) => byCount.has(c))) {
        postMessage({ type: "status", text: `writing on ${n} software thread${n === 1 ? "" : "s"}` } satisfies Status);
        // a count whose software threads did not start runs on fewer: no times of it
        if ((await engine.setThreads(n)) !== n) {
          byCount.delete(n);
          continue;
        }
        warmUp(python, prompt);  // the helpers a switch wakes, out of the time
        byCount.get(n)?.push(written("cpu"));  // (T152: the CPU's steps, whichever side the page chooses)
      }
    }
    await engine.setThreads(threads);
  }
  const perCount = engine.lostThreads ? [] : [...byCount].filter(([, list]) => list.length).map(([n, list]) => ({ threads: n, ...forward.timedCell(list, writes) }));
  // a software thread that stopped while the sides were timed: the times after it are one thread's
  if (engine.lostThreads && !how.alone) how.stopped = true;
  // the rounds (T45) that follow load the model again: on this count too, not searching again while they are timed
  if (memoryShared() && !engine.lostThreads) threadsFound(threads);
  // whatever stopped the GPU while the sides were timed (a failure, a lost device): its cells are empty (timePrompts)
  if (chosen && engine.gpuWhyNot) gpu.lost = engine.gpuWhyNot;
  return { threads, how, perCount, gpu, status: engine.gpuStatus, rows };
}

// T1794: local-only boot phase duration telemetry (Worker boot, Pyodide init, kernel load, model prep).
// Pure formatting & summarization helpers — never performs any network requests.
export type BootPhaseKey = "workerBootMs" | "pyodideInitMs" | "kernelLoadMs" | "modelPrepMs";

export type BootTelemetrySample = Partial<Record<BootPhaseKey, number | null>>;

export type BootPhaseEntry = {
  key: BootPhaseKey;
  label: string;
  ms: number;
  sharePct: number;
};

export type BootTelemetrySummary = {
  phases: BootPhaseEntry[];
  totalMs: number;
  skippedPhases: BootPhaseKey[];
  localOnly: true;
};

const BOOT_PHASES: readonly { key: BootPhaseKey; label: string }[] = [
  { key: "workerBootMs", label: "Worker boot" },
  { key: "pyodideInitMs", label: "Pyodide init" },
  { key: "kernelLoadMs", label: "Kernel load" },
  { key: "modelPrepMs", label: "Model prep" },
];

function isBootTelemetrySummary(input: BootTelemetrySample | BootTelemetrySummary): input is BootTelemetrySummary {
  return "localOnly" in input && input.localOnly === true && Array.isArray(input.phases);
}

function formatDurationMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  return `${Math.round(ms)}ms`;
}

/** Sanitizes, clamps, and summarizes local boot phase durations with total and per-phase share percentages. */
export function summarizeBootTelemetry(sample: BootTelemetrySample): BootTelemetrySummary {
  const valid: { key: BootPhaseKey; label: string; ms: number }[] = [];
  const skippedPhases: BootPhaseKey[] = [];

  for (const { key, label } of BOOT_PHASES) {
    const raw = sample[key];
    if (raw === undefined || raw === null || !Number.isFinite(raw)) {
      skippedPhases.push(key);
      continue;
    }
    const ms = raw < 0 ? 0 : raw;
    valid.push({ key, label, ms });
  }

  let totalMs = 0;
  for (const entry of valid) totalMs += entry.ms;

  const phases: BootPhaseEntry[] = valid.map(({ key, label, ms }) => ({
    key,
    label,
    ms,
    sharePct: totalMs > 0 ? Math.round((ms / totalMs) * 1000) / 10 : 0,
  }));

  return { phases, totalMs, skippedPhases, localOnly: true };
}

/** Formats local boot phase durations into a concise single-line telemetry summary (no network I/O). */
export function formatBootTelemetry(
  input: BootTelemetrySample | BootTelemetrySummary,
  opts: { includeSkipped?: boolean } = {},
): string {
  const summary = isBootTelemetrySummary(input) ? input : summarizeBootTelemetry(input);
  if (summary.phases.length === 0) {
    return "Boot telemetry (local): no valid phase durations";
  }
  const parts = summary.phases.map(
    (phase) => `${phase.label} ${formatDurationMs(phase.ms)} (${phase.sharePct.toFixed(1)}%)`,
  );
  const base = `Boot telemetry (local): total ${formatDurationMs(summary.totalMs)} — ${parts.join(", ")}`;
  if (opts.includeSkipped && summary.skippedPhases.length > 0) {
    return `${base} [skipped: ${summary.skippedPhases.join(", ")}]`;
  }
  return base;
}
