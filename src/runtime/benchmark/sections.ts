// The sections of /benchmark/ (T134) that need neither Pyodide nor a GPU, in a module worker of their own: the page
// starts one for a section and ends it after, so that no WebAssembly memory of one section outlives it (T96: Chromium
// refused a page its third memory; a phone has little room for the next section's).
//
//   { step: "device" }                          what this browser can do: SIMD, relaxed SIMD, 64-bit memories, shared
//                                               memory, WebGPU and OPFS in a worker, the storage the browser grants
//   { step: "cpu", threads }                    the forward pass of forward.ts, the one the model page runs, on a
//                                               made-up int8 model of Llama 3.2 1B's width (random weights, two
//                                               layers), one token at a time at each count of software threads, and
//                                               a prompt's tokens 16 at a time (T108), as the GPU section does them;
//                                               and the CPU's ceilings beside them (T163); T270: the kernels of
//                                               ternary weights beside int8's on one thread, and a rotated basis's turn
//   { step: "line", site, hf, rates, seconds }  the line: a part of the site's model and a range of a model on
//                                               huggingface.co, how long until the first byte and how fast; then
//                                               huggingface.co read no faster than each of rates (MB/s)
//
// The first message is claimed before anything is awaited (a module worker's port opens at its first await, and a
// message that comes before onmessage is set is lost: T109). While a step runs, it tells the page each stage it starts
// ({stage, at, of}, T177): the page shows it, and it answers none of the page's questions.
import { built } from "../built.ts";
import { isUpdated, saidOf, named, unstarted } from "../updated.ts";
import { kindOf, errorMessage, errorName } from "../failure.ts";
// T375.2: the CPU section's made-up model and its plan (a module of its own, so that a test holds the plan to Python's)
import { GROUP, SHAPE, madeUpModel } from "./madeup.ts";
import type { MadeName, Model } from "./madeup.ts";
// T368.7: what the page asks and is answered (contracts/benchmark.ts), and the engine's own types of what it is handed
import type * as Forward from "../forward.ts";
import type { Compiled, Spawn } from "../forward.ts";
import type { Built } from "../built.ts";
import type { Answer, CpuFound, CpuKernels, CpuRow, DeviceFound, Failed, SectionsResults, Staged, ToSections } from "../contracts/benchmark.ts";
import { ceilingsOf } from "./sections-ceilings.ts";
import type { Attempted, Ceilings } from "./sections-ceilings.ts";
import { kernelRows } from "./sections-kernels.ts";
import { line } from "./sections-line.ts";
// a caught value, where its words are read
const stage = (name: string, at: number, of: number) => postMessage({ stage: name, at, of } satisfies Staged);

export const DEFAULT_THREAD_COUNTS: readonly number[] = [1, 2, 4];
const SPAWN_TIMEOUT_MS = 15_000;

export function normalizeThreadCounts(counts: number[] | undefined): number[] {
  if (!Array.isArray(counts) || counts.length === 0) return [...DEFAULT_THREAD_COUNTS];
  const seen = new Set<number>();
  const out: number[] = [];
  for (const raw of counts) {
    if (typeof raw !== "number" || !Number.isFinite(raw) || raw < 1) continue;
    const n = Math.floor(raw);
    if (!seen.has(n)) {
      seen.add(n);
      out.push(n);
    }
  }
  return out.length > 0 ? out : [1];
}

export function safeMsPerToken(times: number[]): number {
  const finite = times.filter((v) => Number.isFinite(v) && v >= 0);
  if (finite.length === 0) return 1e-3;
  finite.sort((a, b) => a - b);
  return Math.max(1e-3, finite[finite.length >> 1]);
}

if (typeof self !== "undefined") {
  self.onmessage = async ({ data }: MessageEvent<ToSections>) => {
    try {
      const result = data.step === "device" ? await device() : data.step === "cpu" ? await cpu(data.threads)
        : await line(data, stage);
      postMessage({ step: data.step, result } satisfies Answer<SectionsResults[keyof SectionsResults]>);
    } catch (error) {
      postMessage({ step: data.step, error: failed(error) } satisfies Failed);
    }
  };
}
// What a caught value is said as. T367.4: a file of this build that is gone (the page was left open across a
// deployment) is said as that, alone, and ends the step wherever it is caught: a section measures this build, and what
// half of its files measure is nothing to report.
const failed = (error: unknown) => saidOf(error, `${errorName(error)}: ${errorMessage(error)}`);
const unlessUpdated = (error: unknown): undefined => {
  if (isUpdated(error)) throw error;
};

// ---- the kernels, as the model's worker compiles them (src/runtime/worker/runtime.ts): the plain build, and the shared one where
// the page is cross-origin isolated. null where this browser cannot compile them (no WebAssembly SIMD); a file that did
// not come is thrown as it is (T440: a 5xx or a line that dropped was said "no WebAssembly SIMD in this browser")
async function kernelsOf(forward: typeof Forward, kind: "plain" | "shared"): Promise<Compiled | null> {
  const fetched = await Promise.all(([`simdkernel_${kind}.wasm`, `simdkernel_relaxed_${kind}.wasm`] satisfies Built[]).map((name) =>
    built(name).then((res) => res.arrayBuffer())));
  try {
    return forward.compileKernels(fetched[0], fetched[1]);
  } catch {
    return null;
  }
}

async function device(): Promise<DeviceFound> {
  const forward = await named(import.meta.url, () => import("../forward.ts"));
  const plain = await kernelsOf(forward, "plain");
  const found: DeviceFound = {
    crossOriginIsolated: self.crossOriginIsolated,
    sharedMemory: typeof SharedArrayBuffer !== "undefined",
    simd: Boolean(plain),
    relaxedSimd: Boolean(plain?.relaxed),
    memory64: forward.memory64(),
    webgpu: Boolean(self.navigator?.gpu),
    opfs: Boolean(navigator.storage?.getDirectory),
    syncHandle: typeof FileSystemFileHandle !== "undefined" && typeof FileSystemFileHandle.prototype.createSyncAccessHandle === "function",
    waitAsync: typeof Atomics.waitAsync === "function",
    cores: navigator.hardwareConcurrency ?? null,
    memoryGB: navigator.deviceMemory ?? null,
  };
  try {
    const { usage, quota } = await navigator.storage.estimate();
    Object.assign(found, { usage, quota } satisfies Partial<DeviceFound>);
  } catch {
    // no navigator.storage here: said by opfs above
  }
  return found;
}

// ---- the CPU. A made-up model of Llama 3.2 1B's width (benchmark/madeup.ts). The forward pass is forward.ts's own
// (createForward, the kernels of simdkernel_*.wasm, the software threads of helper.ts): what differs from the model
// page is only that the plan comes from there instead of from Python.
const TOKENS = 12, WARM = 3;
// T108: a prompt's tokens go through the layers BATCH (16) at a time, without logits
const PROMPT = Array.from({ length: 16 }, (_, i) => 1 + i), PROMPT_RUNS = 5;

// random bytes for the int8 values, a scale that keeps the activations near 1, and norms of 1
function fillWeights(memory: WebAssembly.Memory, base: number, { plan }: Pick<Model, "plan">) {
  const U = new Uint8Array(memory.buffer), F = new Float32Array(memory.buffer);
  const noise = new Uint8Array(1 << 20);
  for (let at = 0; at < noise.length; at += 65536) crypto.getRandomValues(noise.subarray(at, at + 65536));
  for (const t of Object.values(plan.tensors)) {
    const count = t.shape.reduce((a, b) => a * b, 1);
    if (t.kind === "int8") {
      for (let at = 0; at < count; at += noise.length) U.set(noise.subarray(0, Math.min(noise.length, count - at)), base + t.offset + at);
      F.fill(1 / (64 * Math.sqrt(t.shape.at(-1) ?? 1)), (base + t.scales) / 4, (base + t.scales) / 4 + count / GROUP);
    } else {
      F.fill(1, (base + t.offset) / 4, (base + t.offset) / 4 + count);
    }
  }
}

// a software thread of forward.ts, as the model's worker starts one (src/runtime/worker/alone.ts's spawnThread)
const spawn: Spawn = (data) => new Promise((resolve, reject) => {
  const worker = new Worker(new URL("../helper.ts", import.meta.url), { type: "module" });
  let settled = false;
  const timer = setTimeout(() => {
    if (settled) return;
    settled = true;
    worker.terminate();
    reject(new Error(`a software thread did not start within ${SPAWN_TIMEOUT_MS / 1000} s`));
  }, SPAWN_TIMEOUT_MS);
  worker.onmessage = () => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    resolve({ terminate: () => worker.terminate() });
  };
  worker.onerror = async (event) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    reject(await unstarted(event, import.meta.url, event.message ?? "a software thread did not start"));
  };
  worker.postMessage(data);
});

async function cpu(rawCounts?: number[]): Promise<CpuFound> {
  const counts = normalizeThreadCounts(rawCounts);
  const forward = await named(import.meta.url, () => import("../forward.ts"));
  const shared = self.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
  const kernels = shared ? await kernelsOf(forward, "shared") : await kernelsOf(forward, "plain");
  if (!kernels) return { none: "no WebAssembly SIMD in this browser: the model page runs on NumPy here" };
  // T177: making the model, then each count of software threads (one only without shared memory)
  // (T270: and the kernels of ternary weights, last)
  const stages = 2 + counts.filter((asked) => shared || asked === 1).length;
  let done = 0;
  stage("making the model", ++done, stages);
  const model = madeUpModel();
  const after = forward.footprint(model.header, model.size, { dtype: "int8", relaxed: Boolean(kernels.relaxed), halfKV: true, shared });
  const { memory, base } = forward.weightsMemory(model.size, { shared, after });
  fillWeights(memory, base, model);
  const engine = forward.createForward({ memory, base, size: model.size, kernels, plan: model.plan, spawn: shared ? spawn : undefined });
  // T163: the ceilings' loops on the same memory (no memory more: T96); their failure leaves the forward pass alone
  let ceilings: Ceilings | null = null, ceilingsFailed: string | undefined;
  try {
    ceilings = await ceilingsOf(memory, base, model.size, shared);
  } catch (error) {
    unlessUpdated(error);
    ceilingsFailed = failed(error);
  }
  const rows: CpuRow[] = [];
  try {
    for (const asked of counts) {
      // without shared memory there are no software threads: one row, of one thread
      if (!shared && asked > 1) continue;
      stage(`${asked} software thread${asked > 1 ? "s" : ""}`, ++done, stages);
      const threads = await engine.setThreads(asked);
      if (threads !== asked) {
        rows.push({ asked, threads, none: "the browser did not start that many software threads" });
        continue;
      }
      for (let i = 0; i < WARM; i++) engine.forward(1, i, true);
      const times: number[] = [];
      for (let i = 0; i < TOKENS; i++) {
        const began = performance.now();
        engine.forward(1 + i, (WARM + i) % SHAPE.seqLen, true);
        times.push(performance.now() - began);
      }
      const ms = safeMsPerToken(times);
      const logits = engine.logits();
      // a prompt of 16 tokens at positions 0 to 15, over and over (the keys and values of those positions are rewritten)
      engine.forwardMany(PROMPT, 0);
      const blocks: number[] = [];
      for (let i = 0; i < PROMPT_RUNS; i++) {
        const began = performance.now();
        engine.forwardMany(PROMPT, 0);
        blocks.push(performance.now() - began);
      }
      const blockMs = safeMsPerToken(blocks);
      rows.push({ asked, threads, msPerToken: ms, GBps: model.size / (ms / 1000) / 1e9,
                  promptMsPerToken: blockMs / PROMPT.length, finite: logits.every(Number.isFinite) });
      // T163: the ceilings right after the row they are held against (a phone that warms up slows both alike): reading
      // at the same count, and the compute loops after the row of one thread
      if (ceilings) { const c = ceilings; c.read.push({ threads, ...(await attempt(() => c.reading(threads))) }); }
      if (ceilings && threads === 1) {
        const none = { none: "no relaxed SIMD in this browser" };
        ceilings.dot = ceilings.relaxed ? await attempt(ceilings.dotting) : none;
        ceilings.dotRegisters = ceilings.relaxed ? await attempt(ceilings.dottingRegisters) : none;
        ceilings.fma = await attempt(ceilings.fmaing);
      }
    }
  } finally {
    engine.release();
    ceilings?.stop();
  }
  // T270: the kernels of ternary weights, on the memory the model leaves (its forward pass and reading threads are done)
  stage("the kernels of ternary weights, one thread", ++done, stages);
  let kernelsFound: CpuKernels;
  try {
    kernelsFound = await kernelRows(memory, base, model.size, kernels, attempt);
  } catch (error) {
    unlessUpdated(error);
    kernelsFound = { rows: [], error: failed(error) };
  }
  const { read, dot, dotRegisters, fma }: Partial<Ceilings> = ceilings ?? {};
  return { backend: engine.backend, shared, megabytes: model.size / 1e6, tokenMegabytes: tokenBytes(model, kernels) / 1e6,
           layerWeights: layerWeights(model), rows, ceilings: ceilings ? { read, dot, dotRegisters, fma } : { error: ceilingsFailed }, kernels: kernelsFound };
}

// what a token reads: the checkpoint, and with relaxed SIMD matmul_q8r's corrections too (an int32 for each group of
// every int8 matrix: 23.4 MB here). The GB/s column stays the checkpoint's (T157 turns it into other models' speeds);
// its share of reading alone counts these bytes (T163's review). Safari's matmul_q8 reads no corrections.
const tokenBytes = ({ plan, size }: Model, kernels: Compiled) => size + (kernels.relaxed ? Object.values(plan.tensors)
  .filter((t) => t.kind === "int8").reduce((sum, t) => sum + (t.shape.reduce((a, b) => a * b, 1) / t.group) * 4, 0) : 0);

// the weights of the layers' matrices: a multiply-add each for every token of a prompt (no classifier there)
const layerWeights = ({ plan }: Model) => (["wq", "wk", "wv", "wo", "w1", "w2", "w3"] satisfies MadeName[])
  .reduce((sum, name) => sum + plan.tensors[name].shape.reduce((a, b) => a * b, 1), 0);


const attempt = async <Measured>(measure: () => Measured | Promise<Measured>): Promise<Attempted<Measured>> => {
  try {
    return await measure();
  } catch (error) {
    unlessUpdated(error);
    return { error: failed(error), ...(kindOf(error) === "cut-short" ? { cutShort: true } : {}) };
  }
};
