// T93 stage 2: the forward pass of forward.js with helper threads on a shared memory. The forward pass runs in a
// worker, as on the page (the model's worker coordinates); run from the main thread next to Pyodide it waited on
// its helpers several times longer. Python in the main thread only makes the plan.
//   1. Every row is computed whole by one thread with the same kernel, so the logits of a greedy run must be the
//      same to the bit with any number of threads.
//   2. The speeds, the counts in turn, several rounds, the median.
//   3. The search (stage 2b): which count it chooses from navigator.hardwareConcurrency, within a few generations,
//      against the fastest of 2.
//   4. T108: the same text as a prompt in blocks (forwardMany): the last logits the same to the bit with every
//      count, and what a token of a prompt costs in blocks of 1, 2, 4, 8 and 16, with each count.
//
//   node tests/runtime/threads-check.ts [model id ...] [--threads 1,2,4,8] [--rounds 5] [--positions 64] [--kv-start 16]
//        [--from 0] [--without kv16] [--versus-half] [--pairs on|off]
//
// --pairs (T686): the ternary products with the sums in int16 (matmul_t2x) taken, or not, whatever the engine would
// choose (createForward()'s trying); on: and the greedy logits held to an engine's that does not take them, to the bit.
//
// --from: the speeds of step 2 are measured from this position on, the KV cache filled up to it first (T109: the
// attention of a long context).
//
// --without: the optimizations to leave out (the engine's disable, T52), e.g. kv16 for a float32 cache (T160).
//
// --versus-half (T160): the speeds of step 2 again, the keys and values as chosen (float32 for a grouped-query model,
// keysInHalf) and in float16 (what every int8 model on a shared memory had before), engine and engine in turn in
// this process: the one difference between this branch and main.
//
// --kv-start: the KV cache starts this small (the page's KV_START is 256), so that it has to grow, and move, under
// the helper threads within the positions of a run (Fable's review of T93).
import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { forwardUrl } from "../lib/bundle.ts";
import { helperUrl, softwareThread } from "../lib/helper-node.ts";
import { built, runtimeUrl } from "../tree.ts";
const { compileKernels, createForward, weightsMemory } = await import(forwardUrl());  // (the sources', or with ENGINE_FROM=dist a build's: tests/lib/bundle.ts)

const root = new URL("../../", import.meta.url).pathname;
// a helper thread: resolves once it has its kernels on the shared memory
const spawn = (data: unknown) => new Promise((resolve) => {
  const worker = softwareThread();  // (src/runtime/helper.js, or with ENGINE_FROM=dist a build's: tests/lib/helper-node.ts)
  worker.once("message", () => resolve({ terminate: () => worker.terminate() }));
  worker.postMessage(data);
});

if (isMainThread) {
  if (process.env.ENGINE_FROM === "dist") console.log(`threads: helper.js as built, ${helperUrl().pathname.slice(root.length - 1)} (its jobs.js in it)`);
  const { pyodideWithEngine } = await import("../lib/engine.ts");
  const { MODELS } = await import("../../src/models.ts");
  const args = process.argv.slice(2);
  const option = (name: string, value?: string | number) => (args.includes(name) ? args[args.indexOf(name) + 1] : value);
  const counts = String(option("--threads", "1,2,4,8")).split(",").map(Number);
  const rounds = Number(option("--rounds", 5)), positions = Number(option("--positions", 64)), kvStart = Number(option("--kv-start", 16));
  const from = Number(option("--from", 0));
  const without = String(option("--without", "")).split(",").filter(Boolean);
  const wide = args.includes("--wide"), versusHalf = args.includes("--versus-half");
  const pairs = option("--pairs") === undefined ? undefined : option("--pairs") === "on";
  // T101: --high (with --wide) puts the checkpoint 4 GiB up a 64-bit memory, so that every address the forward pass
  // uses is past 2^32 (the pages below are never touched, so they cost no memory)
  const high = wide && args.includes("--high") ? 2 ** 32 : 0;
  const ids = args.filter((a: string, i: number) => !a.startsWith("--") && !(args[i - 1] ?? "").startsWith("--"));
  const { pyodide: py } = await pyodideWithEngine();
  let failed = false;
  for (const id of ids.length ? ids : ["tiny-lm", "llm-jp-3-150m"]) {
    // a model of the list, or <out> of tests/eval/perplexity_prepare.py (or scripts/quantize.py: <out>.bin, .tokenizer.bin, .json)
    const entry = MODELS.find((m) => m.id === id) ?? { name: path.basename(id), checkpoint: path.resolve(`${id}.bin`),
      tokenizer: path.resolve(`${id}.tokenizer.bin`), options: JSON.parse(fs.readFileSync(`${id}.json`, "utf8")) };
    const file = (f: string) => (path.isAbsolute(f) ? f : root + f);
    // the file in pieces straight into the memory: fs.readFileSync takes no file past 2 GiB (T247: Qwen3.5 4B and 9B)
    const size = fs.statSync(file(entry.checkpoint!)).size;
    const { memory, base: low } = weightsMemory(size + high, { shared: true, wide });
    const base = low + high;
    const fd = fs.openSync(file(entry.checkpoint!), "r");
    for (let offset = 0; offset < size;) {
      const length = Math.min(64 << 20, size - offset);
      offset += fs.readSync(fd, new Uint8Array(memory.buffer, base + offset, length), 0, length, offset);
    }
    fs.closeSync(fd);
    py.FS.writeFile("tokenizer.bin", fs.readFileSync(file(entry.tokenizer!)));
    let plan;
    // Python says where every tensor is; the forward pass itself is made in the worker
    const outside = { size, read: (o: number, l: number) => new Uint8Array(memory.buffer, base + o, l).slice(),
      start: (p: any) => { plan = p.toJs({ dict_converter: Object.fromEntries }); return { backend: "", bind() {}, forward() {}, release() {} }; } };
    py.globals.set("OUTSIDE", outside);
    py.globals.set("OPTIONS", py.toPy(entry.options));
    py.runPython(`import llm, engine.model\nfrom llm import Llama\nengine.model.KV_START = ${kvStart}\nLlama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, disable=${JSON.stringify(without)}, **OPTIONS)`);
    const worker = new Worker(new URL(import.meta.url), { workerData: { memory, base, size, plan, counts, rounds, positions, from, wide, versusHalf, pairs } });
    const result = await new Promise<string>((resolve, reject) => { worker.once("message", resolve); worker.once("error", reject); });
    console.log(`${entry.name}: ${result}`);
    failed ||= result.includes("DIFFER");
    await worker.terminate();
  }
  process.exit(failed ? 1 : 0);
} else {
  const { memory, base, size, plan, counts, rounds, positions, from, wide, versusHalf, pairs } = workerData;
  const trying = { pairs };
  const suffix = wide ? "64" : "";  // T101: a 64-bit memory and its kernels
  const kernels = compileKernels(fs.readFileSync(built(`simdkernel_shared${suffix}.wasm`)), fs.readFileSync(built(`simdkernel_relaxed_shared${suffix}.wasm`)), wide);
  const engine = createForward({ memory, base, size, kernels, plan, spawn, trying });
  if (pairs && !engine.pairs) throw new Error("--pairs on: the engine did not take the int16 sums (is the model ternary, on relaxed SIMD?)");
  const greedy = (e = engine) => {
    const seen: Float32Array[] = [];
    let token = plan.bos ?? 1;
    for (let pos = 0; pos < positions; pos++) {
      e.forward(token, pos, true);
      const logits = e.logits();
      seen.push(logits.slice());
      token = logits.indexOf(Math.max(...logits));
    }
    return seen;
  };
  let reference: Float32Array[] = [], differ: number[] = [];
  for (const n of counts) {
    await engine.setThreads(n);
    const seen = greedy();
    if (!reference.length) reference = seen;
    else if (!seen.every((row, i) => row.every((v, j) => Object.is(v, reference[i][j])))) differ.push(n);
  }
  // T108: the greedy text fed back as a prompt, in blocks
  const text = [plan.bos ?? 1, ...reference.slice(0, -1).map((logits) => logits.indexOf(Math.max(...logits)))];
  const blocksDiffer: number[] = [];
  for (const n of counts) {
    await engine.setThreads(n);
    for (let at = 0; at < positions - 1; at += 5) engine.forwardMany(text.slice(at, Math.min(at + 5, positions - 1)), at);
    engine.forward(text[positions - 1], positions - 1, true);
    if (!engine.logits().every((v: number, j: number) => Object.is(v, reference[positions - 1][j]))) blocksDiffer.push(n);
  }
  const blockSizes = [1, 2, 4, 8, 16], prompt: Record<number, Record<number, number[]>> = Object.fromEntries(counts.map((n: number) => [n, Object.fromEntries(blockSizes.map((k) => [k, []]))]));
  for (let r = 0; r < rounds; r++) {
    for (const n of counts) {
      await engine.setThreads(n);
      for (const k of blockSizes) {
        const began = performance.now();
        for (let at = 0; at < positions; at += k) engine.forwardMany(text.slice(at, Math.min(at + k, positions)).map((t) => t ?? 1), at);
        prompt[n][k].push((positions * 1000) / (performance.now() - began));
      }
    }
  }
  const times: Record<number, number[]> = Object.fromEntries(counts.map((n: number) => [n, []]));
  for (let r = 0; r < rounds; r++) {
    for (const n of counts) {
      await engine.setThreads(n);
      if (from) engine.forwardMany(new Array(from).fill(1), 0);  // the KV cache up to where the timing starts
      for (let pos = from; pos < from + 8; pos++) engine.forward(1, pos, true);  // the helpers wake up
      const began = performance.now();
      for (let pos = from; pos < from + positions; pos++) engine.forward(1, pos, true);
      times[n].push((positions * 1000) / (performance.now() - began));
    }
  }
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[xs.length >> 1];
  const one = median(times[counts[0]]);
  // the search, as the page runs it: from the hint, over generations of `positions` tokens
  const hint = globalThis.navigator?.hardwareConcurrency ?? 4;
  let found = 0, generationsUsed = 0;
  const verdicts: any[] = [];  // T114: what the page writes to the console, one per comparison
  await engine.findThreads({ from: hint, chose: (n: number) => { found = n; }, compared: (verdict: any) => verdicts.push(verdict) });
  for (; !found && generationsUsed < 8; generationsUsed++) {
    engine.newGeneration();
    for (let pos = 0; pos < positions; pos++) engine.forward(1, pos, true);
    await new Promise((resolve) => setTimeout(resolve, 0));  // let a helper that is being started come up
  }
  if (verdicts.length !== engine.searchLog.length || verdicts.some((v, i) => v.best !== engine.searchLog[i].best
      || v.candidate !== engine.searchLog[i].candidate || v.faster !== engine.searchLog[i].faster || !(v.bestMs > 0) || !(v.candidateMs > 0))) {
    throw new Error(`the verdicts told (${JSON.stringify(verdicts)}) are not the search's log`);
  }
  const fastest = counts.reduce((a: number, b: number) => (median(times[b]) > median(times[a]) ? b : a));
  const comparisons = engine.searchLog.map(({ best, candidate, times, faster }: any) =>
    `${best} [${times[best].map((t: number) => t.toFixed(2)).join(" ")}] vs ${candidate} [${times[candidate].map((t: number) => t.toFixed(2)).join(" ")}] ${faster ? "->" : "stay"}`).join("; ");
  const searchLine = `the search from ${hint} chose ${found || "nothing"} in ${generationsUsed} generation(s) (${comparisons}); the fastest measured was ${fastest}` +
    (found && times[found] ? ` (${found} runs at ${(median(times[found]) / median(times[fastest]) * 100).toFixed(0)}% of it)` : "");
  const promptLine = "a prompt in blocks of " + blockSizes.join(", ") + ": " + counts.map((n: number) =>
    `${n} thread(s) ${blockSizes.map((k) => median(prompt[n][k]).toFixed(0)).join(" / ")} tok/s (${(median(prompt[n][16]) / median(prompt[n][1])).toFixed(2)}×)`).join(", ");
  // T96: the page keeps one memory for model after model. A second engine on this memory, after the first has
  // ended its threads, must run as the first did (the control area holds what the first left there).
  engine.stopThreads();
  // T686: the int16 sums' logits are the int32 ones', to the bit (an engine on one thread that does not take them)
  let pairsLine = "";
  if (pairs) {
    const without = createForward({ memory, base, size, kernels, plan, trying: { pairs: false } });
    const same = greedy(without).every((row, i) => row.every((v, j) => Object.is(v, reference[i][j])));
    without.release();
    pairsLine = same ? "the int16 sums (matmul_t2x) the same to the bit as the int32 ones; " : "the int16 sums (matmul_t2x) DIFFER from the int32 ones; ";
  } else if (pairs === undefined && Object.values<any>(plan.tensors).some((t) => t?.kind === "ternary")) {
    // (what this device chose: forward/pairs.ts times the two on x86 alone)
    pairsLine = `this device's engine ${engine.pairs ? "took" : "did not take"} the int16 sums (matmul_t2x); `;
  }
  const again = createForward({ memory, base, size, kernels, plan, spawn, trying });
  await again.setThreads(counts[counts.length - 1]);
  let token = plan.bos ?? 1, reused = true;
  for (let pos = 0; pos < positions && reused; pos++) {
    again.forward(token, pos, true);
    const logits = again.logits();
    reused = logits.every((v: number, j: number) => Object.is(v, reference[pos][j]));
    token = logits.indexOf(Math.max(...logits));
  }
  again.stopThreads();
  // The review of T120: helpers that come up after their engine let its helpers go (a visitor choosing another model
  // while the search starts more) are ended at once, not left for the next engine on this memory to wake
  let alive = 0;
  const counted = (data: unknown) => spawn(data).then((helper: any) => {
    alive += 1;
    return { terminate: () => { alive -= 1; return helper.terminate(); } };
  });
  const released = createForward({ memory, base, size, kernels, plan, spawn: counted });
  const starting = released.setThreads(4);  // three helpers, one after another
  released.release();
  const late = (await starting) === 1 && alive === 0;
  // T120: a software thread that the browser stops in the middle of its chunk (iOS may end a worker for memory):
  // this one takes a chunk and ends without counting it. The coordinator must give its helpers up, run the phase
  // again on its own, and go on with one thread, to the same logits
  const { WAKE, COUNTER, ACTIVE, CONTROL_BYTES } = await import(runtimeUrl("jobs.ts"));
  const dying = ({ memory: shared, share }: { memory: WebAssembly.Memory; share: number }) => new Promise((resolve) => {
    const worker = new Worker(`
      const { parentPort, workerData: { memory, share, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } } = require("node:worker_threads");
      const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
      parentPort.postMessage("ready");
      for (let gen = Atomics.load(ctl, WAKE + share); ; gen = Atomics.load(ctl, WAKE + share)) {
        Atomics.wait(ctl, WAKE + share, gen);
        if (Atomics.load(ctl, WAKE + share) & 1) continue;
        Atomics.add(ctl, ACTIVE, 1);
        Atomics.add(ctl, COUNTER, 1);  // a chunk taken, never done
        process.exit(0);
      }`, { eval: true, workerData: { memory: shared, share, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } });
    worker.once("message", () => resolve({ terminate: () => worker.terminate() }));
  });
  const stopped = createForward({ memory, base, size, kernels, plan, spawn: dying, stalledMs: 500 });
  await stopped.setThreads(2);
  let went = true;
  const warned = console.warn;
  console.warn = () => {};  // the one line forward.js writes about it
  token = plan.bos ?? 1;
  for (let pos = 0; pos < positions && went; pos++) {
    stopped.forward(token, pos, true);
    const logits = stopped.logits();
    went = logits.every((v: number, j: number) => Object.is(v, reference[pos][j]));
    token = logits.indexOf(Math.max(...logits));
  }
  console.warn = warned;
  went &&= stopped.lostThreads && stopped.threads === 1 && (await stopped.setThreads(4)) === 1;
  stopped.stopThreads();
  // T229's review: a hybrid model's delta rule reads a state and writes it (the new state beside the old, in the spare
  // place of forward/linear.ts's slots, T285), so a phase that is run again must compute the same. A thread that stops
  // after it has written the first value head of its chunk of a delta rule's phase, never counting the chunk (threads-late-helper.ts), leaves the new state
  // half written; the coordinator gives it up and runs the whole phase again, to the logits the first count computed. A
  // state written in place would have advanced those heads twice. Where the heads are too small for a thread to get a
  // chunk before the coordinator has run them all, nothing stops and nothing is tested: the line says so.
  // T285's review: and one that stops in a later delta rule (skip: the chunks of delta rules it does whole first), where
  // a layer's place and the spare one are not where they began: the phase run again reads the place the layer holds its
  // state in now and writes the spare, in the layer that stops and the positions after it
  let lateLine = "";
  if (plan.linear) {
    const outcomes: { skip: number; same: boolean; stopped: boolean }[] = [];
    for (const skip of [0, 1, 2, 3, 5, 8, 13]) {
      const late = createForward({ memory, base, size, kernels, plan, stalledMs: 500, spawn: (data: any) => new Promise((resolve) => {
        const worker = new Worker(new URL("./threads-late-helper.ts", import.meta.url));
        worker.once("message", () => resolve({ terminate: () => worker.terminate() }));
        worker.postMessage({ ...data, skip });
      }) });
      await late.setThreads(2);
      let same = true;
      console.warn = () => {};
      token = plan.bos ?? 1;
      for (let pos = 0; pos < positions && same; pos++) {
        late.forward(token, pos, true);
        const logits = late.logits();
        same = logits.every((v: number, j: number) => Object.is(v, reference[pos][j]));
        token = logits.indexOf(Math.max(...logits));
      }
      console.warn = warned;
      outcomes.push({ skip, same, stopped: late.lostThreads });
      late.stopThreads();
    }
    const differing = outcomes.filter((o) => !o.same).map((o) => o.skip), stoppedAt = outcomes.filter((o) => o.stopped).map((o) => o.skip);
    lateLine = differing.length ? `a thread that stops after writing a head of a delta rule (after ${differing.join(", ")} of its chunks of them) DIFFERS; `
      : !stoppedAt.length ? "no thread stopped in a delta rule (its heads are too small to share: nothing tested); "
        : `a thread that stops after writing a head of a delta rule (after ${stoppedAt.join(", ")} of its chunks of them) is given up and the text is the same; `;
  }
  // T260's review: an LFM2's convolution layer is two matrix phases with a step of this thread's between them, which writes
  // the layer's state (outside every phase: forward.js's short_conv). The first helper above stops in the very first
  // phase, the matrix in of layer 0, before any state was written. A helper that stops in a later phase (after `skip` of
  // them came and went with no chunk taken for it: skip 1 is the matrix out of layer 0, after the state of position 0 was
  // written; the others in the layers and positions after) must leave the logits of one thread as well: the phase is run
  // again from inputs it does not change, and the state is not written again. Where no helper got to the phase that
  // many wakes in, nothing stopped and nothing is tested: the line says so.
  let convolutionLine = "";
  if (plan.convolution) {
    const dyingAfter = (skip: number) => ({ memory: shared, share }: { memory: WebAssembly.Memory; share: number }) => new Promise((resolve) => {
      const worker = new Worker(`
        const { parentPort, workerData: { memory, share, skip, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } } = require("node:worker_threads");
        const ctl = new Int32Array(memory.buffer, 0, CONTROL_BYTES / 4);
        parentPort.postMessage("ready");
        let wakes = 0;
        for (let gen = Atomics.load(ctl, WAKE + share); ; gen = Atomics.load(ctl, WAKE + share)) {
          Atomics.wait(ctl, WAKE + share, gen);
          if (Atomics.load(ctl, WAKE + share) & 1) continue;
          Atomics.add(ctl, ACTIVE, 1);
          if (wakes++ >= skip) {
            Atomics.add(ctl, COUNTER, 1);  // a chunk taken, never done
            process.exit(0);
          }
          if (Atomics.sub(ctl, ACTIVE, 1) === 1) Atomics.notify(ctl, ACTIVE);  // a phase it took no chunk of
        }`, { eval: true, workerData: { memory: shared, share, skip, WAKE, COUNTER, ACTIVE, CONTROL_BYTES } });
      worker.once("message", () => resolve({ terminate: () => worker.terminate() }));
    });
    const outcomes: { skip: number; same: boolean; stopped: boolean }[] = [];
    const quiet = console.warn;
    for (const skip of [1, 2, 3, 5, 8, 13]) {
      const e = createForward({ memory, base, size, kernels, plan, spawn: dyingAfter(skip), stalledMs: 500 });
      await e.setThreads(2);
      let same = true, tok = plan.bos ?? 1;
      console.warn = () => {};
      for (let pos = 0; pos < positions && same; pos++) {
        e.forward(tok, pos, true);
        const logits = e.logits();
        same = logits.every((v: number, j: number) => Object.is(v, reference[pos][j]));
        tok = logits.indexOf(Math.max(...logits));
      }
      console.warn = quiet;
      outcomes.push({ skip, same, stopped: e.lostThreads });
      e.stopThreads();
    }
    const differing = outcomes.filter((o) => !o.same).map((o) => o.skip), untested = outcomes.filter((o) => !o.stopped).map((o) => o.skip);
    convolutionLine = differing.length ? `a thread that stops in a later phase of a convolution model (after ${differing.join(", ")} phases) DIFFERS; `
      : untested.length === outcomes.length ? "no thread stopped in a later phase of a convolution model (nothing tested); "
        : `a thread that stops in a later phase of a convolution model (after ${outcomes.filter((o) => o.stopped).map((o) => o.skip).join(", ")} phases) is given up and the text is the same; `;
  }
  // T160: as chosen against float16, an engine of each in turn every round (each fills its cache up to from)
  let versusLine = "";
  if (versusHalf) {
    const sides = { chosen: undefined, half: true }, speeds: Record<string, Record<number, number[]>> = { chosen: {}, half: {} };
    for (let r = 0; r < rounds; r++) {
      for (const [side, halfKeys] of Object.entries(sides)) {
        const e = createForward({ memory, base, size, kernels, plan, spawn, halfKeys });
        for (const n of counts) {
          await e.setThreads(n);
          if (from) e.forwardMany(new Array(from).fill(1), 0);
          for (let pos = from; pos < from + 8; pos++) e.forward(1, pos, true);
          const began = performance.now();
          for (let pos = from; pos < from + positions; pos++) e.forward(1, pos, true);
          (speeds[side][n] ??= []).push((positions * 1000) / (performance.now() - began));
        }
        e.stopThreads();
      }
    }
    const chosen = plan.half_kv && plan.n_kv_heads >= plan.n_heads ? "float16" : "float32";
    versusLine = `; from ${from}, keys and values as chosen (${chosen}) against float16: ` + counts.map((n: number) =>
      `${n}: ${median(speeds.chosen[n]).toFixed(1)} / ${median(speeds.half[n]).toFixed(1)} tok/s ` +
      `(${(median(speeds.chosen[n]) / median(speeds.half[n])).toFixed(2)}×)`).join(", ");
  }
  parentPort!.postMessage(`${went ? "a software thread that stops mid-chunk is given up and the text is the same; " : "a software thread that stops mid-chunk DIFFERS or hangs; "}${lateLine}${convolutionLine}` +
    `${late ? "helpers that come up after a release are ended; " : "helpers that come up after a release are left alive (DIFFERS); "}` +
    `${reused ? "a second engine on the same memory runs the same; " : "a second engine on the same memory DIFFERS or hangs; "}${pairsLine}${engine.backend}: ${differ.length ? `logits DIFFER with ${differ.join(", ")} threads` : `logits the same to the bit with ${counts.join(", ")} threads`}; ` +
    `${blocksDiffer.length ? `the prompt in blocks DIFFERS with ${blocksDiffer.join(", ")} threads` : "the prompt in blocks the same to the bit"}; ` +
    counts.map((n: number) => `${n}: ${median(times[n]).toFixed(1)} tok/s (${(median(times[n]) / one).toFixed(2)}×)`).join(", ") + `; ${promptLine}; ${searchLine}${versusLine}`);
  engine.stopThreads();
}
