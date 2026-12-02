// tests/runtime/threads-compare.ts (T378.1, T447): two builds' forward pass WITH software threads, in one process, turn by turn.
// tests/bench/compare-engines.ts measures the page's path with no software thread; a change of the threads' part
// (src/runtime/forward/threads.js), of helper.js or of jobs.js is not seen there. Here each side is a build's
// _astro/forward.<hash>.js and its own _astro/helper.<hash>.js (what a browser runs: tests/lib/bundle.ts), each on a shared
// memory of its own with the same checkpoint, both made once and kept: the forward pass runs in a worker, as on the
// page, and its threads sleep while the other side's turn is on. This tree's Python makes the plan for both.
//
// Before timing, the two must compute the same logits to the bit with every count (exit 1 otherwise). Then, a count of
// threads at a time: a round is old new new old, the next new old old new; a run is `positions` tokens with logits
// from position 0 after 8 that wake the threads. Each side is measured twice a round: the two of one side say how far
// a measurement moves by itself, and the control (the same code built twice, on the two sides) what the tool says of
// no difference: read a ratio against both.
// T620: --prompt times a prompt instead: `positions` tokens from position 0 in blocks of the engine's promptBlock
// (forwardMany, no logits), as Python feeds one; the logits held to the bit are then those of the token after a prompt
// as well. A model is an id of the list, or the files of one (<out>.bin, .tokenizer.bin, .json: tests/make/make_ternary.py,
// tests/eval/perplexity_prepare.py, scripts/quantize.py with that .json beside it): the ternary and six-bit dtypes have no model of
// the site's own.
// T314: --changed, the two compute other numbers by design (a change of the arithmetic, T314's first position): their
// logits are not held to each other's, the largest difference is said, and the tokens with logits are timed from
// position 1 (the first position's own path is a prompt's head, which --prompt times from position 0 as ever).
//
//   node tests/runtime/threads-compare.ts [models = tiny-lm llm-jp-3-150m] --old <a dist> [--new <a dist> = dist]
//                                  [--threads 2,4] [--rounds 21] [--positions 128] [--prompt] [--changed]
//
// tests/bench/compare-builds.sh runs it after compare-engines where THREADS is set (THREADS=2,4), the control beside it.
// The speed of a development machine decides nothing: CI's runners, x86-64 and arm64, the CPU's name with the numbers.
// On a runner of 4 logical cores, 4 threads share the cores with whatever else runs there: its spread is wider.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { builtModule } from "../lib/bundle.ts";
import { softwareThread } from "../lib/helper-node.ts";
import { built } from "../tree.ts";

const root = new URL("../../", import.meta.url).pathname;
const median = (values: number[]) => { const s = [...values].sort((a, b) => a - b); return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2; };
const range = (values: number[], digits = 1) => `${Math.min(...values).toFixed(digits)}–${Math.max(...values).toFixed(digits)}`;

if (isMainThread) {
  const { pyodideWithEngine } = await import("../lib/engine.ts");
  const { MODELS } = await import("../../src/models.ts");
  const { leave } = await import("../lib/leave.ts");
  const args = process.argv.slice(2);
  const option = (name: string, value?: string) => (args.includes(name) ? args[args.indexOf(name) + 1] : value);
  const dists = { old: option("--old"), new: option("--new", path.join(root, "dist")) };
  if (!dists.old) throw new Error("threads-compare: --old <the dist of the build to compare with>");
  const counts = option("--threads", "2,4")!.split(",").map(Number);
  const rounds = Number(option("--rounds", "21")), positions = Number(option("--positions", "128")), prompt = args.includes("--prompt");
  const changed = args.includes("--changed");
  const flags = ["--prompt", "--changed"];
  const ids = args.filter((a: string, i: number) => !a.startsWith("--") && !(args[i - 1]?.startsWith("--") && !flags.includes(args[i - 1])));
  const files = Object.fromEntries(Object.entries(dists).map(([side, dist]) => [side, { forward: String(builtModule("forward", dist)), helper: String(builtModule("helper", dist)) }]));
  const here = (url: string) => new URL(url).pathname.replace(root, "");
  console.log(`threads-compare: ${here(files.old.forward)} with ${here(files.old.helper)} (old) against ${here(files.new.forward)} with ${here(files.new.helper)} (new); ` +
    `${os.cpus()[0]?.model ?? "?"} (${process.arch}, ${os.cpus().length} logical cores), Node ${process.version}, load ${os.loadavg().map((l: number) => l.toFixed(2)).join(" ")}`);
  console.log(`threads-compare: ${prompt ? `a prompt of ${positions} tokens` : `${positions} tokens with logits`} a run, ${rounds} rounds after a warm-up (old new new old, then new old old new), a memory and its threads a side` +
    `${changed ? `; the two compute other numbers by design (--changed)${prompt ? "" : ": the tokens timed from position 1"}` : ""}`);
  const { pyodide: py } = await pyodideWithEngine();
  const rows: string[] = [];
  let failed = false;
  for (const id of ids.length ? ids : ["tiny-lm", "llm-jp-3-150m"]) {
    // (a model of the list, or the files of one, as tests/runtime/threads-check.ts takes them)
    const entry = MODELS.find((m) => m.id === id) ?? (fs.existsSync(`${id}.bin`) ? { name: path.basename(id), checkpoint: path.resolve(`${id}.bin`),
      tokenizer: path.resolve(`${id}.tokenizer.bin`), options: JSON.parse(fs.readFileSync(`${id}.json`, "utf8")) } : null);
    if (!entry || "hf" in entry) throw new Error(`${id}: a model of the site's own files (make models), or <out> of <out>.bin, .tokenizer.bin and .json`);
    const file = (name: string) => (path.isAbsolute(name) ? name : root + name);
    const checkpoint = fs.readFileSync(file(entry.checkpoint!));
    py.FS.writeFile("tokenizer.bin", fs.readFileSync(file(entry.tokenizer!)));
    let plan;
    // Python says where every tensor is (threads-check.ts's way); the forward passes themselves are made in the worker
    py.globals.set("OUTSIDE", { size: checkpoint.length, read: (o: number, l: number) => new Uint8Array(checkpoint.buffer, checkpoint.byteOffset + o, l).slice(),
      start: (p: any) => { plan = p.toJs({ dict_converter: Object.fromEntries }); return { backend: "", bind() {}, forward() {}, release() {} }; } });
    py.globals.set("OPTIONS", py.toPy(entry.options ?? {}));
    py.runPython(`from llm import Llama\nLlama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
    const worker = new Worker(new URL(import.meta.url), { workerData: { files, checkpoint, plan, counts, rounds, positions, prompt, changed } });
    const result = await new Promise<any>((resolve, reject) => { worker.once("message", resolve); worker.once("error", reject); });
    await worker.terminate();
    if (result.differ) {
      failed = true;
      console.log(`${id}: FAILED: ${result.differ}`);
      continue;
    }
    console.log(`${id}: ${result.backend}; ${result.apart === undefined ? "the same logits to the bit" : result.apart === 0 ? "the same logits to the bit (--changed)" : `logits up to ${result.apart.toExponential(2)} apart (--changed)`} from both with ${counts.join(", ")} threads`);
    for (const n of counts) {
      const { old, new: fresh, twice } = result.speeds[n];
      const paired: number[] = [];
      for (let i = 0; i < fresh.length; i += 2) paired.push((fresh[i] + fresh[i + 1]) / (old[i] + old[i + 1]));
      console.log(`${id}, ${n} threads: old ${old.map((s: number) => s.toFixed(1)).join(" ")}; new ${fresh.map((s: number) => s.toFixed(1)).join(" ")}`);
      rows.push(`| ${entry.name} | ${n} | ${median(old).toFixed(1)} | ${range(old)} | ${median(fresh).toFixed(1)} | ${range(fresh)} | ${(median(fresh) / median(old)).toFixed(3)} | ` +
        `${median(paired).toFixed(3)} | ${range(paired, 3)} | ${median(twice).toFixed(3)} | ${Math.max(...twice).toFixed(3)} |`);
    }
  }
  console.log("tok/s: the medians of the rounds' runs and their range; new ÷ old of the medians, and round by round (median, range);");
  console.log("one side twice in a round, the faster ÷ the slower (median, largest): what a measurement moves by itself");
  console.log("| model | threads | old | range | new | range | new ÷ old | by round | range | one side twice | largest |");
  console.log("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
  for (const row of rows) console.log(row);
  console.log(`threads-compare: load after ${os.loadavg().map((l: number) => l.toFixed(2)).join(" ")}${failed ? "; FAILED" : ""}`);
  await leave(failed ? 1 : 0);
} else if (workerData?.files) {
  const { files, checkpoint, plan, counts, rounds, positions, prompt, changed } = workerData;
  const engines: Record<string, any> = {};
  for (const [side, { forward, helper }] of Object.entries<any>(files)) {
    const { compileKernels, createForward, weightsMemory } = await import(forward);
    const kernels = compileKernels(fs.readFileSync(built("simdkernel_shared.wasm")), fs.readFileSync(built("simdkernel_relaxed_shared.wasm")));
    const { memory, base } = weightsMemory(checkpoint.length, { shared: true });
    new Uint8Array(memory.buffer, base, checkpoint.length).set(checkpoint);
    const spawn = (data: unknown) => new Promise((resolve) => {
      const thread = softwareThread(helper);
      thread.once("message", () => resolve({ terminate: () => thread.terminate() }));
      thread.postMessage(data);
    });
    engines[side] = createForward({ memory, base, size: checkpoint.length, kernels, plan, spawn });
  }
  // (a prompt's tokens: made up, the same every time)
  const tokens = Array.from({ length: positions }, (_, i) => (i ? 100 + ((i * 37) % 400) : plan.bos ?? 1));
  // a prompt of count tokens from position 0, in blocks as Python hands them over (no logits)
  const fed = (engine: any, count: number) => {
    for (let at = 0; at < count;) {
      const block = tokens.slice(at, Math.min(count, at + engine.promptBlock));
      engine.forwardMany(block, at);
      at += block.length;
    }
  };
  const greedy = (engine: any) => {
    const seen: Float32Array[] = [];
    let token = plan.bos ?? 1;
    for (let pos = 0; pos < 32; pos++) {
      engine.forward(token, pos, true);
      const logits = engine.logits();
      seen.push(logits.slice());
      token = logits.indexOf(Math.max(...logits));
    }
    // (T620: and the logits of the token after a prompt, where the prompt's blocks are what is timed)
    if (prompt) {
      fed(engine, positions - 1);
      engine.forward(tokens[positions - 1], positions - 1, true);
      seen.push(engine.logits().slice());
    }
    return seen;
  };
  // (T314, --changed: the tokens with logits from position 1, the first run before the clock)
  const from = changed && !prompt ? 1 : 0;
  const run = (engine: any) => {
    for (let pos = 0; pos < 8; pos++) engine.forward(1, pos, true);  // the threads wake up
    if (from) engine.forward(1, 0, true);
    const began = performance.now();
    if (prompt) fed(engine, positions);
    else for (let pos = from; pos < positions; pos++) engine.forward(1, pos, true);
    return ((positions - from) * 1000) / (performance.now() - began);
  };
  const speeds: Record<number, { old: number[]; new: number[]; twice: number[] }> = {};
  let differ = "", apart: number | undefined;
  for (const n of counts) {
    for (const [side, engine] of Object.entries(engines)) {
      const got = await engine.setThreads(n);
      if (got !== n) differ ||= `${side} runs on ${got} threads where ${n} were asked for`;
    }
    const [a, b] = [greedy(engines.old), greedy(engines.new)];
    if (changed) {
      // (the greedy tokens may part, and then the rows are of other tokens: the largest of what both computed)
      apart = Math.max(apart ?? 0, ...a.map((row, i) => row.reduce((most, v, j) => Math.max(most, Math.abs(v - b[i][j])), 0)));
    } else if (!a.every((row, i) => row.every((v, j) => Object.is(v, b[i][j])))) {
      differ ||= `the two compute other logits with ${n} threads`;
    }
    if (differ) break;
    const all: Record<string, number[]> & { old: number[]; new: number[]; twice: number[] } = { old: [], new: [], twice: [] };
    for (let round = 0; round <= rounds; round++) {  // (the first is a warm-up)
      const measured: Record<string, number[]> = { old: [], new: [] };
      for (const side of round % 2 === 0 ? ["old", "new", "new", "old"] : ["new", "old", "old", "new"]) measured[side].push(run(engines[side]));
      if (!round) continue;
      for (const side of ["old", "new"]) {
        all[side].push(...measured[side]);
        all.twice.push(Math.max(...measured[side]) / Math.min(...measured[side]));
      }
    }
    speeds[n] = all;
  }
  const backend = engines.new.backend;
  for (const engine of Object.values(engines)) engine.stopThreads();
  parentPort!.postMessage(differ ? { differ } : { speeds, backend, apart });
}
