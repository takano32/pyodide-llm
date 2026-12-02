// T148 (the review's must-fix 2): the page's default choice of the GPU or the CPU for the blocks of a prompt (not the
// tests' gpuForce.always), on forward.js's real CPU forward pass of llm-jp-3 150M, with a made-up GPU's worker that only
// sleeps for as long as its block would take and answers in the control area (no WebGPU: Node alone). Its times are
// set as multiples of the CPU's own ms a prompt token, measured first, so that the verdicts do not hang on this
// machine's speed. Each generation feeds a prompt as Python does (promptBlock at a time). Checked:
//   - a GPU far faster: the first prompt on the CPU (it is timed first), then every block on the GPU; the eighth
//     generation after the first verdict times the CPU again on the prompt's last 32 tokens only; a short prompt
//     stays on the CPU; another number of threads is timed on the CPU again;
//   - a GPU far slower: every prompt on the CPU, but the eighth after the first verdict, whose first block of 64 goes to
//     the GPU once;
//   - a GPU faster from 36 tokens on (the band of 17 to 64 where the first version of T148 put the prompt on blocks of
//     16 on the GPU in its check, 1.47 times as long): the generation that checks again takes no longer than the others.
// T184 (the review's must-fix): /benchmark/'s page path (forward.js's timePrompts, src/bench.ts's pathTable) on the same
// made-up GPU: far faster, every block of the GPU's side on it and a ratio; failing on its sixth block, the GPU's cells
// empty with why and no ratio anywhere (its time was the CPU's: 0.90× before); no GPU, the CPU's side alone.
// T190: the page path's number of threads: a search run to its end (forward.js's endSearch) and timed on the count it
// chose; a count the model page remembers taken with no search.
// T199: the search's verdict on a made-up clock (forward.js's clock), with one block of every comparison slowed 3 times:
// the count that is fastest still chosen (4 of the owner's Android's 8 logical cores, 2 of CI's runner's 4).
// T223: on the same clock, the owner's Android's llm-jp-3 150M (2 threads fastest, 4 a third of 1's speed) chooses 2;
// a search timed while the GPU gets ready is not remembered, and is searched again once the GPU is ready (the times
// beside the GPU say 4, those after it 2: 2 is remembered); a count remembered from an earlier visit is searched again
// on the first generation (not only on the eighth); and the page's key of the count is one a model.
// T240: the GPU ready inside a generation: the search owed begins at that generation's next token and ends in it.
// T239: the owner's PC's times (8 remembered, 4 no faster, 2 fastest): 2, by the quarter the search compares after half.
// T152: the steps of a generation (forward.js's tokenBlock and generateMany, tokenTimes) on the same made-up GPU, whose
// step sleeps a multiple of the CPU's own ms of a token and writes made-up ids: generations of STEPS steps after a short
// prompt, as Python takes them (tokenBlock at a time on the GPU, else one on the CPU). Far faster: the first steps on the
// CPU (timed first), then every one on the GPU, and the eighth generation after the first verdict its first 4 on the
// CPU; far slower: every step on the CPU but that generation's first run; failing on its second request: the CPU from
// there on, the step it gave back taken by the CPU. And Python's generate() through external(), as the page's worker
// runs it, on the far faster one: sampled and greedy, the steps on the GPU and the counts right (the made-up GPU fails a
// request whose random numbers, history or settings are not what Python should hand over); and through Python on one
// that fails on its second request: the generation goes on whole on the CPU (T152's review: JavaScript's null is jsnull).
// T219: a GPU that samples -1 (SAMPLE's NONE) or an id past the vocabulary: that request refused whole, the CPU from
// there on, and the status line says why; a model on the GPU alone stops with words and is not loaded again.
// T243: a GPU that writes back a key or a value that is no finite number (a float16 with every bit of its exponent set: a
// NaN, an infinity of either sign), which the CPU's kernels would read as a finite one: the block of the prompt, or the
// request for steps, refused whole (nothing of it in the cache, to the bit), the GPU stopped and the status line says
// why, the CPU on from its own keys and values; in a cache kept in float16 and in a float32 one; a finite block taken
// as the GPU wrote it, the largest halves and the subnormals among them.
// T205: release() waits for the GPU's worker to say "ended" (a slow one; one that never does, terminated after 5 s; one
// stopped while it got ready), and so does Llama.release() called from JavaScript through Python, as the page's worker
// calls it (the review); a browser that does not say the device's memory keeps the steps on the CPU.
//   node tests/gpu/gpu-default-check.ts [--forward <another forward.js, to see a broken one fail>] [--quick]
// --quick (T458, the light suite's): a GPU far faster alone, its prompts and its steps (about 20 s): what the engine
// tells the GPU's side; every other case is the whole suite's
import fs from "node:fs";
import path from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { tokenClock } from "../fakes/token-clock.ts";
import { softwareThread } from "../lib/helper-node.ts";
import { built, placeKernels, placePython, runtime, runtimeUrl, treeOf } from "../tree.ts";

const root = new URL("../../", import.meta.url).pathname;
const args = process.argv.slice(2);
const forwardFile = args.includes("--forward") ? path.resolve(args[args.indexOf("--forward") + 1]) : runtime("forward.js");

import { FAKE, faced, madeUpHalf } from "../gpu-default/fake-gpu.ts";
import { runPrompts } from "../gpu-default/prompts.ts";
import { runTokens } from "../gpu-default/tokens.ts";

if (isMainThread) {
  const { pyodideWithEngine } = await import("../lib/engine.ts");
  const { MODELS } = await import("../../src/models.ts");
  const { weightsMemory, footprint } = await import(forwardFile);
  const entry = MODELS.find((m) => m.id === "llm-jp-3-150m")!;
  const { pyodide: py } = await pyodideWithEngine();
  const checkpoint = fs.readFileSync(path.join(root, entry.checkpoint!));
  // the plan forward.js gets from Python (where every tensor is), recorded
  let plan: any;
  py.globals.set("OUTSIDE", { size: checkpoint.length, read: (o: number, l: number) => new Uint8Array(checkpoint.buffer, checkpoint.byteOffset + o, l).slice(),
    start: (p: any) => { plan = p.toJs({ dict_converter: Object.fromEntries }); return { backend: "", bind() {}, forward() {}, release() {} }; } });
  py.FS.writeFile("tokenizer.bin", fs.readFileSync(path.join(root, entry.tokenizer!)));
  py.globals.set("OPTIONS", py.toPy(entry.options ?? {}));
  py.runPython(`from llm import Llama\nLlama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS).release()`);
  const header = [plan.dim, plan.hidden_dim, plan.n_layers, plan.n_heads, plan.n_kv_heads, plan.vocab_size, plan.seq_len];
  const { memory, base } = weightsMemory(checkpoint.length, { shared: true, after: footprint(header, checkpoint.length, { dtype: "int8", halfKV: true, shared: true, gpu: true }) });
  new Uint8Array(memory.buffer).set(checkpoint, base);
  // forward.js waits in Atomics.wait: in a worker, as in the page
  const worker = new Worker(new URL(import.meta.url), { workerData: { memory, base, size: checkpoint.length, plan, forwardFile,
    tokenizer: path.join(root, entry.tokenizer!), options: entry.options ?? {}, quick: args.includes("--quick") } });
  const code = await new Promise<number>((resolve) => {
    worker.on("message", (line: unknown) => console.log(line));
    worker.once("exit", resolve);
    worker.once("error", (error: Error) => { console.error(`FAILED\n- ${error.stack ?? error}`); resolve(1); });
  });
  process.exit(code);
} else {
  const { memory, base, size, plan, forwardFile, tokenizer, options, quick } = workerData;
  const { compileKernels, createForward, endSearch, timePrompts, external } = await import(forwardFile);
  const { OUTSIDE_VOCABULARY } = await import(path.join(path.dirname(forwardFile), "forward", "alone.ts"));  // (T641.10: the part, beside the window)
  const { pathTable } = await import(path.join(root, "src/bench.ts"));
  const kernels = compileKernels(fs.readFileSync(built("simdkernel_shared.wasm")), fs.readFileSync(built("simdkernel_relaxed_shared.wasm")));
  const spawn = (data: unknown) => new Promise((resolve) => {
    const helper = softwareThread(runtimeUrl("helper.ts"));  // (the sources' helper beside the sources' forward: tests/lib/helper-node.ts)
    helper.once("message", () => resolve({ terminate: () => helper.terminate() }));
    helper.postMessage(data);
  });
  const say = (line: unknown) => parentPort!.postMessage(line);
  const failures: string[] = [];
  console.info = () => {};  // forward.js's verdicts: the harness reads what ran where instead
  const PROMPT = 230;  // fed: blocks of 64, 64, 64 and 38
  const prompt = (count: number) => [plan.bos ?? 1, ...Array.from({ length: count - 1 }, (_, i) => 100 + (i % 500))];
  // one generation's prompt as Python hands it over: [ms, tokens on the GPU]
  const feed = (engine: any, count = PROMPT) => {
    engine.newGeneration();
    const fed = prompt(count), began = performance.now();
    for (let at = 0; at < fed.length;) {
      const block = fed.slice(at, at + engine.promptBlock);
      engine.forwardMany(block, at);
      at += block.length;
    }
    return [performance.now() - began, engine.gpuTokens];
  };
  // the CPU's ms a prompt token here, on one thread (the median of five prompts of a GPU-less engine)
  const alone = createForward({ memory, base, size, kernels, plan });
  const perToken = [0, 1, 2, 3, 4].map(() => feed(alone)[0] / PROMPT).sort((a, b) => a - b)[2];
  alone.release();
  say(`the CPU: ${perToken.toFixed(2)} ms a prompt token`);

  const run = async (name: string, fixed: number, tokenCost: number, generations: number, after?: (engine: any) => Promise<any>, failAt = 0) => {
    const line = { fixed: fixed * perToken, perToken: tokenCost * perToken, failAt };
    const gpu = () => {
      const fake = new Worker(FAKE, { eval: true, workerData: line });
      return faced(fake);
    };
    const engine = createForward({ memory, base, size, kernels, plan, spawn, gpu });
    await engine.setThreads(1);
    await engine.gpu;  // ready before the first prompt
    const seen: any[] = [];
    for (let g = 1; g <= generations; g++) seen.push(feed(engine));
    const more = after ? await after(engine) : {};
    engine.release();
    say(`${name}: tokens on the GPU ${seen.map(([, t]) => t).join(" ")}; ms ${seen.map(([ms]) => ms.toFixed(0)).join(" ")}` +
      `${Object.keys(more).length ? `; ${JSON.stringify(more)}` : ""}; status ${engine.gpuStatus}`);
    return { seen, more };
  };
  const expect = (what: string, got: unknown, want: unknown) => {
    if (JSON.stringify(got) !== JSON.stringify(want)) failures.push(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
  };
  const all = (from: number, to: number, value: unknown) => Array.from({ length: to - from + 1 }, () => value);

  // a GPU far faster: 10 ms-a-token of fixed cost, a twentieth of the CPU's a token (faster from 12 tokens on)
  {
    const { seen, more } = await run("a GPU far faster", 10, 0.05, 12, async (engine: any) => {
      const short = feed(engine, 6)[1];
      await engine.setThreads(2);
      return { short, twoThreads: [feed(engine)[1], feed(engine)[1]] };
    });
    const tokens = seen.map(([, t]) => t);
    expect("the first prompt on the CPU", tokens[0], 0);
    expect("then every block on the GPU", tokens.slice(1, 8), all(2, 8, PROMPT));
    expect("the eighth generation after the first verdict: the last 32 tokens on the CPU", tokens[8], PROMPT - 38);
    expect("and the GPU again", tokens.slice(9), all(10, 12, PROMPT));
    expect("a short prompt on the CPU", more.short, 0);
    expect("two threads: the CPU timed again, then the GPU", more.twoThreads, [0, PROMPT]);
  }
  const ctx = { memory, base, size, plan, forwardFile, tokenizer, options, quick, compileKernels, createForward, endSearch, timePrompts, external, OUTSIDE_VOCABULARY, pathTable, kernels, spawn, say, failures, PROMPT, prompt, feed, alone, perToken, run, expect, all, madeUpHalf, tokenClock, root, fs, path, built, placeKernels, placePython, runtime, runtimeUrl, treeOf };
  await runPrompts(ctx);
  await runTokens(ctx);
  if (failures.length) say(`FAILED\n- ${failures.join("\n- ")}`);
  else say("ok");
  process.exit(failures.length ? 1 : 0);
}
