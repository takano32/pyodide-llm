// T760: page-27b entry point (helpers in page-27b-helpers.ts, extra modes in page-27b-modes.ts).
// page-27b.ts (T233): Ternary Bonsai 2 27B on the page's forward pass (src/runtime/forward.js, the ternary kernels, the
// rotated basis, a 64-bit shared memory, software threads), in Node, for CI: the model is 7.66 GB as the ternary
// checkpoint, so the development machine runs none of this (tests/page/page_27b.sh has the stages and fetches the files).
//
//   node tests/page/page-27b.ts <out> compare <references> [--texts 0,1,2,3] [--broken <name>,...] [--weak <name>,...]
//                                                        [--expect-failure]
//                                                        [--threads 4] [--lines none | <logits>,<kl>,<kv>]
//   node tests/page/page-27b.ts <out> speed [--threads 1,2,4] [--positions 12] [--rounds 2]
//   node tests/page/page-27b.ts <out> memory [--threads 4]
//   node tests/page/page-27b.ts <out> write <prompt> [--tokens 1500] [--seed 1] [--threads 4]
//   node tests/page/page-27b.ts <out> long <references> [--context 8192] [--threads 4] [--lines none | <logits>,<kl>,<growth>] [--broken <name>,...]
//   node tests/page/page-27b.ts <out> convert <folder with config.json, the tokenizer and the GGUF> [--context 4096]
//   node tests/page/page-27b.ts <out> starts <text file> [--heads <ids or none>] [--positions 128] [--window <tokens>] [--threads 4]
//   node tests/page/page-27b.ts <out> chat [--heads <A's first token>,<the token put in front of it>] [--fidelity 24] [--format <id>] [--threads 4]
//
// <out>: what tests/page/page_27b.py convert (or tests/eval/perplexity_prepare.py) wrote, <out>.bin, <out>.tokenizer.bin and
// <out>.json (--wide: on a 64-bit memory whatever its size, as the 27B is). The engine gets the options the page's worker merges: the conversion's, then those of the list's entry
// (--entry <id>, hf-ternary-bonsai-2-27b where the list has it; --entry none: the conversion's alone).
//
// compare: what the review of T238 listed (TASKS.md, "T233 が比べること"). <references> is the work directory of
//   tests/reference/reference_27b.sh run with SAVE_LOGITS=<references>/saved: fork-<i>.ids (the fork's own ids of each text, and
//   the 16 tokens it wrote), f32/fork-<i>.single (the logits of the fork with float32 activations, a token at a time),
//   saved/engine-<i>-as-8-bits-round.{logits,keys,values} (the engine's NumPy forward pass with the activations rounded
//   as the ternary kernels round them: the run the page's path corresponds to). The ids go through forward.js one at a
//   time, on --threads threads. Then, for every text:
//     the keys and values of the layers that attend (keysAndValues) against the reference's, rounded to the type the
//       page keeps them in (float16 on a shared memory for this model: keysInHalf);
//     the logits against the float32 fork's: the largest difference, the KL of every position, the most likely token;
//     the 16 tokens the fork wrote: the most likely token after the prompt and after each of them.
//   The lines are LINES below. --broken: the engine broken on purpose in ways that need no other checkpoint (a sign of
//   the rotated basis the other way round, the embedding's rows not turned back), each on the first text: it must
//   fail. --weak: the same for errors smaller than what the rounding of the activations moves this comparison by (one
//   sign of the 17408 or of the 6144 values): what is seen of them is said, and it fails nothing.
//   --expect-failure: the checkpoint itself is a broken conversion (tests/page/page_27b.py --broken): it must fail.
// speed: tokens a second with each count of threads (the counts in turn, --rounds times, the median), the logits the
//   same to the bit with every count, a prompt in blocks (forwardMany) of 4 and 16 tokens and its last logits the same
//   to the bit, what is placed after the checkpoint against footprint(), and that no GPU is started (with why).
// memory: the whole context in blocks of 16, as a long prompt goes: what forward.js has placed after the checkpoint
//   at its end against footprint(), which the worker sizes the memory by, and the tokens a second on the way.
// write: the page's generate() (Python's loop, the sampling kernels, the entry's sampling and format) for a prompt:
//   how many tokens until it stops, how long, and the text (--entry hf-ternary-bonsai-2-27b-thinking: the entry that
//   thinks, its format and its sampling).
// long (the review of T233): a prompt past the 4096 positions the list's context is, through the page's way of a prompt
//   (forwardMany in blocks, a token with its logits where the reference has a row), against what the fork of llama.cpp
//   computes for the same ids (tests/reference/reference_27b.sh's `long` stage: <references>/fork-long.{ids,rows,logits} and
//   long.txt). --context 8192: the checkpoint's header says that many positions (the 4 bytes of it are all that differs
//   between the contexts of a ternary checkpoint, so the file made for 4096 serves: the memory is sized by that header
//   and the engine reads it from there, as it would from a file converted with max_seq_len 8192). What it says: the
//   difference of the logits row by row (the largest, the KL, the most likely token) in bands of positions, and
//   whether it grows past the floor of the first rows (under 128 positions: the rounding of the activations, the
//   fork's own batch path and the keys in float16, which no context length touches), the 16 tokens the fork wrote after
//   the prompt, the tokens a second by 500 positions, and what is placed after the checkpoint against footprint()
//   at that context. The lines: the largest difference of a row past 127 positions at most LOGITS or GROWTH times the
//   floor's largest, whichever is more; the KL likewise; a most likely token that differs only where the fork's own first
//   two are no more than twice the row's largest difference apart. --lines none: the numbers alone.
// starts (T364.2): the same text after each of some first tokens (--heads), a token at a time, the perplexity of
//   the text but its first token. --window (T633): the text in windows of that many tokens, each begun again after the
//   first token, as tests/runtime/start_check.ts measures (its windows of 512): a model too slow for start_check.ts's one thread.
// chat (T633): tests/runtime/chat_nll.py's two readings on the page's engine, for a model whose original does not fit a runner
//   in transformers (the 27B's float16 is 54 GB): A is the page's ids (the entry's BOS, the first token of its format,
//   then the format: [heads[0], ...the format's ids]), B the same with another token in front ([heads[1], ...A]).
//   1. fluency, on the 24 answers written by hand (tests/fixtures/chat-answers.jsonl) and the end of their turn
//   (<|im_end|>, the entry's last stop), in the form that answers at once: the mean nll of their tokens under A and B.
//   2. fidelity, on the model's own greedy answers of 40 tokens, both ways (AGENTS.md: an answer is likelier in the
//   context that wrote it, so each start writes and the other scores): the nll of A's answers and of B's answers under
//   each, KL(A || B) along each, how often the most likely token is the same. The entry's form (--entry ...-thinking:
//   the thinking form, and no fluency, as chat_nll.py). --fidelity N: N prompts, every other one of the 24 up to N
//   (both languages). --format <id>: the format of that entry of the list, the options another's (a made-up model).
// convert: the page's conversion (Pyodide, NumPy with 32-bit integers, the kernels' quantizer) of the GGUF into a
//   64-bit shared memory through a sink, as the worker's checkpointSink has it, by the conduct of a conversion answered
//   from the folder (T374.4, tests/lib/conducting.ts), the tensors fed 16 MiB at a time; the time (from the first of those on), the
//   megabytes a second, Pyodide's heap at the end, and the sha256 of the checkpoint (page_27b.sh holds it to the
//   native conversion's file).
import fs from "node:fs";
import path from "node:path";
import v8 from "node:v8";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { GiB, MiB, LINES, LONG_LINES, LIKELY, breakOf, spawn, base4GiB, splatsRight, argmax, median, convert, built, runtimeUrl, compileBlocks, compileKernels, createForward, footprint, keysInHalf, needsWide, weightsMemory, BLOCK_TYPES } from "./page-27b-helpers.ts";
import { runModes } from "./page-27b-modes.ts";

if (isMainThread) {
  const args = process.argv.slice(2);
  const option = (name: string, value: any) => (args.includes(name) ? args[args.indexOf(name) + 1] : value);
  const VALUED = ["--dtype", "--texts", "--broken", "--weak", "--threads", "--lines", "--positions", "--rounds", "--tokens", "--seed", "--entry", "--context", "--as", "--prompts", "--heads", "--exact", "--quiet", "--window", "--fidelity", "--format"];
  const positional = args.filter((a: string, i: number) => !a.startsWith("--") && !VALUED.includes(args[i - 1]));
  const [out, mode, third] = positional;
  if (!out || !["compare", "speed", "memory", "write", "long", "convert", "starts", "chat"].includes(mode)) {
    console.error("usage: node tests/page/page-27b.ts <out> compare <references> | speed | memory | write <prompt> | long <references> | convert <folder> | starts <text file> | chat");
    process.exit(2);
  }
  const { pyodideWithEngine } = await import("../lib/engine.ts");
  const { MODELS, filled } = await import("../../src/models.ts");
  // --as <a JSON file>:<a name>: what an entry would be, for a model the list does not have yet (T364: tests/page/page_saluki.py entries)
  const drafted = option("--as", "");
  const asked = drafted || option("--entry", "hf-ternary-bonsai-2-27b");
  const entry = drafted ? JSON.parse(fs.readFileSync(drafted.slice(0, drafted.lastIndexOf(":")), "utf8"))[drafted.slice(drafted.lastIndexOf(":") + 1)]
    : MODELS.find((model) => model.id === asked);
  if (drafted && !entry) throw new Error(`no entry ${drafted}`);
  if (mode === "convert") {
    // (T634.2: the dtype the entry keeps, --dtype another: the 1-bit Bonsai 27B's binary, and its ternary of before)
    await convert(out, third, Number(option("--context", entry?.conversion?.max_seq_len ?? 4096)), pyodideWithEngine, args.includes("--blocks"), option("--dtype", entry?.weights ?? "ternary"));
    process.exit(0);
  }
  const converted = JSON.parse(fs.readFileSync(`${out}.json`, "utf8"));
  const options = { ...converted, ...(entry?.options ?? {}) };  // as the worker merges them: the entry's win
  console.log(`page: the options of the conversion: ${JSON.stringify({ ...converted, rotated: converted.rotated && { block: converted.rotated.block } })}`);
  console.log(entry ? `page: the options of ${entry.id} over them: ${JSON.stringify(entry.options)}` : `page: no entry ${asked} in the list: the conversion's options alone`);
  const file = `${out}.bin`, size = fs.statSync(file).size;
  const fd = fs.openSync(file, "r");
  const head = Buffer.alloc(28);
  fs.readSync(fd, head, 0, 28, 0);
  const header = Array.from({ length: 7 }, (_, i) => head.readInt32LE(4 * i));
  // --context: the header says another number of positions (the review of T233: a ternary checkpoint of another context
  // is this file with those 4 bytes changed; the memory is made for it and the engine reads it from there)
  const asksContext = args.includes("--context") && Number(option("--context", 0)) !== header[6];
  if (asksContext) header[6] = Number(option("--context", 0));
  // what the worker asks footprint() with (worker/pool.js's forwardOptions): on a shared memory, with relaxed SIMD (Node has it)
  // (Python and its tokenizer first: a form with kinds of its own has the weights of the file's dtype counted by Python,
  // worker/pool.ts's forwardOptions(), T363.5. The memory of the weights is made after Pyodide's, as on the page)
  const { pyodide: py } = await pyodideWithEngine({ shared: true, wide: args.includes("--wide") || size > 3 * GiB });
  py.globals.set("HEADER", py.toPy(header));
  py.globals.set("OPTIONS", py.toPy(options));
  const counted = options.kinds ? { weights: py.runPython("import llm\nllm.dtype_weights(HEADER, OPTIONS['dtype'], OPTIONS)") } : {};
  const forwardOptions = { ...options, ...counted, int8: true, relaxed: true, halfKV: ["int8", "int6", "ternary", "binary"].includes(options.dtype), shared: true, outliers: 8, gpu: false };
  const after = footprint(header, size, forwardOptions), wide = needsWide(size, after) || args.includes("--wide"), halfKeys = keysInHalf(header, size, forwardOptions);
  console.log(`page: ${path.basename(file)} is ${size} bytes (${(size / GiB).toFixed(3)} GiB), header ${JSON.stringify(header)}; footprint() counts ` +
    `${(after / GiB).toFixed(3)} GiB after it (${((size + after) / GiB).toFixed(2)} GiB in all), a ${wide ? "64" : "32"}-bit memory, keys and values in ${halfKeys ? "float16" : "float32"}`);
  // The review of T230 and T231: the V8 of Node 24 (13.6) on arm64 reads v128.load32_splat of an address above 4 GiB at
  // its low 32 bits, and the ternary kernels take every scale so. The review of T233 found where: in Liftoff, V8's baseline
  // compiler (a function runs as Liftoff's code until its budget runs out and TurboFan's replaces it, within a few
  // milliseconds of a kernel's first call: so a kernel whose first call is above 4 GiB is computed wrongly, and one that
  // begins below, as every kernel of this model does, is not: the 27B's numbers on arm64 agreed with x86-64's); TurboFan's
  // code reads it right; V8 fixed Liftoff in 14.3 (Chrome 143: commit ff9dbb26c2, "[wasm][arm64] Fix splat on memory64").
  // So where the canary (tests/kernels/ternary-check.ts's) fails, Liftoff is turned off for everything compiled from here on
  // (the kernels in the worker too: V8's flags are the process's) and the canary asked again: the numbers are then the
  // model's, as on an engine that reads it right. --anyway: run all the same where it still reads wrongly
  if (base4GiB(size + after) && !splatsRight()) {
    v8.setFlagsFromString("--no-liftoff");
    const right = splatsRight(true);
    console.log(`page: Node ${process.version} (V8 ${process.versions.v8}, ${process.arch}) reads v128.load32_splat wrongly above 4 GiB in Liftoff's code: ` +
      (right ? "--no-liftoff is set, and TurboFan's code reads it where it is (what is computed here is this model)"
        : `and with --no-liftoff too: what it would compute here is not this model${args.includes("--anyway") ? " (run anyway, as asked)" : " — FAILED (run it on x86-64)"}`));
    if (!right && !args.includes("--anyway")) process.exit(1);
  } else if (base4GiB(size + after)) console.log(`page: Node ${process.version} (V8 ${process.versions.v8}, ${process.arch}) reads v128.load32_splat above 4 GiB where it is`);
  const { memory, base } = weightsMemory(size, { shared: true, wide, after });
  let began = performance.now();
  for (let offset = 0; offset < size;) {
    const length = Math.min(64 * MiB, size - offset);
    offset += fs.readSync(fd, new Uint8Array(memory.buffer, base + offset, length), 0, length, offset);
  }
  fs.closeSync(fd);
  if (asksContext) new Int32Array(memory.buffer, base + 24, 1)[0] = header[6];
  console.log(`page: read into the memory in ${((performance.now() - began) / 1000).toFixed(0)} s${asksContext ? `; its header now says ${header[6]} positions` : ""}`);
  py.FS.writeFile("tokenizer.bin", fs.readFileSync(`${out}.tokenizer.bin`));
  let plan;
  // Python says where every tensor is and makes the tokenizer; the forward pass itself is made in the worker
  const outside = { size, read: (o: number, l: number) => new Uint8Array(memory.buffer, base + o, l).slice(),
    start: (p: any) => { plan = p.toJs({ dict_converter: Object.fromEntries }); return { backend: "", bind() {}, forward() {}, release() {} }; } };
  py.globals.set("OUTSIDE", outside);
  began = performance.now();
  py.runPython(`from llm import Llama\nllama = Llama(None, open("tokenizer.bin", "rb").read(), kernels="simdkernel.so", backend=OUTSIDE, **OPTIONS)`);
  console.log(`page: the engine's plan and its tokenizer in ${((performance.now() - began) / 1000).toFixed(1)} s; BOS ${options.bos}, ` +
    `the answer stops at ${JSON.stringify(options.stop_tokens)}`);
  const job: Record<string, any> = { mode, bos: Number(options.bos ?? 1), threads: option("--threads", mode === "speed" ? "1,2,4" : "4").split(",").map(Number) };
  if (mode === "compare") {
    const references = path.resolve(third);
    job.references = references;
    const linesAsked = option("--lines", "");  // none, or logits,kl,kv (a made-up model's own)
    job.lines = linesAsked === "none" ? null : linesAsked ? Object.fromEntries(linesAsked.split(",").map((value: string, i: number) => [["logits", "kl", "kv", "mean"][i], Number(value)])) : LINES;
    // T364.2: a fourth line, the KL on average over a text's positions; and --quiet <texts>: the lines of the logits and of
    // the keys and values hold these texts alone (Underdog Saluki 27B: after a turn's marks, <|im_end|> and "assistant",
    // the rounding of the activations moves a logit by 13 and the last layer's values by as much as they are, whichever
    // way the last bit before it falls: tests/reference/reference_saluki_numpy.py's nudged runs; the two KL lines hold every text)
    job.quiet = args.includes("--quiet") ? option("--quiet", "").split(",").filter(Boolean).map(Number) : null;
    job.broken = option("--broken", "").split(",").filter(Boolean);
    job.weak = option("--weak", "").split(",").filter(Boolean);
    job.weak.forEach(breakOf);
    job.expectFailure = args.includes("--expect-failure");
    // T364.2: --likely holds the logits' line to the tokens the reference gives a probability of LIKELY or more (as long does: the
    // largest over a vocabulary has a tail no sampling reaches); --exact <n>: n rows of every product of the blocks' kernels
    // held to the model of the kernels (tests/kernels/blocks-model.ts) to the bit, on the first of --threads (1: every call is seen)
    job.likely = args.includes("--likely");
    job.exact = Number(option("--exact", 0));
    job.broken.forEach(breakOf);  // (a name that is none is said before anything runs)
    job.texts = [];
    const only = option("--texts", "");
    for (let index = 0; fs.existsSync(`${references}/fork-${index}.ids`); index++) {
      if (only && !only.split(",").map(Number).includes(index)) continue;
      const [prompt, wrote] = fs.readFileSync(`${references}/fork-${index}.ids`, "utf8").split("\n").slice(0, 2).map((line: string) => line.trim().split(/\s+/).map(Number));
      job.texts.push({ index, prompt, wrote });
      // the engine's tokenizer (the converter's tokenizer.bin, the merged options' specials) against the fork's ids:
      // a text as it is, and for a text that is the entry's format of a question, the ids the page sends for that
      // question: its BOS, then the format filled (the review of T250: what stands in front matters to this family)
      const textFile = `${references}/prompt-${index}.txt`;
      if (!fs.existsSync(textFile)) continue;
      const text = fs.readFileSync(textFile, "utf8");
      py.globals.set("TEXT", text);
      const ids = py.runPython("llama.tokenizer.encode(TEXT, llama.specials)").toJs();
      const same = (a: number[], b: number[]) => a.length === b.length && a.every((id: number, i: number) => id === b[i]);
      console.log(`page: text ${index}: the tokenizer gives ${same(ids, prompt) ? "the fork's ids" : `${JSON.stringify(Array.from(ids))}, the fork ${JSON.stringify(prompt)} — FAILED`}`);
      job.tokenizerFailed ||= !same(ids, prompt);
      const question = "What is 17 times 24?";
      if (entry?.template && text.includes(question) && text === `<|im_start|>${filled(entry.template, question)}`) {
        py.globals.set("TEXT", filled(entry.template, question));
        const sent = [Number(options.bos), ...py.runPython("llama.tokenizer.encode(TEXT, llama.specials)").toJs()];
        console.log(`page: text ${index} is ${entry.id}'s format of a question: the page sends ${same(sent, prompt) ? "the fork's ids exactly (its BOS, then the format)" : `${JSON.stringify(sent)}, the fork ${JSON.stringify(prompt)} — FAILED`}`);
        job.tokenizerFailed ||= !same(sent, prompt);
      }
    }
    if (!job.texts.length) throw new Error(`no fork-<i>.ids in ${references}`);
  }
  if (mode === "long") {
    const references = path.resolve(third);
    const linesAsked = option("--lines", "");  // none, or logits,kl,growth
    job.lines = linesAsked === "none" ? null : linesAsked ? Object.fromEntries(linesAsked.split(",").map((value: string, i: number) => [["logits", "kl", "growth"][i], Number(value)])) : LONG_LINES;
    job.references = references;
    job.broken = option("--broken", "").split(",").filter(Boolean);
    job.broken.forEach(breakOf);
    const [prompt, wrote = []] = fs.readFileSync(`${references}/fork-long.ids`, "utf8").split("\n").slice(0, 2).map((line: string) => line.trim().split(/\s+/).filter(Boolean).map(Number));
    const rows = fs.readFileSync(`${references}/fork-long.rows`, "utf8").trim().split(/\s+/).map(Number);
    job.long = { prompt, wrote, rows };
    console.log(`page: the fork's prompt is ${prompt.length} tokens, it wrote ${wrote.length} after it, and kept the logits of ${rows.length} positions of the prompt (${rows[0]} to ${rows.at(-1)})`);
    // the engine's tokenizer against the fork's ids for the text, which the fork took whole
    const textFile = `${references}/long.txt`;
    if (fs.existsSync(textFile)) {
      py.globals.set("TEXT", fs.readFileSync(textFile, "utf8"));
      const ids = Array.from(py.runPython("llama.tokenizer.encode(TEXT, llama.specials)").toJs());
      const first = ids.findIndex((id: unknown, i: number) => i < prompt.length && id !== prompt[i]);
      // --prefix: the fork took only the first LONG_TOKENS of the text (a short pass through the whole pipeline, which cannot
      // say anything about the rest of the ids); without it the fork took the whole text and the lengths must be equal
      const prefix = args.includes("--prefix") && prompt.length < ids.length;
      const same = first < 0 && (prefix || ids.length === prompt.length);
      console.log(`page: the tokenizer gives ${same ? (prefix ? `the fork's ${prompt.length} ids as the first of its ${ids.length} (--prefix: the rest is not compared)` : `the fork's ${ids.length} ids`) : `${ids.length} ids, the fork ${prompt.length}; the first that differs is at ${first < 0 ? prompt.length : first} — FAILED`}`);
      job.tokenizerFailed ||= !same;
    }
  }
  if (mode === "speed") Object.assign(job, { positions: Number(option("--positions", 12)), rounds: Number(option("--rounds", 2)),
    prompts: option("--prompts", "").split(",").filter(Boolean).map(Number) });
  if (mode === "starts") {
    // T364.2: a bare text after each of some first tokens (--heads: ids, or none), a token at a time: how surprised the model is by it
    py.globals.set("TEXT", fs.readFileSync(third, "utf8"));
    const ids = Array.from(py.runPython("llama.tokenizer.encode(TEXT, [])").toJs()).slice(0, Number(option("--positions", 128)));
    job.starts = option("--heads", `${options.bos},none`).split(",").map((head: string) => ({ head, ids: head === "none" ? ids : [Number(head), ...ids] }));
    job.text = { file: path.basename(third), tokens: ids.length };
    job.window = Number(option("--window", ids.length));
  }
  if (mode === "chat") {
    const formatted = option("--format", "") ? MODELS.find((model) => model.id === option("--format", "")) : entry;
    if (!formatted?.template) throw new Error("chat needs an entry of the list with a format (--entry, or --format)");
    const stops = options.stop_tokens ?? [];
    const [first, other] = option("--heads", `${options.bos},${stops[0]}`).split(",").map(Number);
    const end = stops[stops.length - 1];  // the end of a turn (<|im_end|> for a Qwen3.5's 248044, 248045, 248046)
    const thinking = formatted.template.endsWith("<think>\n");
    const encode = (text: string) => { py.globals.set("TEXT", text); return Array.from(py.runPython("llama.tokenizer.encode(TEXT, llama.specials)").toJs()); };
    const pairs = fs.readFileSync(new URL("fixtures/chat-answers.jsonl", import.meta.url), "utf8").split("\n").filter(Boolean).map((line: string) => JSON.parse(line));
    const fidelity = Number(option("--fidelity", pairs.length));
    // (chat_nll.py's choice of prompts: every other one up to N, so that both languages are in it)
    const chosen = fidelity >= pairs.length ? pairs : pairs.filter((_: unknown, i: number) => i % Math.max(1, Math.floor(pairs.length / fidelity)) === 0).slice(0, fidelity);
    const headOf = (pair: { prompt: string; answer: string }) => [first, ...encode(filled(formatted.template, pair.prompt))];
    Object.assign(job, { first, other, end, thinking, form: formatted.id, tokens: 40, stops: [...new Set([...stops, end])],
      fluency: thinking ? [] : pairs.map((pair: { prompt: string; answer: string }) => ({ language: /[\u2e80-\uffff]/.test(pair.prompt) ? "ja" : "en", head: headOf(pair), answer: [...encode(pair.answer), end] })),
      fidelity: chosen.map((pair: { prompt: string; answer: string }) => ({ language: /[\u2e80-\uffff]/.test(pair.prompt) ? "ja" : "en", head: headOf(pair) })) });
  }
  if (mode === "write") {
    // generate() is Python's loop: Pyodide and the forward pass in one worker, as on the page
    if (!entry?.template) throw new Error("write needs an entry of the list with a format");
    Object.assign(job, { prompt: third, thinking: entry.template.endsWith("<think>\n"), entry: entry.id, tokens: Number(option("--tokens", 1500)),
      seed: Number(option("--seed", 1)), sampling: entry.generation, options, template: entry.template, tokenizer: fs.readFileSync(`${out}.tokenizer.bin`) });
    job.text = filled(job.template, third);
  }
  const worker = new Worker(new URL(import.meta.url), { workerData: { memory, base, size, plan, wide, halfKeys, header, forwardOptions, job } });
  const failed = await new Promise((resolve, reject) => {
    worker.on("message", (message: any) => (message.line !== undefined ? console.log(message.line) : resolve(message.failed)));
    worker.once("error", reject);
  });
  await worker.terminate();
  process.exit(failed || job.tokenizerFailed ? 1 : 0);
} else {
  const { memory, base, size, plan, wide, halfKeys, header, forwardOptions, job } = workerData;
  const say = (line: string) => parentPort!.postMessage({ line: `page: ${line}` });
  const suffix = wide ? "64" : "";
  const kernels = compileKernels(fs.readFileSync(built(`simdkernel_shared${suffix}.wasm`)), fs.readFileSync(built(`simdkernel_relaxed_shared${suffix}.wasm`)), wide);
  // (T364.2: and the kernels of llama.cpp's blocks beside them where the plan has such rows, as the page fetches them)
  if (plan.own_kinds) kernels.blocks = compileBlocks(fs.readFileSync(built(`blockkernel_shared${suffix}.wasm`)), fs.readFileSync(built(`blockkernel_relaxed_shared${suffix}.wasm`)));
  const cpu = (await import("node:os")).cpus()[0].model;
  /** an engine on the memory, as the page's worker makes it; broken: what breakOf() made of a name */
  const engineOf = (broken: any, more: Record<string, any> = {}) => {
    let made = plan, wrap: ((exports: any) => any) | undefined;
    if (broken?.plan) made = broken.plan(plan);
    if (broken?.sign) {
      const [width, at] = broken.sign, signs = new Float32Array(plan.derived[`signs.${width}`].slice().buffer);
      for (let i = at < 0 ? 0 : at; i < (at < 0 ? width : at + 1); i++) signs[i] = -signs[i];
      made = { ...plan, derived: { ...plan.derived, [`signs.${width}`]: new Uint8Array(signs.buffer) } };
    }
    if (broken?.kernel) wrap = (exports: any) => ({ ...exports, [broken.kernel]: () => {} });
    return createForward({ memory, base, size, kernels, plan: made, spawn, halfKeys, ...(wrap ? { wrap } : {}), ...more });
  };
  const floats = (file: string) => {
    const data = fs.readFileSync(file);
    return new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
  };
  const vocab = plan.vocab_size;
  const logSoftmax = (row: ArrayLike<number>) => {
    let top = -Infinity;
    for (let i = 0; i < row.length; i++) if (row[i] > top) top = row[i];
    let sum = 0;
    for (let i = 0; i < row.length; i++) sum += Math.exp(row[i] - top);
    const shift = top + Math.log(sum), out = new Float64Array(row.length);
    for (let i = 0; i < row.length; i++) out[i] = row[i] - shift;
    return out;
  };
  /** our rows against theirs (flat, [positions][vocab]): the largest difference, the KL(theirs || ours) of every
   * position, where the most likely token differs and how far apart their own first two are there */
  const distance = (ours: Float32Array[], theirs: Float32Array) => {
    const count = Math.min(ours.length, theirs.length / vocab);
    const found: { count: number; worst: number; where: number; klWorst: number; klSum: number; same: number; gaps: Array<{ position: number; gap: number }>; token: number; probability: number; likely: number; ours?: number; theirs?: number } = { count, worst: 0, where: 0, klWorst: 0, klSum: 0, same: 0, gaps: [], token: -1, probability: 0, likely: 0 };
    for (let position = 0; position < count; position++) {
      const a = ours[position], b = theirs.subarray(position * vocab, (position + 1) * vocab);
      let worst = 0, token = 0;
      for (let i = 0; i < vocab; i++) {
        const apart = Math.abs(a[i] - b[i]);
        if (apart > worst) [worst, token] = [apart, i];
      }
      const la = logSoftmax(a), lb = logSoftmax(b);
      // (the token the largest difference is at, with what each says of it and the probability the reference gives it:
      // the review of T233 found a row past the line whose KL was 7e-6: a token of no probability)
      if (worst > found.worst) Object.assign(found, { worst, where: position, token, ours: a[token], theirs: b[token], probability: Math.exp(lb[token]) });
      for (let i = 0; i < vocab; i++) if (lb[i] >= Math.log(LIKELY)) found.likely = Math.max(found.likely, Math.abs(a[i] - b[i]));
      let kl = 0;
      for (let i = 0; i < vocab; i++) kl += Math.exp(lb[i]) * (lb[i] - la[i]);
      found.klSum += kl;
      found.klWorst = Math.max(found.klWorst, kl);
      const top = argmax(b);
      if (argmax(a) === top) found.same += 1;
      else {
        let second = -Infinity;
        for (let i = 0; i < vocab; i++) if (i !== top && b[i] > second) second = b[i];
        found.gaps.push({ position, gap: b[top] - second });
      }
    }
    return found;
  };
  let failed = false;
  if (job.mode === "compare") {
    const { references, lines } = job;
    const told = (d: ReturnType<typeof distance>) => `largest difference ${d.worst.toFixed(4)} (at position ${d.where}: token ${d.token}, to which the other gives a probability of ${d.probability.toExponential(1)}; ` +
      `${d.likely.toFixed(4)} over the tokens it gives ${LIKELY} or more), KL ${(d.klSum / d.count).toExponential(2)} on average and ` +
      `${d.klWorst.toExponential(2)} at most, the same most likely token at ${d.same} of ${d.count} positions` +
      (d.gaps.length ? ` (${d.gaps.slice(0, 4).map(({ position, gap }) => `position ${position}: the other's first two are ${gap.toFixed(4)} apart`).join("; ")})` : "");
    /** the keys or values of forward.js against the reference's ([layers][positions][kvDim], float32), the reference
     * rounded to the type the page keeps them in: the largest difference of every layer as a part of that layer's
     * largest value, and the worst of those */
    const cached = (ours: Float32Array, theirs: Float32Array, count: number) => {
      const layers = ours.length / count / (plan.n_kv_heads * plan.head_size), row = count * plan.n_kv_heads * plan.head_size;
      const each = [];
      for (let layer = 0; layer < layers; layer++) {
        let worst = 0, largest = 0, apart = 0, size = 0;
        for (let i = layer * row; i < (layer + 1) * row; i++) {
          const want = halfKeys ? Math.f16round(theirs[i]) : theirs[i];
          worst = Math.max(worst, Math.abs(ours[i] - want));
          largest = Math.max(largest, Math.abs(want));
          apart += (ours[i] - want) ** 2;
          size += want ** 2;
        }
        each.push({ worst, largest, part: worst / largest, rms: Math.sqrt(apart / size) });
      }
      return { each, part: Math.max(...each.map((layer) => layer.part)), worst: Math.max(...each.map((layer) => layer.worst)),
        rms: Math.max(...each.map((layer) => layer.rms)) };
    };
    // --exact: what a product of the blocks' kernels was handed and what it wrote, for some of its rows, against the model
    const { blocksModel } = job.exact ? await import("../kernels/blocks-model.ts") : { blocksModel: undefined }, model = job.exact ? blocksModel!() : null;
    const { PACKED } = await import(runtimeUrl("jobs.ts"));
    const held = { calls: 0, rows: 0, wrong: [] as string[], kernels: new Set<string>() };
    const exactly = (k: Record<string, any>) => {
      const names = Object.fromEntries(Object.entries(BLOCK_TYPES).map(([kind, [number]]: [string, any]) => [number, kind]));
      const books = () => new Int8Array(memory.buffer, base + plan.tensors.codebooks.offset, model!.BOOKS.bytes);
      const product = (name: string) => (...args: any[]) => {
        k[name](...args);
        const [out, xq, xs, w, , n, r0, r1, type] = args.map(Number), kind = names[type], bytes = PACKED[kind].rowBytes(n);
        const a = new Int8Array(memory.buffer, xq, n), scales = new Float32Array(memory.buffer.slice(xs, xs + n / 8));
        held.calls += 1;
        held.kernels.add(name);
        for (let j = 0; j < Math.min(job.exact, r1 - r0); j++) {
          const row = r0 + Math.floor(j * (r1 - r0) / Math.min(job.exact, r1 - r0));
          const wanted = model!.expected(kind, new Uint8Array(memory.buffer, w + row * bytes, bytes), 0, n, 1, books(), a, scales)[0];
          const got = new Float32Array(memory.buffer.slice(out + row * 4, out + row * 4 + 4))[0];
          held.rows += 1;
          if (!Object.is(wanted, got) && held.wrong.length < 8) held.wrong.push(`${name} of ${kind}, row ${row} of a matrix at ${w - base} of the file with ${n} columns: ${got}, the model ${wanted}`);
        }
      };
      return { ...k, matmul_sb: product("matmul_sb"), ...(k.matmul_sbr ? { matmul_sbr: product("matmul_sbr") } : {}) };
    };
    const runs: Array<string | null> = [null, ...job.broken, ...job.weak];
    for (const name of runs) {
      const engine = engineOf(name ? breakOf(name) : null, job.exact && !name ? { wrap: exactly } : {});
      await engine.setThreads(job.threads[0]);
      for (const text of name ? job.texts.slice(0, 1) : job.texts) {
        const ids = [...text.prompt, ...text.wrote.slice(0, -1)], rows: Float32Array[] = [];
        const began = performance.now();
        for (let position = 0; position < ids.length; position++) {
          engine.forward(ids[position], position, true);
          rows.push(engine.logits().slice());
        }
        const seconds = (performance.now() - began) / 1000;
        const kv = engine.keysAndValues(0, ids.length);
        const label = `text ${text.index}${name ? `, broken (${breakOf(name).what})` : ""}`;
        if (!name) say(`${label}: ${ids.length} positions a token at a time on ${engine.threads} threads in ${seconds.toFixed(0)} s (${(ids.length / seconds).toFixed(2)} tok/s, ${cpu}), ${engine.backend}`);
        const reasons = [], quiet = !job.quiet || job.quiet.includes(text.index);
        // the keys and values, against the engine's NumPy run with the same rounding of the activations
        const stem = `${references}/saved/engine-${text.index}-as-8-bits-round`;
        const parts: Record<string, any> = {};
        for (const kind of ["keys", "values"]) {
          const found = cached(kv[kind], floats(`${stem}.${kind}`), ids.length);
          parts[kind] = found;
          say(`${label}: the ${kind} against "as 8 bits round" in ${halfKeys ? "float16" : "float32"}: at most ${found.part.toExponential(2)} of a layer's largest ` +
            `(${found.worst.toExponential(2)}); by layer ${found.each.map((layer) => layer.part.toExponential(1)).join(" ")}; ` +
            `the root of the mean square of a layer's differences over that of its ${kind}, at most ${found.rms.toExponential(2)}: ${found.each.map((layer) => layer.rms.toExponential(1)).join(" ")}`);
          if (lines && quiet && found.part > lines.kv) reasons.push(`the ${kind} are ${found.part.toExponential(2)} of a layer's largest off, past ${lines.kv}`);
        }
        const rounded = distance(rows, floats(`${stem}.logits`));
        say(`${label}: the logits against "as 8 bits round": ${told(rounded)}`);
        // the logits, against the fork with float32 activations; where no such run left its file (T364: a model whose
        // llama.cpp has no float32 path yet), against the engine's own NumPy run with float32 activations
        const single = `${references}/f32/fork-${text.index}.single`, forked = fs.existsSync(single) && fs.statSync(single).size > 0;
        const fork = distance(rows, floats(forked ? single : `${references}/saved/engine-${text.index}-float32.logits`));
        say(`${label}: the logits against ${forked ? "the float32 fork" : "the engine's NumPy run in float32 (no float32 fork's file)"}: ${told(fork)}`);
        if (fork.count < ids.length) say(`${label}: the float32 fork wrote ${fork.count} of the ${ids.length} positions`);
        const off = job.likely ? fork.likely : fork.worst;
        if (lines && quiet && off > lines.logits) reasons.push(`the logits are ${off.toFixed(4)} from the float32 fork's${job.likely ? " over the tokens it gives a probability" : ""}, past ${lines.logits}`);
        if (job.exact && !name) {
          say(`${label}: ${held.calls} products of the blocks' kernels (${[...held.kernels].join(", ")}), ${held.rows} rows of them against the model of the kernels: ` +
            (held.wrong.length ? `NOT the model's — FAILED: ${held.wrong.join("; ")}` : "the model's product of what each was handed, to the bit"));
          if (held.wrong.length) reasons.push("a product of the blocks' kernels is not the model's");
          Object.assign(held, { calls: 0, rows: 0, wrong: [] });
        }
        if (lines && fork.klWorst > lines.kl) reasons.push(`a position's KL is ${fork.klWorst.toExponential(2)}, past ${lines.kl}`);
        if (lines?.mean !== undefined && fork.klSum / fork.count > lines.mean) reasons.push(`the KL is ${(fork.klSum / fork.count).toExponential(2)} on average, past ${lines.mean}`);
        const far = fork.gaps.filter(({ gap }) => gap > 2 * off);
        if (lines && quiet && far.length) reasons.push(`the most likely token is another at ${far.length} position(s) where the fork's first two are more than ${(2 * off).toFixed(4)} apart`);
        // the 16 tokens the fork wrote (with its rounded activations): the most likely token after the prompt and after
        // each of them, which is what a greedy generation of the page would write as long as it agrees
        const first = text.prompt.length - 1;
        const greedy = text.wrote.map((token: number, i: number) => argmax(rows[first + i]) === token);
        const other = greedy.map((same: boolean, i: number) => (same ? null : fork.gaps.find(({ position }) => position === first + i) ?? { position: first + i, gap: 0 })).filter(Boolean);
        say(`${label}: greedy: ${greedy.filter(Boolean).length} of ${text.wrote.length} tokens the fork's` +
          (other.length ? ` (${other.map(({ position, gap }: { position: number; gap: number }) => `position ${position}: the float32 fork's first two are ${gap.toFixed(4)} apart`).join("; ")})` : ""));
        if (lines && other.some(({ gap }: { gap: number }) => gap > 2 * fork.worst)) reasons.push("a greedy token is another where the margin does not allow it");
        const mustFail = job.broken.includes(name) || job.expectFailure;
        if (!lines) say(`${label}: no lines asked for`);
        else if (job.weak.includes(name)) say(`${label}: ${reasons.length ? `seen: ${reasons.join("; ")}` : "not seen: under what the rounding of the activations moves this comparison by"}`);
        else if (mustFail) say(`${label}: ${reasons.length ? `caught: ${reasons.join("; ")}` : "NOT CAUGHT — FAILED"}`);
        else say(`${label}: ${reasons.length ? `FAILED: ${reasons.join("; ")}` : `ok: ${quiet ? `the keys and values within ${lines.kv} of a layer's largest, the logits within ${lines.logits} and ` : "(a text whose logits, keys and values are not held) "}KL ${lines.kl}${lines.mean !== undefined ? ` (${lines.mean} on average)` : ""} of the float32 fork's`}`);
        failed ||= Boolean(lines) && !job.weak.includes(name) && (mustFail ? !reasons.length : reasons.length > 0);
      }
      engine.stopThreads();
      await engine.release();
    }
  }
  failed = await runModes({ job, size, say, breakOf, distance, argmax, median, LIKELY, failed, engineOf, cpu, base, header, forwardOptions, plan, memory, kernels, halfKeys, floats, vocab, logSoftmax, wide });
}
