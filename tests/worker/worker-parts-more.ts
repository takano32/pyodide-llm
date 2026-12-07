// T775: second half of checks split from tests/worker/worker-parts-check.ts
// tests/worker/worker-parts-check.ts (T378.3): the parts of the worker that hold something, each by itself.
//
// What the worker's modules keep has owners (worker/request.js: what the page asked for with a load; worker/loaded.js:
// the model loaded now; worker/runtime.js: what the visit finds once; each other module its own `let`s). The others say
// what happened, to a function of the owner, and read. Held here, with no Pyodide, no model and no network:
//
//   request.js   imported as the module it is (it imports nothing): each of its functions changes what it says and
//                nothing else; the page's switches are read from the first message alone; a round's switches are a
//                load's while the round runs and the page's again after it; nothing of it can be assigned from outside
//   loaded.js    in the worker's one context (tests/worker/worker-harness.ts), on a stand-in of Pyodide and of a model: the
//                Llama and forward.js's engine come together and go together, in the order a load needs (release,
//                destroy, the cycle collector, the wait for the GPU's worker to end, and only then a cancelled load ends)
//
//   load.js      a whole load of a model of the site to the ready it reports, on stand-ins of Pyodide, llm and
//                the memory and engine forward.js makes: the model built is adopted, the one before it let go of first,
//                a model whose GPU failed on it alone is loaded again; two files of the visitor's and two URLs, each to its
//                ready (T641.4); and timing.js's page path tells the count it found
//
// What these parts are still bound to: loaded.js to runtime.js's pyodide (the collector is Python's). pool.js's and alone.js's
// (the memory kept from model to model, the model on the GPU alone, the models back on the CPU) is held where its
// stand-ins are: tests/worker/worker-sink-check.ts. worker.js's own (the run going on, the stop): tests/worker/worker-memory-check.ts.
//
//   node tests/worker/worker-parts-check.ts        (Node only, under a second)
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";
import { workerHarness } from "./worker-harness.ts";

export async function runMore() {
{
  const forward = await import(runtimeUrl("forward.js"));
  const { context, run, fresh, messages, requests, sleep } = workerHarness({ root: null });
  const HEADER = [64, 128, 2, 4, 4, 512, 256], BYTES = 4096;
  // Exact float32 llama checkpoint size for HEADER (28 + 4 * 119104)
  const LOCAL_BYTES = 476444;
  const localFile = new Uint8Array(LOCAL_BYTES);
  localFile.set(new Uint8Array(new Int32Array(HEADER).buffer));
  const VALID_TOKENIZER = (() => {
    const buf = new Uint8Array(4 + HEADER[5] * 9);
    const view = new DataView(buf.buffer);
    view.setInt32(0, 1, true);
    for (let i = 0; i < HEADER[5]; i++) {
      const at = 4 + i * 9;
      view.setFloat32(at, -i, true);
      view.setInt32(at + 4, 1, true);
      buf[at + 8] = 65 + (i % 26);
    }
    return buf;
  })();
  const file = new Uint8Array(BYTES);
  file.set(new Uint8Array(new Int32Array(HEADER).buffer));
  const model = (id: string) => ({ id, name: `Small ${id}`, checkpoint: id, tokenizer: `${id}.tokenizer.bin`, bytes: BYTES, options: { dtype: "float32" } });
  const told: string[] = [], built: any[] = [];
  let engines = 0;
  const said: string[] = [];
  context.console = { ...console, warn: (line: string) => said.push(line), info() {} };
  context.stand = {
    forward: { ...forward, weightsMemory: () => ({ memory: new WebAssembly.Memory({ initial: 1 }), base: 0 }), growMemory() {},
      external: () => ({ engine: context.stand.engineOf?.(++engines) ?? { n: ++engines, gpu: context.stand.gpuOf?.(engines) ?? Promise.resolve("prompts on the CPU (a stand-in)"), gpuStatus: "the GPU gets ready (a stand-in)", threads: 1,
        release: () => Promise.resolve(true) } }) },
    pyodide: { version: "0.0.0-stand-in", _module: { HEAPU8: { length: 1000 } }, runPython: (code: string) => told.push(`python: ${code}`),
      globals: { get: () => (size: number) => ({ destroy() {}, getBuffer: () => ({ data: new Uint8Array(size), release() {} }) }) } },
    numpy: { OUTLIER_CHANNELS: 8, Llama: { callKwargs: (_checkpoint: any, _tokenizer: any, options: any) => {
      const made = { n: built.length + 1, backend: "a stand-in's backend", seq_len: HEADER[6], options, destroy: () => told.push(`llama ${made.n}: destroy`) };
      built.push(made);
      context.stand.asBuilt?.(made);
      return made;
    } } },
  };
  run("pyodide = stand.pyodide; llm = stand.numpy; forwardModule = stand.forward; jsKernels = { relaxed: false }; initialized = Promise.resolve();");
  const of = (type: string) => JSON.parse(JSON.stringify(messages.filter((message) => message.type === type)));
  const load = async (data: any) => {
    fresh((url: string) => new Response(url.endsWith(".bin") ? new Uint8Array(8) : file.slice(), { status: 200 }));
    await context.onmessage({ data: { type: "load", root: "https://site.test/app/", ...data } });
    await sleep(50);
  };
  await load({ load: 1, model: model("first"), search: "?without=relaxed" });
  assert.deepEqual(of("error"), []);
  const [ready] = of("ready");
  assert.deepEqual({ ...ready, seconds: Object.keys(ready.seconds).sort() }, { type: "ready", load: 1, pyodide: "0.0.0-stand-in", backend: "a stand-in's backend", seq_len: 256,
    seconds: ["construct", "download"], heap: 1000 + 65536, threads: 1, gpu: "the GPU gets ready (a stand-in)", overlapped: false },
    "the ready of a load: Pyodide's version, the engine's backend and context, the seconds of its parts, the heap with forward.js's memory, the threads, the GPU's line");
  assert.ok(Object.values(ready.seconds).every((seconds: unknown) => typeof seconds === "number" && seconds >= 0), "the seconds of a load's parts are numbers");
  assert.deepEqual([built.length, run("llama") === built[0], run("engineNow()").n, [...built[0].options.disable]], [1, true, 1, ["relaxed"]],
    "the model built is the model loaded now, with forward.js's engine, without what the page's URL switched off");
  assert.deepEqual(requests.map((r) => r.url).sort(), ["https://site.test/app/models/first.000", "https://site.test/app/models/first.tokenizer.bin"], "the model is asked for under the root the page said");
  // (the GPU's line once it is ready: told for the engine that is still the one loaded)
  assert.deepEqual(of("gpu"), [{ type: "gpu", load: 1, note: "prompts on the CPU (a stand-in)" }]);

  // the next model: the first is let go of before the second is built (two never have to fit), and the memory stays
  told.length = 0;
  context.stand.asBuilt = () => told.push("the next is built");
  run("took('convert', 9)");  // (T460: as a conversion before it would have left)
  await load({ load: 2, model: model("second") });
  assert.deepEqual(told, ["llama 1: destroy", "python: import gc; gc.collect()", "the next is built"]);
  assert.ok(!("convert" in of("ready")[0].seconds), "T460: the next load's ready says none of the conversion's seconds before it");
  assert.deepEqual([of("ready").length, of("ready")[0].load, run("llama") === built[1], run("engineNow()").n, of("ready")[0].seconds.download >= 0], [1, 2, true, 2, true]);

  // T156: a model on the GPU alone whose GPU fails as it gets ready is loaded again, on the CPU. (The place on the GPU
  // alone is tests/worker/worker-sink-check.ts's to make: here the model is said to be on it as its engine is built, and its
  // GPU to have failed.) load() asks alone.js with the engine it just adopted, and loads again where the answer is no
  let ended = 0;
  context.stand.direct = { lost: "the GPU could not be opened (a test)", end: async () => { ended += 1; } };
  context.stand.asBuilt = (made: any) => { if (made.n === 3) run("gpuOnlyNow = stand.direct"); };
  await load({ load: 3, model: model("alone") });
  assert.deepEqual(of("error"), []);
  assert.deepEqual([built.length, ended, run("cpuOnly.has('alone')"), run("gpuOnlyLost()"), of("ready").map((r: any) => r.load), run("llama") === built[3]], [4, 1, true, undefined, [3], true],
    "a model on the GPU alone whose GPU failed was not loaded again on the CPU: built twice, its GPU's worker ended, one ready, on the CPU from now on");
  assert.ok(said.some((line) => /the model was on the GPU alone, and is loaded again on the CPU/.test(line)), "the console did not say why the model is loaded again");
  context.stand.asBuilt = undefined;

  // T148: a GPU that gets ready after its model was let go of says nothing to the page (its line is of another engine)
  let late!: (value: string) => void;
  const before = engines;
  context.stand.gpuOf = (n: number) => (n === before + 1 ? new Promise((resolve) => { late = resolve; }) : undefined);
  await load({ load: 5, model: model("late") });
  await load({ load: 6, model: model("after") });
  late("prompts on WebGPU (too late)");
  await sleep(50);
  assert.deepEqual(of("gpu").map(({ load, note }: { load: any; note: any }) => [load, note]), [[6, "prompts on the CPU (a stand-in)"]], "the GPU of a model let go of told the page its line");
  context.stand.gpuOf = undefined;

  // T380.1: an engine with no GPU's side (no WebGPU in a worker here): the status line says the engine's own reason,
  // which is written once, where the engine can read it (forward/reasons.ts: the worker's entry cannot)
  context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "the engine's reason (a stand-in)", threads: 1 });
  await load({ load: 60, model: model("plain") });
  assert.deepEqual([of("error"), of("ready").map((r: any) => r.gpu), of("gpu")], [[], ["prompts on the CPU (the engine's reason (a stand-in))"], []],
    "the line of an engine without a GPU's side is the engine's reason, and no GPU is waited for");
  context.stand.engineOf = undefined;

  // T461: a Llama that throws as it is built (after external() built its engine) lets go of that engine: the load
  // fails as it did, and the engine's threads and GPU's worker are let go of (release()), which nothing else would do
  {
    let released = 0;
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", threads: 1, release: () => { released += 1; return Promise.resolve(true); } });
    context.stand.asBuilt = () => { throw new Error("a checkpoint Python refuses (a stand-in)"); };
    const errors = of("error").length;
    await load({ load: 70, model: model("refused") });
    context.stand.asBuilt = undefined;
    assert.deepEqual([of("error").length - errors, released], [1, 1], "T461: the load failed, and the engine its Llama threw over was let go of");
    // (its review: a release() that throws says so on the console, and the load's error is still what Python said)
    const before = said.length;
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", threads: 1, release: () => { throw new Error("a release that fails (a stand-in)"); } });
    context.stand.asBuilt = () => { throw new Error("a checkpoint Python refuses (a stand-in)"); };
    await load({ load: 71, model: model("refused") });
    context.stand.asBuilt = undefined;
    assert.match(of("error").at(-1)?.message ?? "", /a checkpoint Python refuses/, "T461: the error is Python's, not the release's");
    assert.deepEqual(said.slice(before).filter((line) => line.startsWith("engine:")).length, 1, "T461: the release that failed is said once");
    context.stand.engineOf = undefined;
  }

  // T380.2: software threads that do not start leave the model ready on one thread, as before, and the console is told
  // why; threads that start say nothing
  {
    let stopped = 0;
    const before = said.length;
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", threads: 1, findThreads: async () => { throw new Error("a software thread did not start"); }, stopThreads: () => { stopped += 1; } });
    await load({ load: 61, model: model("alone") });
    assert.deepEqual([of("error"), of("ready").at(-1).load, of("ready").at(-1).threads, stopped], [[], 61, 1, 1], "the model is ready on one thread, and what had started is stopped");
    assert.deepEqual(said.slice(before), ["threads: the software threads did not start (Error: a software thread did not start): one thread"]);
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", threads: 2, findThreads: async () => 2, stopThreads() {} });
    await load({ load: 62, model: model("several") });
    assert.deepEqual([of("error"), of("ready").at(-1).threads, said.length], [[], 2, before + 1], "threads that start say nothing");
    context.stand.engineOf = undefined;
  }

  // T661: ?threads=N that is not reached is said on the console, with why (the engine's threadsShort: its words are
  // tests/runtime/threads-part-check.ts's to hold); N reached, a search that finds fewer than the hint, and a page that named no count say nothing
  {
    const before = said.length;
    let short: string | null = null, count = 4;
    const asked: number[] = [];
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", get threads() { return count; }, stopThreads() {},
      setThreads: async (wanted: number) => { asked.push(wanted); return count; }, findThreads: async () => count, get threadsShort() { return short; } });
    await load({ load: 71, model: model("fixed"), threads: { fixed: 4, hint: 8 } });
    assert.deepEqual([of("error"), of("ready").at(-1).threads, asked, said.length], [[], 4, [4], before], "?threads=4 reached: nothing said");
    count = 1;
    await load({ load: 72, model: model("searched"), threads: { fixed: 0, hint: 8 } });
    await load({ load: 73, model: model("unnamed") });
    assert.deepEqual([of("ready").at(-1).threads, asked, said.length], [1, [4], before], "a search that finds one thread, and a page that named no count: nothing said");
    const lines: string[] = [];
    for (const [why, line] of [["the engine's words of why (a stand-in)", "the engine's words of why (a stand-in)"], [null, "the engine said no reason"]] as [string | null, string][]) {
      short = why;
      await load({ load: 74, model: model(`short-${lines.length}`), threads: { fixed: 4 } });
      assert.deepEqual([of("error"), of("ready").at(-1).threads], [[], 1], `${why}: ready on one thread`);
      lines.push(`threads: ?threads=4 was not reached (${line}): 1 thread`);
    }
    assert.deepEqual(said.slice(before), lines, "?threads=4 not reached: one line each, with the engine's why");
    // the NumPy engine (no forward.js's engine: no findThreads) said where more than one was asked for
    context.stand.engineOf = (n: number) => ({ n, gpu: undefined, gpuWhyNot: "a stand-in", threads: 1 });
    await load({ load: 75, model: model("numpy"), threads: { fixed: 1 } });
    await load({ load: 76, model: model("numpy-2"), threads: { fixed: 2 } });
    assert.deepEqual(said.slice(before + lines.length), ["threads: ?threads=2 was not reached (NumPy computes this model): one thread"]);
    context.stand.engineOf = undefined;
  }

  // T380.2: two files of the visitor's, the second of which is no tokenizer.bin of the first: said with the last line
  // of what the engine threw, Python's own with the exception's name (failure.ts's lastLine(); failureOf() would say
  // a ValueError without its name and another exception by its whole traceback: another sentence)
  {
    const python = (type: string, text: string) => Object.assign(new Error(text), { name: "PythonError", type });
    const traceback = (last: string) => `Traceback (most recent call last):\n  File "<exec>", line 3, in load\n${last}\n`;
    context.stand.pyodide.toPy = () => ({ destroy() {} });
    Object.assign(context.stand.numpy, { checkpoint_dtype: () => "float32", check_tokenizer() {} });
    const two = { id: "local", name: "Two files", bytes: LOCAL_BYTES, options: {}, file: new File([localFile], "model.bin"), tokenizerFile: new File([VALID_TOKENIZER], "tok.bin") };
    for (const [thrown, reason] of [
      [python("ValueError", traceback("ValueError: The tokenizer has 512 pieces, and the checkpoint 256.")), "ValueError: The tokenizer has 512 pieces, and the checkpoint 256."],
      [python("KeyError", traceback("KeyError: 'dim'")), "KeyError: 'dim'"],
      [new Error("one line"), "one line"],
      ["a string\nof two lines ", "of two lines"],
    ]) {
      context.stand.asBuilt = () => { throw thrown; };
      await load({ load: 63, model: two });
      assert.equal(of("error").at(-1)?.message, `tok.bin does not work as the tokenizer.bin of model.bin (${reason})`);
    }
    context.stand.asBuilt = undefined;
    messages.splice(0, messages.length, ...messages.filter((message) => message.type !== "error"));
  }

  // T641.4: the other two kinds of a llama2.c checkpoint's source, each to its ready: two files of the visitor's disk
  // (read where they are: no request), and two URLs (?checkpoint=&tokenizer=: the checkpoint's size is what its server
  // says to the first range request, and its bytes come in range requests). Their options are the files' own
  // (localOptions(): the dtype the header and the size give), the status line says what is done with them
  {
    const kept = said.length;
    // (what localOptions() hands Python: the checkpoint's header among them, read where each kind has it)
    const toPy = context.stand.pyodide.toPy, handed: string[] = [];
    context.stand.pyodide.toPy = (value: Iterable<unknown>) => { handed.push(JSON.stringify([...value])); return toPy(value); };
    const headerHanded = () => handed.includes(JSON.stringify(HEADER));
    const two = { id: "local", name: "Two files", bytes: LOCAL_BYTES, options: {}, file: new File([localFile], "model.bin"), tokenizerFile: new File([VALID_TOKENIZER], "tok.bin") };
    await load({ load: 64, model: two });
    assert.deepEqual([of("error"), requests.length, of("status").map((s: any) => s.text), of("ready").map((r: any) => [r.load, r.overlapped]), built.at(-1).options.dtype, run("llama") === built.at(-1)],
      [[], 0, ["Reading Two files..."], [[64, false]], "float32", true],
      "two files of the visitor's: read without a request, said as read, ready, built with the dtype of their own");
    assert.deepEqual(of("progress").at(-1), { type: "progress", load: 64, received: LOCAL_BYTES, total: LOCAL_BYTES }, "the reading of two files tells its progress to the end");
    assert.equal(built.at(-1).options.dtype, "float32", "pure-TS checkpointDtype read the header and determined float32");
    handed.length = 0;

    const CHECKPOINT = "https://elsewhere.test/m.bin", TOKENIZER = "https://elsewhere.test/tok.bin";
    const ranged = (url: string, init: any) => {
      if (url === TOKENIZER) return new Response(VALID_TOKENIZER, { status: 200 });
      const [, begin, end] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!.map(Number);
      const last = Math.min(end, LOCAL_BYTES - 1);
      return new Response(localFile.slice(begin, last + 1), { status: 206, headers: { "Content-Range": `bytes ${begin}-${last}/${LOCAL_BYTES}` } });
    };
    const urls = { id: "local", name: "Two URLs", options: {}, url: { checkpoint: CHECKPOINT, tokenizer: TOKENIZER } };
    fresh(ranged);
    await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 65, model: urls } });
    await sleep(50);
    assert.deepEqual([of("error"), of("status").map((s: any) => s.text), of("ready").map((r: any) => [r.load, r.overlapped]), built.at(-1).options.dtype, run("llama") === built.at(-1)],
      [[], ["Downloading Two URLs..."], [[65, false]], "float32", true],
      "two URLs: said as a download, ready, built with the dtype of their own");
    assert.deepEqual([requests[0].url, requests[0].range, requests.some((r) => r.url === TOKENIZER), requests.every((r) => r.url === TOKENIZER || r.range)],
      [CHECKPOINT, "bytes=0-27", true, true],
      "two URLs: the header first, by a range request, then the tokenizer and the checkpoint's bytes in range requests");
    assert.deepEqual(of("progress").at(-1), { type: "progress", load: 65, received: LOCAL_BYTES, total: LOCAL_BYTES }, "the download of two URLs tells its progress to the end");
    assert.equal(built.at(-1).options.dtype, "float32", "pure-TS checkpointDtype read the first range request header");
    // T653: an entry of the list, whose tokenizer is a name: the tokenizer.bin of the site's models/, under the root the
    // load hands
    {
      const SITE_TOKENIZER = "https://site.test/app/models/tokenizer.bin";
      fresh((url: string, init: any) => url === SITE_TOKENIZER ? new Response(VALID_TOKENIZER, { status: 200 }) : url === TOKENIZER ? new Response(null, { status: 404 }) : ranged(url, init));
      await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 67, model: { id: "stories42M-f32", name: "Listed", options: {}, bytes: LOCAL_BYTES, url: { checkpoint: CHECKPOINT, tokenizer: "tokenizer.bin" } } } });
      await sleep(50);
      assert.deepEqual([of("error"), of("ready").at(-1)?.load, requests.filter((r) => !r.range).map((r) => r.url)], [[], 67, [SITE_TOKENIZER]],
        "an entry of the list at a URL: its tokenizer.bin is the site's, under the root");
    }
    // a server whose answer to the range request says a size no checkpoint has: the load fails before anything else is asked
    fresh(() => new Response(new Uint8Array(20), { status: 206, headers: { "Content-Range": "bytes 0-19/20" } }));
    await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 66, model: { ...urls, url: { ...urls.url } } } });
    await sleep(50);
    assert.deepEqual([of("error").at(-1)?.message, of("ready"), requests.some((r) => r.url === TOKENIZER)],
      [`${CHECKPOINT} does not answer range requests, so its size is unknown.`, [], false], "a checkpoint at a URL of no size fails before its tokenizer is asked for");
    messages.splice(0, messages.length, ...messages.filter((message) => message.type !== "error"));
    assert.deepEqual(said.slice(kept).filter((line) => !/answered a range request with the whole file/.test(line)), [], "the two kinds said nothing on the console");
    context.stand.pyodide.toPy = toPy;

    // T648.4: a translation model of the site: its model's parts and its vocabularies under models/translations/, the
    // converter's archive placed (the vocabularies' reader), and Python's translation() of their bytes, into the
    // language it names, with the switches and a cutter of the source's sentences, adopted as the model loaded now
    {
      const asked: { name: string; args: any[] }[] = [];
      const translator = { backend: "int8, SIMD kernels (a stand-in)", seq_len: 256, destroy() {} };
      context.stand.pyodide.pyimport = (name: string) => ({ destroy() {}, translation: { callKwargs: (...args: any[]) => { asked.push({ name, args }); return translator; } } });
      run("llama2_convert = {}");
      const translation = { id: "firefox-test", name: "A translation", bytes: BYTES, options: {},
        translation: { folder: "en-ja-3.0", model: "model.enja.bin", source: "src.spm", target: "trg.spm", from: "en", to: "ja" } };
      fresh((url: string) => new Response(url.endsWith(".spm") ? new Uint8Array(8) : file.slice(), { status: 200 }));
      await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 67, model: translation, search: "" } });
      await sleep(50);
      assert.deepEqual([of("error"), of("status").filter((s: any) => s.load === 67).map((s: any) => s.text), of("ready").filter((r: any) => r.load === 67).map((r: any) => [r.backend, r.gpu, r.seq_len]), run("llama") === translator],
        [[], ["Downloading A translation..."], [["int8, SIMD kernels (a stand-in)", "", 256]], true],
        "a translation model: said as a download, ready with its own backend and no GPU's line, the model loaded now");
      assert.deepEqual(requests.map((r) => r.url).filter((url) => url.includes("translations")).sort(), ["https://site.test/app/models/translations/en-ja-3.0/model.enja.bin.000",
        "https://site.test/app/models/translations/en-ja-3.0/src.spm", "https://site.test/app/models/translations/en-ja-3.0/trg.spm"], "the model's parts and its two vocabularies under the root");
      const [{ name, args }] = asked;
      const options = args.at(-1);
      assert.deepEqual(JSON.parse(JSON.stringify([name, args.length, args[3], options.kernels === run("pythonKernels"), options.disable, options.sentences("Hello. How are you?")])),
        ["engine.translating", 5, "ja", true, ["relaxed"], ["Hello. ", "How are you?"]],  // (the switches of the first load's URL)
        "translation() of the model, the two vocabularies and the target's language, with the kernels, the switches and the source's sentences");
      // one vocabulary for both: asked for once, and handed twice
      asked.length = 0;
      requests.length = 0;
      await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 68,
        model: { ...translation, translation: { ...translation.translation, folder: "ja-en-3.1", source: "vocab.spm", target: "vocab.spm", from: "ja", to: "en" } } } });
      await sleep(50);
      assert.deepEqual([of("error"), requests.filter((r) => r.url.endsWith(".spm")).length, asked[0].args[1] === asked[0].args[2], asked[0].args[3]], [[], 1, true, "en"],
        "a model of one vocabulary asks for it once and hands it as both");
      // T650: an entry that names its shortlist: its parts come beside the model's, unsaid, and Python is handed them
      asked.length = 0;
      requests.length = 0;
      fresh((url: string) => new Response(url.endsWith(".spm") ? new Uint8Array(8) : url.includes("/lex.bin.") ? new Uint8Array(24).fill(7) : file.slice(), { status: 200 }));
      await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 69,
        model: { ...translation, translation: { ...translation.translation, shortlist: { file: "lex.bin", bytes: 24 } } } } });
      await sleep(50);
      const handed = asked[0]?.args.at(-1).shortlist;
      assert.deepEqual([of("error"), requests.filter((r) => r.url.includes("/lex.bin.")).map((r) => r.url), handed !== undefined,
        of("progress").filter((p: any) => p.load === 69).every((p: any) => p.total === BYTES), of("ready").filter((r: any) => r.load === 69).length],
        [[], ["https://site.test/app/models/translations/en-ja-3.0/lex.bin.000"], true, true, 1],
        "a shortlist's parts are fetched beside the model's, its progress unsaid, and handed to translation()");
      // T661's review: ?threads=N asked of a translation model (no engine of forward.ts's) is not said to be NumPy's
      const before = said.length;
      await context.onmessage({ data: { type: "load", root: "https://site.test/app/", load: 70, threads: { fixed: 2 }, model: translation } });
      await sleep(50);
      assert.deepEqual([of("error"), said.slice(before)], [[], ["threads: ?threads=2 was not reached (a translation model runs on one thread): one thread"]],
        "?threads=2 of a translation model says what it is");
      delete context.stand.pyodide.pyimport;
    }

    // a model of the site, once ready, drops what the Cache API holds of its parts at another size (and nothing of
    // the two kinds above, which have no parts)
    const deleted: string[] = [], stale = [{ url: "https://site.test/app/models/cached.000?bytes=8" }, { url: `https://site.test/app/models/cached.000?bytes=${BYTES}` }];
    const store = { match: async () => undefined, put: async () => {}, delete: async () => {}, keys: async () => stale };
    context.caches = { open: async () => ({ ...store, delete: async (request: string | { url: string }) => { deleted.push(typeof request === "string" ? request : request.url); } }), delete: async () => true };
    await load({ load: 67, model: model("cached") });
    await sleep(20);
    delete context.caches;
    assert.deepEqual([of("error"), of("ready").map((r: any) => r.load), deleted], [[], [67], ["https://site.test/app/models/cached.000?bytes=8"]],
      "a model of the site did not drop its parts of another size once it was ready (and those of its own size only)");
  }

  // the same for a model of Hugging Face: convert() adopts what the place of its weights built, and load() asks alone.js
  // with the engine that is the model's (not undefined, not the one before): the GPU that failed loads it again
  {
    let converts = 0, ended2 = 0;
    context.stand.convert = async (_model: any) => {
      converts += 1;
      const made = { n: 100 + converts, backend: "a stand-in's backend", seq_len: HEADER[6], destroy() {} };
      context.stand.made = { llama: made, outside: { engine: { n: 100 + converts, gpu: Promise.resolve("a stand-in"), gpuStatus: "stand-in", threads: 1 } } };
      run("adopted(stand.made)");
      if (converts === 1) run("gpuOnlyNow = stand.direct2");
      return {};
    };
    context.stand.direct2 = { lost: "the GPU could not be opened (a test)", end: async () => { ended2 += 1; } };
    run("convert = stand.convert");
    await load({ load: 7, model: { ...model("remote"), hf: { repo: "someone/remote", revision: "0".repeat(40) } } });
    assert.deepEqual(of("error"), []);
    assert.deepEqual([converts, ended2, run("cpuOnly.has('hf:someone/remote@' + '0'.repeat(40))"), of("ready").map((r: any) => r.load), run("engineNow().n")], [2, 1, true, [7], 102],
      "a model of Hugging Face on the GPU alone whose GPU failed was not loaded again: converted twice, its GPU's worker ended, one ready, the engine of the second");
  }

  // T641.17: a model of Hugging Face whose table of every layer's inputs was not all kept as it came (weights.js's
  // rowsReady() false: the kept file stopped taking its bytes) is loaded again, with the table in the memory from now on
  {
    let converts = 0;
    const apart: unknown[] = [];
    context.stand.convert = async () => {
      converts += 1;
      apart.push(run("tableApart()"));
      const made = { n: 200 + converts, backend: "a stand-in's backend", seq_len: HEADER[6], destroy() {} };
      context.stand.made = { llama: made, outside: { engine: { n: 200 + converts, gpu: Promise.resolve("a stand-in"), gpuStatus: "stand-in", threads: 1 } } };
      run("adopted(stand.made)");
      // (as the place of its weights leaves it: weights.js's rowsWhole, said by the file kept as it came)
      context.stand.whole = converts === 1 ? () => false : undefined;
      run("rowsWhole = stand.whole");
      return {};
    };
    run("convert = stand.convert");
    const warned = said.length;
    await load({ load: 8, model: { ...model("rows"), hf: { repo: "someone/rows", revision: "1".repeat(40) } } });
    assert.deepEqual(of("error"), []);
    assert.deepEqual([converts, apart, of("ready").map((r: any) => r.load), run("engineNow().n")], [2, [true, false], [8], 202],
      "a model of Hugging Face whose table was not all kept was not loaded again with its table in the memory: converted twice, one ready, the engine of the second");
    assert.ok(said.slice(warned).some((line) => /loaded again with the table in the memory/.test(line)), "the console did not say why the model is loaded again");
    run("rowsWhole = undefined");
  }

  // ---- timing.js with stand-ins: the page's path (T184) on the model loaded now. What it tells request.js: the count
  // the search ended on, which the rounds that follow load the model on (T190)
  const generator = () => ({ next: () => ({ done: true }), destroy() {} });
  const engine = { gpuSampled: 0, lostThreads: false, searchLog: [], gpuStatus: "prompts on the CPU (a stand-in)", setThreads: async (count: number) => count };
  context.stand.loaded = { outside: { engine }, llama: { backend: "a stand-in's", bos: 1, seq_len: 256, destroy() {},
    generate: { callKwargs: generator }, stats: { toJs: () => ({ sampled: 8, tokens_per_second: 100 }) },
    tokenizer: { encode: () => ({ toJs: () => [1, 2, 3], destroy() {} }) } } };
  context.stand.forward = { ...context.stand.forward, SEARCH_SECONDS: 20, endSearch: async () => ({ threads: 2, found: 2, ended: true }),
    timePrompts: () => [], timedCell: (runs: unknown[]) => ({ runs: runs.length }) };
  run("forwardModule = stand.forward; adopted(stand.loaded); loadAsked({ threads: { fixed: 0, remembered: 0, hint: 4 } });");
  for (const shared of [true, false]) {
    run("loadAsked({ threads: { fixed: 0, remembered: 0, hint: 4 } })");
    context.stand.pool = { shared };
    run("weightsPool = stand.pool");
    const paths = JSON.parse(JSON.stringify(await run("timedPaths")({ prompt: "Once", counts: [64], sampled: 8 })));
    assert.equal(paths.threads, 2);
    assert.deepEqual(paths.how, shared ? { searched: [] } : { alone: "no shared memory here" });
    assert.deepEqual(JSON.parse(JSON.stringify(run("threadsRequest"))), { fixed: 0, remembered: shared ? 2 : 0, hint: 4 },
      shared ? "the count the page path ended on is not what the rounds after it are asked for" : "a count was remembered where there is no shared memory");
    assert.deepEqual(paths.perCount.map((row: any) => row.threads), shared ? [1, 2, 4] : []);
  }
  run("weightsPool = undefined; adopted({}); initialized = undefined;");
}
console.log("ok: load.js on stand-ins: a load to its ready (of the site, two files, two URLs, a translation model), the next model after the first is let go of, a model whose GPU failed on it alone loaded again; timing.js: the page path's count told");


}
