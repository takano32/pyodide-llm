// worker-sink/alone.ts (T742): GPU-alone streaming checks split from tests/worker/worker-sink-check.ts.
import { assert, execFileSync, vm, fileURLToPath, workersStandIn, python, runWorker, strictly, forward, STOPS_MOST, BEFORE, contextOf, contextRead, contextSet, root, FORM, proxy } from "./shared.ts";

export async function run_alone() {
// The review of T156: a model on the GPU alone. Its GPU's worker opens before a byte comes, and makes the device and a
// buffer for every layer's matrices then (4.1 GB of Llama 3.2 3B). A load let go before its engine was built (cancelled,
// failed, another try of the converter) must stop that worker, and the next load wait for its "ended": on the branch
// before the review nothing stopped it, and it held them for the rest of the visit. A built one whose GPU failed
// (gpuOnlyReady) is let go before its load on the CPU begins, whether forward.js had started its GPU or not (T205).
// worker.js runs in a context of its own here, with a WebGPU adapter as the owner's Android has (8 GB said, 256 MiB bound).
{
  const LLAMA3B = [3072, 8192, 28, 24, 8, 128256, 4096];
  const [dim, hidden, layers, heads, kvHeads, vocab] = LLAMA3B, kvDim = (kvHeads * dim) / heads;
  // its tensors in file order, int8, as llm.external_tensors() places them
  const tensors: Record<string, any> = {};
  let end = 28;
  for (const [name, shape, int8] of ([["token_embedding_table", [vocab, dim], true], ["rms_att_weight", [layers, dim], false],
    ["wq", [layers, dim, dim], true], ["wk", [layers, kvDim, dim], true], ["wv", [layers, kvDim, dim], true],
    ["wo", [layers, dim, dim], true], ["rms_ffn_weight", [layers, dim], false], ["w1", [layers, hidden, dim], true],
    ["w2", [layers, dim, hidden], true], ["w3", [layers, hidden, dim], true], ["rms_final_weight", [dim], false]] as [string, number[], boolean][])) {
    const count = shape.reduce((a, b) => a * b, 1);
    tensors[name] = { kind: int8 ? "int8" : "f32", offset: end, shape, group: int8 ? 32 : 0, scales: int8 ? end + count : 0 };
    end += int8 ? count + count / 8 : count * 4;
  }
  const size = end;
  // the GPU's worker (gpu.js; tests/fakes/worker.ts): what it was told, and "ended" a moment after a stop, as its end()
  // says it. (T377) worker.fail({ message }): the browser says the worker's script did not arrive, or that it threw
  const { Worker, made: workers } = workersStandIn({ answer(data, worker) {
    if (data.type === "stop") setTimeout(() => worker.say({ type: "ended" }), 5);
  } });
  const typesPosted = (worker: any) => worker.posted.map(({ type }: { type: string }) => type);
  const placedForms: any[] = [];
  let placing = tensors;  // (T682: the tensors the stand-in of Python places, a Gemma 4's below)
  const android = { deviceMemory: 8, gpu: { requestAdapter: async () => ({ info: { isFallbackAdapter: false },
    limits: { maxStorageBufferBindingSize: 2 ** 28, maxBufferSize: 2 ** 28, minStorageBufferOffsetAlignment: 256 } }) } };
  const gpuContext = vm.createContext({
    self: { navigator: android, location: { search: "" }, crossOriginIsolated: true }, navigator: android,
    console, performance, URL, TextDecoder, TextEncoder, setTimeout, clearTimeout, WebAssembly, Atomics, SharedArrayBuffer, Worker,
    postMessage() {},
  });
  runWorker(gpuContext);
  let engineGpu: any;
  gpuContext.stand = {
    forward: {
      ...forward,
      weightsMemory: () => ({ memory: new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true }), base: 64 }),
      growMemory() {},
      external: () => ({ engine: { gpu: engineGpu } }),
    },
    // (T571: the form it is asked with is written down: where the tensors are depends on all of it)
    llm: { KV_START: 256, OUTLIER_CHANNELS: 8, external_tensors: (_header: any, _dtype: any, form: any) => { placedForms.push(form); return { toJs: () => placing, destroy() {} }; },
      Llama: { callKwargs: () => ({}) } },
  };
  vm.runInContext(strictly("forwardModule = stand.forward; llm = stand.llm; jsKernels = { relaxed: true }; " +
    "sharedKernels = {}; wideKernels = { plain: {}, shared: {} }; roundBegan([]);"), gpuContext);
  // (T641.8: asked for by init(), which this check does not run: asked here as init() asks)
  await vm.runInContext(strictly("adapterAsked = askAdapter()"), gpuContext);
  const opened = () => {
    const into = vm.runInContext(strictly("checkpointSink()"), gpuContext);
    into.sink.open(size, proxy(LLAMA3B), "int8", proxy(FORM));
    assert.ok(into.weights.direct, "Llama 3.2 3B on a device that says 8 GB did not go on the GPU alone");
    // T571: where its tensors are is asked of the whole form (FORM's every key, as the options carry it: a Qwen3.5's linear
    // too). Before, four keys of it went, and Python refused a Qwen3.5 on the GPU alone: "it has linear that keep a state,
    // and the form says none" (models.yml run 40051864570)
    const asked = placedForms.at(-1);
    const keys = new Set(Object.keys(asked?.toJs?.() ?? asked ?? {}));
    assert.deepEqual(Object.keys(FORM).filter((key) => !keys.has(key)), [], "the form where the tensors of a model on the GPU alone are asked: every key of FORM");
    const worker = workers.at(-1)!;
    assert.deepEqual(typesPosted(worker), ["open"]);
    return { into, worker };
  };
  // (1) let go before its engine was built: the worker is stopped, and the next load waits for its "ended"
  {
    const { into, worker } = opened();
    into.release();
    assert.deepEqual(typesPosted(worker), ["open", "stop"], "a model on the GPU alone let go before it was built kept its GPU's worker");
    assert.ok(!worker.terminated);
    await vm.runInContext(strictly("loadBegan({ id: 'the next load' })"), gpuContext);  // (T378.3: what load() says first)
    assert.ok(worker.terminated, "the next load did not wait for the GPU's worker to end");
  }
  // (2) another try of the converter (sink.open() again) lets go of the first one's worker
  {
    const { into, worker } = opened();
    into.sink.open(size, proxy(LLAMA3B), "int8", proxy(FORM));
    assert.deepEqual(typesPosted(worker), ["open", "stop"], "a second sink.open() kept the first GPU's worker");
    into.release();
    await vm.runInContext(strictly("gpuOnlyEnding"), gpuContext);
  }
  // T681: the converter's stop tokens come with the form (convert/stream.py's said): more than the GPU's sampling holds
  // keep the model off the GPU alone before a byte goes there, and the entry's own stop tokens win over them, as they do
  // where the engine is made
  {
    const many = { ...FORM, stop_tokens: Array.from({ length: STOPS_MOST + 1 }, (_, i) => i) };
    const into = vm.runInContext(strictly("checkpointSink()"), gpuContext);
    into.sink.open(size, proxy(LLAMA3B), "int8", proxy(many));
    assert.ok(!into.weights.direct, "T681: a model of more stop tokens than the GPU's sampling holds went on the GPU alone");
    into.release();
    gpuContext.own = { options: { stop_tokens: [1, 2] } };
    const own = vm.runInContext(strictly("checkpointSink(undefined, own)"), gpuContext);
    own.sink.open(size, proxy(LLAMA3B), "int8", proxy(many));
    assert.ok(own.weights.direct, "T681: the entry's own stop tokens did not win over the converter's");
    own.release();
    await vm.runInContext(strictly("loadBegan({ id: 'the next load' })"), gpuContext);
    await vm.runInContext(strictly("gpuOnlyEnding"), gpuContext);
  }
  // T682: a Gemma 4 on a device that says 8 GB, with no test asking for the GPU alone (the owner's choice, 2026-11-26: no
  // line of its own keeps a table of every layer's inputs off it). The place is weightsPlace()'s as for any model, of the
  // bytes the memory holds: where the table stays where the model is kept (the file kept as it comes on the first visit,
  // the kept one attached on the next), the memory holds the rest alone, and the E2B's 2.5 GB with the GPU's 2.6 GB fit
  // twice (both, as before); the E4B's do not, and it goes on the GPU alone, the engine reading the table's rows from that
  // file (direct.rows). Where nothing keeps it (no file: a visit with no origin private file system, T525), the table is
  // in the memory with the rest: the E2B does not fit twice then and goes on the GPU alone too, the engine reading the
  // table's rows in the memory (no direct.rows), which holds the table and the rest, less than the CPU's whole model.
  // (The tensors are Python's for the forms of google/gemma-4-E2B-it's and E4B-it's config.json, int8, a context of 4096)
  {
    const E2B = [1536, 6144, 35, 8, 1, 262144, 4096], E4B = [2560, 10240, 42, 8, 2, 262144, 4096];
    const formOf = (wide: number[], shared: number[], from: number[], double: number[] | null) => ({ ...FORM, arch: "gemma4", head_dim: 256, wide: { layers: wide, head_dim: 512 },
      kv_shared: { layers: shared, from: shared.map((l: number) => (wide.includes(l) ? from[1] : from[0])) }, double, per_layer: 256 });
    const e2bShared = Array.from({ length: 20 }, (_, i) => 15 + i), e4bShared = Array.from({ length: 18 }, (_, i) => 24 + i);
    const models: Record<string, any> = {
      E2B: { header: E2B, form: formOf([4, 9, 14, 19, 24, 29, 34], e2bShared, [13, 14], e2bShared) },
      E4B: { header: E4B, form: formOf([5, 11, 17, 23, 29, 35, 41], e4bShared, [22, 23], null) },
    };
    for (const model of Object.values(models)) {
      model.placed = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c",
        "import json, sys; sys.path.insert(0, sys.argv[1]); import llm; " +
        "print(json.dumps(llm.external_tensors(json.loads(sys.argv[2]), 'int8', json.loads(sys.argv[3]))))", python(), JSON.stringify(model.header), JSON.stringify(model.form)],
      { cwd: fileURLToPath(root) }).toString());
      // (past the last tensor's start, a vector of floats: its length is not asked of here)
      model.size = Math.max(...(Object.values(model.placed) as any[]).flatMap((t) => [t.offset, t.scales || 0])) + 2 ** 20;
      model.hole = forward.tableHole(model.placed);
      model.without = (stretches: [number, number][]) => model.size - stretches.reduce((sum: number, [a, b]: [number, number]) => sum + b - a, 0);
      model.holes = forward.gpuHoles(model.placed);
      // (T682's review: what a token reads of it, the CPU's side of aloneVerdict(): all but the table, of which it reads a row)
      model.reads = model.size - (model.hole[1] - model.hole[0]);
    }
    const keeperOf = () => {
      const keep = { dtype: "int8", held: null as any, closed: 0, holding(stretch: any) { keep.held = stretch; }, write() {}, read: (into: Uint8Array) => into.length,
        whole: () => true, close() { keep.closed++; } };
      return keep;
    };
    const ask = (code: string) => vm.runInContext(strictly(code), gpuContext);
    const opened = async (name: string, keep: any) => {
      const { header, form, size, placed } = models[name];
      placing = placed;
      await ask(`loadBegan({ id: "${name}" })`);
      gpuContext.keep = keep;
      const into = ask("checkpointSink(keep)");
      into.sink.open(size, proxy(header), "int8", proxy(form));
      return into.weights;
    };
    // the engine built on a model on the GPU alone: what reads its table's rows (undefined: the memory, where they are)
    const built = async (weights: any) => {
      weights.llama({}, {});
      const { rows } = weights.direct;
      await weights.direct.end();
      await ask("rowsLetGo")();
      return rows;
    };
    // the E2B, its table in the file kept as it comes: held twice, as before
    {
      const keep = keeperOf(), weights = await opened("E2B", keep);
      assert.deepEqual(weights.hole, models.E2B.hole, "the E2B's table stays in the file kept as it comes");
      assert.ok(!weights.direct, "the E2B went on the GPU alone where both copies fit, its table in the kept file");
      weights.destroy();
    }
    // the E4B on the first visit: on the GPU alone, its table in the file kept as it comes
    {
      const keep = keeperOf(), weights = await opened("E4B", keep);
      assert.ok(weights.direct, "a Gemma 4 E4B on a device that says 8 GB did not go on the GPU alone");
      assert.deepEqual([weights.hole, keep.held], [models.E4B.hole, models.E4B.hole], "the E4B's table stays in the file kept as it comes");
      assert.equal(weights.direct.stored, models.E4B.without([...models.E4B.holes, models.E4B.hole]), "the memory holds neither the GPU's matrices nor the table");
      assert.equal(weights.direct.size, models.E4B.reads, "the CPU's token is reckoned to read all of the checkpoint but the table");
      assert.equal(typeof await built(weights), "function", "the engine reads the table's rows from the file kept as it came");
      assert.equal(keep.closed, 1, "the file let go of with the model");
    }
    // the next visit: the kept E4B, its file attached before the engine is built
    {
      await ask('loadBegan({ id: "E4B" })');
      placing = models.E4B.placed;
      gpuContext.form = { ...models.E4B.form, dtype: "int8" };
      const weights = ask("weightsBuffer")(models.E4B.size, E4B, gpuContext.form, undefined, true);
      assert.ok(weights.direct, "a kept Gemma 4 E4B did not go on the GPU alone");
      assert.deepEqual(weights.hole, models.E4B.hole, "a kept E4B on the GPU alone reads its table from the kept file");
      assert.equal(weights.direct.stored, models.E4B.without([...models.E4B.holes, models.E4B.hole]));
      const reader = keeperOf();
      weights.attach(reader);
      assert.equal(typeof await built(weights), "function");
      assert.equal(reader.closed, 1, "the kept file let go of with the model");
    }
    // nothing keeps them: the table in the memory, and both on the GPU alone
    for (const name of ["E2B", "E4B"]) {
      // (T682's review: the console says the numbers the place was weighed by, once, as where the CPU takes the model)
      const was = gpuContext.console, infos: string[] = [];
      gpuContext.console = { ...console, info: (line: string) => infos.push(line) };
      const weights = await opened(name, undefined);
      gpuContext.console = was;
      assert.deepEqual(infos.filter((line) => line.startsWith("gpu: both copies would not fit")).map((line) => line.replace(/\d+ MB/g, "N MB")),
        ["gpu: both copies would not fit: the CPU's N MB and the GPU's N MB, in N MB of a device that says 8 GB: on the GPU alone"], `the console of the ${name} on the GPU alone`);
      assert.ok(weights.direct, `a Gemma 4 ${name} whose table nothing keeps did not go on the GPU alone`);
      assert.equal(weights.hole, null);
      assert.equal(weights.direct.stored, models[name].without(models[name].holes), "where nothing keeps it, the memory holds the table with the rest");
      assert.equal(weights.direct.size, models[name].reads, "and the CPU's token is reckoned to read none of the table but a row, there too");
      assert.equal(await built(weights), undefined, "the engine reads the table's rows in the memory");
    }
    // (a device that says 4 GB keeps them off the GPU alone, as before: the GPU's copy alone is past half of it)
    android.deviceMemory = 4;
    for (const name of ["E2B", "E4B"]) {
      const weights = await opened(name, undefined);
      assert.ok(!weights.direct, `a Gemma 4 ${name} went on the GPU alone on a device that says 4 GB`);
      weights.destroy();
    }
    android.deviceMemory = 8;
    placing = tensors;
    await ask("loadBegan({ id: 'the next load' })");
    await ask("gpuOnlyEnding");
    console.log("ok: T682, a Gemma 4 on a device that says 8 GB: the E4B on the GPU alone, its table read from the file it is kept in as it comes or was kept in; " +
      "the E2B held twice where its table is kept so, on the GPU alone where nothing keeps it; both, their tables in the memory then; neither on one that says 4 GB");
  }
  // (3) built, its GPU ready: kept (destroy() lets nothing go); then its GPU fails: let go before the load on the CPU
  for (const lost of [null, "the GPU was lost (a test)"]) {
    const { into, worker } = opened();
    engineGpu = Promise.resolve("prompts and answers on WebGPU");
    gpuContext.made = into.weights.llama({}, {});
    into.release();
    assert.deepEqual(typesPosted(worker), ["open"], "a built model on the GPU alone lost its GPU's worker");
    gpuContext.lost = lost;
    vm.runInContext(strictly("gpuOnlyNow.lost = lost"), gpuContext);
    const ready = await vm.runInContext(strictly("gpuOnlyReady({ id: 'probe' }, undefined, made.outside.engine)"), gpuContext);
    assert.equal(ready, !lost);
    assert.equal(vm.runInContext(strictly("cpuOnly.has('probe')"), gpuContext), Boolean(lost));
    assert.deepEqual(typesPosted(worker), lost ? ["open", "stop"] : ["open"]);
    assert.equal(worker.terminated, Boolean(lost), "the load on the CPU began before the GPU's worker ended");
  }
  // (4) the second review of T156: the verdict that the CPU is faster goes to the page with its load's id (the page
  // reads no word of a load another choice cancelled: without it a late verdict was kept for the model chosen since),
  // and a verdict the page kept for this device and /benchmark/'s reading keeps the model off the GPU alone, and says so
  {
    const { into } = opened();
    engineGpu = Promise.resolve("prompts and answers on the CPU");
    gpuContext.made = into.weights.llama({}, {});
    into.release();
    const said: any[] = [], told: string[] = [];
    gpuContext.postMessage = (data: any) => said.push(JSON.parse(JSON.stringify(data)));
    gpuContext.console = { ...console, info: (line: string) => told.push(line) };
    gpuContext.verdict = { key: "arm|valhall||Mali-G615|a browser|0", cpu: { GBps: 28.7, threads: 4, promptGMACs: 40 } };
    vm.runInContext(strictly("gpuOnlyNow.lost = 'the CPU as /benchmark/ measured it'; gpuOnlyNow.verdict = verdict"), gpuContext);
    assert.equal(await vm.runInContext(strictly("gpuOnlyReady({ id: 'kept' }, 7, made.outside.engine)"), gpuContext), false);
    assert.deepEqual(said.filter((data) => data.type === "gpu-alone"), [{ type: "gpu-alone", load: 7, alone: gpuContext.verdict }],
      "the verdict went to the page without its load's id");
    const placed = (cpu: any) => {
      gpuContext.cpu = cpu;
      vm.runInContext(strictly("gpuAdapter.keys = { plain: verdict.key, ternary: \"\", blocks: \"\" }; gpuRequest = { remembered: { alone: verdict }, cpu }"), gpuContext);
      const sunk = vm.runInContext(strictly("checkpointSink()"), gpuContext);
      sunk.sink.open(size, proxy(LLAMA3B), "int8", proxy(FORM));
      const direct = Boolean(sunk.weights.direct);
      sunk.release();
      return direct;
    };
    assert.equal(placed({ GBps: 28.7, threads: 4, promptGMACs: 40 }), false, "a verdict the page kept left the model on the GPU alone");
    assert.ok(told.some((line) => /as the page kept it/.test(line)), "the console did not say the verdict it kept");
    assert.equal(placed({ GBps: 30.1, threads: 4, promptGMACs: 40 }), true, "/benchmark/'s CPU measured again did not weigh the two again");
    await vm.runInContext(strictly("gpuOnlyEnding"), gpuContext);
    gpuContext.console = console;
  }
  // (5) T378.3: what alone.js holds of a model on the GPU alone is its own; the others say what happened and ask.
  // The GPU is lost under the model (forward.js says so to the place's onLost): gpuOnlyLost() says why, to worker.js;
  // the next load begins with no model on the GPU alone (the reason does not outlive the model); a model said to be on
  // the CPU from now on (worker.js, where a run failed under it) goes there by its key, and another model does not
  {
    const ask = (code: string) => vm.runInContext(strictly(code), gpuContext);
    await ask("loadBegan({ id: 'llama-3b' })");
    const { into, worker } = opened();
    assert.deepEqual([ask("gpuOnlyLost()"), ask("memoryShared()"), ask("weightsBytes()")], [null, true, 65536], "a model on the GPU alone, its GPU going on");
    into.weights.direct.onLost("the GPU's device was lost (a test)");
    assert.equal(ask("gpuOnlyLost()"), "the GPU's device was lost (a test)");
    into.release();
    await ask("loadBegan({ id: 'llama-3b' })");
    assert.ok(worker.terminated);
    assert.deepEqual([ask("gpuOnlyLost()"), ask("weightsRoom()"), ask("weightsDrained()")], [undefined, undefined, undefined], "a new load began with the last one's model on the GPU alone");
    const direct = () => {
      const sunk = ask("checkpointSink()");
      sunk.sink.open(size, proxy(LLAMA3B), "int8", proxy(FORM));
      const alone = Boolean(sunk.weights.direct);
      sunk.release();
      return alone;
    };
    ask("gpuRequest = undefined");  // (no verdict kept, as (4) left one)
    assert.equal(direct(), true);
    await ask("loadBegan({ id: 'llama-3b' })");
    ask("onCpuFromNow({ id: 'llama-3b' })");
    assert.equal(direct(), false, "a model whose GPU failed under it went on the GPU alone again");
    await ask("loadBegan({ id: 'llama-3b' })");
    assert.equal(direct(), false, "and again at its next load: for the rest of the visit");
    await ask("loadBegan({ hf: { repo: 'someone/llama-3b', revision: 'abc' }, id: 'llama-3b' })");
    assert.equal(direct(), true, "a Hugging Face model is another model than the site's of the same id");
    ask("onCpuFromNow({ hf: { repo: 'someone/llama-3b', revision: 'abc' } })");
    assert.equal(direct(), false);
    await ask("loadBegan({ name: 'A file of mine' })");
    assert.equal(direct(), true, "a model with a name alone (a file of the visitor's)");
    // T375.5: by the model's facts, which the worker hands on as the whole form: the same header with layers that keep
    // a state (an LFM2's, whose architecture's line is a Llama's but for them) stays in this memory
    const formed = (form: any) => {
      const sunk = ask("checkpointSink()");
      sunk.sink.open(size, proxy(LLAMA3B), "int8", proxy({ ...FORM, ...form }));
      const alone = Boolean(sunk.weights.direct);
      sunk.release();
      return alone;
    };
    await ask("loadBegan({ name: 'A file with a form' })");
    assert.deepEqual([formed({}), formed({ arch: "lfm2", convolution: { layers: "cca".repeat(9) + "a", taps: 3 } }), formed({ arch: "lfm2", convolution: { layers: "a".repeat(28), taps: 3 } })],
      [true, false, true], "an LFM2 with convolution layers went on the GPU alone (the worker hands gpuOnlyUnfit() the form with its layers)");
    await ask("loadBegan({ id: 'the next load' })");
  }
  // (6) T377: the GPU's worker says "error" while the weights are written, before there is an engine to hear it (its
  // script did not arrive, or it threw). It takes nothing and counts nothing from then on, and nothing more is posted
  // to it. T491 (the owner, 2026-11-26): the loops that write throw why at their next wait for it (they waited 60 s, and
  // the load then failed with "the GPU took no weights for 60 s"; from T377, the load ran to its end and was loaded
  // again on the CPU after it): the load gives up there, gpuOnlyGaveUp() says why and puts the model on the CPU, and its
  // worker is let go of. An error past the last wait (all of it drained, the engine not built yet) is handed to the
  // engine once it is built: it says why in its own words (the place's onLost), and gpuOnlyReady() has the model loaded
  // again on the CPU, as before. forward.js's engine is a stand-in here that listens as the real one does (gpuside.js:
  // worker.onerror, from start() on)
  {
    const ask = (code: string) => vm.runInContext(strictly(code), gpuContext);
    const soon = (promise: Promise<unknown>) => {
      let timer: any;
      return Promise.race([Promise.resolve(promise).then(() => "ended", (error) => `threw: ${error.message}`),
        new Promise((resolve) => { timer = setTimeout(() => resolve("still waiting"), 3000); })]).finally(() => clearTimeout(timer));
    };
    const listening = { ...gpuContext.stand.forward, external: ({ gpu, direct }: any) => {
      const worker = gpu();
      worker.onerror = (event: any) => direct.onLost(`the GPU's worker did not start (${event.message})`);
      return { engine: { gpu: engineGpu } };
    } };
    gpuContext.listening = listening;
    const inWq = new Uint8Array(1000), notStarted = "the GPU's worker did not start (no such script)";
    const line = "gpu: the GPU's worker did not start (no such script): the model was on the GPU alone, and is loaded again on the CPU";
    for (const [title, failsAt] of [["before a byte", 0], ["between two stretches", 1], ["while the weights wait for it", 2]]) {
      ask("gpuRequest = undefined; forwardModule = listening");
      await ask(`loadBegan({ id: 'unstarted ${failsAt}' })`);
      const { into, worker } = opened();
      const said: string[] = [];
      gpuContext.console = { ...console, warn: (text: string) => said.push(text) };
      if (failsAt === 0) worker.fail({ message: "no such script" });
      into.weights.write(tensors.wq.offset, inWq);
      if (failsAt === 1) worker.fail({ message: "no such script" });
      into.weights.write(tensors.wq.offset + 1000, inWq);
      // (the room is asked after every stretch, and all of it before the engine is built: sources.js, load.js)
      const waiting = ask("weightsDrained()");
      if (failsAt === 2) setTimeout(() => worker.fail({ message: "no such script" }), 20);
      assert.equal(await soon(waiting), `threw: ${notStarted}`, `a GPU's worker that failed ${title}: the weights went on waiting for it, or did not throw why`);
      assert.equal(await soon(ask("weightsRoom()")), `threw: ${notStarted}`);
      assert.deepEqual(typesPosted(worker), ["open", ...Array(Math.min(failsAt as number, 2)).fill("weights")], `a GPU's worker that failed ${title} was posted what it will not take`);
      // (the load ends: its weights let go of, as every loader's finally does; then load() asks why)
      into.release();
      assert.equal(ask(`gpuOnlyGaveUp({ id: 'unstarted ${failsAt}' })`), true, `a GPU's worker that failed ${title}: the load was not given up for the CPU`);
      assert.deepEqual([ask(`cpuOnly.has('unstarted ${failsAt}')`), ask("gpuOnlyGone()"), said], [true, false, [line]],
        `a GPU's worker that failed ${title}: not on the CPU from now on, or not said once`);
      await ask("gpuOnlyEnding");
      assert.ok(worker.terminated, `a GPU's worker that failed ${title} was not let go of before the load on the CPU`);
      gpuContext.console = console;
    }
    // a worker that goes on: waited for until it takes them, and a failure of the load besides is the load's own
    {
      ask("gpuRequest = undefined; forwardModule = listening");
      await ask("loadBegan({ id: 'going on' })");
      const { into, worker } = opened();
      into.weights.write(tensors.wq.offset, inWq);
      const waiting = ask("weightsDrained()");
      assert.equal(await Promise.race([waiting.then(() => "ended"), new Promise((resolve) => setTimeout(() => resolve("still waiting"), 300))]), "still waiting",
        "the weights did not wait for a GPU's worker that goes on and has not taken them yet");
      // (the worker takes them, as gpu.js's take() counts: the wait ends)
      const flow = new BigInt64Array(worker.posted.find(({ type }: { type: string }) => type === "open").flow);
      Atomics.add(flow, 0, 1000n);
      Atomics.notify(flow, 0);
      assert.equal(await soon(waiting), "ended");
      into.release();
      assert.deepEqual([ask("gpuOnlyGaveUp({ id: 'going on' })"), ask("cpuOnly.has('going on')")], [false, false], "a load that failed for another reason was given up for the CPU");
      await ask("gpuOnlyEnding");
    }
    // past the last wait, before the engine is built: the engine is handed the error, and the model is loaded again on
    // the CPU once built (gpuOnlyReady(), as from T377)
    {
      ask("gpuRequest = undefined; forwardModule = listening");
      await ask("loadBegan({ id: 'drained' })");
      const { into, worker } = opened();
      const said: string[] = [];
      gpuContext.console = { ...console, warn: (text: string) => said.push(text) };
      await ask("weightsDrained()");
      worker.fail({ message: "no such script" });
      engineGpu = Promise.resolve("prompts on the CPU (a stand-in)");
      gpuContext.made = into.weights.llama({}, {});
      into.release();
      assert.deepEqual([ask("gpuOnlyLost()"), ask("gpuOnlyGone()"), ask("gpuOnlyGaveUp({ id: 'drained' })")], [notStarted, false, false],
        "a GPU's worker that failed once all was drained: the engine was not handed its error, or a built model was given up as a load");
      assert.equal(await ask("gpuOnlyReady({ id: 'drained' }, 9, made.outside.engine)"), false);
      assert.deepEqual([ask("cpuOnly.has('drained')"), worker.terminated, said], [true, true, [line]]);
      gpuContext.console = console;
    }
    // T491: a kept model read under a GPU's worker that fails (its read failed and was taken for a kept file that could
    // not be read, and the model was converted again): what loadConverted() fails with is the GPU's, not a miss, and it
    // reads no more of the kept parts
    {
      ask("gpuRequest = undefined; forwardModule = listening");
      await ask("loadBegan({ id: 'read, kept' })");
      const PART = 28, head = new Uint8Array(PART);
      head.set(new Uint8Array(new Int32Array(LLAMA3B).buffer));
      let read = 0;
      gpuContext.stand.kept = { BEFORE, contextOf, contextRead, contextSet, openKept: async () => ({ manifest: { bytes: size, options: { ...FORM, dtype: "int8" } }, where: "opfs",
        async *parts() {
          for (let at = 0; at < size; at += PART) {
            read += 1;
            if (read === 2) workers.at(-1)!.fail({ message: "no such script" });
            yield at === 0 ? head : new Uint8Array(Math.min(PART, size - at));
          }
        } }) };
      ask("keptModule = stand.kept");
      const said: string[] = [];
      gpuContext.console = { ...console, warn: (text: string) => said.push(text) };
      const model = { id: "read, kept", hf: { repo: "someone/kept", revision: "abc" } };
      const failed = await ask("loadConverted")(model, new AbortController().signal, 1).then(
        (answer: any) => `answered ${JSON.stringify(answer)}`, (error: any) => `threw: ${error.message}`);
      assert.equal(failed, `threw: ${notStarted}`, "T491: a kept model's read that the GPU's worker failed was taken for a kept file that could not be read");
      assert.equal(read, 2, "the kept parts were read on past the GPU's worker that failed");
      assert.equal(ask("gpuOnlyGaveUp")(model), true);
      await ask("gpuOnlyEnding");
      gpuContext.console = console;
    }
    // T491: load() itself, its loader a stand-in that places the weights as checkpointLoaded() does: a GPU's worker that
    // fails gives the first load up at its next wait, and the model is loaded once more, on the CPU, and is ready; so
    // does one that takes nothing for 60 s (the owner, 2026-11-26: it failed the load), on this check's clock (forward.js
    // waits a second at a time, each at once here); a load that fails for another reason fails as it did, and a
    // cancelled one stays cancelled
    {
      const loads: string[] = [], said: string[] = [], posted: string[] = [];
      const silent = async (waiting: () => Promise<unknown>) => {
        const real = { waitAsync: Atomics.waitAsync, now: performance.now };
        let clock = 0;
        performance.now = () => clock;
        Atomics.waitAsync = ((array: any, index: any, value: any, ms: any) => ({ async: true, value: new Promise<"timed-out">((resolve) => setImmediate(() => { clock += ms; resolve("timed-out"); })) })) as any;
        try {
          return await waiting();
        } finally {
          [Atomics.waitAsync, performance.now] = [real.waitAsync, real.now];
        }
      };
      gpuContext.loaderStandIn = async (_model: any, _kind: any, signal: AbortSignal) => {
        const into = ask("checkpointSink()");
        into.sink.open(size, proxy(LLAMA3B), "int8", proxy(FORM));
        loads.push(into.weights.direct ? "the GPU alone" : "the CPU");
        try {
          if (into.weights.direct) into.weights.write(tensors.wq.offset, inWq);  // (a memory of a page here: nothing is written on the CPU)
          if (into.weights.direct && (gpuContext.failing === "gpu" || gpuContext.failing === "cancel")) workers.at(-1)!.fail({ message: "no such script" });
          if (gpuContext.failing === "cancel") gpuContext.cancel();
          await ask("weightsRoom()");
          if (into.weights.direct && gpuContext.failing === "silent") await silent(() => ask("weightsDrained()"));
          if (gpuContext.failing === "other") throw new Error("a part was refused");
          signal.throwIfAborted();
          return {};
        } finally {
          into.release();
        }
      };
      ask("gpuRequest = undefined; forwardModule = listening; checkpointLoaded = loaderStandIn; letGo = async () => {}; " +
        "startThreads = async () => 1; pyodide = { version: 'a stand-in' }; llama = { backend: 'a stand-in', seq_len: 1 }");
      gpuContext.console = { ...console, warn: (text: string) => said.push(text) };
      gpuContext.postMessage = (data: any) => posted.push(data.type);
      const loaded = (id: string, failing: string) => {
        const cancelled = new AbortController();
        Object.assign(gpuContext, { failing, cancel: () => cancelled.abort(new Error("cancelled")) });
        loads.length = said.length = posted.length = 0;
        return ask("load")({ id }, cancelled.signal, 3).then(() => "ready", (error: any) => `threw: ${error.message}`);
      };
      assert.equal(await loaded("loaded, gpu", "gpu"), "ready");
      assert.deepEqual([loads, said, posted.filter((type) => type === "ready").length], [["the GPU alone", "the CPU"], [line], 1],
        "T491: a load whose GPU's worker failed was not given up and loaded once more on the CPU");
      await ask("gpuOnlyEnding");
      assert.equal(await loaded("loaded, silent", "silent"), "ready");
      assert.deepEqual([loads, said, posted.filter((type) => type === "ready").length],
        [["the GPU alone", "the CPU"], ["gpu: the GPU said nothing for 60 s: the model was on the GPU alone, and is loaded again on the CPU"], 1],
        "T491: a load whose GPU's worker took nothing for 60 s was not loaded once more on the CPU");
      await ask("gpuOnlyEnding");
      assert.equal(await loaded("loaded, other", "other"), "threw: a part was refused");
      assert.deepEqual([loads, said, ask("cpuOnly.has('loaded, other')")], [["the GPU alone"], [], false], "a load that failed for another reason was loaded again on the CPU");
      await ask("gpuOnlyEnding");
      assert.match(await loaded("loaded, cancelled", "cancel"), /^threw: /, "a cancelled load was ready");
      assert.deepEqual([loads, said, ask("cpuOnly.has('loaded, cancelled')")], [["the GPU alone"], [], false], "a cancelled load whose GPU's worker failed was given up for the CPU");
      await ask("gpuOnlyEnding");
      gpuContext.console = console;
      gpuContext.postMessage = () => {};
    }
    // an error after the engine is built is the engine's alone to hear: said once
    {
      await ask("loadBegan({ id: 'late' })");
      const { into, worker } = opened();
      const { direct } = into.weights;
      gpuContext.made = into.weights.llama({}, {});
      into.release();
      const lost: any[] = [];
      direct.onLost = (why: any) => lost.push(why);
      worker.fail({ message: "it threw" });
      assert.deepEqual(lost, ["the GPU's worker did not start (it threw)"], "an error of the GPU's worker under a built engine was not said once");
      await direct.end();
    }
    ask("forwardModule = stand.forward");
    await ask("loadBegan({ id: 'the next load' })");
  }
  console.log("ok: a model on the GPU alone lets go of its GPU's worker where its load ends without it (T156's review); what alone.js holds of it is told and asked (T378.3); " +
    "a GPU's worker that fails before the engine is built is waited for no longer (T377), the load gives up at once and the model goes on the CPU (T491)");
}

}
