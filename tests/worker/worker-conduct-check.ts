// tests/worker/worker-conduct-check.ts (T374.2.1)
// The worker's side of a conversion's conduct (src/runtime/worker/conduct.js, and convert() of src/runtime/worker/convert.js
// around it), alone: the conduct is a stand-in that plays a list of requests (a JavaScript generator behind the face
// Pyodide gives a Python one: next(answer) and return(), each request a proxy to be destroyed), the network is
// tests/worker/worker-harness.ts's, a folder of the visitor's disk is stand-in Files that write down what is read of them
// (T374.2.2), and there is no Pyodide. What is seen of both answerers (huggingface.co's and a folder's): every kind of request answered with what it asks
// for, a file that is not there answered with undefined (never null), the 404 of the file a conduct ends on thrown in
// its own words, a stream's parts fed to the conversion itself, every other failure and a cancelled load ending the
// loop with the generator closed and nothing left open, every proxy destroyed once, and (T403) the file opened to keep the conversion in let go whatever ended it.
//
//   node tests/worker/worker-conduct-check.ts
//
// What this does not see: the real conduct (tests/worker/worker-fetches-check.ts runs it in Pyodide with this loop, on a
// made-up hub; tests/unit/test_conduct.py alone), a real line, and a browser's own file system (tests/browser/e2e.ts).
import assert from "node:assert/strict";
import { REVISION, OTHER, ok, world, hf, url, notFound, equalBytes } from "./worker-conduct-shared.ts";
import { runMore } from "./worker-conduct-more.ts";


// ---- every kind of request is answered with what it asks for, and the end is the conversion
{
  const w = world();
  const { MiB, bytesOf, body, requests, messages, fresh } = w;
  const SIZE = 30 * MiB, BASE = 1000, SECOND = 5 * MiB + 3;
  const files = {
    [url("owner/model", REVISION, "config.json")]: () => new Response("{\"a\":\"config\"}"),
    [url("vocabulary/owner", OTHER, "tokenizer.model")]: () => new Response(bytesOf(7, 77)),
    [url("owner/model", REVISION, "model.safetensors")]: (init: any) => {
      if (init.method === "HEAD") return new Response(null, { headers: { "Content-Length": String(SIZE) } });
      const [, from, to] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!;
      const end = Math.min(SIZE, Number(to) + 1);
      // (the first range of all does not show its size: the conduct then asks for it)
      return new Response(body(Number(from), end, { delay: Number(from) >= BASE ? 300 : 0 }), { status: 206, headers: Number(to) === 99 ? {} : { "Content-Range": `bytes ${from}-${end - 1}/${SIZE}` } });
    },
    [url("owner/model", REVISION, "second.safetensors")]: (init: any) => {
      const [, from, to] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!;
      // (a MiB every 300 ms of the worker's clock: the page is told as a stream comes, four times a second at most)
      return new Response(body(Number(from), Number(to) + 1, { delay: 300 }), { status: 206, headers: { "Content-Range": `bytes ${from}-${to}/${SECOND}` } });
    },
  };
  fresh((address: string, init: any) => files[address]?.(init) ?? notFound());
  const got: Record<string, any> = {}, fed: [string, number, Uint8Array][] = [];
  const failed = await w.convert(hf({ config: undefined, vocabulary: { repo: "vocabulary/owner", revision: OTHER, tokenizer: "tokenizer.model" } }), function* (make: any): Generator<any, void, any> {
    got.config = yield ["text", "weights", "config.json"];
    got.optional = yield ["text", "vocabulary", "tokenizer_config.json"];
    got.tokenizer = yield ["bytes", "vocabulary", "tokenizer.model"];
    got.noBytes = yield ["bytes", "weights", "tokenizer.json"];
    got.unsaid = yield ["range", "weights", "model.safetensors", 0, 100];
    got.size = yield ["size", "weights", "model.safetensors"];
    got.said = yield ["range", "weights", "model.safetensors", 10, 20];
    got.noRange = yield ["range", "weights", "model.safetensors.index.json", 0, 100];
    w.opened(make);
    for (const [name, begin, end, before] of [["model.safetensors", BASE, SIZE, 0], ["second.safetensors", 3, SECOND, SIZE - BASE]] as [string, number, number, number][]) {
      let at = begin;
      got[`after ${name}`] = yield ["stream", "weights", name, begin, end, before, SIZE - BASE + SECOND - 3, w.feeding((part: Uint8Array) => {
        fed.push([name, at, part.slice()]);
        at += part.length;
        return (before + at - begin) / (SIZE - BASE + SECOND - 3);
      })];
      got[name] = at;
    }
    got.empty = yield ["stream", "weights", "second.safetensors", 7, 7, 0, 0, w.feeding(() => assert.fail("a stream of nothing was fed"))];
    got.conversion = w.conversion();
    yield ["done", got.conversion];
    assert.fail("the conduct was asked on after its end");
  });
  assert.equal(failed, undefined, `the conversion failed: ${failed?.error?.stack}`);
  assert.equal(got.config, "{\"a\":\"config\"}", "a text is the file's text");
  assert.equal(got.optional, undefined, "a text that is not there is undefined (None in Python; null is not)");
  equalBytes(got.tokenizer, bytesOf(7, 77), "bytes are the file's bytes, of the vocabulary's repository where the request says so");
  assert.ok(ArrayBuffer.isView(got.tokenizer) && (got.tokenizer as Uint8Array).BYTES_PER_ELEMENT === 1 && got.tokenizer.constructor.name === "Uint8Array", "bytes are a Uint8Array (a buffer for Python)");
  assert.equal(got.noBytes, undefined, "bytes that are not there are undefined");
  assert.equal(got.unsaid.length, 2);
  equalBytes(got.unsaid[0], bytesOf(0, 100), "a range is the bytes asked for");
  assert.equal(got.unsaid[1], undefined, "a size the answer did not show is undefined, not NaN");
  assert.equal(got.size, SIZE, "the size is the file's");
  equalBytes(got.said[0], bytesOf(10, 20), "a range is the bytes asked for, from where it begins");
  assert.equal(got.said[1], SIZE, "a range's answer says the size of the whole file where the server showed it");
  assert.equal(got.noRange, undefined, "a range of a file that is not there is undefined");
  // the streams: every byte once, in the order of the file, each stream ended with undefined
  assert.equal(got["model.safetensors"], SIZE, "the first stream did not end at the end asked for");
  assert.equal(got["second.safetensors"], SECOND, "the second stream did not end at the end asked for");
  assert.equal(got.empty, undefined, "a stream of nothing is answered with undefined at once");
  assert.ok("after model.safetensors" in got && got["after model.safetensors"] === undefined && got["after second.safetensors"] === undefined, "a stream is answered with undefined once it is fed");
  for (const [name, at, part] of fed) equalBytes(part, bytesOf(at, at + part.length), `a part of ${name} at ${at} is not the file's bytes there`);
  assert.ok(fed.filter(([name]) => name === "model.safetensors").length >= 3, "the stream came in one piece");
  // what was asked of the network, and where
  const asked = requests.map((r) => `${r.method} ${r.url.replace("https://huggingface.co/", "")}${r.range ? ` ${r.range}` : ""}`);
  assert.deepEqual(asked.slice(0, 8), [
    `GET owner/model/resolve/${REVISION}/config.json`,
    `GET vocabulary/owner/resolve/${OTHER}/tokenizer_config.json`,
    `GET vocabulary/owner/resolve/${OTHER}/tokenizer.model`,
    `GET owner/model/resolve/${REVISION}/tokenizer.json`,
    `GET owner/model/resolve/${REVISION}/model.safetensors bytes=0-99`,
    `HEAD owner/model/resolve/${REVISION}/model.safetensors`,
    `GET owner/model/resolve/${REVISION}/model.safetensors bytes=10-19`,
    `GET owner/model/resolve/${REVISION}/model.safetensors.index.json bytes=0-99`,
  ]);
  assert.equal(asked[8], `GET owner/model/resolve/${REVISION}/model.safetensors bytes=${BASE}-${BASE + 8 * MiB - 1}`, "the stream begins where the request says");
  assert.ok(asked.every((line) => !line.includes("second.safetensors") || /bytes=\d+-\d+$/.test(line)));
  assert.equal(asked.filter((line) => line.includes("second.safetensors")).at(-1)!.split("-").at(-1), String(SECOND - 1), "the second stream was asked for past its end, or not to it");
  // the progress: of the total the request said, what was in before this stream counted, and the share the conduct said
  const progress = messages.filter((m) => m.type === "progress");
  const TOTAL = SIZE - BASE + SECOND - 3;
  assert.ok(progress.length >= 2, "no progress was told");
  assert.ok(progress.every((m) => m.total === TOTAL || m.total === 0), `the progress is of another total than the stream's: ${JSON.stringify(progress[0])}`);
  const whole = progress.filter((m) => m.total === TOTAL);
  assert.ok(whole.every((m, i) => i === 0 || m.received >= whole[i - 1].received), "what arrived went back between two streams");
  assert.equal(whole.at(-1).received, TOTAL, "the last progress of the streams is not all of them: before counts what the earlier streams brought");
  assert.equal(whole.at(-1).converted, 1, "the share converted is the conduct's");
  assert.ok(whole.some((m) => m.received > SIZE - BASE && m.received < TOTAL), "nothing was told while the second stream came");
  // the model as it is listed: no key of undefined; and what the converter takes besides the files
  // (compared as text: the worker's objects are of its own context)
  assert.equal(JSON.stringify(w.played.listed), JSON.stringify([{ repo: "owner/model", revision: REVISION, weights: "model.safetensors", tokenizer: "tokenizer.json",
    vocabulary: { repo: "vocabulary/owner", revision: OTHER, tokenizer: "tokenizer.model" } }]));
  assert.ok(!Object.hasOwn(w.played.listed[0], "config"), "a key whose value is undefined was handed to Python");
  assert.deepEqual(Object.keys(w.played.made[0]).sort(), ["dtype", "max_seq_len", "quantize_rows", "readers", "sink"]);
  assert.equal(w.played.made[0].max_seq_len, 4096, "T326: the context asked for, the page's most where the entry asks none");
  assert.equal(typeof w.played.made[0].dtype, "function", "no bits asked for: the worker's choice");
  // the end: the generator closed and let go, the conversion let go, every proxy once
  const [steps] = w.played.steps;
  assert.equal(steps.returned, 1, "the generator was not closed after its end");
  assert.equal(steps.afterReturn, 0);
  assert.equal(steps.answers[0], undefined, "the first next() sends nothing");
  assert.equal(steps.answers.length, 12, "the conduct was sent something for a part: the parts go to the feed of their stream alone");
  assert.ok(w.allDestroyed() >= 20, "fewer proxies than the requests alone make");
  assert.equal(got.conversion.destroyed, 1);
  assert.equal(w.kept.keeps.length, 1, "the conversion was not kept");
  assert.equal(w.run("llama !== undefined"), true, "no engine was made of the conversion");
  ok("every kind of request is answered with what it asks for: text, bytes, range, size, streams and their end; a file that is not there with undefined");
  ok(`the end of a conduct: the conversion kept and made an engine of, the generator closed, ${w.proxies.length} proxies destroyed once each`);

  // ---- the dtype asked for and the kernels' quantizer and readers go to the conduct, and are let go
  w.run("pythonKernels = 'simdkernel.so'; adopted({})");
  fresh(() => notFound());
  const refused = await w.convert(hf(), function* () {
    yield ["text", "weights", "config.json"];
    yield ["missing", "weights", "config.json"];
  }, { conversion: { dtype: "int6", max_seq_len: 512 } });
  assert.match(refused!.error.message, /^owner\/model has no config\.json at /);
  const make = w.played.made.at(-1)!;
  assert.equal(make.dtype, "int6");
  assert.equal(make.max_seq_len, 512);
  assert.equal(make.quantize_rows.name, "the quantizer of simdkernel.so");
  assert.equal(make.readers.name, "the readers of simdkernel.so");
  w.allDestroyed();
  assert.equal(make.quantize_rows.destroyed, 1);
  w.run("pythonKernels = undefined");
  ok("the bits asked for, the context and the kernels' quantizer and readers go to the conduct; a conversion that ends early lets go of them");

  // ---- T363.5: a model whose conversion keeps its GGUF's blocks (conversion.blocks). The word goes to the conduct
  // where the load runs on forward.ts's int8 kernels, with the kernels of the blocks fetched first, every build this
  // visit has kernels of; any other load converts it widened, as a model without the word, and fetches none of them
  const early = function* () {
    yield ["text", "weights", "config.json"];
    yield ["missing", "weights", "config.json"];
  };
  const blocks = { dtype: "int8", blocks: true };
  const fetched = () => requests.map(({ url: address }) => address.split("/").pop()).filter((name): name is string => Boolean(name && name.startsWith("blockkernel")));
  // (no kernels of forward.ts here: NumPy computes)
  fresh(() => notFound());
  await w.convert(hf(), early, { conversion: blocks });
  assert.equal(w.played.made.at(-1).blocks, false, "without forward.ts's kernels the blocks are widened");
  assert.deepEqual(fetched(), [], "and their kernels are not fetched");
  // (the kernels are there: two builds of them, one with relaxed SIMD, one without)
  const compiled: [number, number | null][] = [];
  w.context.stand.forward.compileBlocks = (plain: ArrayBuffer, relaxed?: ArrayBuffer) => { compiled.push([plain.byteLength, relaxed?.byteLength ?? null]); return { plain: "the blocks' kernels", relaxed: relaxed ? "and the relaxed ones" : null }; };
  w.run("jsKernels = { plain: {}, relaxed: {} }; sharedKernels = { plain: {}, relaxed: null }; wideKernels = undefined");
  const kernel = (address: string) => (/blockkernel_relaxed_/.test(address) ? new Response(new Uint8Array(7)) : /blockkernel_/.test(address) ? new Response(new Uint8Array(5)) : notFound());
  fresh(kernel);
  await w.convert(hf(), early, { conversion: blocks });
  assert.equal(w.played.made.at(-1).blocks, true, "on forward.ts's kernels the conduct is asked to keep the blocks");
  assert.deepEqual(fetched().sort(), ["blockkernel_plain.wasm", "blockkernel_relaxed_plain.wasm", "blockkernel_shared.wasm"], "the kernels of the blocks, of every build there is (the relaxed ones where the build has relaxed SIMD)");
  assert.deepEqual(compiled.sort(), [[5, null], [5, 7]]);
  assert.equal(w.run("jsKernels.blocks.plain + ', ' + sharedKernels.blocks.relaxed"), "the blocks' kernels, null", "each build has its own");
  // (they are fetched once a visit)
  fresh(kernel);
  await w.convert(hf(), early, { conversion: blocks });
  assert.deepEqual(fetched(), [], "a second such model fetches none again");
  // (the switches that leave the int8 kernels out: the blocks are widened)
  for (const without of ["kernels", "int8"]) {
    w.run(`roundBegan(["${without}"])`);
    await w.convert(hf(), early, { conversion: blocks });
    assert.equal(w.played.made.at(-1).blocks, false, `?without=${without}: the blocks are widened`);
  }
  w.run("roundBegan([])");
  // (a model without the word never has it, and never fetches)
  w.run("jsKernels = { plain: {}, relaxed: {} }; sharedKernels = undefined");
  fresh(kernel);
  await w.convert(hf(), early, { conversion: { dtype: "int8" } });
  assert.ok(!("blocks" in w.played.made.at(-1)) && fetched().length === 0, "a model that does not ask for its blocks");
  // (kernels that do not come end the load: gone for good in the server's words, as any built file; asked for again by the next)
  fresh(() => new Response("", { status: 500 }));
  const conducts = w.played.made.length;
  const ended = await w.convert(hf(), early, { conversion: blocks });
  assert.match(ended!.error.message, /^Could not fetch blockkernel_(relaxed_)?plain\.wasm: 500$/, "the kernels' own failure is the load's");
  assert.equal(w.played.made.length, conducts, "and nothing of the model is asked for");
  fresh(kernel);
  await w.convert(hf(), early, { conversion: blocks });
  assert.deepEqual(fetched().sort(), ["blockkernel_plain.wasm", "blockkernel_relaxed_plain.wasm"], "the next such load asks again");
  // (T364.3: the list's own entries of such a model, as the page hands them over (address.ts's weighed(): whatever the
  // device says of its memory, their conversion is the entry's): the blocks kept, the other rows int8, in the context
  // the page cuts every conversion to)
  {
    (globalThis as any).location ??= { search: "" };
    const { weighed } = await import("../../src/page/address.ts"), { MODELS } = await import("../../src/models.ts");
    const listed = MODELS.filter((entry) => entry.conversion?.blocks);
    // (T643.20: every such entry of the list, whichever they are: models-check holds what makes one)
    assert.ok(listed.some(({ id }) => id === "hf-underdog-saluki-27b"), "the list has such entries");
    fresh(kernel);
    for (const entry of listed) {
      const handed = weighed(entry);
      await w.convert(handed.hf, early, { conversion: handed.conversion });
      const make = w.played.made.at(-1);
      assert.deepEqual([make.blocks, make.dtype, make.max_seq_len], [true, "int8", 4096], `${entry.id}: what the conduct is asked`);
    }
    assert.deepEqual(fetched(), [], "with the kernels the visit already has");
  }
  w.run("jsKernels = undefined");
  ok("a conversion that keeps a GGUF's blocks: asked of the conduct where forward.ts's int8 kernels run, with the blocks' kernels of every build fetched once; widened without them; a fetch that fails ends the load");

  // ---- "missing": the 404 of that very file, in refused()'s words; the place decides the repository
  const vocabulary = { repo: "vocabulary/owner", revision: OTHER, tokenizer: "tokenizer.model" };
  for (const [where, repository, revision] of [["weights", "owner/model", REVISION], ["vocabulary", "vocabulary/owner", OTHER]]) {
    fresh(() => notFound());
    const lost = await w.convert(hf({ vocabulary }), function* (): Generator<any, void, any> {
      assert.equal(yield ["text", "weights", "other.json"], undefined);
      assert.equal(yield ["text", "vocabulary", "other.json"], undefined);
      assert.equal(yield ["bytes", where, "tokenizer.model"], undefined);
      assert.equal(yield ["range", where, "tokenizer.json", 0, 10], undefined);
      yield ["missing", where, "tokenizer.model"];
      assert.fail("the conduct was asked on after a file was missing");
    });
    assert.equal(lost!.error.message, `${repository} has no tokenizer.model at ${revision} on huggingface.co, or has no commit ${revision}.`);
    assert.equal(lost!.error.status, 404);
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
  }
  ok("a conduct that ends on a missing file: the 404 of that file of that repository is thrown, in the words the worker had for it");

  // ---- a failure that is not a 404 is never an answer: the loop ends, the generator is closed
  for (const [kind, request, answer, words] of [
    ["text", ["text", "weights", "tokenizer_config.json"], () => new Response("", { status: 503 }), /^huggingface\.co answered 503 for tokenizer_config\.json of owner\/model\.$/],
    ["text (gated)", ["text", "weights", "config.json"], () => new Response("", { status: 401, headers: { "X-Error-Code": "GatedRepo" } }), /^owner\/model is gated on huggingface\.co/],
    ["bytes", ["bytes", "weights", "tokenizer.json"], () => new Response("", { status: 429 }), /asks this address to make fewer requests/],
    ["range", ["range", "weights", "model.safetensors", 0, 100], () => new Response("", { status: 403 }), /^huggingface\.co answered 403 for model\.safetensors of owner\/model\.$/],
    ["text (the line)", ["text", "weights", "config.json"], () => Promise.reject(new TypeError("Failed to fetch")), /^Failed to fetch$/],
    ["size", ["size", "weights", "model.safetensors"], () => new Response(null, { status: 404 }), /^Could not learn the size of /],
  ] as [string, any[], () => any, RegExp][]) {
    fresh(answer);
    let resumed = false;
    const failed = await w.convert(hf(), function* (make: any) {
      w.opened(make);  // (a place for the weights is open, as after a first candidate)
      yield request;
      resumed = true;
    });
    assert.match(failed!.error.message, words, kind);
    assert.equal(resumed, false, `${kind}: a failure was answered to the conduct`);
    const steps = w.played.steps.at(-1);
    assert.equal(steps.returned, 1, `${kind}: the generator was not closed`);
    assert.equal(steps.answers.length, 1, `${kind}: the generator was sent something after the failure`);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1, `${kind}: the place of the weights was left behind`);
  }
  ok("a failure that is not a 404 (5xx, 401, 403, 429, the line, a size that cannot be learnt) is not answered: the generator is closed, nothing is left open");

  // ---- a part of a stream that fails for good, and a part cut short
  {
    fresh((_address: string, init: any) => {
      if (init.headers?.Range === `bytes=${8 * MiB}-${16 * MiB - 1}`) return new Response("", { status: 403 });
      const [from, to] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!.slice(1).map(Number);
      return new Response(body(from, to + 1), { status: 206 });
    });
    const parts: number[] = [];
    const failed = await w.convert(hf(), function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "model.safetensors", 0, 20 * MiB, 0, 20 * MiB, w.feeding((part: Uint8Array) => { parts.push(part.length); return 0.5; })];
      assert.fail("a stream with a hole in it was ended as a whole one");
    });
    assert.match(failed!.error.message, /answered 403 for model\.safetensors/);
    assert.ok(parts.length <= 1, "parts after the one that failed went to the conduct");
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1);
    ok("a part of a stream that fails for good ends the loop: no later part goes to the conduct, the generator is closed");
  }

  // ---- the conduct's own failure (a refusal of the converter's, in Python) is thrown as it is, and the rest let go
  {
    fresh(() => new Response("{}"));
    const failed = await w.convert(hf(), function* (make: any) {
      w.opened(make);
      yield ["text", "weights", "config.json"];
      throw Object.assign(new Error("Traceback\nValueError: This model cannot be converted."), { type: "ValueError" });
    });
    assert.equal(failed!.error.type, "ValueError");
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1);
    // a request nothing answers, and a conduct that ends without a word
    for (const [play, words] of [
      // (T407: what such a request brings is let go of all the same: a feed is a proxy of the conversion's)
      [function* () { yield ["folder", "weights", "x", 0, 1, 0, 1, w.feeding(() => assert.fail("a request nothing answers was fed"))]; }, /asked for folder/],
      [function* () { yield ["text", "weights", "config.json"]; }, /ended without a word/],
    ] as const) {
      fresh(() => new Response("{}"));
      const wrong = await w.convert(hf(), play);
      assert.match(wrong!.error.message, words);
      assert.equal(w.played.steps.at(-1).returned, 1);
      w.allDestroyed();
    }
    // a part the converter refuses: thrown from the feed, the other connections stopped, the generator closed
    fresh((_address: string, init: any) => {
      const [from, to] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!.slice(1).map(Number);
      return new Response(body(from, to + 1), { status: 206 });
    });
    const fedParts: number[] = [];
    const refusedPart = await w.convert(hf(), function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "model.safetensors", 0, 30 * MiB, 0, 30 * MiB, w.feeding((part: Uint8Array) => {
        fedParts.push(part[0]);
        if (fedParts.length >= 2) throw Object.assign(new Error("Traceback\nValueError: The file ended before all of its tensors were read."), { type: "ValueError" });
        return 0.3;
      })];
      assert.fail("a stream the converter refused a part of was ended as a whole one");
    });
    assert.equal(refusedPart!.error.type, "ValueError");
    // (T404: the refused part goes to the converter once, and nothing after it)
    assert.equal(fedParts.length, 2, `the converter was handed ${fedParts.length} parts, not 2 (one taken, then the refused one, once)`);
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    ok("a failure of the conduct's own is thrown as it came, and a conduct that asks what nothing answers is refused; the generator is closed all the same");
  }

  // ---- a cancelled load: in the middle of a stream, while an answer waits, and as an answer comes
  {
    const cancel = new AbortController();
    fresh((_address: string, init: any) => {
      const [from, to] = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!.slice(1).map(Number);
      return new Response(body(from, to + 1, { signal: init.signal }), { status: 206 });
    });
    let parts = 0;
    const failed = await w.convert(hf(), function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "model.safetensors", 0, 40 * MiB, 0, 40 * MiB, w.feeding(() => {
        if (++parts === 2) cancel.abort();
        return 0.1;
      })];
      assert.fail("a cancelled stream was ended as a whole one");
    }, { signal: cancel.signal });
    assert.equal(failed!.error.name, "AbortError");
    assert.equal(parts, 2, "a part went to the converter after the load was cancelled");
    const steps = w.played.steps.at(-1);
    assert.equal(steps.returned, 1, "the generator of a cancelled load was not closed");
    assert.equal(steps.afterReturn, 0);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1, "a cancelled load left the place of its weights behind");
    const asked = requests.length;
    await w.sleep(1000);
    assert.equal(requests.length, asked, "a cancelled load went on asking");
    assert.equal(parts, 2, "a part went to the converter after the generator was closed");
  }
  for (const [name, route, when] of [
    ["while an answer waits", () => "hang", (cancel: AbortController) => setImmediate(() => cancel.abort())],
    ["as an answer comes", (cancel: AbortController) => () => { const answer = new Response("{}"); cancel.abort(); return answer; }, () => {}],
    // (the fetch itself ended well: nothing but the loop's own look at the signal keeps the answer from the conduct)
    ["once an answer is all there", (cancel: AbortController) => () => new Response(new ReadableStream({ pull(controller) {
      cancel.abort();
      controller.enqueue(new TextEncoder().encode("{}"));
      controller.close();
    } }, { highWaterMark: 0 })), () => {}],
  ] as [string, (cancel: AbortController) => any, (cancel: AbortController) => void][]) {
    const cancel = new AbortController();
    const routed = route(cancel);
    fresh(typeof routed === "string" ? () => routed : routed);
    let resumed = false;
    const play = w.convert(hf(), function* (make: any) {
      w.opened(make);
      yield ["text", "weights", "config.json"];
      resumed = true;
    }, { signal: cancel.signal });
    when(cancel);
    const failed = await play;
    assert.equal(failed!.error.name, "AbortError", name);
    assert.equal(resumed, false, `${name}: a cancelled load was answered`);
    assert.equal(w.played.steps.at(-1).returned, 1, name);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1, name);
  }
  ok("a cancelled load (in the middle of a stream, while an answer waits, as it comes, once it is all there) sends the conduct nothing more, closes it and leaves nothing open");
}

// ---- T403: the file opened to keep a conversion in as it comes (a model that may go on the GPU alone) is let go
// whatever ended the conversion: its handle is the only one its file can have, and the next conversion of the model
// got none (and was not kept) after one that ended before its weights came
{
  const w = world({ gpu: true });
  w.context.crossOriginIsolated = true;
  w.run("sharedKernels = {}; wideKernels = { plain: {}, shared: {} }; gpuAdapter = { fallback: false };");
  assert.equal(w.run("gpuOnlyPossible('int8')"), true, "the check's device may not put a model on the GPU alone: nothing is opened to keep it in");
  // (T375.5: and only a dtype whose packing may be there, which the worker asks forward.ts: no file is opened for another)
  assert.deepEqual(["ternary", "int6", "float32"].map((dtype) => w.run(`gpuOnlyPossible('${dtype}')`)), [true, false, false]);
  const endings: [string, () => any, () => Generator<any, void, any>, RegExp][] = [
    ["a config.json that is not there", () => notFound(), function* () { yield ["text", "weights", "config.json"]; yield ["missing", "weights", "config.json"]; }, /has no config\.json/],
    ["a head the server refuses", () => new Response("", { status: 503 }), function* () { yield ["range", "weights", "model.safetensors", 0, 100]; }, /answered 503/],
    ["a tokenizer the converter refuses", () => new Response("x"), function* () { yield ["bytes", "weights", "tokenizer.json"]; throw new Error("This model cannot be converted."); }, /cannot be converted/],
  ];
  for (const [name, route, play, words] of endings) {
    w.fresh(route);
    const before = { ...w.kept };
    const failed = await w.convert(hf(), play);
    assert.match(failed!.error.message, words, name);
    assert.equal(w.kept.opened, before.opened + 1, `${name}: no file was opened to keep the conversion in (after an earlier one that ended early?)`);
    assert.equal(w.kept.open, 0, `${name}: the file opened to keep the conversion in was left open`);
    assert.equal(w.kept.dropped, before.dropped + 1, name);
  }
  // a load cancelled while its first file comes
  const cancel = new AbortController();
  w.fresh(() => "hang");
  const play = w.convert(hf(), function* () { yield ["text", "weights", "config.json"]; }, { signal: cancel.signal });
  setImmediate(() => cancel.abort());
  assert.equal((await play)!.error.name, "AbortError");
  assert.equal(w.kept.open, 0, "a load cancelled before its weights came left the file to keep it in open");
  assert.equal(w.kept.refused, 0, "a conversion found the file of an earlier one still open");
  assert.equal(w.kept.opened, endings.length + 1);
  // and where letting go of that file fails, the rest is let go all the same; what is thrown is what the conversion
  // itself failed with (T407)
  w.kept.dropFails = true;
  w.fresh(() => new Response("", { status: 503 }));
  const failed = await w.convert(hf(), function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; });
  assert.match(failed!.error.message, /answered 503/, "what letting go failed with was thrown in place of the conversion's own failure");
  assert.equal(w.kept.dropped, endings.length + 2, "the file to keep the conversion in was not let go of");
  assert.equal(w.played.steps.at(-1).returned, 1, "the generator was left open where the kept file could not be let go");
  w.allDestroyed();
  assert.equal(w.buffers.at(-1).destroyed, 1, "the place of the weights was left behind where the kept file could not be let go");
  ok("T403: a conversion that ends before its weights come (a file that is not there, a refusal, a cancelled load) lets go of the file opened to keep it in: the next one opens it");

  // T380.2: where that file cannot be opened the conversion goes on as it did, without it, and the console is told why
  // (it was silent: a model on the GPU alone then read "there is no file system here", with nothing of the cause)
  w.kept.dropFails = false;
  w.kept.open = 1;  // (held by something else: OPFS gives a file one handle)
  const warn = console.warn, said: string[] = [];
  console.warn = (...words: unknown[]) => said.push(words.join(" "));
  try {
    w.fresh(() => new Response("", { status: 503 }));
    const before = { ...w.kept };
    const went = await w.convert(hf(), function* () { yield ["text", "weights", "config.json"]; });
    assert.match(went!.error.message, /answered 503/, "the conversion did not go on to its own end without the file");
    assert.deepEqual([w.kept.refused, w.kept.opened, w.kept.dropped], [before.refused + 1, before.opened, before.dropped], "the file was refused, and nothing of it is let go");
    assert.deepEqual(said, ["kept: no file to keep this model in as it comes (Error: Access Handles cannot be created if there is another open Access Handle): it is not kept, and a model's table of every layer's inputs is held in the memory"]);
    // and a file that opens says nothing
    w.kept.open = 0;
    said.length = 0;
    await w.convert(hf(), function* () { yield ["text", "weights", "config.json"]; });
    assert.deepEqual([said, w.kept.open], [[], 0]);
  } finally {
    console.warn = warn;
  }
  ok("T380.2: a file to keep a conversion in that cannot be opened is said on the console, and the conversion goes on without it");
}

// ---- T407: a conduct that throws as it is closed. Everything after it is let go of all the same, and what is thrown
// is what the conversion failed with; after a conversion that ended well, what closing it failed with

await runMore();

