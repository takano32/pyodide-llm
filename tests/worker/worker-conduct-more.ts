// T760: second half of checks split from tests/worker/worker-conduct-check.ts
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
import { HEADER, passed, ok, world, hf, notFound, equalBytes } from "./worker-conduct-shared.ts";

export async function runMore() {
{
  const w = world();
  w.played.returnFails = true;
  const cancel = new AbortController();
  const endings: [string, () => any, (make: any) => Generator<any, void, any>, (error: any) => boolean, AbortSignal?][] = [
    ["a refusal of the server", () => new Response("", { status: 503 }), function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; }, (error: any) => /answered 503/.test(error.message)],
    ["a file that is not there", () => notFound(), function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; yield ["missing", "weights", "config.json"]; }, (error: any) => /has no config\.json/.test(error.message)],
    ["a cancelled load", () => { cancel.abort(); return new Response("{}"); }, function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; }, (error: any) => error.name === "AbortError", cancel.signal],
    ["a conversion that ended well", () => new Response("{}"), function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; yield ["done", w.conversion()]; }, (error: any) => /would not be closed/.test(error.message)],
  ];
  for (const [name, route, play, right, signal] of endings) {
    w.fresh(route);
    const failed = await w.convert(hf(), play, { signal });
    assert.ok(failed && right(failed.error), `${name}, and a conduct that throws as it is closed: ${failed?.error?.message} was thrown`);
    const steps = w.played.steps.at(-1);
    assert.equal(steps.returned, 1, name);
    assert.equal(steps.destroyed, 1, `${name}: the generator's proxy was left behind after its return() threw`);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1, `${name}: the place of the weights was left behind`);
  }
  ok("T407: a conduct that throws as it is closed: its proxy, the conversion and the kernels' two are let go of all the same, and the conversion's own failure (a cancelled load too) is what is thrown");
}

// ---- T411: two of the lettings go fail after a conversion that ended well: the first of them is what is thrown (the
// order of convert.ts's finally), and the rest is let go of all the same
{
  const w = world();
  w.played.returnFails = true;
  w.fresh(() => new Response("{}"));
  const failing = w.conversion(), counted = failing.destroy;
  failing.destroy = () => { counted.call(failing); throw new Error("the conversion would not be let go of"); };
  const failed = await w.convert(hf(), function* (make: any) { w.opened(make); yield ["text", "weights", "config.json"]; yield ["done", failing]; });
  assert.match(failed?.error?.message ?? "", /would not be closed/, `the first failure of letting go (the conduct's return) is thrown: ${failed?.error?.message} was`);
  assert.equal(failing.destroyed, 1, "the conversion was not let go of");
  w.allDestroyed();
  ok("T411: where two of the lettings go fail after a conversion that ended well, the first is thrown, and everything is let go of");
}

// ---- T411: a request of a kind that is a name every object has (its prototype's) is one nothing answers: the
// answerers are looked up as their own keys (Object.hasOwn), not by `in`
{
  const w = world();
  w.fresh(() => notFound());
  for (const kind of ["toString", "constructor", "hasOwnProperty"]) {
    const failed = await w.convert(hf(), function* () { yield [kind, "weights", "config.json"]; });
    assert.match(failed?.error?.message ?? "", new RegExp(`asked for ${kind}, which nothing here answers`), `${kind}: ${failed?.error?.message ?? "no failure"}`);
  }
  w.allDestroyed();
  ok("T411: a request named as a prototype's name (toString, constructor) is refused as one nothing answers");
}

// ---- T374.2.2: a folder of the visitor's disk answers the same conduct from its Files
{
  const w = world();
  const { MiB, bytesOf, requests, messages, fresh } = w;
  // a File that writes down what is read of it; the disk gives a stream `chunk` bytes at a time
  const reads: string[] = [], cancelled: string[] = [];
  const disk = (name: string, size: number, { chunk = MiB, fails }: { chunk?: number; fails?: boolean } = {}) => {
    const bytes = (from: number, to: number) => bytesOf(from, to);
    const failing = () => { throw new DOMException("A requested file or directory could not be found at the time an operation was processed.", "NotFoundError"); };
    return {
      name, size,
      text: async () => { reads.push(`text ${name}`); if (fails) failing(); return new TextDecoder("latin1").decode(bytes(0, size)); },
      arrayBuffer: async () => { reads.push(`bytes ${name}`); if (fails) failing(); return bytes(0, size).slice().buffer; },
      slice(begin = 0, end = size) {
        const from = Math.min(begin, size), to = Math.max(from, Math.min(end, size));
        return {
          size: to - from,
          arrayBuffer: async () => { reads.push(`range ${name} ${from}-${to}`); if (fails) failing(); return bytes(from, to).slice().buffer; },
          stream() {
            reads.push(`stream ${name} ${from}-${to}`);
            let at = from;
            return { getReader: () => ({
              read: async () => {
                if (fails && at > from) failing();
                if (at >= to) return { done: true, value: undefined };
                const value = bytes(at, Math.min(to, at + chunk)).slice();
                at += value.length;
                return { done: false, value };
              },
              cancel: () => { cancelled.push(name); },
            }) };
          },
        };
      },
    };
  };
  const SIZE = 5 * MiB + 17, BASE = 1000;
  const folder = (more: any[] = []) => ({ weights: "Model.safetensors", files: [disk("Config.JSON", 40), disk("tokenizer.model", 77), disk("Model.safetensors", SIZE),
    disk("config.json", 9), disk("empty.txt", 0), ...more] });
  fresh(() => assert.fail("a folder asked the network for something"));
  const got: Record<string, any> = {}, fed: [number, Uint8Array][] = [];
  let rooms = 0;
  w.context.stand.direct = { room: async () => { rooms++; } };
  const failed = await w.convert(folder(), function* (make: any): Generator<any, void, any> {
    got.config = yield ["text", "weights", "config.json"];
    got.optional = yield ["text", "weights", "tokenizer_config.json"];
    got.elsewhere = yield ["text", "vocabulary", "config.json"];
    got.tokenizer = yield ["bytes", "weights", "tokenizer.model"];
    got.noBytes = yield ["bytes", "weights", "tokenizer.json"];
    got.head = yield ["range", "weights", "Model.safetensors", 0, 100];
    got.past = yield ["range", "weights", "model.safetensors", SIZE - 10, SIZE + 10];
    got.noRange = yield ["range", "weights", "model.safetensors.index.json", 0, 100];
    got.size = yield ["size", "weights", "MODEL.SAFETENSORS"];
    got.nothing = yield ["size", "weights", "empty.txt"];
    w.opened(make);
    w.run("gpuOnlyNow = stand.direct");  // (a place whose room is waited for: T156)
    // (a stream that ends before its file does, as a shard's: what is read is to the end asked for)
    got.middle = [];
    yield ["stream", "weights", "tokenizer.model", 10, 50, 0, 40, w.feeding((part: Uint8Array) => { got.middle.push(part.slice()); return 0.5; })];
    let at = BASE;
    got.after = yield ["stream", "weights", "Model.safetensors", BASE, SIZE, BASE, SIZE, w.feeding((part: Uint8Array) => {
      // (the room is waited for after each part, before the next is read)
      assert.equal(rooms, 1 + fed.length, "a part was fed before the room for the one before it was waited for");
      fed.push([at, part.slice()]);
      at += part.length;
      return (at - BASE) / (SIZE - BASE);
    })];
    got.empty = yield ["stream", "weights", "Model.safetensors", SIZE, SIZE, SIZE, SIZE, w.feeding(() => assert.fail("a stream of nothing was fed"))];
    w.run("gpuOnlyNow = undefined");
    got.conversion = w.conversion();
    yield ["done", got.conversion];
  });
  assert.equal(failed, undefined, `the conversion of a folder failed: ${failed?.error?.stack}`);
  assert.equal(got.config.length, 40, "a text is the text of the file of that name, whatever the case of its letters: of two such, the first");
  assert.equal(got.optional, undefined, "a text the folder does not have is undefined (None in Python; null is not)");
  assert.equal(got.elsewhere.length, 40, "a folder is one place: whatever place is asked, the file is the folder's");
  equalBytes(got.tokenizer, bytesOf(0, 77), "bytes are the file's bytes");
  assert.ok(ArrayBuffer.isView(got.tokenizer) && (got.tokenizer as Uint8Array).BYTES_PER_ELEMENT === 1 && got.tokenizer.constructor.name === "Uint8Array", "bytes are a Uint8Array (a buffer for Python)");
  assert.equal(got.noBytes, undefined, "bytes the folder does not have are undefined");
  equalBytes(got.head[0], bytesOf(0, 100), "a range is the bytes asked for");
  assert.equal(got.head[1], SIZE, "a range's answer says the size of the whole file: a disk knows it");
  equalBytes(got.past[0], bytesOf(SIZE - 10, SIZE), "a range past the end of the file is what there is of it");
  assert.equal(got.noRange, undefined, "a range of a file the folder does not have is undefined");
  assert.equal(got.size, SIZE);
  assert.equal(got.nothing, 0);
  assert.ok("after" in got && got.after === undefined && got.empty === undefined, "a stream is answered with undefined once it is fed");
  assert.equal(fed.length, 5, "the parts are the disk's: each goes to the conversion as it was read, by one call");
  let end = BASE;
  for (const [at, part] of fed) {
    assert.equal(at, end, "the parts of a stream are not one after another");
    equalBytes(part, bytesOf(at, at + part.length), `a part at ${at} is not the file's bytes there`);
    end = at + part.length;
  }
  assert.equal(end, SIZE, "the stream did not end at the end asked for");
  assert.equal(rooms, 6, "the room of the weights is waited for once a part (T156)");
  assert.equal(got.middle.length, 1);
  equalBytes(got.middle[0], bytesOf(10, 50), "a stream that ends before its file is the bytes to the end asked for");
  assert.deepEqual(reads, ["text Config.JSON", "text Config.JSON", "bytes tokenizer.model", "range Model.safetensors 0-100", `range Model.safetensors ${SIZE - 10}-${SIZE}`,
    "stream tokenizer.model 10-50", `stream Model.safetensors ${BASE}-${SIZE}`, `stream Model.safetensors ${SIZE}-${SIZE}`], "what was read of the folder, in order: nothing of a file nobody asked for, and nothing twice");
  assert.deepEqual(requests, [], "a folder asked the network for something");
  assert.deepEqual(cancelled, [], "a stream that ended was cancelled");
  // the model as it is listed for Python: the names, and nothing of the Files
  assert.equal(JSON.stringify(w.played.listed), JSON.stringify([{ weights: "Model.safetensors" }]), "what Python is handed of a folder is the name of its weights");
  // the progress: nothing arrives from a disk (0 of the size of the file, as before T374.2.2), the share converted is the conduct's
  const progress = messages.filter((m) => m.type === "progress");
  assert.ok(progress.length >= 1, "no progress was told of a folder");
  assert.ok(progress.every((m) => m.received === 0 && [40, SIZE].includes(m.total) && m.perSecond === undefined), `a folder's progress: ${JSON.stringify(progress[0])}`);
  assert.equal(progress.at(-1).total, SIZE, "the total is the one the stream's request says");
  assert.equal(progress.at(-1).converted, 1);
  // the end: as huggingface.co's, but that nothing is kept of a folder
  const [steps] = w.played.steps;
  assert.equal(steps.returned, 1);
  assert.equal(steps.answers.length, 14, "the conduct was sent something for a part: the parts go to the feed of their stream alone");
  w.allDestroyed();
  assert.equal(got.conversion.destroyed, 1);
  assert.equal(w.kept.keeps.length, 0, "a folder's conversion was kept");
  assert.equal(w.kept.opened, 0, "a file was opened to keep a folder's conversion in");
  assert.equal(w.run("llama !== undefined"), true, "no engine was made of the folder's conversion");
  ok("a folder answers every kind of request from its Files: by name whatever the case, a name it does not have with undefined, a range with the size, a stream as the disk gives it, a part a call, the room waited for after each");
  ok("a folder's progress says what it said (0 arrived of the file's size, the share converted), nothing is asked of the network, nothing is kept, Python is handed names alone");

  // ---- a conduct that ends for want of a file: the folder's own words (T427)
  {
    reads.length = 0;
    const lost = await w.convert(folder(), function* (make: any): Generator<any, void, any> {
      w.opened(make);
      assert.equal(yield ["text", "weights", "model-00001-of-00002.safetensors"], undefined);
      yield ["missing", "weights", "model-00001-of-00002.safetensors"];
      assert.fail("the conduct was asked on after a file was missing");
    });
    assert.equal(lost!.error.message, "The folder has no model-00001-of-00002.safetensors, which the model needs.");
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1);
    ok("a folder's conduct that ends on a missing file: said in the folder's words, the generator closed, nothing left open");
  }

  // ---- a file that is there and cannot be read is a failure, never the answer "not there"
  for (const request of [["text", "weights", "tokenizer_config.json"], ["bytes", "weights", "tokenizer_config.json"], ["range", "weights", "tokenizer_config.json", 0, 10]]) {
    let resumed = false;
    const failed = await w.convert(folder([disk("tokenizer_config.json", 50, { fails: true })]), function* (make: any) {
      w.opened(make);
      yield request;
      resumed = true;
    });
    assert.equal(failed!.error.name, "NotFoundError", `${request[0]}: ${failed!.error.message}`);
    assert.equal(resumed, false, `${request[0]}: a file that could not be read was answered to the conduct`);
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1);
  }
  {
    // (a disk that fails in the middle of a stream)
    const parts: number[] = [];
    const failed = await w.convert({ weights: "broken.safetensors", files: [disk("broken.safetensors", 3 * MiB, { fails: true })] }, function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "broken.safetensors", 0, 3 * MiB, 0, 3 * MiB, w.feeding((part: Uint8Array) => { parts.push(part.length); return 0.3; })];
      assert.fail("a stream the disk failed in was ended as a whole one");
    });
    assert.equal(failed!.error.name, "NotFoundError");
    assert.deepEqual(parts, [MiB], "a part went to the conversion after the disk failed");
    w.allDestroyed();
  }
  ok("a file of a folder that cannot be read (its text, its bytes, a range, the middle of a stream) is thrown as the browser says it, and is not answered");

  // ---- a part the converter refuses, and a load cancelled in the middle of a stream and as an answer comes
  {
    const refusedPart = await w.convert(folder(), function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "Model.safetensors", 0, SIZE, 0, SIZE, w.feeding(() => { throw Object.assign(new Error("Traceback\nValueError: The file ended before all of its tensors were read."), { type: "ValueError" }); })];
      assert.fail("a stream the converter refused a part of was ended as a whole one");
    });
    assert.equal(refusedPart!.error.type, "ValueError");
    w.allDestroyed();
    const cancel = new AbortController();
    let parts = 0;
    cancelled.length = 0;
    const failed = await w.convert(folder(), function* (make: any) {
      w.opened(make);
      yield ["stream", "weights", "Model.safetensors", 0, SIZE, 0, SIZE, w.feeding(() => {
        if (++parts === 2) cancel.abort();
        return 0.1;
      })];
      assert.fail("a cancelled stream was ended as a whole one");
    }, { signal: cancel.signal });
    assert.equal(failed!.error.name, "AbortError");
    assert.equal(parts, 2, "a part went to the converter after the load was cancelled");
    assert.deepEqual(cancelled, ["Model.safetensors"], "the file's reader was not cancelled with the load");
    assert.equal(w.played.steps.at(-1).returned, 1);
    w.allDestroyed();
    assert.equal(w.buffers.at(-1).destroyed, 1);
    // (the read itself ended well: the loop's own look at the signal keeps the answer from the conduct)
    const early = new AbortController();
    let resumed = false;
    const slow = disk("config.json", 9);
    const text = slow.text;
    slow.text = async () => { early.abort(); return text(); };
    const stopped = await w.convert({ weights: "x.safetensors", files: [slow] }, function* (make: any) {
      w.opened(make);
      yield ["text", "weights", "config.json"];
      resumed = true;
    }, { signal: early.signal });
    assert.equal(stopped!.error.name, "AbortError");
    assert.equal(resumed, false, "a cancelled load of a folder was answered");
    w.allDestroyed();
    ok("a folder's stream: a part the converter refuses ends it, a cancelled load cancels the file's reader and feeds nothing more; a load cancelled as an answer comes is not answered");
  }
}

// ---- T235: what the list says of a model wins over what its conversion says, made now or kept before
{
  const w = world();
  const yarn = { rope_type: "yarn", factor: 4, original_max_position_embeddings: 8192 };
  // (as src/models/formats.ts's PLAIN_ROPE beside an entry's tokens)
  const entry = { bos: 151643, stop_tokens: [151643, 151645], rope_scaling: {} };
  w.fresh(() => notFound());
  const play = function* (make: any): Generator<any, void, any> {
    w.opened(make);
    yield ["done", w.conversion({ rope_scaling: yarn, rope_theta: 1000000, template: "{prompt}" })];
  };
  assert.equal(await w.convert(hf(), play), undefined);
  assert.deepEqual(JSON.parse(JSON.stringify(w.engines.at(-1).rope_scaling)), yarn, "a model the list says nothing of has its conversion's RoPE (?hf=)");
  assert.equal(await w.convert(hf(), play, { options: entry }), undefined);
  const fresh = JSON.parse(JSON.stringify(w.engines.at(-1)));
  assert.deepEqual([fresh.rope_scaling, fresh.bos, fresh.rope_theta, fresh.template], [{}, 151643, 1000000, undefined],
    "a conversion made now: the entry's RoPE and BOS over the converter's, the rest the converter's, the template the page's alone");
  // what was kept is what the converter said (the manifest of the conversion above), yarn and all
  assert.deepEqual(w.kept.keeps.at(-1).options.rope_scaling, yarn, "what is kept is the conversion's own options, not the entry's");
  // a visit after: the same manifest, read back
  const manifest = JSON.parse(JSON.stringify(w.kept.keeps.at(-1)));
  const header = new Uint8Array(new Int32Array(HEADER).buffer);
  const whole = new Uint8Array(manifest.bytes);
  whole.set(header);
  w.kept.found = { manifest, where: "opfs", async *parts() { yield whole; }, tokenizer: async () => new Uint8Array(4) };
  const made = w.engines.length;
  w.run("adopted({})");
  assert.equal(await w.convert(hf(), () => assert.fail("a kept conversion was converted again"), { options: entry }), undefined);
  assert.equal(w.engines.length, made + 1);
  assert.equal(w.run("llama !== undefined"), true, "the model built of a kept conversion is not the model loaded now (T378.3: loaded.js adopts it)");
  const again = JSON.parse(JSON.stringify(w.engines.at(-1)));
  assert.deepEqual([again.rope_scaling, again.bos, again.rope_theta, again.template], [{}, 151643, 1000000, undefined],
    "a conversion kept before: the entry's RoPE over the manifest's yarn");
  assert.equal(await w.convert(hf(), () => assert.fail("a kept conversion was converted again")), undefined);
  assert.deepEqual(JSON.parse(JSON.stringify(w.engines.at(-1).rope_scaling)), yarn, "a kept conversion the list says nothing of keeps its own RoPE");
  w.kept.found = undefined;
  ok("an entry's options (T235: rope_scaling: {}) win over a conversion's, made now and kept before; without them the conversion's own stand");
}

// ---- T326: a conversion is made at the context the load asks for (kept.ts's contextOf(): the entry's, or the page's
// most, 4096), and the longest context it may be read at is kept beside it; a kept one is read at the context asked
// for, its header's seq_len set to it before anything reads the header, and no longer than that longest
{
  const w = world();
  w.fresh(() => notFound());
  const play = function* (make: any): Generator<any, void, any> {
    w.opened(make);
    yield ["done", w.conversion()];
  };
  assert.equal(await w.convert(hf(), play), undefined);
  assert.equal(w.played.made.at(-1).max_seq_len, 4096, "a model that asks no context is converted at 4096");
  assert.equal(w.kept.keeps.at(-1).longest, 32768, "the conversion's longest is kept beside it");
  assert.equal(await w.convert(hf(), play, { conversion: { max_seq_len: 8192 } }), undefined);
  assert.equal(w.played.made.at(-1).max_seq_len, 8192, "and one that asks for 8192 at 8192");
  const manifest = JSON.parse(JSON.stringify(w.kept.keeps.at(-1)));
  for (const [asked, read] of [[2048, 2048], [16384, 16384], [65536, 32768], [undefined, 4096]]) {
    const whole = new Uint8Array(manifest.bytes);
    whole.set(new Uint8Array(new Int32Array(HEADER).buffer));
    w.kept.found = { manifest, where: "opfs", async *parts() { yield whole; }, tokenizer: async () => new Uint8Array(4) };
    assert.equal(await w.convert(hf(), () => assert.fail("a kept conversion was converted again"), asked ? { conversion: { max_seq_len: asked } } : {}), undefined);
    assert.equal(new Int32Array(whole.buffer, 0, 7)[6], read, `asked for ${asked ?? "none"}, read at ${read}`);
  }
  w.kept.found = undefined;
  ok("a conversion is made at the context asked for and keeps its longest; a kept one is read at the context asked for, up to its longest");
}

// ---- T1741: kept tokenizer read failure falls back to re-conversion (unreadable), truncated kept part closes iterator,
// proxy destroy errors do not leak sibling proxies or mask body errors, and partial flush/pause failures preserve the original error
{
  const w = world();
  w.fresh(() => notFound());
  const play = function* (make: any): Generator<any, void, any> {
    w.opened(make);
    yield ["done", w.conversion()];
  };
  assert.equal(await w.convert(hf(), play), undefined);
  const manifest = JSON.parse(JSON.stringify(w.kept.keeps.at(-1)));

  // 1) Evicted/unreadable kept tokenizer falls back to fresh conversion instead of throwing
  let reconverted = 0;
  const whole = new Uint8Array(manifest.bytes);
  whole.set(new Uint8Array(new Int32Array(HEADER).buffer));
  w.kept.found = {
    manifest, where: "opfs",
    async *parts() { yield whole; },
    tokenizer: async () => { throw new Error("tokenizer evicted"); },
  };
  assert.equal(await w.convert(hf(), function* (make: any) { reconverted++; w.opened(make); yield ["done", w.conversion()]; }), undefined);
  assert.equal(reconverted, 1, "unreadable kept tokenizer must fall back to re-conversion");

  // 2) Truncated kept part closes async iterator via return() and falls back to re-conversion
  let closedTruncated = 0;
  w.kept.found = {
    manifest, where: "opfs",
    parts() {
      let yielded = false;
      return {
        [Symbol.asyncIterator]() { return this; },
        async next() {
          if (!yielded) { yielded = true; return { done: false, value: new Uint8Array(4) }; }
          return { done: true, value: undefined };
        },
        async return() { closedTruncated++; return { done: true, value: undefined }; },
      };
    },
    tokenizer: async () => new Uint8Array(4),
  };
  assert.equal(await w.convert(hf(), function* (make: any) { reconverted++; w.opened(make); yield ["done", w.conversion()]; }), undefined);
  assert.equal(closedTruncated, 1, "truncated kept parts iterator must be closed via return()");
  assert.equal(reconverted, 2);

  // 3) Aborted signal during kept tokenizer read rethrows AbortError rather than falling back
  const cancel = new AbortController();
  w.kept.found = {
    manifest, where: "opfs",
    async *parts() { yield whole; },
    tokenizer: async () => { cancel.abort(); throw new DOMException("aborted", "AbortError"); },
  };
  const abortedRes = await w.convert(hf(), () => assert.fail("aborted kept read must not re-convert"), { signal: cancel.signal });
  assert.equal(abortedRes?.error?.name, "AbortError", "aborted kept tokenizer read must propagate AbortError");
  w.kept.found = undefined;

  // 4) When conversion.options.destroy() throws, sibling proxies (tokenizer & widened) are still destroyed
  const conv = w.conversion();
  const tok = w.proxy("tok", { getBuffer: () => ({ data: new Uint8Array(4), release() {} }) });
  const wid = w.proxy("wid", { toJs: () => ({ BF16: "kernel" }) });
  const opts = w.proxy("opts", { toJs: () => ({ dtype: "int8", bos: 1 }) });
  const origOptsDestroy = opts.destroy.bind(opts);
  opts.destroy = () => { origOptsDestroy(); throw new Error("opts destroy boom"); };
  const badConv = w.proxy("badConv", {
    get options() { return opts; },
    get tokenizer() { return tok; },
    get widened() { return wid; },
    get longest() { return 32768; },
  });
  const destroyFailed = await w.convert(hf(), function* (make: any) { w.opened(make); yield ["done", badConv]; });
  assert.match(destroyFailed?.error?.message ?? "", /opts destroy boom/);
  assert.equal(tok.destroyed, 1, "tokenizer proxy must still be destroyed when options.destroy() throws");
  assert.equal(wid.destroyed, 1, "widened proxy must still be destroyed when options.destroy() throws");
  assert.equal(badConv.destroyed, 1, "conversion proxy must still be destroyed");
  conv.destroy();

  // 5) Partial flush()/pause() failure in catch preserves original error and drops the handle
  const wGpu = world({ gpu: true });
  wGpu.context.crossOriginIsolated = true;
  wGpu.run("sharedKernels = {}; wideKernels = { plain: {}, shared: {} }; gpuAdapter = { fallback: false };");
  wGpu.fresh(() => notFound());
  let flushCalls = 0, pauseCalls = 0, dropCalls = 0;
  wGpu.context.stand.kept.isPinnedRevision = () => true;
  wGpu.context.stand.kept.openPartial = async () => undefined;
  wGpu.context.stand.kept.savePartial = async () => {};
  wGpu.context.stand.kept.keeper = async () => ({
    write() {},
    flush() { flushCalls++; throw new Error("flush disk full"); },
    pause() { pauseCalls++; throw new Error("pause handle closed"); },
    finish: async () => {},
    drop: async () => { dropCalls++; },
  });
  const partialErr = await wGpu.convert(hf(), function* (make: any) {
    wGpu.opened(make);
    const badState = wGpu.proxy("badState", { toJs: () => { throw new Error("bad state toJs"); } });
    assert.throws(() => make.on_state(badState), /bad state toJs/);
    assert.equal(badState.destroyed, 1, "onState must destroy rawState even when toJs throws");
    const goodState = wGpu.proxy("goodState", { toJs: () => ({ step: 1, begin: 0, done: 5, total: 10 }) });
    make.on_state(goodState);
    assert.equal(goodState.destroyed, 1);
    throw new Error("primary network drop");
  });
  assert.match(partialErr?.error?.message ?? "", /primary network drop/, "original error must not be masked by flush/pause failure");
  assert.ok(flushCalls >= 1 && pauseCalls === 1 && dropCalls === 1, `expected flush>=1, pause=1, drop=1; got ${flushCalls}/${pauseCalls}/${dropCalls}`);
  ok("T1741: kept fallback, iterator close, sibling proxy release, onState cleanup, and partial flush/pause error preservation");
}

console.log(`worker-conduct-check: ${passed} checks passed`);
// (T384: not at once, as tests/worker/worker-fetches-check.ts)
setTimeout(() => process.stdout.write("", () => process.exit(0)), 200);

}
