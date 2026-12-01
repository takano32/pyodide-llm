// T760: shared helpers split from tests/worker/worker-conduct-check.ts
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
import { pyProxies } from "../fakes/pyodide.ts";
import { workerHarness } from "./worker-harness.ts";
import { runtimeUrl } from "../tree.ts";

// (T326: kept.ts's own: the context a conversion is made at and a kept one is read at)
const { BEFORE, contextOf, contextRead, contextSet } = await import(runtimeUrl("kept.ts"));

(setTimeout(() => {
  console.error("worker-conduct-check: still waiting after 120 s");
  process.exit(1);
}, 120000) as any).unref?.();

const REVISION = "0123456789abcdef0123456789abcdef01234567", OTHER = REVISION.split("").reverse().join("");
const HEADER = [64, 128, 2, 4, 4, 256, 128], FORM = { bias: false, arch: "llama", qk_norm: false, head_dim: 0, linear: null, rotated: null, convolution: null };
let passed = 0;
const ok = (name: string) => { passed++; console.log(`ok: ${name}`); };

// ---- the stand-ins. Every proxy counts how often it was destroyed, and refuses to be read afterwards
function world({ gpu = false } = {}) {
  const harness = workerHarness({ told: true, gpu });
  const { context, run, MiB } = harness;
  // (the proxies and the generator's face are tests/fakes/pyodide.ts's)
  const { proxies, proxy, readable, generator, allDestroyed } = pyProxies();
  // body is a JavaScript generator function (make): it yields requests (arrays) and is sent the answers
  const played: { made: any[]; listed: any[]; steps: any[]; returnFails?: boolean } = { made: [], listed: [], steps: [] };
  let body: any;
  const conductStandIn = (listed: any, make: any) => {
    // (T407: a finally of the conduct's that throws as it is closed)
    const steps = generator(body(make, listed.value), { closing() { if (played.returnFails) throw new Error("the conduct would not be closed"); } });
    played.steps.push(steps);
    played.made.push(make);
    return steps;
  };
  const buffers: any[] = [];
  const kept: { open: number; opened: number; refused: number; dropped: number; finished: number; keeps: any[]; found?: any; dropFails?: boolean } = { open: 0, opened: 0, refused: 0, dropped: 0, finished: 0, keeps: [] };
  // what the engine was made with: the options of each Llama (T235)
  const engines: any[] = [];
  context.stand = {
    // (the converter's window: asked for the kernels' readers alone)
    converter: { kernel_readers: (kernels: any) => proxy(`the readers of ${kernels}`) },
    numpy: { Llama: { callKwargs: (_checkpoint: any, _tokenizer: any, options: any) => { engines.push(options); return {}; } }, OUTLIER_CHANNELS: 8, KV_START: 256, kernel_quantizer: (kernels: any) => proxy(`the quantizer of ${kernels}`) },
    pyodide: {
      // (T640.14: jinja2, which a conversion waits for as NumPy is: here it comes at once)
      version: "314.0.7", loadPackage: async () => {},
      toPy: (value: any) => { const made = proxy("the model as it is listed", { value }); played.listed.push(value); return made; },
      pyimport: (name: string) => {
        assert.equal(name, "convert.conduct");
        return proxy("the module", { get conduct() { return proxy("the function", { callKwargs: conductStandIn }); } });
      },
      // (no kernels of forward.js: the checkpoint's place is a Python bytearray)
      globals: { get: () => (size: number) => { const buffer = proxy("the checkpoint's buffer", { getBuffer: () => ({ data: new Uint8Array(size), release() {} }) }); buffers.push(buffer); return buffer; } },
    },
    forward: { aloneHolds: () => false, aloneTakes: (dtype: string) => ["int8", "ternary"].includes(dtype) },
    // the kept models: a file opened to keep a conversion in as it comes has the one handle its file can have (OPFS)
    kept: {
      openKept: async () => kept.found ?? null, replaced: async () => [], forget: async () => {}, BEFORE, contextOf, contextRead, contextSet,
      keep: async (_model: any, manifest: any) => { kept.keeps.push(manifest); },
      keeper: async () => {
        if (kept.open) {
          kept.refused++;
          throw new Error("Access Handles cannot be created if there is another open Access Handle");
        }
        kept.open++;
        kept.opened++;
        return { write() {}, finish: async () => { kept.open--; kept.finished++; },
          drop: async () => {
            kept.open--;
            kept.dropped++;
            if (kept.dropFails) throw new Error("the file system let go of nothing");
          } };
      },
    },
  };
  run("llama2_convert = stand.converter; keptModule = stand.kept; pyodide = stand.pyodide; llm = stand.numpy; " +
    "forwardModule = stand.forward; jsKernels = undefined; pythonKernels = undefined; roundBegan([]);");
  // the feed a stream's request brings (the conversion's own, a proxy): feed(part) returns the share converted
  const feeding = (feed: (part: Uint8Array) => number) => {
    const made = Object.assign((part: Uint8Array) => {
      assert.equal(made.destroyed, 0, "a part was fed after the stream's feed was destroyed");
      assert.ok(ArrayBuffer.isView(part) && part.BYTES_PER_ELEMENT === 1, "what is fed is a part's bytes");
      return feed(part);
    }, { destroyed: 0, destroy() { made.destroyed++; } });
    Object.defineProperty(made, "name", { value: "the feed of a stream" });
    proxies.push(made);
    return made;
  };
  // what a conversion does as it is made: the place of the weights opened through the sink, as Writer opens it
  const opened = (make: any) => make.sink.open(1000, readable("the header", HEADER), "int8", readable("the form", FORM));
  // the conversion a conduct ends with, as the worker gets it: a proxy
  const conversion = (more = {}) => proxy("the conversion", {
    get options() { return readable("the options", { dtype: "int8", bos: 1, ...more }); },
    get tokenizer() { return proxy("the tokenizer", { getBuffer: () => ({ data: new Uint8Array(4), release() {} }) }); },
    // (T385: how each type with a kernel's reader was read)
    get widened() { return readable("the readers", { BF16: "kernel" }); },
    // (T326: the longest context its checkpoint may be read at, the model's own)
    get longest() { return 32768; } });
  const convert = (hf: any, play: any, { signal = new AbortController().signal, conversion: asked, options }: { signal?: AbortSignal; conversion?: any; options?: any } = {}) => {
    body = play;
    proxies.length = 0;
    return harness.failure(context.convert({ id: "made-up", name: "Made up", hf, ...(asked && { conversion: asked }), ...(options && { options }) }, signal, 1));
  };
  // (allDestroyed(): every proxy made since convert() began was destroyed exactly once)
  return { ...harness, MiB, proxies, proxy, played, buffers, kept, engines, opened, conversion, feeding, convert, allDestroyed };
}
const hf = (more = {}) => ({ repo: "owner/model", revision: REVISION, weights: "model.safetensors", tokenizer: "tokenizer.json", ...more });
const url = (repository: string, revision: string, name: string) => `https://huggingface.co/${repository}/resolve/${revision}/${name}`;
const notFound = () => new Response("", { status: 404, headers: { "X-Error-Code": "EntryNotFound" } });
const equalBytes = (a: Uint8Array, b: Uint8Array, what: string) => assert.ok(a.length === b.length && Buffer.from(a.buffer, a.byteOffset, a.length).equals(Buffer.from(b.buffer, b.byteOffset, b.length)), what);

export { BEFORE, contextOf, contextRead, contextSet, REVISION, OTHER, HEADER, FORM, passed, ok, world, hf, url, notFound, equalBytes };
