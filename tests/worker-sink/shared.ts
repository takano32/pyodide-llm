// T145, (7) and (8) of the review of T144 (2026-09-26): what lays out a checkpoint besides its header (its form,
// llm.FORM: bias, arch, qk_norm, head_dim) goes from the converter's sink.open() through worker/weights.ts's
// weightsBuffer() to forward/memory.ts's footprint(), under the same names and with the same defaults. A name changed on
// one side only (head_dim, headDim) raises nothing: footprint() counts dim / heads, and a Qwen3 0.6B's keys and values
// come out 45% short (T124). Node only, with the native Python for FORM (numpy):
//
//   node tests/worker/worker-sink-check.ts          (PYTHON=.venv/bin/python to take another Python)
//
// worker.js runs in a vm context with a few stand-ins (no Pyodide, no kernels, a memory of one page): its top level
// only declares, and its functions are what is called.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import { workers as workersStandIn } from "../fakes/worker.ts";
import { python, runtimeUrl } from "../tree.ts";
export const forward = await import(runtimeUrl("forward.js"));
export const { STOPS_MOST } = await import(runtimeUrl("shaders.js"));  // (T681: the GPU sampling's, SAMPLE's)
// (T326: the header set to the context a load asks for; T281: and to fewer where the memory holds no more)
export const { BEFORE, contextOf, contextRead, contextSet } = await import(runtimeUrl("kept.ts"));
import { runWorker } from "../worker/worker-source.ts";
import { strictly } from "../worker/worker-harness.ts";
import { contract, differing } from "../contracts/contracts.ts";

export const root = new URL("../..", import.meta.url);
export const FORM = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c",
  "import json, sys; sys.path.insert(0, sys.argv[1]); import llm; print(json.dumps(llm.FORM))", python()],
{ cwd: fileURLToPath(root) }).toString());
// T229: "linear", the linear-attention layers of a Qwen3.5 (null where there are none); T237: "rotated", the basis the
// matrices are stored in (null: the model's own), whose signs and rotated inputs footprint() counts; T260: "convolution",
// the convolution layers of an LFM2 (null where there are none), which keep a few rows and no keys and values; T359:
// "kinds", the rows a file holds in a kind of their own (null where there are none; T363.5: of llama.cpp's blocks where
// a conversion kept a GGUF's, whose kernels' tables and activations footprint() counts, with Python's count of the
// weights that are still the dtype's: dtype_weights()); T363: "tiled", the order of the columns of a linear-attention
// layer's output matrix (null but in such a file: an array of a token's frame more, T363.5); T331: "wide" and "double", a
// Gemma 4's layers of wider heads and of an FFN twice as wide (null where there are none; footprint() reads them from
// T331.2, and until then no plan of a Gemma 4 is made: engine/plan.py); T330: "kv_shared", the layers that read another's
// keys and values (the same); T329: "per_layer", the width of every layer's input of its own table (0 where there is none)
export const context = vm.createContext({
  self: { navigator: {}, location: { search: "" }, crossOriginIsolated: false },
  console, performance, URL, TextDecoder, TextEncoder, setTimeout, clearTimeout, WebAssembly, Atomics, postMessage() {},
  // (this realm's, which the memories below are made in: worker.js asks whether a memory is shared with instanceof)
  SharedArrayBuffer,
});
runWorker(context);
export const counted: any[] = [];
export let destroyed = 0;
export const getDestroyed = () => destroyed;
export const resetDestroyed = () => { destroyed = 0; };
context.stand = {
  forward: {
    ...forward,
    footprint: (...args: any[]) => {
      counted.push(args);
      return forward.footprint(...args);
    },
    // a shared memory where one is asked for, unless the test refuses it (T130), or gives it at a lowered maximum (in pages: as
    // weightsMemory() marks a memory it made at its second or third try, the review of T130); what was made is written down
    weightsMemory: (size: any, { shared }: any = {}) => {
      (context.made ??= []).push(shared ? "shared" : "plain");
      if (shared && context.refuseShared) throw new Error("no shared memory here");
      if (!shared) return { memory: new WebAssembly.Memory({ initial: 1 }), base: 0 };
      const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
      if (context.sharedMaximum !== undefined) Object.assign(memory, { maximum: context.sharedMaximum, limited: true });
      return { memory, base: 8192 };
    },
    growMemory() {},
  },
  // with ?without=kernels: the checkpoint in a Python bytearray
  pyodide: { globals: { get: () => () => ({ destroy: () => destroyed++, getBuffer: () => ({ data: new Uint8Array(8), release() {} }) }) } },
};
vm.runInContext(strictly("forwardModule = stand.forward; pyodide = stand.pyodide; jsKernels = { relaxed: true }; " +
  "llm = { KV_START: 256, OUTLIER_CHANNELS: 8, dtype_weights: () => 123456 }; roundBegan([]);"), context);
export const proxy = (value: any) => ({ toJs: () => value, destroy() {} });
export const opened = (header: number[], form: any, dtype = "int8") => {
  counted.length = 0;
  const into = vm.runInContext(strictly("checkpointSink()"), context);
  into.sink.open(600e6, proxy(header), dtype, proxy(form));
  assert.equal(counted.length, 1, "sink.open() did not size the memory by footprint()");
  const [header2, size, options] = counted[0];
  assert.deepEqual([...header2], header);
  assert.equal(size, 600e6);
  assert.equal(options.dtype, dtype);
  for (const key of Object.keys(FORM)) assert.equal(options[key], form[key], `${key} of the form did not reach footprint()`);
  return into;
};

export { assert, execFileSync, vm, fileURLToPath, workersStandIn, contract, differing, python, runtimeUrl, runWorker, strictly };
