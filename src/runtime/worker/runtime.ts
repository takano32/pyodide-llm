import { hasJspi } from "../jspi.ts";
const hasWebNN = () => typeof navigator !== "undefined" && "ml" in navigator;
// worker/runtime.ts (T378.3): what this visit's worker finds once and every load reads: the runtime (Pyodide, the
// engine's Python, the kernels, forward.ts), what the page's URL fixes for the visit, WebGPU and its adapter. This module alone
// sets these (init(), and the adapter as it comes): the others read the names, and ask for the runtime (runtimeAsked)
// or wait for it (runtimeReady).
// A module of worker.ts; it takes its neighbours' names by static imports, and a bundler links them (T367.3).

import { built } from "../built.ts";
import type { Built } from "../built.ts";
import { resolvePyodideVersion, pyodideSteps, placePython } from "./pyodide.ts";
import { since, took } from "./clock.ts";
import { wentWithout } from "./outdated.ts";
import { kindOf, told } from "../failure.ts";
import type { EngineWindow, Pyodide, PyodideModule } from "../contracts/python.ts";
import type { Force } from "../contracts/gpu/protocol.ts";
import type * as Forward from "../forward.ts";
import type { Adapter, Compiled } from "../forward.ts";

// (T368.3: these two are there once the runtime is ready, which every load waits for: their types say that state.
// forward.ts may not come, no WebAssembly SIMD or its file gone: forwardModule is undefined then, and jsKernels null)
export let pyodide: Pyodide, llm: EngineWindow;
// the WASM SIMD kernels that llm.py loads with ctypes (the sampling, a conversion's quantizer and readers):
// their path in Pyodide's file system, or undefined
export let pythonKernels: string | undefined;
// T93: the forward pass in JavaScript (forward.ts) and its kernels, compiled once
export let forwardModule: typeof Forward | undefined, jsKernels: Compiled | null | undefined;
// T93 stage 2: the kernels for a shared memory (only where the page is cross-origin isolated)
export let sharedKernels: Compiled | null | undefined;
// T101: the kernels for a 64-bit memory, for a model past 4 GiB ({ plain, shared }), where the browser has Memory64
export let wideKernels: { plain: Compiled | null; shared: Compiled | null } | undefined;
// T475: where a kernel of a 64-bit memory did not come because the site was updated since this page was opened, that
// failure (updated.ts's), which a model past 4 GB is refused with in place of "no 64-bit memory here"
export let wideUpdated: unknown;
// ?wide=on: a 64-bit memory for every model, to try that path on a small one (measuring, tests), as ?offline=on says
export let forceWide = false;
// ?gpuTest= (T148, T156; the tests only): what a fallback adapter is taken for (hasWebGpu's comment below)
export let gpuForce: Force = {};
// ?bench= (T45): the page measures the CPU's combinations, and no GPU starts beside them
export let benchPage = false;
// T107: ?hfParts=<MiB>&hfConnections=<N> fix the two, to measure; the page offers no way to them
const HF_CONNECTIONS = 6;
export let hfPartBytes = 0, hfConnections = HF_CONNECTIONS;  // 0: not fixed, decided per file from its first part
// when Pyodide became usable, to tell that first model from the ones chosen afterwards
export let pyodideAt = 0;
// T156: the adapter, asked for before a model is loaded ({ fallback, limits } or null): whether a model the device
// cannot hold twice goes on the GPU alone is decided before its bytes come (forward.ts's weightsPlace, gpuOnlyUnfit)
export let gpuAdapter: Adapter | null = null;
// init() as a promise: every load waits for it, also the one that replaces the first
let initialized: Promise<void> | undefined;
// T969.3: unified Pyodide runtime state (zero-Pyodide bypass retired)
let pyodideLoaded = false;

// T148: a prompt's tokens through the layers on the GPU (gpu.ts) by default, wherever this worker has WebGPU and
// forward.ts can put the model there, and the GPU is faster than the CPU here (AGENTS.md's policy 9: no option).
// ?gpuTest=on, for the tests only: a fallback adapter (SwiftShader, the only WebGPU of CI) taken as a GPU, and every
// block of a prompt it can take given to it (its speed is no GPU's: the tests look at its numbers, not at its time),
// and the first right shader of the matrices taken untimed (SwiftShader timed Llama 3.2 1B's past gpu.ts's 180 s)
export const hasWebGpu = Boolean(self.navigator?.gpu);
// T156: the adapter as it is asked for, by init() (T641.8: no longer as this module is imported): a load waits for it
// (weights.ts's loadBegan()), and every load asks for the runtime first (worker.ts's loadOf()). Before that, nothing
export let adapterAsked: Promise<void> | undefined;
// (and its key, T148's: what the page kept of the model on this device holds only for the same, shaders.ts's deviceKey)
function askAdapter(): Promise<void> {
  if (!hasWebGpu) return Promise.resolve();
  return navigator.gpu.requestAdapter().then(async (adapter) => {
    if (!adapter) return;
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    // (T232, packed: WGSL's packed int8 dot, which ternary weights are multiplied with on the GPU)
    gpuAdapter = { fallback: Boolean(adapter.info?.isFallbackAdapter ?? ("isFallbackAdapter" in adapter && adapter.isFallbackAdapter)),
      limits: { maxStorageBufferBindingSize, maxBufferSize },
      packed: Boolean(navigator.gpu.wgslLanguageFeatures?.has("packed_4x8_integer_dot_product")) };
    try {
      const wgsl = await import("../shaders/key.ts");
      // (T232: a model of ternary weights has a key of its own, with its shaders: gpu.ts says that one; T547.3.7: and a
      // model of llama.cpp's blocks one, with theirs. T623: the three in one, by the shaders of a model's own)
      gpuAdapter.keys = { plain: wgsl.deviceKey(adapter), ternary: wgsl.deviceKey(adapter, adapter, "ternary"), blocks: wgsl.deviceKey(adapter, adapter, "blocks") };
    } catch (error) {
      // no key: nothing the page kept of this device holds (a model on the GPU alone is weighed again)
      console.warn(`gpu: no key of this device (${told(error)}): what the page kept of it is not used`);
    }
  }).catch((error) => {
    // (T380.2: said. What was found of the adapter before it failed stays; with none, no model goes on the GPU)
    console.warn(`gpu: the adapter could not be asked for (${told(error)}): no GPU on this visit`);
  });
}

// The WASM SIMD kernels (kernels/*.ts), which llm.py loads with ctypes. They are optional: without
// them, or with ?kernel=off, NumPy does the math, several times slower. They are read even with ?kernel=off: the
// switches say what is used (request.ts's switchesNow()), and the benchmark's rounds with the kernels need them there (T119: its
// "everything" round sampled on NumPy after the page's switch had turned them off, and said nothing).
// (T463: a function of its own, which tests/worker/worker-parts-check.ts runs on a made-up network)
async function placeKernels() {
  // (T644.2: the one module; Python's kernels are the sampling's and the converter's, and none of them is relaxed.
  // Also where it is gone, T367.4: NumPy answers, and T439: where the site was updated the page is told why it is
  // slower; any other failure goes on to NumPy saying nothing, as it did. T442: a body cut short as well, as where it
  // did not come: that ended the start before)
  const kernel = await built("simdkernel.so").then((res) => res.arrayBuffer()).catch((error) => void wentWithout(error));
  if (kernel && kernel.byteLength > 0) {
    try {
      pyodide.FS.writeFile("/home/pyodide/simdkernel.so", new Uint8Array(kernel));
      pythonKernels = "/home/pyodide/simdkernel.so";
    } catch (error) {
      console.warn(`kernels: could not write simdkernel.so (${told(error)}): Python runs NumPy`);
    }
  }
}

// The kernels of every memory this visit may make (T93, T101), compiled once forward.ts is here (forwardModule).
// (T490: a function of its own, which a check can run in the worker's context)
async function compileKernelsHere() {
  // one build of the kernels: simdkernel_<kind>.wasm and simdkernel_relaxed_<kind>.wasm, or null
  const build = async (kind: "plain" | "shared" | "plain64" | "shared64", wide = false) => {
    const [plain, relaxed] = await Promise.all(([`simdkernel_${kind}.wasm`, `simdkernel_relaxed_${kind}.wasm`] satisfies Built[]).map((name) =>
      built(name).then((res) => res.arrayBuffer()).catch((error) => {
        // (T439: the kernels of a 64-bit memory are no slower path: without them a model past 4 GB is refused, T475:
        // by the site's update where that is why)
        if (!wide) void wentWithout(error);
        else if (kindOf(error) === "updated") wideUpdated ??= error;
        return null;
      })));
    return plain && forwardModule ? forwardModule.compileKernels(plain, relaxed, wide) : null;
  };
  jsKernels = await build("plain");
  // (T490: on their own as well: a shared build that does not compile leaves the plain one, one thread on a memory that
  // is not shared; in the caller's one try it lost every kernel and ran NumPy)
  if (jsKernels && self.crossOriginIsolated) {
    try {
      sharedKernels = await build("shared");
    } catch (error) {
      console.warn(`kernels: the kernels of a shared memory did not compile (${told(error)}): one thread`);
      sharedKernels = null;
    }
  }
  // T101: on their own, so that a browser that says it makes 64-bit memories and then cannot compile their kernels
  // (Playwright's WebKit did, 2026-09-25) keeps the 32-bit ones: in the same try it lost every kernel and ran NumPy
  if (jsKernels && forwardModule?.memory64()) {
    try {
      wideKernels = { plain: await build("plain64", true), shared: self.crossOriginIsolated ? await build("shared64", true) : null };
    } catch {
      wideKernels = undefined;
    }
  }
}

// T462: how the runtime's two modules from elsewhere are taken: Pyodide's loader by its URL (pyodide.ts's
// pyodideSteps()), and forward.ts (its failure told as the site's update where that is why: T439). A check in Node
// hands its own (tests/worker/worker-init-check.ts: a made-up Pyodide, and forward.ts as Node imports it), where these imports
// are none a vm runs
type Starts = { pyodide: (url: string) => Promise<PyodideModule>; forward: () => Promise<typeof Forward> };
const STARTS: Starts = {
  pyodide: (url) => import(/* @vite-ignore */ url),
  forward: () => import("../forward.ts").catch((error) => {
    void wentWithout(error, import.meta.url);
    throw error;
  }),
};

// T653: the site no longer serves these two checkpoints (their entries take Hugging Face's files), and nothing else
// asks for their parts: what a visit kept of them in sources.ts's MODEL_CACHE ("models-v2") would stay on its disk
const REMOVED_CHECKPOINTS = ["llm-jp-3-150m.f16", "stories42M.f32"];
async function dropRemovedParts() {
  if (typeof globalThis.caches?.open !== "function") return;
  try {
    const cache = await globalThis.caches.open("models-v2");
    for (const request of await cache.keys()) {
      const path = new URL(request.url).pathname;
      if (REMOVED_CHECKPOINTS.some((name) => path.includes(`/models/${name}.`))) await cache.delete(request);
    }
  } catch (error) {
    // Best-effort cleanup of retired cached model parts; ignore storage errors.
    console.debug("dropRemovedParts:", error);
  }
}

async function init(search: string, starts: Starts) {
  const started = performance.now();
  // (T641.8: the two this worker began as its modules were imported, now with its first load: before anything awaits)
  adapterAsked = askAdapter();
  // what an earlier version of the page stored (sources.ts's MODEL_CACHE is the one now)
  globalThis.caches?.delete("models-v1").catch(() => {});
  void dropRemovedParts();
  const asked = new URLSearchParams(search);
  hfPartBytes = 0;
  hfConnections = HF_CONNECTIONS;
  const parts = Number(asked.get("hfParts")), connections = Number(asked.get("hfConnections"));
  if (parts >= 1 && parts <= 64) hfPartBytes = Math.round(parts * 1024 * 1024);
  if (connections >= 1 && connections <= 32) hfConnections = Math.floor(connections);
  forceWide = asked.get("wide") === "on";
  // (T156: ?gpuTest=only, the tests' too: a model the GPU can take on the GPU alone, whatever its size)
  const gpuTestParam = asked.get("gpuTest"); gpuForce = gpuTestParam === "on" || gpuTestParam === "only" ? { fallback: true, always: true, quick: true, only: gpuTestParam === "only" } : {};
  benchPage = asked.has("bench");
  // T872.2.1: start forward.ts + WASM kernel compilation in parallel with Pyodide startup
  // so native WASM kernels are ready independently without blocking on Pyodide.
  const nativeForward = forwardReady(starts);
  // T367.2: the engine's Python (a window and its parts, T348) is one archive, engine.zip, of this worker's
  // build (built.ts). It is small and of this site, so it is asked for now, beside Pyodide, and is there when that is ready.
  const engine = built("engine.zip").then((res) => res.arrayBuffer());
  engine.catch(() => {});  // (it is awaited below: a load that ends before that leaves no unhandled rejection)
  const version = await resolvePyodideVersion(search);
  pyodide = await pyodideSteps(version, starts.pyodide);

  await placePython(pyodide, engine, "engine.zip");
  llm = pyodide.pyimport("llm");

  await Promise.all([placeKernels(), nativeForward]);
  took("pyodide", since(started));
  pyodideAt = performance.now();
}

// T363.5: the kernels of llama.cpp's blocks (blockkernel_*.wasm, kernels/blocks.ts), beside every build of the kernels
// this visit has. They are fetched when a model with rows of such types is first loaded, and by no other visit: every
// build there is, since which of them the model runs on is known only once its header is (the memory it takes), in the
// middle of a conversion that cannot wait. Without them such a model does not run, and there is no slower path in
// their place: a fetch that fails fails the load, as the site having been updated where that is why (built())
let blocksAsked: Promise<void> | undefined;
export function blockKernels() {
  blocksAsked ??= Promise.all(([[jsKernels, "plain"], [sharedKernels, "shared"], [wideKernels?.plain, "plain64"], [wideKernels?.shared, "shared64"]] as const).map(async ([compiled, kind]) => {
    if (!compiled || compiled.blocks) return;
    const [plain, relaxed] = await Promise.all(([`blockkernel_${kind}.wasm`, `blockkernel_relaxed_${kind}.wasm`] satisfies Built[]).map((name, i) =>
      (i && !compiled.relaxed ? null : built(name).then((res) => res.arrayBuffer()))));
    if (plain && forwardModule) compiled.blocks = forwardModule.compileBlocks(plain, relaxed);
  })).then(() => {}).finally(() => {
    blocksAsked = undefined;  // (a build that has them is not asked again; one that failed is, by the next load of such a model)
  });
  return blocksAsked;
}

/** A load was asked for: the runtime starts with the first one (the model downloads while Pyodide loads), from what
 * the page's URL said, and is the same promise for every later one */
export function runtimeAsked(search: string, starts = STARTS) {
  if (!initialized) {
    // T1324: clear cached initialization promise on rejection so a subsequent retry can recover
    // cleanly while still coalescing concurrent callers during an in-flight or succeeded init.
    const attempt: Promise<void> = init(search, starts).then(
      () => { pyodideLoaded = true; },
      (error) => {
        if (initialized === attempt) initialized = undefined;
        throw error;
      },
    );
    initialized = attempt;
  }
  return initialized;
}
let forwardInitialized: Promise<void> | undefined;
/** T872.2.1: load forward.ts and compile WASM kernels independently of Pyodide. */
export function forwardReady(starts = STARTS) {
  if (forwardModule && jsKernels !== undefined) return Promise.resolve();
  forwardInitialized ??= (async () => {
    try {
      forwardModule = await starts.forward();
      await compileKernelsHere();
    } catch (error) {
      console.warn(`kernels: forward.js and its kernels did not start (${told(error)}): the engine runs NumPy`);
      jsKernels = null;
    }
  })();
  return forwardInitialized;
}
/** The runtime as a promise, which a load waits for (undefined before any was asked for) */
export const runtimeReady = () => initialized;
/** T806.3: whether the lazy Pyodide gate has completed initialization. */
export const pyodideGateLoaded = () => pyodideLoaded;

/** T701/T102/T103: probe optional browser JSPI and WebNN capabilities on demand. */
export const optionalCapabilities = () => ({ jspi: hasJspi(), webnn: hasWebNN() });
