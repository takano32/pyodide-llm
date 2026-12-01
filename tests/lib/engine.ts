// The engine as the page runs it, for the tests and measurements that run in Node (T93): Pyodide with
// llm.py and the sampling kernels, and the forward pass in src/runtime/forward.js on a WebAssembly memory of its
// own. Python gets one function for it:
//
//   kernel_llama(checkpoint, tokenizer, **options)
//
// which is Llama(checkpoint, tokenizer, kernels="simdkernel.so", **options) as it used to be: the checkpoint (bytes)
// is copied into the memory of forward.js. With "kernels" in disable it is the NumPy engine, as on the page. And
//
//   kernel_llama_file(path, tokenizer, **options)
//
// reads a checkpoint file of this machine straight into the memory of forward.js, never into Pyodide's: a model of
// gigabytes does not fit Pyodide's heap as a file and as bytes besides (T100).
import fs from "node:fs";
import { loadPyodide } from "pyodide";
import { forwardUrl } from "./bundle.ts";
import { built, placeKernels, placePython, treeOf } from "../tree.ts";
// (T367.3.1: the sources' forward.js, or with ENGINE_FROM=dist the one a build wrote: tests/bundle.ts. Python, the
// sampling kernels and the kernels forward.js compiles are the tree's either way.)
export const forwardFrom = forwardUrl();
if (process.env.ENGINE_FROM === "dist") console.log(`engine: forward.js as built, ${forwardFrom.pathname.slice(treeOf().root.length)}`);
const { compileKernels, compileBlocks, external, weightsMemory } = await import(forwardFrom);

// shared: false gives the memory the page has where it is not cross-origin isolated (one thread, float32 keys)
// wide (T101): a 64-bit memory and the kernels built for it, whatever the size of the model
export async function pyodideWithEngine({ shared = true, wide = false } = {}) {
  const pyodide = await loadPyodide();
  await pyodide.loadPackage("numpy", { messageCallback: () => {} });
  placePython(pyodide, treeOf());
  placeKernels(pyodide, treeOf());
  // a shared memory, as the page has where it is cross-origin isolated (since T93 stage 3, the usual case), so that
  // what these tests run is what the page runs: forward.js keeps an int8 model's keys and values in float16 there
  // (T110). No software threads are started: those are tests/runtime/threads-check.ts's.
  // A page that is not cross-origin isolated has no SharedArrayBuffer at all, where Node always has one: without
  // this, forward.js threw a ReferenceError on every int8 model there (?coi=off, T113's reload without the service
  // worker) and no test saw it (the review of 2026-09-25)
  if (!shared) Reflect.deleteProperty(globalThis, "SharedArrayBuffer");
  const variant = (shared ? "shared" : "plain") + (wide ? "64" : "");
  const kernels = compileKernels(fs.readFileSync(built(`simdkernel_${variant}.wasm`)), fs.readFileSync(built(`simdkernel_relaxed_${variant}.wasm`)), wide);
  // (T363.5: and the kernels of llama.cpp's blocks beside them, which the page fetches for a model with such rows)
  kernels.blocks = compileBlocks(fs.readFileSync(built(`blockkernel_${variant}.wasm`)), fs.readFileSync(built(`blockkernel_relaxed_${variant}.wasm`)));
  // a checkpoint (Python bytes) copied into a memory of forward.js, as what Llama(backend=) takes. halfKeys: the type of
  // the keys and values the worker would hand the engine (external's, T160, T130); left out (None), the engine's own
  pyodide.globals.set("outside", (data: { getBuffer: (t: string) => { data: Uint8Array; release: () => void } }, halfKeys: unknown) => {
    const view = data.getBuffer("u8");
    const size = view.data.length;
    const { memory, base } = weightsMemory(size, { shared, wide });
    new Uint8Array(memory.buffer, base, size).set(view.data);
    view.release();
    return external({ memory, base, size, kernels, halfKeys });
  });
  pyodide.globals.set("outside_file", (file: string) => {
    const size = fs.statSync(file).size;
    const { memory, base } = weightsMemory(size, { shared, wide });
    const fd = fs.openSync(file, "r");
    for (let offset = 0; offset < size;) {
      offset += fs.readSync(fd, new Uint8Array(memory.buffer, base + offset, Math.min(64 << 20, size - offset)), 0, Math.min(64 << 20, size - offset), offset);
    }
    fs.closeSync(fd);
    return external({ memory, base, size, kernels });
  });
  pyodide.runPython(`
import llm

def kernel_llama(checkpoint, tokenizer, half_keys=None, **options):
    """The engine as the page runs it: the forward pass in forward.js, the sampling on simdkernel.so (T93)."""
    if "kernels" in tuple(options.get("disable", ())):
        return llm.Llama(checkpoint, tokenizer, kernels="simdkernel.so", **options)
    return llm.Llama(None, tokenizer, kernels="simdkernel.so", backend=outside(checkpoint, half_keys), **options)

def kernel_llama_file(path, tokenizer, **options):
    """The same with the checkpoint read from a file of this machine into the memory of forward.js directly."""
    return llm.Llama(None, tokenizer, kernels="simdkernel.so", backend=outside_file(path), **options)
`);
  return { pyodide, kernels };
}
