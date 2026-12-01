// T760: shared helpers split from tests/runtime/layer-parts-check.ts
// tests/runtime/layer-parts-check.ts (T375.3): the parts the engine chooses as it is made, each by itself with stand-ins for
// its neighbours: the three kinds of layers (src/runtime/forward/attention.ts, linear.ts, convolution.ts), the two
// FFNs (ffn.ts) and the cache of the keys and values (cache.ts). No engine, no model, no kernels, no Pyodide: a few
// bytes of memory, kernels that write down what they are asked, and the phases and matmuls written down the same.
// Node only, under a second, in the light suite.
//
//   node tests/runtime/layer-parts-check.ts
//
// What it sees of each kind: what it puts in a token's frame and says it keeps besides, of what sizes the model
// (T375.5: sizes.ts's Sizes, the plan's or the form's), and what it says of a form (which layers are its own, its
// widths); that it takes its tensors by their names and of the memory what it said it keeps; a step of several tokens (what goes out as matmuls and phases, in what order, at what
// addresses); that position 0's clear() empties its state and nothing else; that a kind which keeps keys and values
// has no clear(); and that a plan without a kind's numbers is refused as the kind is asked.
// What it does not see: the numbers (tests/contracts/plan-facts-check.ts and tests/runtime/forward-check.ts hold the engine to NumPy).
import { runtimeUrl } from "../tree.ts";


const { attention } = await import(runtimeUrl("forward/attention.js"));
const { linear } = await import(runtimeUrl("forward/linear.js"));
const { convolution } = await import(runtimeUrl("forward/convolution.js"));
const { gatedFfn, plainFfn } = await import(runtimeUrl("forward/ffn.js"));
const { keyValueCache } = await import(runtimeUrl("forward/cache.js"));
const { LAYER_KINDS } = await import(runtimeUrl("forward/kinds.js"));
const { perLayer } = await import(runtimeUrl("forward/perlayer.js"));
const { KIND } = await import(runtimeUrl("jobs.js"));

// ---- the stand-ins
// a memory of a few pages: alloc() takes 64-byte lines of it from 4096 on, and the views are read each time (the test
// swaps the buffer for a larger one as a WebAssembly memory does when it grows)
function memoryOf(bytes = 1 << 20) {
  let buffer = new ArrayBuffer(bytes), top = 4096;
  const taken: [number, number][] = [];
  return {
    taken,
    alloc(size: number) {
      const at = top;
      top += Math.ceil(size / 64) * 64;
      if (top > buffer.byteLength) {
        const larger = new ArrayBuffer(2 * top);
        new Uint8Array(larger).set(new Uint8Array(buffer));
        buffer = larger;
      }
      taken.push([at, size]);
      return at;
    },
    get F() { return new Float32Array(buffer); },
    get U() { return new Uint8Array(buffer); },
    get H() { return new Uint16Array(buffer); },
  };
}
// what a part is handed: the tensors the model has (a matrix is its name, a vector an address of its own), the frame
// (every name an address, S apart), and everything asked of the kernels, of matmuls() and of phase() in said, in order
// (sizes: what sizes the model, as the kind's frame() and state() are asked with)
function coreOf(plan: Record<string, unknown>, { has = [], cache, sizes }: { has?: string[]; cache?: unknown; sizes?: unknown } = {}) {
  const said: [string, ...any[]][] = [], room = memoryOf();
  const vectors = new Map<string, number>(), names = ["x", "xb", "xb2", "q", "kNow", "vNow", "before", "hb", "hb2", "gate", "mixed", "conv", "z", "work", "att", "tiled"];
  const at = Object.fromEntries(names.map((name, i) => [name, 1000 * (i + 1)]));
  const core = {
    plan, sizes, eps: 1e-5, room, at, S: 100000, cache, said,
    k: new Proxy({}, { get: (_, name: string) => (...args: unknown[]) => { said.push([name, ...args]); return 0; } }),
    matrix: (name: string) => (has.includes(name) ? { name } : null),
    floats: (name: string) => (has.includes(name) ? (vectors.has(name) ? vectors.get(name)! : vectors.set(name, 7e6 + 1e5 * vectors.size).get(name)!) : 0),
    matmuls: (input: number, count: number, list: [{ name?: string } | null, number, number, number][]) => said.push(["matmuls", input, count, ...list.map(([m, out, stride, l]) => [m?.name, out, stride, l])]),
    phase: (jobs: unknown[]) => said.push(["phase", ...jobs]),
  };
  return { core, said, room, at, vector: (name: string) => vectors.get(name)! };
}
const names = (said: [string, ...unknown[]][]) => said.map(([name]) => name);
const S = 100000;

export { attention, linear, convolution, gatedFfn, plainFfn, keyValueCache, LAYER_KINDS, perLayer, KIND, memoryOf, coreOf, names, S };
