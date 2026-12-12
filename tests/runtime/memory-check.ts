// T130 (the review of 2026-10-01): three things of the KV cache and of what createForward puts after the checkpoint that no
// other test holds to the byte, on forward.js's own createForward() with kernels that do nothing (no Pyodide, no built
// kernels: Node alone, with the native Python for the engine's own placing of the tensors, as worker-sink-check.ts has it):
//   (1) the cache grows in place and loses no byte it holds. Every position of every layer's keys and values is written
//       with a number of its own as the engine writes a token (the kernel that adds the biases says it: add_inplace on
//       the key and the value), and after every token the cache is read back whole: through the doublings from a small
//       start, a last one that is no doubling (a context that is no power of two times the start), one layer or several,
//       keys and values in float32 or float16. A block moved to the wrong place, or written over before it moved, is read
//       back as another position's number.
//   (2) footprint() is an upper bound of what createForward allocates after the checkpoint at the end of its whole
//       context, and a close one (the megabyte it adds for alignment, and the page the memory grows by): for every kind
//       of model (a key for every head and grouped-query, biases, heads of another size than dim / heads, GPT-2, GPT-NeoX),
//       int8, six bits, float16 and float32, with and without relaxed SIMD, on a shared memory (its base, and the type of
//       the keys and values keysInHalf says) and on a plain one. T229's review: and a Qwen3.5's hybrid attention, whose
//       linear layers keep a state (in count + 1 places, T285) and no keys and values (a small one with a state that outweighs the rest, the
//       0.8B whole, four layers of the 27B's shape). The worker sizes the memory by footprint(); an engine
//       that put more after the checkpoint than it counted runs out of memory near the end of its context.
//   (3) the memory of a cache that doubles never holds more than the whole context's: it has the size footprint() counts
//       when the last doubling is done (a memory does not shrink, so what it held at its largest is what it holds). The cache
//       before T130 held 1.5 times the context at the last doubling, and a model at the edge of a 32-bit memory (Qwen2.5 3B:
//       3.89 GiB) ran out of memory there.
//   (4) a shared memory that the browser refuses leaves a plain one that holds what the worker sized the shared one for: of
//       the models of the list that are near an edge and two a visitor can open with ?hf=, the plain engine fits a 32-bit
//       memory wherever the shared one did, and a 64-bit memory (16 GiB) wherever pastWide(), asked with the shared size, let
//       it pass (T130: the type of the keys and values on the plain memory, in footprint()).
//   node tests/runtime/memory-check.ts [--forward <another forward.js, to see a broken one fail>]     (PYTHON=.venv/bin/python)
// A forward.js of another place needs jobs.js and its modules (forward/) beside it (it imports them by its own address).
import assert from "node:assert/strict";
import path from "node:path";
import { workers, ended } from "../fakes/worker.ts";
import { plans } from "../lib/plans.ts";
import { runtime, runtimeUrl } from "../tree.ts";

const root = new URL("../..", import.meta.url);
const args = process.argv.slice(2);
const forwardFile = args.includes("--forward") ? path.resolve(args[args.indexOf("--forward") + 1]) : runtime("forward.js");
const { createForward, footprint, keysInHalf, needsWide, pastWide } = await import(forwardFile);
const { CONTROL_BYTES } = await import(runtimeUrl("jobs.ts"));
const PAGE = 65536, MiB = 2 ** 20;
let began = performance.now();
const seconds = () => { const was = began; began = performance.now(); return `${((began - was) / 1000).toFixed(1)} s`; };

const { plansOf, planOf, FORM, empty, nothing } = plans(root);
// T260: the convolution layers of the LFM2 shapes below (llm.convolution_form()): the 350M's 16 layers (the 700M's and
// the 1.2Bs' too), the 230M's 14, and eight layers of four taps
const CONVOLUTION_350M = { layers: "ccaccaccacacacac", taps: 3 };
const CONVOLUTION_230M = { layers: "ccacacacacacac", taps: 3 };
const CONVOLUTION_SMALL = { layers: "ccaccaca", taps: 4 };
// T229: the linear-attention layers of the Qwen3.5 shapes below (llm.linear_form())
const LINEAR_SMALL = { every: 4, key_heads: 8, value_heads: 16, key_dim: 128, value_dim: 128, conv: 4 };
const LINEAR_08B = { every: 4, key_heads: 16, value_heads: 16, key_dim: 128, value_dim: 128, conv: 4 };
const LINEAR_27B = { every: 4, key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128, conv: 4 };
// T237: a rotated basis is a block and the signs of every width (footprint() counts them by their widths; what they are is no
// matter here)
const ROTATED = { block: 1024, signs: { 5120: "", 6144: "", 17408: "" } };
const ROTATED_SMALL = { block: 64, signs: { 256: "", 512: "" } };

const engineOn = (p: { size: number }, plan: { relaxed?: boolean }, { base, memory, halfKeys, kernels = nothing, gpu }: { base: number; memory: WebAssembly.Memory; halfKeys: boolean; kernels?: () => unknown; gpu?: unknown }) =>
  createForward({ memory, base, size: p.size, kernels: { plain: empty, relaxed: plan.relaxed ? empty : null, wide: false }, plan, halfKeys, gpu, wrap: kernels });
const plainMemory = (p: { size: number }, base: number) => new WebAssembly.Memory({ initial: Math.ceil((base + p.size) / PAGE) + 1 });
// a shared memory with room for the checkpoint and what the engine puts after it (the GPU's way into the engine wants one)
const sharedMemory = (p: { size: number }, bound: number) => new WebAssembly.Memory({ initial: Math.ceil((CONTROL_BYTES + p.size) / PAGE) + 1,
  maximum: Math.ceil((CONTROL_BYTES + p.size + bound + 2 * MiB) / PAGE) + 2, shared: true });
// the GPU's worker, that says nothing but that it ended when it was stopped: the engine puts aside the place its keys and
// values of a block come back through (and its rows) as it starts it
const silentGpu = () => workers({ answer: ended }).factory();

// half to float, exactly (forward.js's own)
function halfToFloat(h: number) {
  const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 0x1f, fraction = h & 0x3ff;
  if (exponent === 0) return sign * fraction * 2 ** -24;
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
}

// ---- (1) the cache grows in place
{
  const shapes = [];
  for (const layers of [1, 2, 3]) for (const kvHeads of [2, 4]) for (const seqLen of [19, 33, 70]) {
    for (const dtype of ["float32", "int8"]) shapes.push({ header: [64, 128, layers, 4, kvHeads, 100, seqLen], form: { ...FORM, bias: true }, dtype });
  }
  let runs = 0, positions = 0;
  for (const p of plansOf(shapes)) {
    const [, , layers, , kvHeads, , seqLen] = p.header, kvDim = kvHeads * p.head_size;
    // float32 keys and values in a float32 file's engine; float16 and float32 in an int8 file's (what the worker hands it)
    for (const halfKeys of p.keep_int8 ? [false, true] : [false]) {
      for (const start of [4, 8, 16]) {
        const memory = plainMemory(p, 64);
        // a number of its own for every (side, layer, position, value): below 31744 where float16 keeps it (3 layers of
        // 70 positions of 64 values, twice: 26880)
        const id = (side: number, l: number, pos: number, i: number) => ((side * layers + l) * seqLen + pos) * kvDim + i;
        let calls = 0, pos = 0;
        const kernels = () => new Proxy({
          // a layer's calls of add_inplace, as a token goes through it with biases: q, k, v, then the two residual adds. The
          // key and the value are written here, where the engine will take them into the cache
          add(dst: number, _src: number, n: number) {
            const call = calls++, l = Math.floor(call / 5), j = call % 5;
            if (j === 1 || j === 2) {
              const F = new Float32Array(memory.buffer);
              for (let i = 0; i < n; i++) F[dst / 4 + i] = id(j - 1, l, pos, i);
            }
          },
          // the float16 of a key and a value: the number as it is, to read back as the half it is
          to_f16(dst: number, src: number, n: number) {
            const F = new Float32Array(memory.buffer), H = new Uint16Array(memory.buffer);
            for (let i = 0; i < n; i++) H[dst / 2 + i] = F[src / 4 + i];
          },
        }, { get: (target, name) => (target as Record<string | symbol, unknown>)[name] ?? (() => 0) });
        const engine = engineOn(p, planOf(p, { kvStart: start }), { base: 64, memory, halfKeys, kernels });
        for (pos = 0; pos < seqLen; pos++) {
          calls = 0;
          engine.forward(7, pos, false);
          const { keys, values } = engine.keysAndValues(0, pos + 1);
          const count = pos + 1;
          for (const [side, got] of [[0, keys], [1, values]]) {
            for (let l = 0; l < layers; l++) for (let t = 0; t < count; t++) for (let i = 0; i < kvDim; i++) {
              const want = halfKeys ? halfToFloat(id(side, l, t, i)) : id(side, l, t, i), at = (l * count + t) * kvDim + i;
              if (got[at] !== want) {
                assert.fail(`${p.dtype} file, ${halfKeys ? "float16" : "float32"} keys and values, ${layers} layers, ${kvHeads} keys and values of 16, a cache ` +
                  `starting at ${start} of ${seqLen} positions: after the token at ${pos}, the ${side ? "value" : "key"} of layer ${l} at position ${t} ` +
                  `(${i}) is ${got[at]}, not ${want}`);
              }
            }
          }
          positions++;
        }
        engine.release();
        runs++;
      }
    }
  }
  console.log(`ok: the cache grows in place without losing a byte (${runs} engines of 1 to 3 layers, ${positions} tokens each read back whole: ` +
    `starts of 4, 8 and 16, contexts of 19, 33 and 70, float32 and float16; ${seconds()})`);
}

// ---- (2) footprint() holds what createForward allocates
{
  const big = (name: string, header: number[], form: Record<string, unknown> = {}, dtypes = ["int8", "int6"], loose = false) => dtypes.map((dtype) => ({ name, header, form: { ...FORM, ...form }, dtype, loose }));
  // models that are small in everything but their context and their vocabulary (20000 words: what grows with it, the logits,
  // the corrections of the classifier and the columns of its outlier channels, is 0.1 to 0.6 MiB each, not lost in the
  // megabyte footprint() allows for alignment): the keys and values outweigh the rest, as they do of a 3B
  const shapes = [
    ...big("llama, a key for every head, a classifier of its own", [256, 512, 8, 8, 8, -20000, 4096], {}, ["int8", "int6", "float32", "float16"]),
    ...big("llama, grouped-query, the classifier the embedding", [256, 512, 8, 8, 2, 20000, 4096]),
    ...big("qwen2, biases and grouped-query", [256, 512, 8, 8, 2, 20000, 4096], { bias: true }),
    ...big("qwen3, normalized heads of 64 in a dim of 256", [256, 512, 8, 8, 4, 20000, 4096], { qk_norm: true, head_dim: 64 }),
    // T230: ternary weights (rows of whole groups of 128): no corrections, and the activations' sums after their scales
    ...big("ternary qwen3, grouped-query", [256, 512, 8, 8, 4, 20000, 4096], { qk_norm: true, head_dim: 64 }, ["ternary"]),
    ...big("ternary, a key for every head, a classifier of its own", [256, 768, 8, 8, 8, -20000, 4096], {}, ["ternary"]),
    ...big("gpt2", [256, 1024, 4, 8, 8, 20000, 1024], { arch: "gpt2" }, ["int8", "int6", "float32"]),
    ...big("gpt-neox, a classifier of its own", [256, 1024, 4, 8, 8, -20000, 2048], { arch: "neox" }),
    // rows that are no whole groups of 32: the int8 kernels do not run, the weights are widened to float32, and the keys and
    // values are float32 whatever the worker says may be float16 (llm's keep_int8, which half_kv follows). Its
    // groups are of 8, which footprint() takes for 32 (the scales then cost a quarter, not an eighth): more counted, never
    // less, so only the bound is held
    ...big("int8 kernels cannot run (dim 200)", [200, 400, 8, 4, 4, 1000, 4096], {}, ["int8"], true),
    // T229, the review: Qwen3.5's hybrid attention. A linear-attention layer keeps a state of a size the context does not
    // change (in one of count + 1 places, T285: the delta rule reads a layer's and writes the spare one), and no keys and
    // values; only the full-attention layers do.
    // One whose state (12.6 MB) and keys and values (2 of 8 layers) outweigh the rest, in every dtype:
    ...big("qwen3.5, a state of 12.6 MB", [256, 512, 8, 4, 2, 20000, 4096], { arch: "qwen35", head_dim: 64, linear: LINEAR_SMALL },
      ["int8", "int6", "float32", "float16"]),
    // and the real shapes: the 0.8B whole (24 layers, a classifier the embedding of 248320 words), and four layers of the 27B's (3
    // linear and 1 full, three value heads to a key head, 24 heads of 256 that do not fill a dim of 5120). The two small
    // matrices of a linear layer's gates, its taps and its other vectors are float32 in every file (2 MB a layer of the 27B's),
    // which footprint() counts as int8 weights, and so for their relaxed corrections, a ninth of them: over by that much more
    // than the megabyte (hybridOver()), 0.5 MiB for the 0.8B, 12 MiB of the 27B's 28 GB, never under
    // T487: and one whose only width that is no whole groups of 32 is what its linear layers read (3 value heads of 80):
    // footprint() hears it from the kind (its widest), and counts the weights widened, as the engine has them
    ...big("qwen3.5, int8 kernels cannot run (value heads 240 wide)", [256, 512, 8, 4, 2, 1000, 4096],
      { arch: "qwen35", head_dim: 64, linear: { every: 4, key_heads: 1, value_heads: 3, key_dim: 64, value_dim: 80, conv: 4 } }, ["int8"], true),
    ...big("qwen3.5 0.8B", [1024, 3584, 24, 8, 2, 248320, 4096], { arch: "qwen35", head_dim: 256, linear: LINEAR_08B }, ["int8"]),
    ...big("qwen3.5 27B's layers, 4 of 64", [5120, 17408, 4, 24, 4, 1000, 4096], { arch: "qwen35", head_dim: 256, linear: LINEAR_27B }, ["int8"]),
    // T237's review: and in a rotated basis, as Ternary Bonsai 2 27B is (its signs of three widths, and a place in every
    // frame for the rotated input of a matrix: 27B's widest input is 17408 wide, 16 frames of it)
    ...big("qwen3.5 27B's layers, 4 of 64, in a rotated basis", [5120, 17408, 4, 24, 4, 1000, 4096],
      { arch: "qwen35", head_dim: 256, linear: LINEAR_27B, rotated: ROTATED }, ["int8"]),
    ...big("qwen3.5, a state of 12.6 MB, in a rotated basis", [256, 512, 8, 4, 2, 20000, 4096],
      { arch: "qwen35", head_dim: 64, linear: LINEAR_SMALL, rotated: ROTATED_SMALL }, ["int8", "float32"]),
    ...big("llama in a rotated basis", [256, 512, 8, 8, 2, 20000, 4096], { rotated: ROTATED_SMALL }, ["int8", "int6"]),
    // T260: an LFM2. A convolution layer keeps its last taps tokens' values (taps rows of dim floats) and no keys and
    // values; only the attention layers do. A small one in every dtype (three attention layers of eight), with a
    // classifier of its own, and the real 350M whole (6 attention layers of 16, a vocabulary of 65536)
    ...big("lfm2, eight layers of four taps", [256, 512, 8, 8, 2, -20000, 4096], { arch: "lfm2", convolution: CONVOLUTION_SMALL },
      ["int8", "int6", "float32", "float16"]),
    ...big("lfm2 350M", [1024, 4608, 16, 16, 8, 65536, 4096], { arch: "lfm2", convolution: CONVOLUTION_350M }, ["int8", "int6"]),
    // (the review) and the other published shapes (the headers of the list's converted files: the FFN's inside after Lfm2MLP's
    // rule): the 230M's (14 layers, an FFN of 2560 as its config says it), the 700M's (24 heads in a dim of 1536) and the 1.2Bs'
    // (32 heads in a dim of 2048)
    ...big("lfm2 230M", [1024, 2560, 14, 16, 8, 65536, 4096], { arch: "lfm2", convolution: CONVOLUTION_230M }, ["int8", "int6"]),
    ...big("lfm2 700M", [1536, 6912, 16, 24, 8, 65536, 4096], { arch: "lfm2", convolution: CONVOLUTION_350M }, ["int8", "int6"]),
    ...big("lfm2 1.2B", [2048, 8192, 16, 32, 8, 65536, 4096], { arch: "lfm2", convolution: CONVOLUTION_350M }, ["int8", "int6"]),
    // T261: a Gemma 3, whose keys and values are every layer's and of every position (a local layer reads the last of
    // them): a small one in every dtype, and the real 270M and 1B whole (a vocabulary of 262144, heads of 256 that do
    // not fill the width, one head of keys and values)
    ...big("gemma3, six layers", [256, 512, 6, 4, 1, 20000, 4096], { arch: "gemma3", head_dim: 128 }, ["int8", "int6", "float32", "float16"]),
    ...big("gemma3 270M", [640, 2048, 18, 4, 1, 262144, 4096], { arch: "gemma3", head_dim: 256 }, ["int8", "int6"]),
    ...big("gemma3 1B", [1152, 6912, 26, 4, 1, 262144, 4096], { arch: "gemma3", head_dim: 256 }, ["int8", "int6"]),
    // T331.2: a Gemma 4, whose full-attention layers have heads twice as wide (and so keys and values), and some an FFN
    // twice as wide: a small one in every dtype
    ...big("gemma4, six layers", [256, 512, 6, 4, 1, 20000, 4096], { arch: "gemma4", head_dim: 64, wide: { layers: [2, 5], head_dim: 128 }, double: [3, 4, 5] },
      ["int8", "int6", "float32", "float16"]),
    // T330.2: and one whose last layers read the keys and values of others, and keep none
    ...big("gemma4, sharing keys and values", [256, 512, 6, 4, 1, 20000, 4096], { arch: "gemma4", head_dim: 64, wide: { layers: [2, 5], head_dim: 128 },
      double: [4, 5], kv_shared: { layers: [4, 5], from: [3, 2] } }, ["int8", "float32"]),
    // T329.2: and one with an embedding of every layer: a table no matrix multiplies (no corrections of relaxed SIMD of
    // it), the inputs of every layer of a prompt's block, and what a token's row of the table is read into
    ...big("gemma4, an embedding of every layer", [256, 512, 6, 4, 1, 20000, 4096], { arch: "gemma4", head_dim: 64, wide: { layers: [2, 5], head_dim: 128 },
      double: [4, 5], kv_shared: { layers: [4, 5], from: [3, 2] }, per_layer: 64 }, ["int8", "int6", "float32", "float16"]),
    // (and one whose inputs of a prompt's block, 12 layers of 512 values, 0.4 MiB, are more than the line of the
    // megabyte allowed for alignment is wide: footprint() leaving them out falls under it; a vocabulary of 2000)
    ...big("gemma4, wide inputs of every layer", [256, 512, 12, 4, 1, 2000, 4096], { arch: "gemma4", head_dim: 64, wide: { layers: [5, 11], head_dim: 128 },
      per_layer: 512 }, ["int8", "float32"]),
    // and ternary in a rotated basis, as Ternary Bonsai 2 27B is (T231's frame: the activations' scales and their sums, and T237's:
    // the rotated input of a matrix, in one frame; every row of the 27B's matrices is whole groups of 128)
    ...big("ternary qwen3.5 27B's layers, 4 of 64, in a rotated basis", [5120, 17408, 4, 24, 4, 1000, 4096],
      { arch: "qwen35", head_dim: 256, linear: LINEAR_27B, rotated: ROTATED }, ["ternary"]),
    // T232: and a ternary Llama in a rotated basis, which no model of the list is: what the GPU still refuses once it takes
    // ternary weights, without the linear-attention layers that come first
    ...big("ternary llama in a rotated basis", [256, 512, 8, 8, 2, 20000, 4096], { rotated: ROTATED_SMALL }, ["ternary"]),
    // T454: a float32 file whose options say a RoPE scaling: the engine makes its tables of them (two of 4096 × 32
    // float32, 1 MiB) and does not read the file's
    ...big("llama, float32, yarn said by the options", [256, 512, 8, 8, 8, -20000, 4096], {}, ["float32"])
      .map((shape) => ({ ...shape, scaling: { rope_type: "yarn", factor: 4, original_max_position_embeddings: 1024 } })),
  ];
  // the float32 vectors of the linear layers of a hybrid model, whose relaxed corrections (a ninth of a float32's bytes) footprint() counts
  const hybridOver = (p: { header: number[]; form: { linear?: { every: number; key_heads: number; value_heads: number; key_dim: number; value_dim: number; conv: number } } }) => {
    if (!p.form.linear) return 0;
    const { every, key_heads: K, value_heads: V, key_dim, value_dim, conv } = p.form.linear, [dim, , layers] = p.header;
    const lines = layers - Math.floor(layers / every), mixed = 2 * K * key_dim + V * value_dim;
    return (lines * (2 * V * dim + conv * mixed + 2 * V + value_dim) * 4) / 8;
  };
  let engines = 0, tightest = Infinity, loosest = 0;
  const plans = plansOf(shapes.map(({ name, loose, ...shape }) => shape));
  plans.forEach((p: any, n: number) => {
    const quantized = ["int8", "int6", "ternary"].includes(p.dtype);
    for (const relaxed of [true, false]) {
      for (const shared of [true, false]) {
        // (the worker's options: whether the int8 kernels run is footprint()'s to say)
        const options = { ...p.form, dtype: p.dtype, int8: true, relaxed, halfKV: quantized, outliers: 8, gpu: false, shared, rope_scaling: p.scaling };
        const base = shared ? CONTROL_BYTES : 64, bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
        const memory = plainMemory(p, base);
        const engine = engineOn(p, planOf(p, { relaxed, outliers: 8 }), { base, memory, halfKeys });
        const used = engine.memoryBytes() - base - p.size;
        engine.release();
        const where = `${shapes[n].name}, ${p.dtype}, ${relaxed ? "relaxed SIMD" : "no relaxed SIMD"}, ${shared ? "shared" : "plain"} memory, ` +
          `${halfKeys ? "float16" : "float32"} keys and values`;
        assert.ok(used <= bound, `${where}: createForward put ${(used / MiB).toFixed(2)} MiB after the checkpoint, footprint() counted ${(bound / MiB).toFixed(2)}`);
        engines++;
        if (shapes[n].loose) continue;
        // close: the megabyte it allows for alignment less what it did not count (nothing, or a page), and no more
        const over = relaxed && p.keep_int8 ? hybridOver(p) : 0;
        assert.ok(bound - used <= 1.2 * MiB + over, `${where}: footprint() counted ${((bound - used) / MiB).toFixed(2)} MiB more than createForward put there`);
        assert.ok(bound - used >= 0.9 * MiB, `${where}: footprint() left ${((bound - used) / MiB).toFixed(2)} MiB over what createForward put there, of the megabyte it allows for alignment`);
        tightest = Math.min(tightest, bound - used);
        loosest = Math.max(loosest, bound - used);
      }
    }
  });
  // and where the page asks for the GPU (the prompt's blocks on it, T135: the engine puts aside the place the keys and values
  // of a block come back through, and its rows), for every model the GPU takes: int8 and six bits of whole groups
  let withGpu = 0, rotatedTaken = 0, convolutional = 0;
  plans.forEach((p: any, n: number) => {
    if (p.dtype === "ternary" && p.form.rotated) {
      // T232 (the review of T237): the GPU takes ternary weights (the ternary Qwen3s below go on as the int8 models do);
      // T271.1: and a model in a rotated basis now (the 27B, T233, a hybrid one too: T271.2 took its linear-attention
      // layers), its worker started, and what is put aside for it footprint()'s with a GPU
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed: true, halfKV: true, outliers: 8, gpu: true, shared: true };
      const bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
      const engine = engineOn(p, planOf(p, { outliers: 8 }), { base: CONTROL_BYTES, memory: sharedMemory(p, bound), halfKeys, gpu: silentGpu });
      const used = engine.memoryBytes() - CONTROL_BYTES - p.size;
      assert.equal(engine.gpuWhyNot, null, `${shapes[n].name}: the GPU refused a rotated basis ("${engine.gpuWhyNot}")`);
      assert.ok(used <= bound, `${shapes[n].name}: a GPU asked for put ${(used / MiB).toFixed(2)} MiB after the checkpoint, footprint() with a GPU counts ${(bound / MiB).toFixed(2)}`);
      engine.release();
      rotatedTaken++;
      return;
    }
    if (p.form.convolution) {
      // T545: an LFM2's prompts are the GPU's: its worker is started, and what is put aside for it (the attending layers'
      // keys and values of a block, the convolution layers' rows that come back with them) is footprint()'s
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed: true, halfKV: p.dtype !== "float32" && p.dtype !== "float16", outliers: 8, gpu: true, shared: true };
      const bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
      let asked = 0;
      const engine = engineOn(p, planOf(p, { outliers: 8 }), { base: CONTROL_BYTES, memory: sharedMemory(p, bound), halfKeys,
        gpu: () => { asked++; return silentGpu(); } });
      const used = engine.memoryBytes() - CONTROL_BYTES - p.size;
      const floats = p.dtype === "float32" || p.dtype === "float16";
      assert.equal(engine.gpuWhyNot, floats ? "float32 weights are not on the GPU yet" : null, `${shapes[n].name}, ${p.dtype}: the GPU's refusal is "${engine.gpuWhyNot}"`);
      assert.equal(asked, floats ? 0 : 1, `${shapes[n].name}, ${p.dtype}: a GPU's worker was started ${asked} times`);
      assert.ok(used <= bound && (floats || bound - used <= 1.2 * MiB),
        `${shapes[n].name}, ${p.dtype}, a GPU asked for: createForward put ${(used / MiB).toFixed(2)} MiB after the checkpoint, footprint() counted ${(bound / MiB).toFixed(2)}`);
      engine.release();
      convolutional++;
      return;
    }
    if (p.form.arch === "gemma4") {
      // T334.1: a Gemma 4's prompts are the GPU's (T331.2 to T334: a Gemma 4 stayed on the CPU for what its layers have):
      // its worker is started, and what is put aside for it (the keys and values of a block, the inputs of every layer of a
      // block) is footprint()'s; but not of float weights, nor with an FFN of the wider ones in a layer a block runs (the
      // layers up to the last that keeps keys and values of its own: no published Gemma 4's), which the engine says why of
      const shared = p.form.kv_shared?.layers ?? [], last = Math.max(...Array.from({ length: p.header[2] }, (_, l) => l).filter((l) => !shared.includes(l)));
      const floats = p.dtype === "float32" || p.dtype === "float16";
      // (nor with layers of one table of RoPE of two sizes of heads: the made-up one of wide inputs, whose layers that attend
      // every position are of both; the layers first, as gpuFit() asks)
      const layers = Array.from({ length: p.header[2] }, (_, l) => l), local = p.form.local?.layers ?? [];
      const head = (l: number) => (p.form.wide?.layers.includes(l) ? p.form.wide.head_dim : p.form.head_dim);
      const mixed = [true, false].some((isLocal) => new Set(layers.filter((l) => local.includes(l) === isLocal).map(head)).size > 1);
      const why = (p.form.double ?? []).some((l: number) => l <= last) || mixed ? "this pair of norms and FFN is not on the GPU yet" : floats ? "float32 weights are not on the GPU yet" : null;
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed: true, halfKV: !floats, outliers: 8, gpu: !why, shared: true };
      const bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
      let asked = 0;
      const engine = engineOn(p, planOf(p, { outliers: 8 }), { base: CONTROL_BYTES, memory: sharedMemory(p, bound), halfKeys,
        gpu: () => { asked++; return silentGpu(); } });
      const used = engine.memoryBytes() - CONTROL_BYTES - p.size;
      assert.equal(engine.gpuWhyNot, why, `${shapes[n].name}, ${p.dtype}: the GPU's refusal is "${engine.gpuWhyNot}"`);
      assert.equal(asked, why ? 0 : 1, `${shapes[n].name}, ${p.dtype}: a GPU's worker was started ${asked} times`);
      assert.ok(used <= bound && (why !== null || bound - used <= 1.2 * MiB),
        `${shapes[n].name}, ${p.dtype}, a GPU asked for: createForward put ${(used / MiB).toFixed(2)} MiB after the checkpoint, footprint() counted ${(bound / MiB).toFixed(2)}`);
      engine.release();
      convolutional++;
      return;
    }
    // (T271.2: a Qwen3.5's prompts are the GPU's too: what is put aside for it, its linear-attention layers' states and
    // rows besides the attending layers' keys and values of a block, is footprint()'s)
    if (!p.keep_int8 || shapes[n].loose) return;
    for (const relaxed of [true, false]) {
      // (T271.1: a model in a rotated basis too: the GPU takes it, and what is put aside for it is footprint()'s with a GPU)
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed, halfKV: true, outliers: 8, gpu: true, shared: true };
      const bound = footprint(p.header, p.size, options), halfKeys = keysInHalf(p.header, p.size, options);
      const engine = engineOn(p, planOf(p, { relaxed, outliers: 8 }), { base: CONTROL_BYTES, memory: sharedMemory(p, bound), halfKeys, gpu: silentGpu });
      const used = engine.memoryBytes() - CONTROL_BYTES - p.size;
      assert.ok(engine.gpu, "no GPU's worker was asked for");
      // T232: and the model was taken, a ternary one as an int8 one (T271.1: one in a rotated basis too)
      assert.equal(engine.gpuWhyNot, null, `${shapes[n].name}, ${p.dtype}: the GPU's refusal is "${engine.gpuWhyNot}"`);
      engine.release();
      const where = `${shapes[n].name}, ${p.dtype}, ${relaxed ? "relaxed SIMD" : "no relaxed SIMD"}, a GPU asked for`;
      const over = relaxed ? hybridOver(p) : 0;
      assert.ok(used <= bound && bound - used <= 1.2 * MiB + over && bound - used >= 0.9 * MiB,
        `${where}: createForward put ${(used / MiB).toFixed(2)} MiB after the checkpoint, footprint() counted ${(bound / MiB).toFixed(2)}`);
      withGpu++;
    }
  });
  console.log(`ok: footprint() holds what createForward allocates and no more than a megabyte over (and, for a hybrid model, the corrections of its float32 gates) (${engines} engines: ${plans.length} models and dtypes, ` +
    `with and without relaxed SIMD, on a shared and a plain memory; ${(tightest / MiB).toFixed(2)} to ${(loosest / MiB).toFixed(2)} MiB over; ` +
    `and ${withGpu} with the GPU asked for, ${rotatedTaken} ternary models in a rotated basis (T271.1: taken), ${convolutional} of an LFM2 (T545: taken, but a float one) or a Gemma 4 (T334.1: taken, but a float one or one with a wider FFN in a block); ${seconds()})`);
}

// ---- (3) the memory of a cache that doubles never holds more than the whole context's
{
  const shapes = [4096, 3000].map((seqLen) => ({ header: [256, 512, 8, 8, 8, 1000, seqLen], form: FORM, dtype: "int8" }));
  let engines = 0;
  for (const p of plansOf(shapes)) {
    const seqLen = p.header[6];
    for (const halfKeys of [false, true]) {
      // (float16 on a shared memory, float32 on a plain one: where the shape is a key for every head)
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed: true, halfKV: true, outliers: 8, gpu: false, shared: halfKeys };
      assert.equal(keysInHalf(p.header, p.size, options), halfKeys, "the options do not stand for the type of keys and values they are meant to");
      const memory = plainMemory(p, 64), engine = engineOn(p, planOf(p, { kvStart: 256 }), { base: 64, memory, halfKeys });
      // a token at each position where the cache is full: it doubles (256, 512, 1024, 2048, and the context's end where that is no doubling)
      for (const pos of [255, 256, 511, 512, 1023, 1024, 2047, 2048, seqLen - 1]) engine.forward(7, pos, false);
      const used = engine.memoryBytes() - 64 - p.size, bound = footprint(p.header, p.size, options);
      engine.release();
      const where = `a context of ${seqLen}, ${halfKeys ? "float16" : "float32"} keys and values`;
      assert.ok(used <= bound, `${where}: its memory held ${(used / MiB).toFixed(1)} MiB after the checkpoint at the last doubling, footprint() counts ${(bound / MiB).toFixed(1)}`);
      assert.ok(bound - used <= 1.2 * MiB, `${where}: its memory held ${(used / MiB).toFixed(1)} MiB, ${((bound - used) / MiB).toFixed(1)} under footprint()`);
      engines++;
    }
  }
  console.log(`ok: a cache that doubles up to its context holds the whole context and no more at its last doubling (${engines} engines of 4096 and 3000 positions, float32 and float16; ${seconds()})`);
}

// ---- (4) a shared memory refused leaves a plain one that holds what the shared one was sized for
{
  const GiB = 2 ** 30;
  // [name, header, size, form, dtype]: sizes from llama2_convert.checkpoint_size() of each model's config.json (the list's
  // headers; a 12B and a 13B model are what ?hf= can open that the list has none like)
  const listed: [string, number[], number, Record<string, unknown>, string][] = [
    ["llm-jp-3 440M", [1024, 3584, 16, 8, 8, -99584, 4096], 503255068, {}, "int8"],
    ["Qwen2.5 0.5B Instruct", [896, 4864, 24, 14, 2, 151936, 4096], 555992604, { bias: true }, "int8"],
    ["Qwen3 0.6B (no thinking)", [1024, 3072, 28, 16, 8, 151936, 4096], 670744604, { qk_norm: true, head_dim: 128 }, "int8"],
    ["llm-jp-3.1 1.8B instruct4", [2048, 7168, 24, 16, 16, -99584, 4096], 2101354524, {}, "int8"],
    ["SmolLM2 1.7B Instruct", [2048, 8192, 24, 32, 32, 49152, 4096], 1925586972, {}, "int8"],
    ["Qwen2.5 3B Instruct", [2048, 11008, 36, 16, 2, 151936, 4096], 3472375836, { bias: true }, "int8"],
    ["Llama 3.2 3B Instruct", [3072, 8192, 28, 24, 8, 128256, 4096], 3614847004, {}, "int8"],
    ["sarashina2.2 3B Instruct", [2560, 8960, 32, 16, 8, -102400, 4096], 2936678428, {}, "int6"],
    ["Qwen3 4B (no thinking)", [2560, 9728, 36, 32, 8, 151936, 4096], 4525840412, { qk_norm: true, head_dim: 128 }, "int8"],
    ["Qwen3 4B (no thinking)", [2560, 9728, 36, 32, 8, 151936, 4096], 3520272412, { qk_norm: true, head_dim: 128 }, "int6"],
    ["Llama 3.1 Swallow 8B Instruct", [4096, 14336, 32, 32, 8, -128256, 4096], 9034809372, {}, "int8"],
    ["llm-jp-4 8B instruct", [4096, 14336, 32, 32, 8, -196608, 4096], 9664741404, {}, "int8"],
    ["Qwen3 8B (no thinking)", [4096, 12288, 36, 32, 8, -151936, 4096], 9215463452, { qk_norm: true }, "int8"],
    ["japanese-gpt 1B", [2048, 8192, 24, 16, 16, 44928, 1024], 1467400220, { arch: "gpt2" }, "int8"],
    ["japanese-gpt-neox small", [768, 3072, 12, 12, 12, -44416, 2048], 172787740, { arch: "neox" }, "int8"],
    ["Pythia 12B (?hf=)", [5120, 20480, 36, 40, 40, -50688, 2048], 13333749788, { arch: "neox" }, "int8"],
    ["Llama 2 13B (?hf=)", [5120, 13824, 40, 40, 40, -32000, 4096], 11390177308, {}, "int6"],
    // T230: the ternary models there are, as ternary (Ternary Bonsai 1.7B, 4B, 8B: Qwen3s; Ternary Bonsai 2 27B: a Qwen3.5)
    ["Ternary Bonsai 1.7B", [2048, 6144, 28, 16, 8, 151936, 4096], 457490460, { qk_norm: true, head_dim: 128 }, "ternary"],
    ["Ternary Bonsai 4B", [2560, 9728, 36, 32, 8, 151936, 4096], 1069200412, { qk_norm: true, head_dim: 128 }, "ternary"],
    ["Ternary Bonsai 8B", [4096, 12288, 36, 32, 8, -151936, 4096], 2176815132, { qk_norm: true }, "ternary"],
    ["Ternary Bonsai 2 27B", [5120, 17408, 64, 24, 4, -248320, 4096], 7242233884,
      { arch: "qwen35", head_dim: 256, linear: { every: 4, key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128, conv: 4 },
        rotated: ROTATED }, "ternary"],
  ];
  let cases = 0, atTheEdge = 0;
  for (const [name, header, size, form, dtype] of listed) {
    for (const relaxed of [true, false]) {
      for (const gpu of [true, false]) {
        const options = { ...FORM, ...form, dtype, int8: true, relaxed, halfKV: true, outliers: 8, gpu };
        const shared = footprint(header, size, { ...options, shared: true }), plain = footprint(header, size, { ...options, shared: false });
        const where = `${name} as ${dtype}, ${relaxed ? "relaxed SIMD" : "no relaxed SIMD"}${gpu ? ", the GPU asked for" : ""}`;
        // a model the shared memory holds in 32 bits is held by the plain one, which the page makes where the browser refused
        // the shared (the worker sized by the shared one's, and chose 32 or 64 bits by it)
        assert.ok(needsWide(size, shared) || !needsWide(size, plain),
          `${where}: ${((8192 + size + shared) / GiB).toFixed(2)} GiB on a shared memory fits 32 bits, ${((64 + size + plain) / GiB).toFixed(2)} on a plain one does not`);
        // and pastWide(), asked with the shared size before the weights are fetched, lets through no model that the plain
        // memory a refusal leaves cannot hold (16 GiB of a 64-bit memory)
        assert.ok(pastWide(size, shared) || !pastWide(size, plain),
          `${where}: ${((8192 + size + shared) / GiB).toFixed(2)} GiB on a shared memory passes pastWide(), ${((64 + size + plain) / GiB).toFixed(2)} on a plain one is past 16 GiB`);
        if (needsWide(size, plain) !== needsWide(size, shared) || plain !== shared) atTheEdge++;
        cases++;
      }
    }
  }
  console.log(`ok: a shared memory refused leaves a plain one that holds what the shared one was sized for (${cases} cases of ${listed.length} models, ` +
    `the plain memory's keys and values a type of their own in ${atTheEdge})`);
}
// T281: the longest context a checkpoint is placed at where a ?context= asks more than the memory of a page holds
// (forward/memory.ts's longestFitting(), which the worker's contextFitted() asks): its own where that fits, else the
// longest that does and no shorter than the floor; a file laid out by its context (a float one, a GPT-2's table of
// positions) at its own
{
  const { longestFitting } = await import(runtimeUrl("forward/memory.ts"));
  // (a Llama of 27B's shape: 64 layers, a dim of 5120, 8 key heads of 128; int8's 1.0625 bytes a weight)
  const header = [5120, 17408, 64, 40, 8, 151936, 262144], size = 7.2e9, options = { dtype: "int8", arch: "llama", head_dim: 128 };
  const at = (context: number) => [...header.slice(0, 6), context];
  // (on a 32-bit memory, a checkpoint of a seventh of it: 1 GB)
  for (const [wide, past, bytes] of [[true, pastWide, size], [false, needsWide, size / 7]]) {
    const fits = (context: number) => !past(bytes, footprint(at(context), bytes, options));
    const fitted = longestFitting(header, bytes, options, wide, 4096);
    assert.ok(fitted > 4096 && fitted < 262144 && fits(fitted) && !fits(fitted + 1), `${wide ? "64" : "32"}-bit: ${fitted} positions are the longest that fit`);
    assert.equal(longestFitting(at(fitted), bytes, options, wide, 4096), fitted, "its own where that fits");
    assert.equal(longestFitting(at(fitted + 1), bytes, options, wide, 4096), fitted, "one more does not");
  }
  assert.equal(longestFitting(header, 17e9, options, true, 4096), 4096, "the floor where nothing fits (the worker refuses it as before)");
  assert.equal(longestFitting(at(2048), 17e9, options, true, 4096), 2048, "a context below the floor is its own");
  assert.equal(longestFitting(header, size, { ...options, dtype: "float32" }, true, 4096), 262144, "a float file's tables are as long as its context");
  assert.equal(longestFitting(header, size, { ...options, arch: "gpt2" }, true, 4096), 262144, "so is a table of learned positions");
  console.log("ok: a context past what the memory of a page holds is cut to the longest that fits, not below 4096; a file laid out by its context stays at it");
}

// T1325: 10 consecutive model switches — allocation plan, release sequence, and zero-leak verification
{
  const { planAllocation, createMemoryLeakTracker, weightsMemory, growMemory, PAGE } = await import(runtimeUrl("forward/memory.ts"));

  // Explicit boundary checks
  assert.throws(() => weightsMemory(-1), Error, "weightsMemory rejects negative size");
  assert.throws(() => weightsMemory(Number.NaN), Error, "weightsMemory rejects NaN size");
  assert.throws(() => planAllocation([64, 128, 2, 2, 2, 256, 128], -100), Error, "planAllocation rejects negative size");

  // 10 consecutive model switches alternating small/medium/large checkpoints
  const models: Array<{ name: string; header: number[]; size: number; gpuBytes: number }> = [
    { name: "tiny-a", header: [256, 512, 4, 4, 4, 1024, 512], size: 256 * 1024, gpuBytes: 128 * 1024 },
    { name: "small-b", header: [512, 1024, 6, 8, 4, 2048, 512], size: 512 * 1024, gpuBytes: 256 * 1024 },
    { name: "tiny-c", header: [256, 512, 4, 4, 4, 1024, 512], size: 192 * 1024, gpuBytes: 96 * 1024 },
    { name: "med-d", header: [768, 1536, 8, 12, 4, 4096, 512], size: 768 * 1024, gpuBytes: 384 * 1024 },
    { name: "small-e", header: [512, 1024, 6, 8, 4, 2048, 512], size: 384 * 1024, gpuBytes: 192 * 1024 },
    { name: "med-f", header: [768, 1536, 8, 12, 4, 4096, 512], size: 640 * 1024, gpuBytes: 320 * 1024 },
    { name: "tiny-g", header: [256, 512, 4, 4, 4, 1024, 512], size: 256 * 1024, gpuBytes: 128 * 1024 },
    { name: "large-h", header: [1024, 2048, 8, 16, 4, 4096, 512], size: 1024 * 1024, gpuBytes: 512 * 1024 },
    { name: "small-i", header: [512, 1024, 6, 8, 4, 2048, 512], size: 320 * 1024, gpuBytes: 160 * 1024 },
    { name: "tiny-j", header: [256, 512, 4, 4, 4, 1024, 512], size: 256 * 1024, gpuBytes: 128 * 1024 },
  ];

  const tracker = createMemoryLeakTracker();
  let pooled: { memory: WebAssembly.Memory; base: number; maxPages: number } | undefined;
  let poolAllocations = 0;
  let maxSingleModelTotal = 0;

  for (let i = 0; i < models.length; i++) {
    const m = models[i];
    const plan = planAllocation(m.header, m.size, { dtype: "int8", int8: true, halfKV: true, shared: false });
    assert.ok(plan.pages > 0 && plan.totalBytes === plan.baseBytes + m.size + plan.afterBytes);
    const modelBudget = plan.totalBytes + m.gpuBytes;
    if (modelBudget > maxSingleModelTotal) maxSingleModelTotal = modelBudget;

    // Release previous model's GPU + SAB scratch before allocating next model (strict release order)
    if (i > 0) {
      assert.equal(tracker.release(`gpu-${i - 1}`), true, `GPU buffer released before switch ${i}`);
      assert.equal(tracker.release(`sab-${i - 1}`), true, `SAB scratch released before switch ${i}`);
    }

    // Reuse pooled WASM memory when it fits, otherwise release old pool first
    const neededPages = Math.ceil((64 + m.size) / PAGE) + 1;
    if (!pooled || neededPages > pooled.maxPages) {
      if (pooled) assert.equal(tracker.release("wasm-pool"), true, "old WASM pool released before realloc");
      const created = weightsMemory(m.size, { shared: false, after: plan.afterBytes });
      pooled = { memory: created.memory, base: created.base, maxPages: 65536 };
      poolAllocations += 1;
      tracker.allocate("wasm-pool", "wasm", created.memory.buffer.byteLength);
    } else {
      const currentPages = pooled.memory.buffer.byteLength / PAGE;
      if (neededPages > currentPages) {
        growMemory(pooled.memory, neededPages - currentPages, false);
        assert.equal(tracker.release("wasm-pool"), true);
        tracker.allocate("wasm-pool", "wasm", pooled.memory.buffer.byteLength);
      }
    }

    tracker.allocate(`sab-${i}`, "sab", plan.afterBytes);
    tracker.allocate(`gpu-${i}`, "gpu", m.gpuBytes);
  }

  // Final teardown after 10th model
  assert.equal(tracker.release(`gpu-${models.length - 1}`), true);
  assert.equal(tracker.release(`sab-${models.length - 1}`), true);
  assert.equal(tracker.release("wasm-pool"), true);

  const snap = tracker.snapshot();
  assert.equal(poolAllocations, 1, "plain WASM pool was allocated once and grown/reused across all 10 model switches");
  assert.equal(snap.liveCount, 0, "zero leaked WASM/SAB/GPU handles after 10 consecutive model switches");
  assert.equal(snap.liveBytes, 0, "zero leaked bytes after teardown");
  assert.equal(snap.releasedBeforeReallocViolations, 0, "no resource overwritten without prior release");
  assert.ok(snap.peakBytes <= maxSingleModelTotal + 2 * 1024 * 1024, `peak memory stays bounded (${snap.peakBytes} vs ${maxSingleModelTotal})`);
  console.log("ok: T1325 10 consecutive model switches maintain pool reuse, strict release ordering, and zero leaks");
}

// ---- T1725: forward/memory.ts boundary guards, IEEE-754 halfToFloat, KV policy & leak-tracker contracts
{
  const { growMemory, weightsMemory, planAllocation, kvBytesForMode, shouldUseKvQ8_0, halfToFloat, createMemoryLeakTracker } =
    await import(runtimeUrl("forward/memory.js"));
  const mem = new WebAssembly.Memory({ initial: 1 });
  for (const bad of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(() => growMemory(mem, bad, false), /growMemory: invalid pages/);
  }
  for (const bad of [-1, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.throws(() => weightsMemory(bad), /weightsMemory: invalid checkpoint size/);
    assert.throws(() => planAllocation([32, 64, 1, 2, 2, 16, 32], bad), /planAllocation: invalid checkpoint size/);
  }
  assert.throws(() => kvBytesForMode(-1, 2, 64, 128, "fp16"), /kvBytesForMode: invalid nLayers/);
  assert.throws(() => kvBytesForMode(1, 2, Number.NaN, 128, "q8_0"), /kvBytesForMode: invalid headSize/);

  const q8Inf = shouldUseKvQ8_0({ nLayers: 2, nKvHeads: 2, headSize: 64, seqLen: 512, maxBufferSize: Number.POSITIVE_INFINITY, deviceMemoryGiB: Number.NaN });
  assert.equal(q8Inf.useQ8, false);
  const q8Low = shouldUseKvQ8_0({ nLayers: 2, nKvHeads: 2, headSize: 64, seqLen: 512, maxBufferSize: 512 * 1024 * 1024 });
  assert.equal(q8Low.useQ8, true);

  assert.equal(halfToFloat(0x0000), 0);
  assert.ok(Object.is(halfToFloat(0x8000), -0));
  assert.equal(halfToFloat(0x3c00), 1);
  assert.equal(halfToFloat(0x7c00), Number.POSITIVE_INFINITY);
  assert.equal(halfToFloat(0xfc00), Number.NEGATIVE_INFINITY);
  assert.ok(Number.isNaN(halfToFloat(0x7e00)));

  const tr = createMemoryLeakTracker();
  tr.allocate("a", "wasm", 1024);
  tr.allocate("a", "wasm", 2048); // overwrite without prior release
  assert.equal(tr.snapshot().releasedBeforeReallocViolations, 1);
  assert.equal(tr.release("missing"), false);
  assert.equal(tr.release("a"), true);
  assert.equal(tr.snapshot().liveCount, 0);
  console.log("ok: T1725 forward/memory.ts boundary guards, halfToFloat, KV Q8 policy, and leak-tracker verified");
}
