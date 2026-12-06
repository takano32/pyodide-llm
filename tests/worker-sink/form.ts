// worker-sink/form.ts (T742): FORM, footprint, and sink.open checks split from tests/worker/worker-sink-check.ts.
import { assert, execFileSync, vm, fileURLToPath, contract, differing, python, strictly, forward, BEFORE, contextOf, contextRead, contextSet, root, FORM, context, counted, getDestroyed, proxy, opened } from "./shared.ts";

export const QWEN3 = [1024, 3072, 28, 16, 8, 151936, 4096];
export const GPT2 = [768, 3072, 12, 12, 12, 50257, 1024];
export const qwen3 = { ...FORM, qk_norm: true, head_dim: 128 };

export async function run_form() {
assert.deepEqual(Object.keys(FORM).sort(), ["arch", "bias", "convolution", "double", "gated_residual", "head_dim", "kinds", "kv_shared", "linear", "moe", "ngram_ple", "per_layer", "qk_norm", "rotated", "sparse_attn", "tiled", "wide"],
  "FORM has other keys now: say here which of them footprint() reads");

// T368.2: the type whatever is TypeScript reads a form by (src/runtime/contracts/form.ts) says the same keys, and the
// same architectures as Python's table of them (engine/layout.py's LAYOUTS); its two kinds of layers have the keys of
// Python's (plan-keys-check.ts holds those to the plan's)
{
  const typed = contract("form.ts");
  const archs = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-c",
    "import json, sys; sys.path.insert(0, sys.argv[1]); from engine.layout import LAYOUTS; from engine.dtypes import DTYPES; print(json.dumps([list(LAYOUTS), list(DTYPES)]))", python()],
  { cwd: fileURLToPath(root) }).toString());
  const lines = [...differing("contracts/form.ts's Form, to Python's FORM", typed.keysOf("Form"), new Set(Object.keys(FORM))),
    ...differing("contracts/form.ts's Arch, to Python's LAYOUTS", typed.literalsOf("Arch"), new Set(archs[0])),
    ...differing("contracts/form.ts's Dtype, to Python's DTYPES", typed.literalsOf("Dtype"), new Set(archs[1]))];
  assert.deepEqual(lines, [], `${lines.join("; ")}: src/runtime/contracts/form.ts and src/python/engine/layout.py say different things`);
  console.log(`ok: contracts/form.ts's Form has FORM's ${Object.keys(FORM).length} keys, its Arch Python's ${archs[0].length} layouts, its Dtype Python's ${archs[1].length} dtypes`);
}

// (7) footprint()'s defaults are FORM's: a form without arch or head_dim (the options of a model converted before
// T124, a manifest) is counted as the engine reads it
const defaults = forward.footprint.toString();
assert.equal(/\barch = "(\w+)"/.exec(defaults)?.[1], FORM.arch, "footprint()'s default arch is not FORM's");
assert.equal(Number(/\bhead_dim = (\d+)/.exec(defaults)?.[1]), FORM.head_dim, "footprint()'s default head_dim is not FORM's");
for (const header of [QWEN3, GPT2, [288, 768, 6, 6, 6, 32000, 256]]) {
  for (const dtype of ["int8", "float32"]) {
    assert.equal(forward.footprint(header, 600e6, { dtype }),
      forward.footprint(header, 600e6, { dtype, arch: FORM.arch, head_dim: FORM.head_dim }),
      `footprint() without a form is not footprint() with FORM's defaults (${header}, ${dtype})`);
  }
}

// (8) sink.open() -> weightsBuffer() -> footprint()
opened(QWEN3, qwen3);
// T363.5: a form with kinds: Python is asked how many weights the dtype itself still packs (with the header, the dtype
// and the whole form), and footprint() is handed its answer; a form without is not asked
{
  const asked: any[] = [];
  context.stand.weights = (header: any, dtype: any, options: any) => { asked.push([[...header], dtype, options.kinds]); return 4242; };
  vm.runInContext(strictly("llm.dtype_weights = stand.weights"), context);
  const kinds = { w1: Array(QWEN3[2]).fill("IQ2_XXS"), wcls: "IQ3_S" };
  opened(QWEN3, { ...qwen3, kinds });
  // (once for footprint() and once for the type of the keys and values, which is asked the same way)
  assert.ok(asked.length > 0, "sink.open() did not ask Python for the weights of the dtype's own");
  for (const one of asked) assert.deepEqual(one, [QWEN3, "int8", kinds]);
  assert.equal(counted[0][2].weights, 4242, "Python's count did not reach footprint()");
  const times = asked.length;
  opened(QWEN3, qwen3);
  assert.ok(asked.length === times && !("weights" in counted[0][2]), "a form without kinds asks nothing");
  // what the test stands on: footprint() counts by them (the corrections of relaxed SIMD are of the dtype's own weights,
  // the blocks' kernels have tables, and a group of activations takes 16 bytes where it took 4)
  const plain = forward.footprint(QWEN3, 600e6, { ...qwen3, dtype: "int8" }), said = forward.footprint(QWEN3, 600e6, { ...qwen3, dtype: "int8", kinds, weights: 0 });
  assert.ok(forward.footprint(QWEN3, 600e6, { ...qwen3, dtype: "int8", kinds }) > plain + 34992 && said < plain - 600e6 / 9.5, "footprint() does not count a form's kinds");
  assert.ok(forward.takesBlocks(kinds) && !forward.takesBlocks(null) && !forward.takesBlocks({ wq: "int6", w1: ["int8", "float16"] }), "takesBlocks()");
}
// what the test stands on: the head's size changes what footprint() counts (a Qwen3 0.6B, T124)
assert.ok(forward.footprint(QWEN3, 600e6, { ...qwen3, dtype: "int8" }) > 1.5 * forward.footprint(QWEN3, 600e6, { ...FORM, dtype: "int8" }));
// T237: a rotated basis reaches footprint() as the options carry it (its block and the signs' texts by the width), and
// is counted: the signs of the three widths and a rotated input in each of the 16 frames
const rotated = { block: 1024, signs: { 1024: "00".repeat(128), 2048: "00".repeat(256), 3072: "00".repeat(384) } };
assert.ok(forward.footprint(QWEN3, 600e6, { ...qwen3, rotated, dtype: "int8" }) - forward.footprint(QWEN3, 600e6, { ...qwen3, dtype: "int8" })
  >= (1024 + 2048 + 3072) * 4 + 16 * 3072 * 4, "footprint() does not count a rotated basis");
// T260: an LFM2's convolution layers reach footprint() as the options carry them, and are counted: no keys and values
// for the 10 convolution layers of the 350M's 16 (2 kv dim floats a position a layer less), and their rows
const LFM2 = [1024, 4608, 16, 16, 8, 65536, 4096], lfm2 = { ...FORM, arch: "lfm2", convolution: { layers: "ccaccaccacacacac", taps: 3 } };
opened(LFM2, lfm2);
{
  const some = forward.footprint(LFM2, 600e6, { ...lfm2, dtype: "int8" });
  const all = forward.footprint(LFM2, 600e6, { ...lfm2, convolution: { layers: "a".repeat(16), taps: 3 }, dtype: "int8" });
  // (the keys and values of 10 layers more; the rows of 10 layers less, and, T375.5, the 16 frames' place for what a
  // convolution layer's matrix in gives, 3 dim floats, which a model with no such layer has not: nor has the engine)
  assert.equal(all - some, 10 * 4096 * 2 * 512 * 4 - 10 * 3 * 1024 * 4 - 16 * 3 * 1024 * 4, "footprint() does not count an LFM2's convolution layers");
}
opened(GPT2, { ...FORM, bias: true, arch: "gpt2" });
assert.notEqual(forward.footprint(GPT2, 600e6, { ...FORM, arch: "gpt2", dtype: "int8" }), forward.footprint(GPT2, 600e6, { ...FORM, dtype: "int8" }));

// T160 (the review): the type of the keys and values the worker sized the memory for (keysInHalf) is what it hands the
// engine (external's halfKeys). Without it createForward takes float32 for every grouped-query model: the same answer
// where float32 fits a 32-bit memory, and not for Llama 3.2 3B (64-bit either way: 0.46 GB more). No other test runs
// this path: forward-check and gpu-check make their engines themselves.
// T130: a shared memory asked for and refused. The plain one keeps float32 but where only float16 fits a 32-bit
// memory: llm-jp-3.1 1.8B float32 (3.66 GiB; the float16 of a shared memory would have left it 1.1 GiB short of
// counting it), sarashina2.2 3B in six bits float16 (4.36 GiB in float32). Before, the worker handed the engine the
// shared memory's answer and the engine took float32 on any plain memory: out of memory near the end of the context.
{
  const handed: any[] = [];
  context.stand.forward.external = (args: any) => {
    handed.push(args.halfKeys);
    return {};
  };
  vm.runInContext(strictly("roundBegan([]); sharedKernels = {}; wideKernels = { plain: {}, shared: {} }; threadsRequest = undefined; " +
    "llm.Llama = { callKwargs: () => ({}) };"), context);
  const cases = [["llm-jp-3 150M", [512, 2048, 12, 8, 8, 99584, 4096], 160e6, {}, true],
    ["Qwen2.5 0.5B", [896, 4864, 24, 14, 2, 151936, 4096], 555992604, { bias: true }, false],
    ["Qwen2.5 3B", [2048, 11008, 36, 16, 2, 151936, 4096], 3472375836, { bias: true }, false],
    ["Llama 3.2 3B", [3072, 8192, 28, 24, 8, 128256, 4096], 3614847004, {}, true],
    ["llm-jp-3.1 1.8B", [2048, 7168, 24, 16, 16, -99584, 4096], 2101354524, {}, true],
    ["sarashina2.2 3B, six bits", [2560, 8960, 32, 16, 8, -102400, 4096], 2936678428, {}, true, "int6"],
    // T230: the ternary dtype is sized as int8 is but for its bytes: a grouped-query model's keys and values float32
    // (Ternary Bonsai 1.7B, 0.46 GB), float16 on a shared memory where the model is past 4 GiB (Ternary Bonsai 2 27B, 7.2 GB)
    ["Ternary Bonsai 1.7B, ternary", [2048, 6144, 28, 16, 8, 151936, 4096], 457490460, { qk_norm: true, head_dim: 128 }, false, "ternary"],
    ["Ternary Bonsai 2 27B, ternary", [5120, 17408, 64, 24, 4, -248320, 4096], 7242233884, { arch: "qwen35", head_dim: 256,
      linear: { every: 4, key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128, conv: 4 } }, true, "ternary"]];
  // on a plain memory: float32 but where float16 keeps on a 32-bit memory a model float32 would not (Llama 3.2 3B is
  // past it either way: float32, the owner, 2026-09-28)
  const plain: Record<string, boolean> = { "llm-jp-3 150M": false, "Qwen2.5 0.5B": false, "Qwen2.5 3B": false, "Llama 3.2 3B": false, "llm-jp-3.1 1.8B": false,
    "sarashina2.2 3B, six bits": true, "Ternary Bonsai 1.7B, ternary": false, "Ternary Bonsai 2 27B, ternary": false };
  const handedFor = (header: any, size: any, form: any, dtype: any) => {
    handed.length = 0;
    const into = vm.runInContext(strictly("checkpointSink()"), context);
    into.sink.open(size, proxy(header), dtype, proxy({ ...FORM, ...form }));
    into.weights.llama({}, {});
    assert.equal(handed.length, 1, "the engine was not made through external()");
    return handed[0];
  };
  // (T380.2: a shared memory that was refused is said on the console, once a memory that is made; nothing where none was)
  const warned: string[] = [];
  context.console = { ...console, warn: (line: string) => warned.push(line) };
  for (const [isolated, refused] of [[true, false], [false, false], [true, true]]) {
    context.self.crossOriginIsolated = isolated;
    context.refuseShared = refused;
    warned.length = 0;
    vm.runInContext(strictly("weightsPool = undefined"), context);  // a new memory for every case: the refusal is when one is made
    for (const [name, header, size, form, half, dtype = "int8"] of (cases as any[])) {
      const want = isolated && !refused ? half : plain[name];
      const where = `${name}${isolated ? refused ? " (a shared memory refused)" : "" : " (not isolated)"}`;
      assert.equal(handedFor(header, size, form, dtype), want,
        `${where}: the worker hands the engine ${want ? "float16" : "float32"} keys and values`);
      // (T378.3: what timing.js asks of the memory: software threads can be had on a shared one alone)
      assert.equal(vm.runInContext(strictly("memoryShared()"), context), isolated && !refused, `${where}: whether the memory is shared`);
      vm.runInContext(strictly("weightsPool = undefined"), context);
      assert.equal(vm.runInContext(strictly("memoryShared()"), context), false, "no memory, and a shared one");
    }
    assert.deepEqual(warned, refused ? cases.map(() => "memory: no shared memory for this model (Error: no shared memory here): a memory that is not shared, and one thread") : [],
      `the console of ${isolated ? refused ? "a shared memory refused" : "a shared memory" : "a page that is not isolated"}`);
  }
  context.console = console;
  // (the review of T130) a shared memory the browser gave at a lowered maximum: where the forward pass does not fit it, the
  // worker makes a plain one instead (and hands the engine what a plain memory keeps); where it does, it keeps the shared one
  context.self.crossOriginIsolated = true;
  context.refuseShared = false;
  const GiB = 2 ** 30 / 65536;  // pages
  const said = context.console;
  context.console = { ...console, info() {} };  // (what the worker says of it)
  for (const [name, header, size, form, half, dtype = "int8"] of (cases as any[])) {
    const need = Math.ceil((8192 + size + forward.footprint(header, size, { ...FORM, ...form, dtype, int8: true, relaxed: true, halfKV: true, shared: true, outliers: 8, gpu: false })) / 65536) + 1;
    for (const [maximum, shared] of [[need - 1, false], [need, true], [need + GiB, true]]) {
      context.sharedMaximum = maximum;
      context.made = [];
      vm.runInContext(strictly("weightsPool = undefined"), context);
      const want = shared ? half : plain[name], where = `${name}, a shared memory of ${maximum} pages where ${need} are needed`;
      assert.equal(handedFor(header, size, form, dtype), want, `${where}: the worker hands the engine ${want ? "float16" : "float32"} keys and values`);
      assert.deepEqual(context.made, shared ? ["shared"] : ["shared", "plain"], `${where}: ${shared ? "kept" : "a plain memory made instead"}`);
    }
  }
  context.console = said;
  context.sharedMaximum = undefined;
  context.self.crossOriginIsolated = false;
  context.refuseShared = false;
  vm.runInContext(strictly("sharedKernels = undefined; wideKernels = undefined; delete llm.Llama;"), context);
  console.log("ok: the worker hands the engine the type of keys and values it sized the memory for");
}

// the Python buffer of ?without=kernels: let go once, by another open() (another tokenizer) or by release()
vm.runInContext(strictly('roundBegan(["kernels"]);'), context);
const into = vm.runInContext(strictly("checkpointSink()"), context);
assert.ok(vm.runInContext(strictly("weightsBytes()"), context) > 0, "the last model's memory of forward.js");
into.sink.open(600e6, proxy(QWEN3), "int8", proxy(qwen3));
// (T378.3: Python holds these weights: no memory of forward.js is the model's, which the page's heap would count twice)
assert.equal(vm.runInContext(strictly("weightsBytes()"), context), 0, "a model in a Python buffer still counts the last model's memory of forward.js");
assert.equal(getDestroyed(), 0);
into.sink.open(600e6, proxy(QWEN3), "int8", proxy(qwen3));
assert.equal(getDestroyed(), 1, "a second open() kept the first buffer");
into.release();
into.release();
assert.equal(getDestroyed(), 2, "release() let go of the buffer not once");
// T503: a model of llama.cpp's blocks widened past Python's 32-bit memory is refused in the owner's words; a small one
// widened, and a large one that is no model of blocks, are not
vm.runInContext(strictly("blocksWidenedNow(true)"), context);
assert.throws(() => into.sink.open(5e9, proxy(QWEN3), "int8", proxy(qwen3)), /^Error: This model runs on the SIMD kernels only, which this browser \(or \?without=kernels\) leaves out\.$/);
into.sink.open(600e6, proxy(QWEN3), "int8", proxy(qwen3));
await vm.runInContext(strictly("loadBegan({ id: 'another' })"), context);
into.sink.open(5e9, proxy(QWEN3), "int8", proxy(qwen3));  // (a load after it, of no blocks: the word is not carried over)
into.release();
console.log("ok: FORM's keys and defaults reach footprint() from sink.open()");
// T281: a context asked past what the memory of a page holds (?context=): the header the converter hands sink.open() is
// placed at the longest context that fits (weights.ts's contextFitted(): here a 32-bit memory's, no 64-bit kernels), the
// memory sized for that, and its seq_len written as that as it passes; the converter's own bytes stay as they were
{
  vm.runInContext(strictly("roundBegan([]); blocksWidenedNow(false)"), context);
  const long = [...QWEN3.slice(0, 6), 262144];
  counted.length = 0;
  const into = vm.runInContext(strictly("checkpointSink"), context)(undefined, {}, 262144);
  into.sink.open(600e6, proxy(long), "int8", proxy(qwen3));
  const placed = counted[0][0][6];
  assert.ok(placed > 4096 && placed < 262144, `placed at ${placed} positions`);
  assert.ok(counted.every(([header]) => header[6] === placed), "the memory sized at that context, every time it was asked");
  const options = counted[0][2], fits = (at: number) => !forward.needsWide(600e6, forward.footprint([...long.slice(0, 6), at], 600e6, options));
  assert.ok(fits(placed) && !fits(placed + 1), "the longest that fits a 32-bit memory");
  const head = new Uint8Array(new Int32Array([...long, 77]).buffer);
  for (const [at, end] of [[0, 20], [20, 26], [26, 32]]) into.sink.write(at, { getBuffer: () => ({ data: head.subarray(at, end), release() {} }) });
  assert.deepEqual([...new Int32Array(vm.runInContext("weightsNow", context).buffer, 0, 8)], [...long.slice(0, 6), placed, 77], "its seq_len written as that, wherever the writes cut it");
  assert.deepEqual([...new Int32Array(head.buffer)], [...long, 77], "the converter's bytes stay its own");
  // and a context that fits is placed as it is, and the header written as the converter wrote it
  counted.length = 0;
  const fitting = vm.runInContext(strictly("checkpointSink"), context)(undefined, {}, 8192);
  fitting.sink.open(600e6, proxy([...QWEN3.slice(0, 6), 8192]), "int8", proxy(qwen3));
  assert.equal(counted[0][0][6], 8192);
  assert.equal(fitting.context, undefined);
}
console.log("ok: a context past what the memory holds is cut to the longest that fits, and the header written so as it passes (T281)");

// T329.2.2: a Gemma 4's table of every layer's inputs stays in the file the checkpoint is kept in. On the first visit
// sink.open() makes the memory without it (the bytes after it as much lower), every byte goes to the file as it comes,
// and the engine reads the table's rows from that file (the keeper); on the next, a kept one's file read from once it is
// opened (attach()). The model is let go of with its file; where the table was not all written, it is loaded again
// with the table in the memory, as it is where the file is kept as another dtype, or where its file cannot be opened
{
  const ask = (code: string) => vm.runInContext(strictly(code), context);
  ask("roundBegan([])");
  const GEMMA = [64, 128, 10, 4, 1, 100, 64], size = 40000, hole = [10000, 28000];
  const form = { ...FORM, arch: "gemma4", per_layer: 16 };
  // (the table as external_tensors() places it: 100 rows of 160 int8 values, then their scales, 20 bytes a row)
  const tensors = { per_layer_table: { kind: "int8", offset: 10000, shape: [100, 160], group: 32, scales: 26000 } };
  const bytes = Uint8Array.from({ length: size }, (_, i) => (i * 13 + 7) & 255);
  let handed: any;
  context.stand.forward = { ...context.stand.forward, external: (args: any) => { handed = args; return {}; } };
  context.stand.python = { external_tensors: () => ({ toJs: () => tensors, destroy() {} }), Llama: { callKwargs: () => ({}) } };
  ask("forwardModule = stand.forward; llm.external_tensors = stand.python.external_tensors; llm.Llama = stand.python.Llama");
  const keeperOf = (dtype = "int8", whole = true) => {
    const file = new Uint8Array(size), keep = { dtype, held: null as any, closed: 0, file,
      holding(stretch: any) { keep.held = stretch; }, write(offset: number, chunk: Uint8Array) { file.set(chunk, offset); },
      read(into: Uint8Array, at: number) { into.set(file.subarray(at, at + into.length)); return into.length; }, whole: () => whole, close() { keep.closed++; } };
    return keep;
  };
  const sunk = (keep: any, dtype = "int8", given = form) => {
    const into = ask("checkpointSink")(keep);
    into.sink.open(size, proxy(GEMMA), dtype, proxy(given));
    for (let at = 0; at < size; at += 7000) {
      const data = bytes.subarray(at, Math.min(at + 7000, size));
      into.sink.write(at, { getBuffer: () => ({ data, release() {} }) });
    }
    return into;
  };
  const inMemory = (length: number) => new Uint8Array(ask("weightsNow").buffer, 0, length);
  const without = Uint8Array.from([...bytes.subarray(0, hole[0]), ...bytes.subarray(hole[1])]);
  await ask("loadBegan({ id: 'gemma' })");
  // the first visit
  const keep = keeperOf(), into = sunk(keep);
  assert.deepEqual(into.weights.hole, hole);
  assert.deepEqual(keep.held, hole, "the keeper was told the stretch it holds");
  assert.deepEqual(keep.file, bytes, "every byte to the file as it came");
  assert.deepEqual(inMemory(without.length), without, "the memory holds the checkpoint without the table, the rest moved down");
  into.weights.llama({}, {});
  const { apart } = handed;
  assert.equal(handed.oneThread, false, "the engine is told no one thread was asked for (T371)");
  assert.deepEqual([apart.stored, apart.place(5), apart.place(hole[1]), apart.place(size - 1)], [size - (hole[1] - hole[0]), 5, hole[0], size - 1 - (hole[1] - hole[0])]);
  apart.rows(10000 + 3 * 160, 160, 30000);
  assert.deepEqual(new Uint8Array(ask("weightsNow").buffer, 30000, 160), bytes.subarray(10480, 10640), "a row read from the file into the memory");
  assert.equal(ask("rowsReady")({ id: "gemma" }), true);
  await ask("rowsLetGo")();
  await ask("rowsLetGo")();
  assert.equal(keep.closed, 1, "the file let go of with the model, once");
  // a table not all written: loaded again, with the table in the memory from then on (and its file let go of)
  const short = keeperOf("int8", false), again = sunk(short);
  again.weights.llama({}, {});
  assert.equal(ask("rowsReady")({ id: "gemma" }), false);
  await ask("rowsLetGo")();
  assert.equal(short.closed, 1);
  const third = sunk(keeperOf());
  assert.equal(third.weights.hole, null, "a model whose table was not all kept keeps it in the memory, this visit");
  assert.deepEqual(inMemory(size), bytes);
  // the next visit: a kept one, read whole but the table, and its file attached before the engine is made
  await ask("loadBegan({ id: 'gemma, kept' })");
  const kept = ask("weightsBuffer")(size, GEMMA, { ...form, dtype: "int8" }, undefined, true);
  assert.deepEqual(kept.hole, hole);
  for (let at = 0; at < size; at += 7000) kept.write(at, bytes.slice(at, Math.min(at + 7000, size)));
  assert.deepEqual(inMemory(without.length), without);
  const reader = keeperOf();
  reader.file.set(bytes);
  kept.attach(reader);
  kept.llama({}, {});
  handed.apart.rows(10000, 160, 30000);
  assert.deepEqual(new Uint8Array(ask("weightsNow").buffer, 30000, 160), bytes.subarray(10000, 10160));
  assert.equal(ask("rowsReady")({ id: "gemma, kept" }), true, "a kept file is whole");
  await ask("rowsLetGo")();
  assert.equal(reader.closed, 1);
  // (T521: the review of T329.2.2) and loadConverted() asks the kept parts to skip the table once the first part's
  // header says where it is (a kept file read whole is 2.6 GB too many on a real Gemma 4, and the same model after)
  const first = new Uint8Array(7000);
  first.set(new Uint8Array(new Int32Array(GEMMA).buffer));
  const skipped: any[] = [];
  context.stand.kept = { BEFORE, contextOf, contextRead, contextSet, openKept: async () => ({ manifest: { bytes: size, options: { ...form, dtype: "int8" } }, where: "opfs",
    async *parts(skipping: any) {
      skipped.push(skipping.range);
      yield first;
      skipped.push(skipping.range && [...skipping.range]);
      throw new Error("no more parts here");
    } }) };
  ask("keptModule = stand.kept");
  const missed = await ask("loadConverted")({ id: "gemma, kept" }, new AbortController().signal, 1);
  assert.match(missed.miss, /no more parts here/);
  assert.deepEqual(skipped, [undefined, hole], "the table skipped once the header said where it is");
  await ask("rowsLetGo")();
  // the table in the memory: a file kept as another dtype than the model is converted to, a model without the table, ?without=kernels
  for (const [keeping, dtype, given] of [[keeperOf("int8"), "int6", form], [keeperOf(), "int8", { ...form, per_layer: 0 }]]) {
    const plain = sunk(keeping, dtype, given);
    assert.equal(plain.weights.hole, null);
    assert.equal(keeping.held, null);
    assert.ok(keeping.file.every((byte: number) => byte === 0), "nothing to a file the table does not stay in");
  }
  ask('roundBegan(["kernels"])');
  assert.equal(ask("weightsBuffer")(size, GEMMA, { ...form, dtype: "int8" }, keeperOf(), true).hole, null);
  ask("roundBegan([])");
  // (T371) the engine is told whether the page asked for one thread, which is why an isolated page's memory is not shared
  ask("threadsRequest = { fixed: 1 }");
  sunk(keeperOf()).weights.llama({}, {});
  assert.equal(handed.oneThread, true, "?threads=1 told to the engine");
  ask("threadsRequest = undefined");
  await ask("rowsLetGo")();
  console.log("ok: a Gemma 4's table of every layer's inputs stays in the file it is kept in as it comes (or was kept in), the rest in the memory; " +
    "its rows are read from there, the file let go of with the model; where the table was not all written it is loaded again with the table in the memory");
}


}
