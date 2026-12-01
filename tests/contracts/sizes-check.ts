// tests/contracts/sizes-check.ts (T375.5): what sizes a model before it is loaded, each part by itself with stand-ins for its
// neighbours: the table of the architectures (src/runtime/forward/architectures.ts), a model's sizes of its header and
// form (sizes.ts's sizesOfForm(), kindsHad()), footprint() (memory.ts) with a table of kinds written here, and what
// alone.ts answers of the GPU (gpuBytes(), layerWeightsOf(), gpuOnlyUnfit()) by the facts of the two tables. No engine,
// no model, no kernels, no Pyodide. Node only, under a second, in the light suite.
//
//   node tests/contracts/sizes-check.ts
//
// What it sees: that footprint() counts what the kinds it is handed say (a token's frame, what is apart from it, what
// the layers keep, keys and values for the kinds that cache them) and names none of them; that the packing's line and
// the architecture's line are what it reads (a line changed changes the count as the line says); that a model goes on
// the GPU alone by its facts.
// What it does not see: whether the lines are right (tests/contracts/plan-keys-check.ts holds the architectures and the kinds'
// layers() and widths() to Python's plans, tests/kernels/kernel-registry-check.ts the packings to Python's dtypes), and
// whether footprint() holds what an engine places (tests/runtime/memory-check.ts, tests/contracts/plan-facts-check.ts).
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";

const { ARCHITECTURES, architectureOf } = await import(runtimeUrl("forward/architectures.js"));
const { sizesOfForm, sizesOfPlan, kindsHad } = await import(runtimeUrl("forward/sizes.js"));
const { footprint, keysInHalf } = await import(runtimeUrl("forward/memory.js"));
const { gpuBytes, layerWeightsOf, gpuOnlyUnfit, aloneFactsUnfit, gpuWeightBytes } = await import(runtimeUrl("forward/alone.js"));
const { PACKED, BATCH, weightBytes } = await import(runtimeUrl("jobs.js"));
const { LAYER_KINDS } = await import(runtimeUrl("forward/kinds.js"));

const align = (n: number) => Math.ceil(n / 64) * 64;
// [dim, hidden, layers, heads, kvHeads, vocab, seqLen]
const HEADER = [64, 192, 6, 4, 2, 1000, 128];

// ---- the architectures
{
  assert.ok(["llama", "gpt2", "neox", "qwen35", "lfm2"].every((name) => Object.hasOwn(ARCHITECTURES, name)));
  for (const [name, line] of Object.entries<Record<string, unknown>>(ARCHITECTURES)) {
    assert.deepEqual(Object.keys(line).sort(), ["activation", "gate", "gatedFfn", "headGate", "layerNorm", "local", "positions", "rope"], name);
    assert.equal(architectureOf(name), line);
  }
  for (const name of ["no such architecture", "toString", "constructor", ""]) assert.equal(architectureOf(name), ARCHITECTURES.llama, "a name the table has not is sized as a Llama (Python refuses it by its own words)");
  console.log(`ok: the ${Object.keys(ARCHITECTURES).length} architectures' lines, and a Llama's for a name that is none of them`);
}

// ---- stand-ins: two kinds of layers written here. "plain" attends and caches (as the product's attention: the kind of
// a layer that no kind says is its own); "echo" keeps a state, says which layers of a form are its own by a key of its
// own, has a width of its own, an array apart from the frame and two things it keeps
const asked: [string, any][] = [];
const plain = { frame: (sizes: any) => { asked.push(["plain", sizes]); return { arrays: sizes.gate ? [["gate", 40]] : [], apart: [["scores", 1000]] }; }, cached: (sizes: any, _form: any, layers: any[]) => ({ widths: layers.map(() => sizes.widths.kv), windows: layers.map(() => 0) }), make() {} };
const echo: {
  layers: (form: { echo?: { every: number; wide: number } }, count: number) => boolean[] | null;
  widths: (form: { echo?: { every: number; wide: number } }) => Record<string, unknown>;
  frame: (sizes: any) => { arrays: [string, number][]; apart: [string, number][]; widest: number };
  state?: (sizes: any, count: number) => number[];
  cached?: (sizes: any, form: any, layers: any[]) => { widths: number[]; windows: number[] };
  make(): void;
} = {
  layers: ({ echo: numbers }, count) => (numbers ? Array.from({ length: count }, (_, l) => l % numbers.every === 0) : null),
  widths: ({ echo: numbers }) => (numbers ? { echo: { wide: numbers.wide } } : {}),
  frame: (sizes) => { asked.push(["echo", sizes]); return { arrays: [["heard", sizes.widths.echo.wide * 4]], apart: [["far", 300]], widest: sizes.widths.echo.wide }; },
  state: (sizes, count) => [count * 1000, 20],
  make() {},
};
const KINDS = { attention: plain, echo };

// ---- a model's sizes of its header and its form
{
  const none = sizesOfForm(HEADER, {}, KINDS);
  assert.deepEqual(none, { dim: 64, hidden: 192, heads: 4, kvHeads: 2, seqLen: 128, kinds: Array(6).fill("attention"), widths: { q: 64, kv: 32, linear: null, rotated: [64, 192] }, gate: false, headGate: false, numbers: {} });
  const form = { head_dim: 32, echo: { every: 3, wide: 256 } }, some = sizesOfForm(HEADER, form, KINDS);
  assert.deepEqual(some.kinds, ["echo", "attention", "attention", "echo", "attention", "attention"], "a layer is of the kind that says so of the form, and attends where none does");
  assert.deepEqual(some.widths, { q: 128, kv: 64, linear: null, echo: { wide: 256 }, rotated: [64, 128, 192, 256] },
    "the heads' widths by the head's size, a kind's own widths, and every width a matrix reads (a kind's widest among them), in order");
  assert.equal(some.numbers, form, "the kinds' numbers are the form's, under their names");
  assert.deepEqual(kindsHad(some, KINDS), [{ kind: "attention", count: 4 }, { kind: "echo", count: 2 }], "the kinds a model has, in the table's order");
  assert.deepEqual(kindsHad(none, KINDS), [{ kind: "attention", count: 6 }], "and not a kind it has no layer of");
  assert.deepEqual(kindsHad(some, { echo, attention: plain }).map(({ kind }: { kind: string }) => kind), ["echo", "attention"], "(the table's order, not the layers')");
  // two kinds that both say a layer is theirs: the first of the table has it
  const twice = sizesOfForm(HEADER, form, { attention: plain, first: { ...echo, layers: (_: unknown, count: number) => Array(count).fill(true) }, echo });
  assert.deepEqual(twice.kinds, Array(6).fill("first"));
  // the gate is the architecture's line, nothing of the form's
  assert.deepEqual(["llama", "gpt2", "neox", "qwen35", "lfm2", undefined, "no such"].map((arch) => sizesOfForm(HEADER, { arch }, KINDS).gate), [false, false, false, true, false, false, false]);
  // and of a plan: what the plan says, said again
  const plan = { dim: 1, hidden_dim: 2, n_heads: 3, n_kv_heads: 6, seq_len: 4, layers: [{ kind: "a" }, { kind: "b" }], widths: { q: 5 }, tensors: { wg: {} } };
  assert.deepEqual(sizesOfPlan(plan), { dim: 1, hidden: 2, heads: 3, kvHeads: 6, seqLen: 4, kinds: ["a", "b"], widths: plan.widths, gate: true, headGate: false, numbers: plan });
  // (T344: a gate of each head, a Spark-X2.5's, of the form's architecture and of the plan's row)
  assert.deepEqual(["qwen35", "spark", "llama"].map((arch) => [sizesOfForm(HEADER, { arch }, KINDS).gate, sizesOfForm(HEADER, { arch }, KINDS).headGate]),
    [[true, false], [true, true], [false, false]]);
  assert.deepEqual([sizesOfPlan({ ...plan, tensors: { head_gate: {} } }).gate, sizesOfPlan({ ...plan, tensors: { head_gate: {} } }).headGate], [true, true]);
  assert.equal(sizesOfPlan({ ...plan, tensors: {} }).gate, false);
  console.log("ok: a model's sizes of its header and form: every layer's kind by the kinds' own word, the widths, the kinds had in the table's order; and of a plan as the plan says");
}

// ---- footprint() counts what the kinds say
{
  const options = { dtype: "float32" };
  const count = (form: Record<string, unknown>, kinds: Record<string, unknown> = KINDS) => footprint(HEADER, 1e6, { ...options, ...form }, kinds);
  const [dim, hidden, layers, heads, kvHeads, vocab, seqLen] = HEADER, kv = kvHeads * (dim / heads);
  // every layer attends: a megabyte, BATCH frames and what is apart, the logits, and the keys and values of every layer
  const frame = (q: number, read: number, extra: number) => [dim, Math.max(dim, q, read), dim, q, kv, kv, dim, hidden, hidden].reduce((sum, n) => sum + align(n * 4), 0) +
    align(Math.max(dim, hidden, q, read)) + align(Math.ceil(Math.max(dim, hidden, q, read) / 32) * 4) + extra;
  asked.length = 0;
  assert.equal(count({}), 2 ** 20 + BATCH * (frame(dim, 0, 0) + align(1000)) + vocab * 4 + seqLen * layers * 2 * kv * 4);
  assert.ok(asked.length > 0 && asked.every(([kind]) => kind === "plain"), "a kind the model has no layer of is not asked");
  // two layers of six echo: their array in the frame (and xb and xq as wide as it reads), what they keep apart from it,
  // their two things kept (each as the engine takes it of the memory), and no keys and values for them
  asked.length = 0;
  const form = { echo: { every: 3, wide: 256 } };
  assert.equal(count(form), 2 ** 20 + BATCH * (frame(dim, 256, align(256 * 4)) + align(1000) + align(300)) + vocab * 4 + align(2 * 1000) + align(20) + seqLen * 4 * 2 * kv * 4);
  assert.ok(asked.some(([kind]) => kind === "echo") && asked.every(([, sizes]) => sizes.widths.echo.wide === 256), "each kind is asked with the model's sizes");
  // a rotated basis: a place in the frame for a rotated input, and the signs of every width (the kind's among them)
  assert.equal(count({ ...form, rotated: { block: 64 } }) - count(form), BATCH * align(256 * 4) + [64, 192, 256].reduce((sum, width) => sum + align(width * 4), 0));
  // a kind that says nothing of what it keeps, and caches nothing, adds its frame alone
  const quiet = { ...echo, state: undefined };
  assert.equal(count(form, { attention: plain, echo: quiet }), count(form) - align(2000) - align(20));
  assert.equal(count(form, { attention: plain, echo: { ...echo, cached: plain.cached } }), count(form) + seqLen * 2 * 2 * kv * 4, "keys and values for the layers of a kind that caches them");
  // T641.6: each layer where its kind says it keeps them: of its own width (none: it keeps none), and the ring of its
  // window's positions where the context is long enough (ringPositions(): 2 * (24 + BATCH) of 128 here)
  const placed = (widths: number[], windows: number[]) => ({ attention: plain, echo: { ...echo, cached: (_sizes: unknown, _form: unknown, layers: unknown[]) => ({ widths: layers.map((_, at) => widths[at]), windows: layers.map((_, at) => windows[at]) }) } });
  assert.equal(count(form, placed([3 * kv, 0], [0, 0])), count(form) + seqLen * 2 * 3 * kv * 4, "a layer's own width, and none for one that keeps none");
  assert.equal(count(form, placed([kv, kv], [24, 64 - BATCH])), count(form) + (2 * (24 + BATCH) + seqLen) * 2 * kv * 4, "a ring where it is shorter than the context");
  assert.equal(count({ ...form, direct: true }, placed([kv, kv], [24, 64 - BATCH])), count({ ...form, direct: true }), "(none on the GPU alone)");
  // the gate, by the architecture's line alone
  assert.equal(count({ arch: "qwen35" }) - count({ arch: "llama" }), BATCH * align(40));
  // (the product's table is the default)
  assert.equal(footprint(HEADER, 1e6, options), footprint(HEADER, 1e6, options, LAYER_KINDS));
  console.log("ok: footprint() with a table of kinds written here: a token's frame, what is apart from it, what the layers keep and the keys and values of those that cache, each as the kinds say");
}

// ---- footprint() reads the packing's line and the architecture's
{
  const size = 36e6, wide = [1024, 4096, 4, 16, 16, 32000, 256], [dim, , , , , vocab, seqLen] = wide, headSize = 64;
  for (const [dtype, packing] of Object.entries<any>(PACKED)) {
    const of = (more: Record<string, unknown>) => footprint(wide, size, { dtype, outliers: 0, ...more });
    // the weights of a file are its bytes by the bytes of a weight; relaxed SIMD's corrections are four bytes a group
    // where the packing's relaxed kernel takes them, and nothing where it does not
    const weights = size / weightBytes(packing);
    assert.ok(Math.abs(of({ relaxed: true }) - of({ relaxed: false }) - (packing.sums ? (weights / packing.group) * 4 : 0)) <= 1, `${dtype}: the corrections`);
    // off the int8 kernels every weight is widened to float32
    assert.ok(Math.abs(of({ int8: false, relaxed: false }) - of({ relaxed: false }) - weights * 4) <= 1, `${dtype}: widened`);
    // the scales of a token's activations as its kernels take them: xs bytes a group of 32
    assert.equal(of({ relaxed: false }) - footprint(wide, size, { dtype: "float32" }) - seqLen * headSize * 4, BATCH * (align((4096 / 32) * packing.xs) - align((4096 / 32) * 4)), `${dtype}: the bytes of xs, and the RoPE tables a packed file leaves out`);
    // float16 keys and values only of packed weights
    assert.ok(of({ halfKV: true, shared: true }) < of({ shared: true }) && keysInHalf(wide, size, { dtype, halfKV: true, shared: true }), `${dtype}: float16 keys and values`);
  }
  for (const dtype of ["float32", "float16"]) {
    assert.equal(footprint(wide, size, { dtype, halfKV: true, shared: true }), footprint(wide, size, { dtype, shared: true }), `${dtype}: float32 keys and values, whatever the caller allows`);
    assert.equal(keysInHalf(wide, size, { dtype, halfKV: true, shared: true }), false);
  }
  // a table of positions: no matrix (not among the weights that have corrections), widened of a packed file; and the
  // RoPE tables Python makes of any file of a model without RoPE, and of a packed file of one with it; and (T261) the
  // two tables of the local layers, which no file has, of an architecture that may have such layers, where the options
  // say the model has (T510: none of one without; a window as long as the context, so that no ring changes the keys)
  const lines = Object.entries<any>(ARCHITECTURES).filter(([, { gate }]) => !gate);
  for (const [arch, { positions, rope, local }] of lines) {
    const more = local ? seqLen * headSize * 4 : 0, said = local ? { local: { layers: [0], window: seqLen } } : {};
    const float = footprint(wide, size, { dtype: "float32", arch, ...said }) - footprint(wide, size, { dtype: "float32" });
    assert.equal(float, (rope ? 0 : seqLen * headSize * 4) + more, `${arch}: a float32 file`);
    // (T510's review: options that say there are none (null) count no tables of them, and a form alone, which is all
    // a conversion's sink.open() has, says nothing and counts them: a Gemma 2's window is the whole context, and no
    // ring makes up for the keys and values counted of every layer of every position)
    if (local) {
      const gap = (options: object) => footprint(wide, size, { dtype: "float32", arch, ...options }) - footprint(wide, size, { dtype: "float32" });
      assert.equal(gap({ local: null }), rope ? 0 : seqLen * headSize * 4, `${arch}: no local layers, no tables of theirs`);
      assert.equal(gap({}), (rope ? 0 : seqLen * headSize * 4) + more, `${arch}: a form that says nothing of local layers`);
    }
    const packed = footprint(wide, size, { dtype: "int8", arch, relaxed: false, outliers: 0, ...said }) - footprint(wide, size, { dtype: "int8", relaxed: false, outliers: 0 });
    assert.equal(packed, (positions ? seqLen * dim * 4 : 0) + more, `${arch}: an int8 file`);
    const corrected = footprint(wide, size, { dtype: "int8", arch, outliers: 0, ...said }) - footprint(wide, size, { dtype: "int8", outliers: 0 }) - packed;
    assert.ok(Math.abs(corrected + (positions ? (seqLen * dim) / 8 : 0)) <= 1, `${arch}: no corrections for a table of positions`);
  }
  assert.ok(lines.some(([, { positions }]) => positions) && lines.some(([, { rope }]) => !rope) && lines.some(([, { local }]) => local),
    "(the table has a line with a table of positions, one without RoPE and one with local layers)");
  // an embedding apart from the classifier (a negative vocabulary) is no matrix either
  assert.ok(Math.abs(footprint(wide, size, { dtype: "int8", outliers: 0 }) - footprint([...wide.slice(0, 5), -vocab, seqLen], size, { dtype: "int8", outliers: 0 }) - (vocab * dim) / 8) <= 1);
  console.log(`ok: footprint() by the lines of the two tables: the weights, the corrections and the activations' scales of ${Object.keys(PACKED).join(", ")}; float16 keys and values of packed weights only; a table of positions and RoPE's tables by the architecture`);
}

// ---- the GPU: what it would hold, and whether a model goes on it alone, by the same facts
{
  const header = [2048, 8192, 16, 32, 8, 128256, 4096], [dim, hidden, layers] = header;
  // (T271.4: and the gate of the attention's output, a matrix as wide as q, where the architecture has one; T344: or a
  // row a head, a Spark-X2.5's)
  for (const [arch, { gatedFfn, gate, headGate, positions }] of Object.entries<any>(ARCHITECTURES)) {
    const matrices = 2 * dim * dim + 2 * (dim / 4) * dim + (gatedFfn ? 3 : 2) * hidden * dim + (!gate ? 0 : headGate ? header[3] * dim : dim * dim);
    assert.equal(layerWeightsOf(header, { arch }), layers * matrices, `${arch}: the weights of a layer's matrices, ${gatedFfn ? "three" : "two"} of the FFN`);
    for (const dtype of ["int8", "int6", "ternary"]) {
      assert.equal(gpuBytes(header, { arch, dtype }) - gpuBytes(header, { arch: "llama", dtype }), layers * (matrices - layerWeightsOf(header, {}) / layers) * gpuWeightBytes(dtype) + (positions ? header[6] * dim * 4 : 0), `${arch}, ${dtype}: on the GPU`);
    }
  }
  assert.equal(layerWeightsOf(header, { head_dim: 128 }), layers * (2 * 4096 * dim + 2 * 1024 * dim + 3 * hidden * dim), "(by the head's size where the form says one)");
  // T334.4: a Gemma 4's layers each of its own sizes, the E2B's (google/gemma-4-E2B-it's config.json): heads of 256 and
  // every fifth layer's of 512, the last 20 reading the keys and values of a layer before them (no k nor v of their own)
  // and of an FFN twice as wide, an input of every layer of 256 (the projection of the embedded rows, a layer's gate and
  // its projection back)
  {
    const e2b = [1536, 6144, 35, 8, 1, 262144, 4096], [dim, hidden, layers, heads, , vocab, seqLen] = e2b, perLayer = 256;
    const wide = [4, 9, 14, 19, 24, 29, 34], shared = Array.from({ length: 20 }, (_, i) => 15 + i);
    const form = { arch: "gemma4", head_dim: 256, wide: { layers: wide, head_dim: 512 }, kv_shared: { layers: shared, from: shared.map((l) => (wide.includes(l) ? 14 : 13)) },
      double: shared, per_layer: perLayer };
    let weights = layers * perLayer * dim, keys = 0;
    for (let l = 0; l < layers; l++) {
      const head = wide.includes(l) ? 512 : 256, own = !shared.includes(l);
      weights += 2 * heads * head * dim + (own ? 2 * head * dim : 0) + 3 * (own ? 1 : 2) * hidden * dim + 2 * perLayer * dim;
      keys += own ? head : 0;
    }
    assert.equal(layerWeightsOf(e2b, form), weights, "a Gemma 4's layers' weights, each layer's of its own sizes");
    const bytes = (weights + vocab * dim) * gpuWeightBytes("int8") + layers * 2 * dim * 4 + 2 * keys * seqLen * 2 + seqLen * 512 * 4 + 3 * vocab * 4;
    assert.ok(Math.abs(gpuBytes(e2b, { ...form, dtype: "int8" }) - bytes) < 1, `a Gemma 4 on the GPU: ${gpuBytes(e2b, { ...form, dtype: "int8" })} against ${bytes}`);
  }
  const adapter = { fallback: false, packed: true, limits: { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32 } };
  // by the architecture's facts: RMSNorms, a gated FFN, no table of positions (T271.4: a gate of the attention's output
  // is the GPU's alone too now, a Qwen3.5's; T344: a Spark-X2.5's of its heads, and its exact GELU). T382: each fact by a reason of its
  // own, the first of them in aloneFactsUnfit()'s order (said to nobody but the tests: the worker reads yes or no)
  const STATE = "layers that keep a state are not on the GPU yet",
    ACTIVATION = "a gate of the FFN that is neither SiLU's nor GELU's is not on the GPU alone";
  for (const [arch, { activation }] of Object.entries<any>(ARCHITECTURES)) {
    const said = gpuOnlyUnfit(header, "int8", { arch }, adapter);
    assert.equal(said, !["silu", "gelu", "gelu_erf"].includes(activation) ? ACTIVATION : null, `${arch}: ${said}`);
  }
  // (T294: GPT-2 and GPT-NeoX are on the GPU alone too; T334.3: Gemma 3/4 and PLaMo 3; T344: Spark-X2.5; BitNet's squared ReLU is not)
  assert.deepEqual(["llama", "gpt2", "neox", "qwen35", "lfm2", "gemma3", "gemma4", "plamo3", "spark", "bitnet"].map((arch) => gpuOnlyUnfit(header, "int8", { arch }, adapter)),
    [null, null, null, null, null, null, null, null, null, ACTIVATION]);
  // (T334.3's review: a Gemma 2 passes by its architecture's facts, as the line above says, but not by its form: the cap
  // of its scores, which the converter writes, keeps it off the GPU alone before it is loaded; the name alone decides
  // nothing of it)
  const CAPPED = "attention whose scores are capped is not on the GPU yet";
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "gemma2" }, adapter), null);
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "gemma2", score_softcap: 50 }, adapter), CAPPED, "a Gemma 2 whose scores are capped went on the GPU alone");
  // (T682: and a table of every layer's inputs, a Gemma 4's, with no test asking for it: the owner's choice, 2026-11-26.
  // Its rows stay where the model is kept, or in the memory where nothing keeps it: worker/weights.ts's tableInFile())
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "gemma4", per_layer: 32 }, adapter), null, "a Gemma 4 with its table of every layer's inputs was kept off the GPU alone");
  // (T487: the table's five lines never have one of these facts without another, so each is asked by itself here, of
  // facts no architecture has: RMSNorms with GPT-2's FFN, LayerNorms with a gated one, a table of positions alone)
  const LLAMAS = { stateful: false, positions: false, gatedFfn: true, layerNorm: false, activation: "silu", local: false };
  assert.equal(aloneFactsUnfit(LLAMAS), null);
  // (T261: an activation nobody named, or none, is neither a SiLU's nor a GELU's; T334.3: a GELU and local layers are the
  // GPU alone's; T344: the exact GELU too, and a BitNet's squared ReLU not)
  for (const [fact, value, reason] of [["stateful", true, STATE], ["positions", true, null], ["gatedFfn", false, null], ["layerNorm", true, null],
    ["activation", "gelu", null], ["activation", "gelu_erf", null], ["activation", "relu2", ACTIVATION], ["activation", "relu", ACTIVATION], ["activation", undefined, ACTIVATION], ["local", true, null]] as [string, unknown, string | null][]) {
    assert.equal(aloneFactsUnfit({ ...LLAMAS, [fact]: value }), reason, `a model that is a Llama but for ${fact} = ${value}`);
  }
  // (the order: the first of them that holds)
  assert.deepEqual([aloneFactsUnfit({ stateful: true, positions: true, gatedFfn: false, layerNorm: true, activation: "relu2" }),
    aloneFactsUnfit({ ...LLAMAS, positions: true, gatedFfn: false, layerNorm: true, activation: "relu2" })],
  [STATE, ACTIVATION]);
  // and every layer attending: the form's layers that keep a state keep the model off it, whatever its name, but for a
  // Qwen3.5's linear-attention layers (T271.4: the GPU alone keeps their state itself)
  const linear = { every: 4, key_heads: 16, value_heads: 16, key_dim: 128, value_dim: 128, conv: 4 };
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "llama", linear }, adapter), null);
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "qwen35", linear }, adapter), null);
  // (T271.4: their matrices are each one piece of what the device binds: a token's layer reads them whole)
  // (wqkv: 6144 rows of 2048, 12 MiB, past 8; every other matrix of this header within it)
  const narrow = { ...adapter, limits: { maxStorageBufferBindingSize: 8 * 2 ** 20, maxBufferSize: 8 * 2 ** 20 } };
  assert.equal(gpuOnlyUnfit([2048, 1024, 16, 32, 8, 128256, 4096], "int8", { arch: "qwen35", linear }, narrow), "a layer's matrices are past a buffer of this GPU");
  assert.equal(gpuOnlyUnfit([2048, 1024, 16, 32, 8, 128256, 4096], "int8", { arch: "qwen35" }, narrow), null, "(the same without its linear-attention layers)");
  // (T634.3's review: by their bytes on the GPU, the packing they are held as there's: binary's are ternary's codes, twice
  // the checkpoint's. wqkv as ternary's codes is 3 MiB, past 2, and its bits 1.5 MiB, within)
  const two = { ...adapter, packed: true, limits: { maxStorageBufferBindingSize: 2 * 2 ** 20, maxBufferSize: 2 * 2 ** 20 } };
  for (const dtype of ["ternary", "binary"]) {
    assert.equal(gpuOnlyUnfit([2048, 1024, 16, 32, 8, 128256, 4096], dtype, { arch: "qwen35", linear }, two), "a layer's matrices are past a buffer of this GPU", `${dtype}: wqkv by its bytes on the GPU`);
    assert.equal(gpuOnlyUnfit([2048, 1024, 16, 32, 8, 128256, 4096], dtype, { arch: "qwen35" }, two), null, `${dtype}: (the same without its linear-attention layers)`);
  }
  // (T567: a linear-attention layer's taps are held twice on the GPU, as gpu/linear.ts makes them: the plan's vector of
  // them (taps × mixed) and the rows the convolution reads (taps × mixed, a place's): a tap more is 2 × mixed floats a layer,
  // of the three linear layers of four (one attending every four), mixed = 2 × 16 × 128 + 16 × 128)
  {
    const small = [64, 96, 4, 4, 2, 100, 32], mixed = 2 * 16 * 128 + 16 * 128;
    assert.equal(gpuBytes(small, { arch: "qwen35", linear: { ...linear, conv: 5 } }) - gpuBytes(small, { arch: "qwen35", linear }), 3 * 2 * mixed * 4,
      "a tap more of a Qwen3.5's three linear-attention layers: their taps and the rows they read");
    // (T641.3: and their matrices, a second copy of what kinds.ts's gpu.alone says: q, k and v as one (mixed), z and
    // the output (read = 16 × 128 each); the attending layer's q, k, v, o and the gate of its output (q 64, kv 32); the
    // FFN's three of every layer)
    const read = 16 * 128;
    assert.equal(layerWeightsOf(small, { arch: "qwen35", linear }), (2 * 64 + 2 * 32 + 64) * 64 + 3 * (mixed + 2 * read) * 64 + 4 * 3 * 96 * 64,
      "the weights of a Qwen3.5's matrices: its attending layer's and its three linear-attention layers'");
  }
  // (T573: and a place's state, bound whole: 16 value heads of 128 × 128 floats are 1 MiB, past a device that binds 512
  // KiB, where every matrix of this small header is within it: wqkv, 6144 rows of 64, is 384 KiB)
  const half = { ...adapter, limits: { maxStorageBufferBindingSize: 2 ** 19, maxBufferSize: 2 ** 19 } };
  assert.equal(gpuOnlyUnfit([64, 96, 4, 4, 2, 100, 32], "int8", { arch: "qwen35", linear }, half), "a layer's state is past a buffer of this GPU");
  assert.equal(gpuOnlyUnfit([64, 96, 4, 4, 2, 100, 32], "int8", { arch: "qwen35", linear }, { ...half, limits: { maxStorageBufferBindingSize: 2 ** 20, maxBufferSize: 2 ** 20 } }), null,
    "(a device that binds 1 MiB takes it)");
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "lfm2", convolution: { layers: "ca".repeat(8), taps: 3 } }, adapter), STATE);
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "lfm2", convolution: { layers: "a".repeat(16), taps: 3 } }, adapter), null, "(an LFM2 without a convolution layer has a Llama's facts)");
  assert.equal(gpuOnlyUnfit(header, "int8", { rotated: { block: 1024 } }, adapter), null, "(T271.1: a rotated basis is the GPU's, its packed forms')");
  // (T363.5's review: a model of llama.cpp's blocks says the dtype int8, so this line of gpuOnlyUnfit() alone kept it off
  // the GPU alone; a form that names no kinds is as before. T547.3.7: of kinds the GPU takes it goes, where the
  // browser has the packed int8 dot; a kind no packing has keeps it off)
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "llama", kinds: { w1: ["IQ2_XXS", "int8"] } }, { ...adapter, packed: true }), null, "rows as blocks the GPU takes, on the GPU alone");
  assert.equal(gpuOnlyUnfit(header, "int8", { arch: "llama", kinds: { wcls: "Q4_K" } }, { ...adapter, packed: true }), null, "and one row of a kind of its own");
  assert.match(gpuOnlyUnfit(header, "int8", { arch: "llama", kinds: { w1: ["IQ2_XXS", "int8"] } }, { ...adapter, packed: false }) ?? "", /packed int8 dot/, "not without the packed int8 dot");
  assert.notEqual(gpuOnlyUnfit(header, "int8", { arch: "llama", kinds: { w1: ["Q4_0", "int8"] } }, { ...adapter, packed: true }), null, "nor of a kind no packing has");
  for (const kinds of [{}, null, undefined]) assert.equal(gpuOnlyUnfit(header, "int8", { arch: "llama", kinds }, adapter), null, "a form that names no kinds is a Llama's");
  // by the packing's line: whether a model of it may be there alone, and what its shaders need of the browser
  const lacking = { ...adapter, packed: false };
  // (a packing the GPU does not hold at all, gpu: null, stays on the CPU as well)
  for (const [dtype, { gpu }] of Object.entries<any>(PACKED)) {
    assert.equal(gpuOnlyUnfit(header, dtype, {}, adapter), gpu?.alone ? null : `${dtype} weights stay on the CPU`);
    assert.equal(gpuOnlyUnfit(header, dtype, {}, lacking), !gpu?.alone ? `${dtype} weights stay on the CPU`
      : gpu.dot ? `${dtype} weights need the packed int8 dot product of WGSL, which this browser lacks` : null);
  }
  assert.ok(Object.values<any>(PACKED).some(({ gpu }) => !gpu?.alone) && Object.values<any>(PACKED).some(({ gpu }) => gpu?.dot), "(the table has a packing that stays on the CPU and one that needs the dot)");
  for (const dtype of ["float32", "float16", "made-up"]) assert.equal(gpuOnlyUnfit(header, dtype, {}, adapter), `${dtype} weights stay on the CPU`);
  assert.deepEqual([gpuOnlyUnfit(header, "int8", {}, null), gpuOnlyUnfit(header, "int8", {}, { ...adapter, fallback: true }), gpuOnlyUnfit(header, "int8", {}, { ...adapter, fallback: true }, { fallback: true })],
    ["no GPU adapter here", "a fallback adapter: the CPU in the GPU's place", null]);
  assert.equal(gpuOnlyUnfit(header, "int8", { head_dim: 30 }, adapter), "heads of a size that is no multiple of 4 are not on the GPU");
  // where a joined matrix's parts start and how long they are, in the packing's bytes of a row and its scales a group
  const small = { ...adapter, limits: { maxStorageBufferBindingSize: 2 ** 24, maxBufferSize: 2 ** 28 } };
  assert.equal(gpuOnlyUnfit(header, "int8", {}, small), "a layer's matrices are past a buffer of this GPU");
  assert.equal(gpuOnlyUnfit(header, "ternary", {}, small), null, "(a quarter of the bytes)");
  assert.equal(gpuOnlyUnfit([96, 200, 6, 4, 2, 500, 77], "int8", {}, adapter), "q, k and v or gate and up would not start where this GPU binds a buffer");
  console.log("ok: the GPU by the same lines: the matrices of a layer by the FFN's kind, a weight's bytes by how the GPU holds its packing, and a model on the GPU alone by its facts and its packing");
}
// ---- T547.3.7's review: a form whose rows have kinds of their own, each row's and layer's bytes as its kind on the GPU, and
// the stretch of the checkpoint a stack of layers of their own kinds is, from its first layer's values to its last's end
{
  const { gpuHoles } = await import(runtimeUrl("forward/alone.js"));
  const header = [256, 768, 2, 8, 2, -320, 64], plain = { arch: "llama", head_dim: 32 }, dim = 256, hidden = 768, vocab = 320;
  const kinds = { w1: ["Q4_K", "IQ2_XXS"], wcls: "IQ3_S" };
  const more = hidden * dim * (gpuWeightBytes("Q4_K") - gpuWeightBytes("int8")) + hidden * dim * (gpuWeightBytes("IQ2_XXS") - gpuWeightBytes("int8")) +
    vocab * dim * (gpuWeightBytes("IQ3_S") - gpuWeightBytes("int8"));
  assert.ok(Math.abs(gpuBytes(header, { ...plain, dtype: "int8", kinds }) - gpuBytes(header, { ...plain, dtype: "int8" }) - more) < 1e-6, "each row and layer as its kind");
  // (a stack of a Q4_K layer of 8 rows of 256 and an int8 one: the int8 layer's scales after its values, a float32 a group of 32)
  const q4k = 8 * 144, int8 = 8 * 256, at = 4096;
  const tensors = { wq: { kind: "layers", offset: at, shape: [2, 8, 256], group: 256, scales: at + q4k,
    layers: [{ kind: "Q4_K", offset: at, group: 256, scales: at + q4k }, { kind: "int8", offset: at + q4k, group: 32, scales: at + q4k + int8 }] } };
  assert.deepEqual(gpuHoles(tensors), [[at, at + q4k + int8 + (8 * 256 / 32) * 4]], "a stack of layers of their own kinds is one stretch, to its last layer's scales' end");
  console.log("ok: the GPU's bytes of rows of kinds of their own by each row and layer, and a stack of them one stretch of the checkpoint");
}
// T634.2: the 1-bit Bonsai as binary checkpoints (python's checkpoint_size() of their headers), with their forward pass at
// 4096 positions on a shared memory: the 1.7B to the 8B fit a 32-bit memory, the 27B passes it (its entries say so: wide,
// tests/contracts/models-check.ts), as ternary did. A change of footprint() or of the sizes that moves the 27B under 4 GiB is told
// here, for the entries' wide to be taken off
{
  const { needsWide } = await import(runtimeUrl("forward/memory.js"));
  const LINEAR = { every: 4, key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128, conv: 4 };
  for (const [name, header, form, bytes, wide] of [["1.7B", [2048, 6144, 28, 16, 8, 151936, 4096], { qk_norm: true, head_dim: 128 }, 242434076, false],
    ["8B", [4096, 12288, 36, 32, 8, -151936, 4096], { qk_norm: true, head_dim: 128 }, 1153011740, false],
    ["27B", [5120, 17408, 64, 24, 4, -248320, 4096], { arch: "qwen35", head_dim: 256, linear: LINEAR }, 3883513884, true]] as [string, number[], Record<string, unknown>, number, boolean][]) {
    const options = { ...form, dtype: "binary", shared: true, halfKV: true };
    const after = footprint(header, bytes, { ...options, halfKV: keysInHalf(header, bytes, options) });
    assert.equal(needsWide(bytes, after), wide, `the 1-bit Bonsai ${name}: ${((bytes + after) / 2 ** 30).toFixed(2)} GiB with its forward pass`);
  }
  console.log("ok: T634.2, the 1-bit Bonsai as binary: the 27B's forward pass past a 32-bit memory, the smaller ones' within");
}
console.log("sizes-check: ok");
