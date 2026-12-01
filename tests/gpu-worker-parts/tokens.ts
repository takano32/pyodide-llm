// gpu-worker-parts/tokens.ts (T742): split from tests/gpu/gpu-worker-parts-check.ts.
import { HIDDEN, HEADS, KV_HEADS, HEAD, LAYERS, BATCH, CONTEXT, GROUP, KV_DIM, KV_ROW, ADD, COPY_DST, COPY_SRC, DIM, FLASH_Q_TILE, HEAD_NORM, QUANTIZE, Q_DIM, RMSNORM, ROPE, SIZES, STORAGE, SWIGLU, assert, bindLayers, block, closed, device_, end, getClosed, grow, handed, held, keysIn, openDevice, planned, posted, prepare, prompt, random, roomFor, routed, runtimeUrl, same, standIn, tablesOn, unwritten, upload, uploadLayers } from "./shared.ts";

export async function run_tokens() {
// ---- T379.1: tokens.js's forms of a token's layer compile the catalogue's texts, and the ones of the model's weights.
// (tokenCandidates() and tokenCodes() make no pipeline: which forms a device and a model may take, and each form's WGSL.)
// Every text is a row's of shaders/engine.ts (what the device's key hashes), a ternary model's matrices are the rows of
// the ternary packing and no other model's are: the worker gives the maker the packing, and a packing given the wrong
// way round is a shader of one kind of weights run on the other (a form refused on every device, or wrong steps).
{
  const { tokenCandidates, tokenCodes } = await import(runtimeUrl("gpu/tokens.js"));
  const { ENGINE_SHADERS, TERNARY_SHADERS, BLOCK_SHADERS } = await import(runtimeUrl("shaders.js"));
  const rowOf = new Map([...ENGINE_SHADERS, ...TERNARY_SHADERS, ...BLOCK_SHADERS].map((row) => [row.text(), row]));
  // (T642.3: what the device has is the record's features, which openDevice() took once: no navigator is read here)
  const features = { subgroups: true, packed: true };
  let forms = 0, codes = 0;
  // (T547.2.4: and a model of llama.cpp's blocks besides int8, whose forms are DP4A's alone and have the matrices' keys
  // again with ":" and a type after them, of its own rows: T547.3.3, a type each of those it has; an int8 model has none)
  for (const [own, types] of [[null, []], ["ternary", []], ["blocks", ["Q4_K"]], ["blocks", ["Q2_K"]], ["blocks", ["Q4_K", "Q2_K"]]]) for (const layerNorm of [false, true]) {
    const ternary = own === "ternary", blocks = types;
    const candidates = tokenCandidates({ own, features, plan: { layerNorm } });
    assert.ok(candidates.length > 0, "a device with subgroups and the packed dot has forms of a token's layer");
    // (T642.14: a ternary model's too, whose matrices take ternary's text under the role's key with ":ternary")
    if (own) assert.ok(candidates.every((form) => form.dp4a && !("ternary" in form)), "a model of blocks' or ternary weights' forms are DP4A's, the int8 model's");
    for (const form of candidates) for (const apart of [false, true]) for (const gated of [false, true]) for (const floatHead of [false, true]) {
      forms += 1;
      // (T579: every role's matrices int8 or ternary, and of each type the model has)
      const roles = new Map(["qkv", "add", "glu", "classifier", "write", "mix"].map((role) => [role, new Set([ternary ? "ternary" : "int8", ...blocks])]));
      const made = tokenCodes(form, { apart, gated, glu: "swiglu", layerNorm, floatHead, roles });
      const typeOf = (key) => key.split(":")[1];
      assert.deepEqual([...new Set(made.map(([key]) => typeOf(key)).filter(Boolean))], form.dp4a ? [...(ternary ? ["ternary"] : []), ...blocks] : [], `${form.name}: the matrices' keys of each type the model has, and none of another`);
      for (const [key, code] of made) {
        const row = rowOf.get(code), said = `${form.name}${own ? ` (a ${own} model)` : ""}, ${key}`;
        assert.ok(row, `${said}: a text of no row of the catalogue, which the device's key does not hold`);
        codes += 1;
        if (row.name !== "fusedDp4aMatVec") continue;
        assert.equal(row.given.weights, typeOf(key) ?? "int8", `${said}: the matrix of the other packing of the weights`);
        assert.equal(TERNARY_SHADERS.includes(row), ternary, `${said}: a ternary model's shaders are its own rows, and no other model takes them`);
        assert.equal(BLOCK_SHADERS.includes(row), Boolean(typeOf(key)) && typeOf(key) !== "ternary", `${said}: a model of blocks' own shaders are its own rows, and none other's`);
      }
    }
  }
  // T579: a form compiles the pipelines its model's matrices take and no other: a role all of blocks has no key of int8,
  // a type no matrix of a role has is no key of it, and a role the model has no matrix of (mix, write) none at all
  {
    const [form] = tokenCandidates({ own: "blocks", features, plan: { layerNorm: false } });
    const roles = new Map([["qkv", new Set(["Q4_K", "IQ2_XS"])], ["add", new Set(["int8", "Q4_K"])], ["glu", new Set(["IQ1_M"])], ["classifier", new Set(["Q2_K"])]]);
    const keys = tokenCodes(form, { apart: false, gated: true, glu: "swiglu", layerNorm: false, floatHead: false, roles }).map(([key]) => key);
    assert.deepEqual(keys, ["normQuantize", "qkv:Q4_K", "qkv:IQ2_XS", "add", "add:Q4_K", "glu:IQ1_M", "classifier:Q2_K"], `${form.name}: the keys of a model of blocks are those its matrices take (${keys})`);
  }
  // T579's review: the roles tokenShape() gathers from the kinds' matrices(), the FFN and the classifier: what joins the
  // stream by "add", or (a norm behind it) by "write"; an LFM2's convolution's in by "mix", a Qwen3.5's gate by "mix" and
  // its linear-attention layers' by "write"; each matrix by the packings of its layers
  {
    const { tokenShape } = await import(runtimeUrl("gpu/tokens.js"));
    const matrix = (packing: any, packings?: any) => ({ rows: 64, n: 64, packing, ...(packings ? { packings } : {}), layers: [] });
    const shape = (kinds, matrices, vectors = {}, classifier = "int8") => {
      const plan = { kinds, matrices: Object.fromEntries(Object.entries(matrices).map(([name, packing]) => [name, Array.isArray(packing) ? matrix("layers", packing) : matrix(packing)])),
        vectors, tokens: { classifier: matrix(classifier) }, activation: "silu", layerNorm: false };
      const { roles } = tokenShape({ plan, own: null, weights: { matrices: plan.matrices } });
      return Object.fromEntries([...roles].map(([role, packings]) => [role, [...packings].sort()]));
    };
    const llama = { wq: "int8", wk: "int8", wv: "int8", wo: "int8", w1: "int8", w2: "int8", w3: "int8" };
    assert.deepEqual(shape(["attention", "attention"], llama), { qkv: ["int8"], add: ["int8"], glu: ["int8"], classifier: ["int8"] }, "a Llama's roles");
    assert.deepEqual(shape(["attention"], llama, { attentionPost: {}, ffnPost: {} }), { qkv: ["int8"], write: ["int8"], glu: ["int8"], classifier: ["int8"] },
      "a Gemma 3's: o and down by write, no add");
    assert.deepEqual(shape(["attention"], llama, { ffnPost: {} }), { qkv: ["int8"], add: ["int8"], write: ["int8"], glu: ["int8"], classifier: ["int8"] }, "one norm behind: down alone by write");
    assert.deepEqual(shape(["convolution", "attention"], { ...llama, win: "int8", wout: "Q4_K" }), { mix: ["int8"], add: ["Q4_K", "int8"], qkv: ["int8"], glu: ["int8"], classifier: ["int8"] },
      "an LFM2's: its convolution's in by mix, out by add");
    assert.deepEqual(shape(["linear", "attention"], { ...llama, wg: "int8", wqkv: ["IQ2_XS", "Q4_K"], wz: "IQ1_M", wout: "int8", wv: ["IQ3_S", "Q4_K"] }, {}, "Q2_K"),
      { write: ["IQ1_M", "IQ2_XS", "Q4_K"], add: ["int8"], qkv: ["IQ3_S", "Q4_K", "int8"], mix: ["int8"], glu: ["int8"], classifier: ["Q2_K"] },
      "a Qwen3.5's of blocks: the linear layers' by write, the gate by mix, each matrix by its layers' packings, the classifier by its type");
  }
  // T642.3: a device without subgroups has no form of them, and one without WGSL's packed dot no DP4A's (a model of its
  // own shaders, ternary's or blocks', none at all: they are DP4A's)
  for (const own of [null, "ternary", "blocks"]) for (const [subgroups, packed] of [[false, true], [true, false], [false, false]]) {
    const names = tokenCandidates({ own, features: { subgroups, packed }, plan: { layerNorm: false } }).map((form) => form.name);
    const all = tokenCandidates({ own, features, plan: { layerNorm: false } });
    assert.deepEqual(names, all.filter((form) => (subgroups || !form.subgroups) && (packed || !form.dp4a)).map((form) => form.name),
      `${own ?? "int8"}, subgroups ${subgroups}, packed ${packed}: the forms the device's features allow`);
    if (!packed && own) assert.deepEqual(names, [], `a ${own} model has no form without the packed dot`);
  }
  console.log(`gpu-worker-parts-check: tokens.js's ${forms} forms of a token's layer (by the model's packing, its norm and its shape) compile ${codes} texts, each a row of the catalogue and of the model's own packing`);
}
// ---- T565: the bundles of a linear-attention layer's states (gpu/linear.ts's stateBundles()), as the 27B's go past a
// 128 MiB binding: 48 places of 3 MiB, 42 a bundle; the place after the first bundle's is the second's at 0, a place
// past the first of the second bundle at its place in it (the made-up models' bundles are a place each: T271.5's review)
{
  const { stateBundles } = await import(runtimeUrl("gpu/linear.js"));
  const size = 48 * 128 * 128, MiB = 2 ** 20, of = stateBundles(48, size, 128 * MiB);
  assert.deepEqual(of.bytes, [42 * 3 * MiB, 6 * 3 * MiB]);
  assert.deepEqual([0, 41, 42, 47].map(of.of), [[0, 0], [0, 41 * size], [1, 0], [1, 5 * size]]);
  // (a device that binds all of them: one bundle, every place at its own; one that binds less than a place: a place a bundle)
  assert.deepEqual(stateBundles(48, size, 2 ** 31).bytes, [48 * 3 * MiB]);
  assert.deepEqual(stateBundles(3, size, MiB).bytes, [3 * MiB, 3 * MiB, 3 * MiB]);
  console.log("gpu-worker-parts-check: the 27B's 48 places of state go in bundles of 42 and 6 where a device binds 128 MiB, each place at its own in its bundle");
}
// ---- T573: a linear-attention layer whose state alone is past a buffer the device binds is refused before anything is
// made (a model on both: gpuOnlyUnfit() refuses it of one on the GPU alone)
{
  const { linear } = await import(runtimeUrl("gpu/linear.js"));
  const plan = { batch: 1, kinds: ["linear", "attention"], linear: { keyHeads: 16, valueHeads: 16, keyDim: 128, valueDim: 128, taps: 4 } };
  const made = [];
  const m = { plan, limit: 2 ** 20 - 4, device: new Proxy({}, { get: (_, name) => (...args) => { made.push(name); return {}; } }) };
  const refused = await linear.block(m).then(() => null, (error) => error);
  assert.match(String(refused?.message), /^a linear-attention layer's state of 1048576 bytes is past a buffer of this GPU \(1048572 bytes\)$/, `${refused}`);
  assert.deepEqual(made, [], "nothing made on the device");
  console.log("gpu-worker-parts-check: a linear-attention layer's state of 1 MiB is refused on a device that binds 4 bytes less, before anything is made");
}

}
