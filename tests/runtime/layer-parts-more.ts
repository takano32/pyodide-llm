// T760: second half of checks split from tests/runtime/layer-parts-check.ts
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
import assert from "node:assert/strict";
import { attention, linear, convolution, gatedFfn, plainFfn, keyValueCache, LAYER_KINDS, perLayer, memoryOf, coreOf, names, S } from "./layer-parts-shared.ts";

export async function runMore() {
{
  const plan = { dim: 16 }, form = { convolution: { layers: "cac", taps: 3 } }, sizes = { dim: 16, numbers: form };
  assert.deepEqual(convolution.frame(sizes), { arrays: [["mixed", 3 * 16 * 4]] });
  assert.throws(() => convolution.frame({ dim: 16, numbers: { convolution: null } }), /not the numbers of the layers of its kind/);
  // (T375.5) what it says of a form: a letter a layer; no widths of its own, no keys and values
  assert.deepEqual([convolution.layers(form, 3), convolution.layers({}, 3)], [[true, false, true], null]);
  assert.deepEqual([convolution.widths, convolution.cached], [undefined, undefined]);
  const { core, said, room, at, vector } = coreOf(plan, { sizes, has: ["win", "wout", "conv"] });
  const layers = convolution.make(core, 2), bytes = 3 * 16 * 4;
  assert.deepEqual(room.taken, [[4096, 2 * bytes]], "taps rows of dim values a layer");
  assert.deepEqual(convolution.state(sizes, 2), [2 * bytes], "what it says it keeps is what it takes of the memory");
  const rows = 4096 + bytes;
  room.F.fill(9, (rows + 2 * 64) / 4, (rows + bytes) / 4);  // (the newest of the second layer's rows)
  layers.layer(1, { kind: "convolution", place: 1, rope: false })(2, 4);
  assert.deepEqual(said, [["matmuls", at.xb, 2, ["win", at.mixed, S, 1]],
    ["short_conv", at.xb, vector("conv") + bytes, rows, at.mixed, 16, 3], ["short_conv", at.xb + S, vector("conv") + bytes, rows, at.mixed + S, 16, 3],
    ["matmuls", at.xb, 2, ["wout", at.xb2, S, 1]]]);
  assert.ok(room.F.subarray(rows / 4, rows / 4 + 16).every((value) => value === 9), "the rows moved up by one a token: the newest is the oldest after two");
  room.F.fill(5, 4096 / 4 - 1, (4096 + 2 * bytes) / 4 + 1);
  layers.clear();
  assert.ok(room.F.subarray(4096 / 4, (4096 + 2 * bytes) / 4).every((value) => value === 0), "position 0 clears the rows");
  assert.deepEqual([room.F[4096 / 4 - 1], room.F[(4096 + 2 * bytes) / 4]], [5, 5], "and nothing else");
  console.log("ok: a short convolution: its frame and its numbers; a step's two matmuls and the kernel between them, a token at a time; the rows; what position 0 clears");
}

// ---- T331.2: a layer of wide heads (a Gemma 4's full-attention layer) takes its own stacks at its place among them,
// its heads' size and how much RoPE turns; the heads of v are normalized by a weight of ones where the plan says so
{
  const plan = { dim: 64, n_heads: 4, n_kv_heads: 1, head_size: 16, seq_len: 48, rotary: 8, widths: { q: 128, kv: 32 }, tensors: {}, value_norm: true, score_softcap: 0 };
  const sizes = { dim: 64, heads: 4, seqLen: 48, widths: { q: 128, kv: 32 }, gate: false, numbers: {} };
  const room = memoryOf(), cache = keyValueCache({ room, k: { to_f16() {} }, kvDim: 32, half: false, start: 16, seqLen: 48 });
  const made = coreOf(plan, { has: ["wq", "wk", "wv", "wo", "wq_wide", "wk_wide", "wv_wide", "wo_wide", "q_norm", "k_norm", "q_norm_wide", "k_norm_wide", "freq_cis_real", "freq_cis_imag"], cache, sizes });
  const fact = (place: number, wide: boolean, stack: number) => ({ kind: "attention", place, rope: true, window: 0, local: false, head: wide ? 32 : 16, kv_heads: 1, rotary: wide ? 8 : 16, wide, stack, double: false, ffn: place, kept: stack, reads: place });
  const facts = [fact(0, false, 0), fact(1, true, 0), fact(2, false, 1), fact(3, true, 1)];
  const layers = attention.make(made.core, 4, facts);
  assert.deepEqual([0, 1, 2, 3].map((place) => cache.width(place)), [16, 32, 16, 32], "each place as wide as its heads' keys and values");
  const steps = facts.map((f) => layers.layer(f.place, f));
  cache.place();
  const ones = made.room.taken.find(([, bytes]) => bytes === 32 * 4)![0];
  assert.ok(made.room.F.subarray(ones / 4, ones / 4 + 32).every((one) => one === 1), "the weight of v's norm: ones, as wide as the widest head");
  made.said.length = 0;
  steps[3](1, 5);
  const { at } = made, said = made.said;
  assert.deepEqual(said[0], ["matmuls", at.xb, 1, ["wq_wide", at.q, S, 1], ["wk_wide", at.kNow, S, 1], ["wv_wide", at.vNow, S, 1]], "the wide stacks, at its place among them");
  assert.deepEqual(said.filter(([name]) => name === "rms_norm").map(([, , , w, n]) => [w, n]),
    [...Array(4).fill([made.vector("q_norm_wide") + 32 * 4, 32]), [made.vector("k_norm_wide") + 32 * 4, 32], [ones, 32]], "q's and k's heads by the wide norms, v's by ones");
  assert.deepEqual(said.filter(([name]) => name === "rope").map((call) => call.slice(4)), [[4, 32, 8], [1, 32, 8]], "RoPE: heads of 32, 8 of their values");
  assert.equal(said.find(([name]) => name === "rope")![2], made.vector("freq_cis_real") + 5 * 16 * 4, "the table's row of the wide heads, 16 angles a position");
  assert.deepEqual(said.at(-1), ["matmuls", at.xb, 1, ["wo_wide", at.xb2, S, 1]]);
  made.said.length = 0;
  steps[2](1, 5);
  assert.deepEqual(said[0].slice(3).map(([name, , , l]: [string, unknown, unknown, number]) => [name, l]), [["wq", 1], ["wk", 1], ["wv", 1]], "a narrow layer, at its place among the narrow ones");
  console.log("ok: a layer of wide heads: its own stacks at its place among them, its heads' size and RoPE; the heads of v normalized by ones; every place of the cache as wide as its layer's keys and values");
}

// ---- the two FFNs
{
  // (T331.2: every layer's FFN of the model's width, at its place in the stacks)
  const plan = { dim: 16, hidden_dim: 48, activation: "silu", layers: Array.from({ length: 4 }, (_, l) => ({ double: false, ffn: l })) };
  const gated = coreOf(plan, { has: ["w1", "w2", "w3"] });
  gatedFfn(gated.core)(3, 2);
  const at = gated.at;
  assert.deepEqual(gated.said, [["matmuls", at.xb, 2, ["w1", at.hb, S, 3], ["w3", at.hb2, S, 3]],
    ["swiglu", at.hb, at.hb, at.hb2, 48], ["swiglu", at.hb + S, at.hb + S, at.hb2 + S, 48],
    ["matmuls", at.hb, 2, ["w2", at.xb2, S, 3]], ["add", at.x, at.xb2, 16], ["add", at.x + S, at.xb2 + S, 16]]);
  // T261: a Gemma's: the gate's activation is a GELU's, by its own kernel, and what the FFN gives is normalized (the
  // layer's weights of the norm behind it) before it joins the stream
  const gemma = coreOf({ ...plan, activation: "gelu" }, { has: ["w1", "w2", "w3", "rms_ffn_post_weight"] });
  gatedFfn(gemma.core)(3, 2);
  assert.deepEqual(gemma.said, [["matmuls", at.xb, 2, ["w1", at.hb, S, 3], ["w3", at.hb2, S, 3]],
    ["geglu", at.hb, at.hb, at.hb2, 48], ["geglu", at.hb + S, at.hb + S, at.hb2 + S, 48],
    ["matmuls", at.hb, 2, ["w2", at.xb2, S, 3]],
    ["rms_norm", at.xb2, at.xb2, gemma.vector("rms_ffn_post_weight") + 3 * 16 * 4, 16, 1e-5], ["add", at.x, at.xb2, 16],
    ["rms_norm", at.xb2 + S, at.xb2 + S, gemma.vector("rms_ffn_post_weight") + 3 * 16 * 4, 16, 1e-5], ["add", at.x + S, at.xb2 + S, 16]]);
  // (the two apart: a GELU with no norm behind, a SiLU with one; and an activation the engine has no kernel for, or
  // none at all, is refused as the FFN is made)
  const gelu = coreOf({ ...plan, activation: "gelu" }, { has: ["w1", "w2", "w3"] });
  gatedFfn(gelu.core)(0, 1);
  assert.deepEqual(names(gelu.said), ["matmuls", "geglu", "matmuls", "add"]);
  // T342: a Spark-X2.5's: the exact GELU, by its own kernel
  const exact = coreOf({ ...plan, activation: "gelu_erf" }, { has: ["w1", "w2", "w3"] });
  gatedFfn(exact.core)(1, 2);
  assert.deepEqual(exact.said, [["matmuls", at.xb, 2, ["w1", at.hb, S, 1], ["w3", at.hb2, S, 1]],
    ["geglu_erf", at.hb, at.hb, at.hb2, 48], ["geglu_erf", at.hb + S, at.hb + S, at.hb2 + S, 48],
    ["matmuls", at.hb, 2, ["w2", at.xb2, S, 1]], ["add", at.x, at.xb2, 16], ["add", at.x + S, at.xb2 + S, 16]]);
  // T283: a BitNet's: the square of a ReLU, by its own kernel, and what w2 reads normalized first (the layer's weights,
  // hidden_dim of them)
  const bitnet = coreOf({ ...plan, activation: "relu2" }, { has: ["w1", "w2", "w3", "rms_ffn_sub_weight"] });
  gatedFfn(bitnet.core)(2, 2);
  assert.deepEqual(bitnet.said, [["matmuls", at.xb, 2, ["w1", at.hb, S, 2], ["w3", at.hb2, S, 2]],
    ["reglu2", at.hb, at.hb, at.hb2, 48], ["reglu2", at.hb + S, at.hb + S, at.hb2 + S, 48],
    ["rms_norm", at.hb, at.hb, bitnet.vector("rms_ffn_sub_weight") + 2 * 48 * 4, 48, 1e-5],
    ["rms_norm", at.hb + S, at.hb + S, bitnet.vector("rms_ffn_sub_weight") + 2 * 48 * 4, 48, 1e-5],
    ["matmuls", at.hb, 2, ["w2", at.xb2, S, 2]], ["add", at.x, at.xb2, 16], ["add", at.x + S, at.xb2 + S, 16]]);
  const normed = coreOf(plan, { has: ["w1", "w2", "w3", "rms_ffn_post_weight"] });
  gatedFfn(normed.core)(0, 1);
  assert.deepEqual(names(normed.said), ["matmuls", "swiglu", "matmuls", "rms_norm", "add"]);
  for (const activation of ["relu", undefined, "toString"]) {
    assert.throws(() => gatedFfn(coreOf({ ...plan, activation }, { has: ["w1", "w2", "w3"] }).core), /^Error: This engine has no gated FFN whose activation is /);
  }
  assert.throws(() => plainFfn(coreOf(plan, { has: ["w1", "w2", "b1", "b2"] }).core), /^Error: This engine has no FFN without a gate whose activation is "silu"\.$/);
  const plain = coreOf({ ...plan, activation: "gelu" }, { has: ["w1", "w2", "b1", "b2"] });
  plainFfn(plain.core)(3, 1);
  assert.deepEqual(plain.said, [["matmuls", at.xb, 1, ["w1", at.hb, S, 3]], ["gelu", at.hb, at.hb, plain.vector("b1") + 3 * 48 * 4, 48],
    ["matmuls", at.hb, 1, ["w2", at.xb2, S, 3]], ["add", at.x, at.xb2, 16], ["add", at.x, plain.vector("b2") + 3 * 16 * 4, 16]]);
  // T331.2: an FFN twice as wide (a Gemma 4's): its own stacks, at its place among them, its width
  const doubled = coreOf({ ...plan, activation: "gelu", layers: [{ double: false, ffn: 0 }, { double: true, ffn: 0 }, { double: false, ffn: 1 }, { double: true, ffn: 1 }] },
    { has: ["w1", "w2", "w3", "w1_double", "w2_double", "w3_double"] });
  const ffn = gatedFfn(doubled.core);
  ffn(3, 1);
  ffn(2, 1);
  assert.deepEqual(doubled.said, [["matmuls", at.xb, 1, ["w1_double", at.hb, S, 1], ["w3_double", at.hb2, S, 1]], ["geglu", at.hb, at.hb, at.hb2, 96],
    ["matmuls", at.hb, 1, ["w2_double", at.xb2, S, 1]], ["add", at.x, at.xb2, 16],
    ["matmuls", at.xb, 1, ["w1", at.hb, S, 1], ["w3", at.hb2, S, 1]], ["geglu", at.hb, at.hb, at.hb2, 48],
    ["matmuls", at.hb, 1, ["w2", at.xb2, S, 1]], ["add", at.x, at.xb2, 16]]);
  console.log("ok: the FFNs: a gated one (two matrices, swiglu or a Gemma's geglu, one more, the norm behind where the model has one, into the stream) and GPT-2's (a matrix, gelu with its bias, one more, into the stream with its bias)");
}

// ---- T329.2: a Gemma 4's embedding of every layer (perlayer.ts), its rows read by a stand-in of what reads the file
{
  // three layers of inputs of 8 values; a table of 10 rows stored as int8 in groups of 8 (three scales a row)
  const plan = { dim: 16, n_layers: 3, activation: "gelu",
    tensors: { per_layer_table: { kind: "int8", offset: 5000, scales: 90000, group: 8, shape: [10, 24] }, per_layer_norm: { kind: "f32", offset: 0, scales: 0, group: 0, shape: [8] } } };
  const has = ["per_layer_projection", "per_layer_norm", "ple_gate", "ple_proj", "ple_post"];
  const read: [number, number, number][] = [], made = coreOf(plan, { has }), { at, room } = made;
  // (what reads the file: the values of a row are i - 5, the scales 0.5, 2 and -1)
  const rows = (offset: number, bytes: number, to: number) => {
    read.push([offset, bytes, to]);
    if (offset < 90000) for (let i = 0; i < bytes; i++) room.U[to + i] = (i - 5) & 255;
    else new Float32Array(room.U.buffer, to, 3).set([0.5, 2, -1]);
  };
  const part = perLayer(made.core, rows);
  // (what it took: the inputs of BATCH tokens, then what a row is read into: its 24 values, a line, and its 12 bytes of scales)
  const [[inputs, inputsBytes], [into, intoBytes]] = room.taken;
  assert.deepEqual([inputsBytes, intoBytes], [16 * 24 * 4, 64 + 12]);
  part.inputs([7, 2], 2);
  const norm = made.vector("per_layer_norm");
  assert.deepEqual(made.said, [["matmuls", at.x, 2, ["per_layer_projection", inputs, 96, 0]],
    ...[0, 1].flatMap((t) => [0, 1, 2].map((l) => ["rms_norm", inputs + t * 96 + l * 32, inputs + t * 96 + l * 32, norm, 8, 1e-5]))]);
  assert.deepEqual(read, [[5000 + 7 * 24, 24, into], [90000 + 7 * 12, 12, into + 64], [5000 + 2 * 24, 24, into], [90000 + 2 * 12, 12, into + 64]]);
  const want = Array.from({ length: 24 }, (_, i) => Math.fround((i - 5) * [0.5, 2, -1][i >> 3]));
  for (const t of [0, 1]) assert.deepEqual([...room.F.subarray((inputs + t * 96) / 4, (inputs + t * 96) / 4 + 24)], want, "a row of the table, added to the projection");
  made.said.length = 0;
  part.layer(1, 2);
  assert.deepEqual(made.said, [["matmuls", at.x, 2, ["ple_gate", at.hb, S, 1]],
    ["geglu", at.hb, at.hb, inputs + 32, 8], ["geglu", at.hb + S, at.hb + S, inputs + 96 + 32, 8],
    ["matmuls", at.hb, 2, ["ple_proj", at.xb2, S, 1]],
    ["rms_norm", at.xb2, at.xb2, made.vector("ple_post") + 16 * 4, 16, 1e-5], ["add", at.x, at.xb2, 16],
    ["rms_norm", at.xb2 + S, at.xb2 + S, made.vector("ple_post") + 16 * 4, 16, 1e-5], ["add", at.x + S, at.xb2 + S, 16]]);
  // a float32 table is one read a row (and a SiLU's gate where the model's activation is that); a model without the table has none
  const plain = coreOf({ ...plan, activation: "silu", tensors: { ...plan.tensors, per_layer_table: { kind: "f32", offset: 5000, scales: 0, group: 0, shape: [10, 24] } } }, { has });
  const plainRead: [number, number, number][] = [];
  perLayer(plain.core, (offset: number, bytes: number, to: number) => plainRead.push([offset, bytes, to])).inputs([3], 1);
  assert.deepEqual(plainRead, [[5000 + 3 * 24 * 4, 96, plain.room.taken[1][0]]]);
  assert.equal(perLayer(coreOf({ ...plan, tensors: {} }).core, rows), null);
  // (T543: a table whose scales are no float32s, ternary's float16 ones, is refused, not read as other numbers)
  const ternary = coreOf({ ...plan, tensors: { ...plan.tensors, per_layer_table: { kind: "ternary", offset: 5000, scales: 90000, group: 8, shape: [10, 24] } } }, { has });
  assert.throws(() => perLayer(ternary.core, rows), /^Error: This engine reads no row of a table stored as "ternary"\.$/);
  console.log("ok: the embedding of every layer: the projection of the embedded token, a norm of every layer's, its row of the table read by what is handed in (values, then scales) and added; every layer's gate, its input, the projection back, the norm and the stream");
}

// ---- the table
assert.deepEqual(Object.keys(LAYER_KINDS), ["attention", "linear", "convolution", "mamba2", "lightning_attn", "cross_attention"], "the kinds, in the order they are made in (what they take of the memory is in that order)");
assert.deepEqual([LAYER_KINDS.attention, LAYER_KINDS.linear, LAYER_KINDS.convolution], [attention, linear, convolution]);
for (const [name, kind] of Object.entries(LAYER_KINDS) as [string, any][]) assert.deepEqual([typeof kind.frame, typeof kind.make], ["function", "function"], name);
// T568.4: what a kind says of the GPU's side: its matrices and the vectors it hands are among the names of its tensors (a
// name it forgets there is a matrix or a vector of every layer to forward/gpufit.ts's kindOf(), counted and placed so)
{
  const linearForm = { every: 2, key_heads: 1, value_heads: 2, key_dim: 16, value_dim: 16, conv: 4 };
  const sizes = { dim: 64, numbers: { linear: linearForm, convolution: { layers: "ca", taps: 3 } }, widths: { linear: LAYER_KINDS.linear.widths({ linear: linearForm }).linear } };
  for (const [name, { gpu }] of Object.entries(LAYER_KINDS) as [string, any][]) {
    if (!gpu) continue;
    for (const own of [...(gpu.matrices ?? []), ...Object.keys(gpu.vectors?.(sizes) ?? {})]) assert.ok(gpu.names.includes(own), `${name}'s gpu.names has ${own}, a matrix or a vector it hands the GPU`);
  }
  console.log("ok: every kind's matrices and vectors on the GPU are among the names of its tensors");
}

}
