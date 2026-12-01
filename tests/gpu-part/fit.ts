// gpu-part/fit.ts (T742): split from tests/gpu/gpu-part-check.ts.
import { BATCH, CONTROL_BYTES, DELTA_THREADS, GPU_BEAT, GPU_BLOCK, GPU_DONE, GPU_FAILED, GPU_RECHECK, GPU_TOKENS, GPU_WANTED, IDS, LAYER_KINDS, OUTSIDE_VOCABULARY, PAGE, PROMPTS_CPU, PROMPTS_GPU, PROMPTS_UNTIMED, ROWS, SHAPE, STAGING, STOPS_MOST, TOKEN_RECHECK, WEIGHTS, assert, runtimeUrl, controlArea, cpuStep, feed, gpuFit, gpuSide, halfToFloat, kindsOf, linearSizes, made, matrixOf, ownOf, quiet, requests, said, sides, step, tick, tokensOf } from "./shared.ts";

export async function run_fit() {
// ---- gpuFit(): why the GPU would not take a model, and the vectors it reads
{
  const fitOf = (shape: any = {}, weights: any = {}, device: any = {}, direct?: any) =>
    gpuFit({ shape: { ...SHAPE, ...shape }, weights: { ...WEIGHTS, ...weights }, device: { gpuRoom: undefined, sharedMemory: true, ...device }, direct });
  assert.deepEqual([fitOf().unfit(), fitOf().tokensUnfit()], [null, null]);
  assert.deepEqual(Object.keys(fitOf()).sort(), ["matrices", "tokensUnfit", "unfit", "vectors"]);
  const reasons = [
    // (T271.2: a Qwen3.5's linear-attention layers are the GPU's for its prompts, not yet its steps: below; heads wider
    // than its delta rule takes, or value heads no whole multiple of the key heads, are not)
    // (T568.4: the linear kind's to say: forward/linear.ts's gpu.unfit())
    ...[{ key_heads: 2, value_heads: 2, key_dim: DELTA_THREADS + 4, value_dim: 128 }, { key_heads: 2, value_heads: 2, key_dim: 128, value_dim: DELTA_THREADS + 4 },
      { key_heads: 2, value_heads: 3, key_dim: 128, value_dim: 128 }].map((heads) =>
      [{ gpuKinds: kindsOf(["attention", "linear"], linearSizes({ every: 4, conv: 4, ...heads })) }, {}, {}, /^linear-attention layers are not on the GPU yet$/]),
    // (T545: an LFM2's convolution layers are the GPU's for its prompts, not its steps: below)
    // (T375.2: a kind of layer that keeps a state and is neither of the two: not on the GPU, without a line for it)
    [{ stateful: true }, {}, {}, /^layers that keep a state are not on the GPU yet$/],
    // (T375.5, T484: the GPU's layers are RMSNorms with a gated FFN or LayerNorms with GPT-2's; another pair of the two
    // facts, which the CPU's engine runs, is not handed to the GPU's worker to find out)
    [{ gatedFfn: false }, { w3: null }, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    [{ layerNorm: true }, {}, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    // (T261.4: what a Gemma 3 has besides is the GPU's now (below); not an activation no shader has (a BitNet's squared
    // ReLU, one not named), norms behind LayerNorms, nor a Gemma 4's layers. T344: a Spark-X2.5's exact GELU is, below)
    [{ activation: "relu2" }, {}, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    [{ activation: undefined }, {}, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    [{ layerNorm: true, gatedFfn: false, activation: "gelu" }, { w3: null, attPost: 4096 }, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    [{ extras: true }, {}, {}, /^this pair of norms and FFN is not on the GPU yet$/],
    // (T612: a Gemma 2's cap of the attention's scores, which comes before what else it has, its cap of the logits)
    [{ scoresCapped: true }, {}, {}, /^attention whose scores are capped is not on the GPU yet$/],
    [{ scoresCapped: true, extras: true, activation: "gelu" }, {}, {}, /^attention whose scores are capped is not on the GPU yet$/],
    [{}, {}, { sharedMemory: false }, /^the page is not cross-origin isolated$/],
    [{ headSize: 6 }, {}, {}, /^heads of a size that is no multiple of 4 are not on the GPU$/],
    [{}, { wq: { rows: 8, n: 8, kind: "f32", layer: () => [0] } }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 8, 0, { group: 128 }) }, {}, /^float32 weights are not on the GPU yet$/],
    // (T375.4: a packing the GPU does not know, whatever its groups: on the CPU, without a line for it here)
    [{}, { w1: matrixOf(24, 8, 0, { kind: "made-up" }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 128, 0, { kind: "made-up", group: 128 }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 8, 0, { kind: "toString" }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 128, 0, { kind: "ternary" }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 8, 0, { kind: "int6", group: 16 }) }, {}, /^float32 weights are not on the GPU yet$/],
    // (T363.5's review: llama.cpp's blocks, alone, beside int8 matrices, and as a stack with a kind to each layer: T547.3.4, T547.3.5, of a
    // kind no packing has, Q6_K: every type of BLOCKS is the GPU's now;
    // T547.2.3: but Q4_K's, which the GPU keeps as they are: below)
    [{}, { w1: matrixOf(24, 256, 0, { kind: "Q4_0", group: 256 }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 256, 0, { kind: "Q4_K", group: 32 }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, { w1: matrixOf(24, 256, 0, { kind: "layers", group: 256, layers: [{ kind: "Q4_0" }, { kind: "int8" }] }) }, {}, /^float32 weights are not on the GPU yet$/],
    [{}, {}, { gpuRoom: 1000 }, /^the layers on the GPU as well \(0 MB\) would not leave this device enough memory$/],
  ];
  for (const [shape, weights, device, reason] of reasons) assert.match(fitOf(shape, weights, device).unfit(), reason);
  // T371 (the owner's choice C): a memory not shared on an isolated page is said by why: ?threads=1, or else not shared
  const isolated = Object.getOwnPropertyDescriptor(globalThis, "crossOriginIsolated");
  globalThis.crossOriginIsolated = true;
  try {
    assert.match(fitOf({}, {}, { sharedMemory: false, oneThread: true }).unfit(), /^one thread was asked for$/);
    assert.match(fitOf({}, {}, { sharedMemory: false }).unfit(), /^the model's memory is not shared$/);
    assert.equal(fitOf({}, {}, { oneThread: true }).unfit(), null, "a shared memory with one thread asked for (it is not)");
  } finally {
    if (isolated) Object.defineProperty(globalThis, "crossOriginIsolated", isolated);
    else delete globalThis.crossOriginIsolated;
  }
  assert.match(fitOf({}, {}, { sharedMemory: false, oneThread: true }).unfit(), /^the page is not cross-origin isolated$/, "not isolated, whatever was asked");
  // T547.2.3: a matrix of Q4_K blocks beside int8 ones goes to the GPU (as it is there, by the packed forms' Q4_K text)
  assert.equal(fitOf({}, { w1: matrixOf(24, 256, 0, { kind: "Q4_K", group: 256 }) }).unfit(), null, "Q4_K's blocks beside int8 matrices");
  // T547.3.1: and a stack whose layers are each of a kind of their own, of Q4_K and int8 (each layer's bytes as its own)
  {
    const layers = [matrixOf(24, 256, 0, { kind: "Q4_K", group: 256 }), matrixOf(24, 256, 5000)];
    const stack = fitOf({}, { w1: matrixOf(24, 256, 0, { kind: "layers", group: 256, layers }) });
    assert.equal(stack.unfit(), null, "a stack of Q4_K's and int8's layers");
    // (the review: but one of a kind the GPU does not take keeps the model on the CPU)
    const one = fitOf({}, { w1: matrixOf(24, 256, 0, { kind: "layers", group: 256, layers: [layers[0], matrixOf(24, 256, 5000, { kind: "Q4_0", group: 256 })] }) });
    assert.match(one.unfit(), /^float32 weights are not on the GPU yet$/, "a stack with a layer the GPU does not take");
  }
  // T545: an LFM2: its prompts go (the matrices in and out and the taps with the others, each of its own layers);
  // T545.2: and its steps
  {
    const sizes = { dim: 8, numbers: { convolution: { layers: "ca", taps: 3 } } }, kinds = ["attention", "convolution"];
    const lfm2 = fitOf({ gpuKinds: kindsOf(kinds, sizes), kinds: ["convolution", "attention"], places: [0, 0], attending: 1, stateBytes: 96 },
      { own: ownOf(kinds, sizes, { win: matrixOf(24, 8, 46000), wout: matrixOf(8, 8, 48000) }, { conv: 49000 }) });
    assert.deepEqual([lfm2.unfit(), lfm2.tokensUnfit()], [null, null], "T545.2: its steps too");
    assert.deepEqual(Object.keys(lfm2.matrices()), ["wq", "wk", "wv", "wo", "w1", "w2", "w3", "win", "wout"]);
    assert.deepEqual(lfm2.vectors().conv, { at: 49000, size: 24, of: "convolution" });
  }
  // T271.2: a Qwen3.5: its prompts go (its linear-attention layers' matrices, taps and gates, each of their own layers,
  // and the gate of its attending layers' output, theirs); T271.3: and its steps. The GPU's delta rule takes heads up to the
  // second copy's width (forward/gpuside.ts's DELTA_MOST is shaders/steps.ts's DELTA_THREADS)
  {
    const linear = { every: 2, key_heads: 1, value_heads: 3, key_dim: 4, value_dim: 8, conv: 4 }, mixed = 2 * 4 + 24;
    const sizes = linearSizes(linear), kinds = ["attention", "linear"];
    const qwen35 = fitOf({ gpuKinds: kindsOf(kinds, sizes), kinds: ["linear", "attention"], places: [0, 0], attending: 1, stateBytes: 4 * (3 * 4 * 8 + 4 * mixed) },
      { own: ownOf(kinds, sizes, { wqkv: matrixOf(mixed, 8, 46000), wz: matrixOf(24, 8, 47000), wout: matrixOf(8, 24, 48000), wg: matrixOf(8, 8, 45000) },
        { conv: 49000, wb: 49500, wa: 49600, dt_bias: 49700, decay: 49800, delta_norm: 49900 }) });
    assert.deepEqual([qwen35.unfit(), qwen35.tokensUnfit()], [null, null], "T271.3: its prompts and its steps");
    // (T568.4: the kinds' own after every model's, in the table's order: the attending layers' gate, then the linear layers')
    assert.deepEqual(Object.keys(qwen35.matrices()), ["wq", "wk", "wv", "wo", "w1", "w2", "w3", "wg", "wqkv", "wz", "wout"]);
    assert.deepEqual(kindsOf(kinds, sizes).map(({ plan }) => plan), [{}, { linear: { keyHeads: 1, valueHeads: 3, keyDim: 4, valueDim: 8, taps: 4 } }], "its numbers in the GPU's plan");
    const vectors = qwen35.vectors();
    assert.deepEqual([vectors.conv, vectors.wb, vectors.wa, vectors.dtBias, vectors.decay, vectors.deltaNorm], [{ at: 49000, size: 4 * mixed, of: "linear" },
      { at: 49500, size: 24, of: "linear" }, { at: 49600, size: 24, of: "linear" }, { at: 49700, size: 3, of: "linear" }, { at: 49800, size: 3, of: "linear" },
      { at: 49900, size: 8, of: "linear" }]);
    const { DELTA_MOST } = await import(runtimeUrl("forward/linear.js"));
    assert.equal(DELTA_MOST, DELTA_THREADS, "the widest heads the GPU's delta rule takes, forward/linear.ts's copy of shaders/steps.ts's");
    // T271.1: and the blocks of a rotated basis its shaders take, forward/alone.ts's copy of shaders/rotate.ts's
    const { ROTATE_MOST } = await import(runtimeUrl("forward/alone.js")), shaders = await import(runtimeUrl("shaders.js")), { REASONS } = await import(runtimeUrl("forward/reasons.js"));
    assert.equal(ROTATE_MOST, shaders.ROTATE_MOST, "the largest block, forward/alone.ts's copy of shaders/rotate.ts's");
    for (const [block, why] of [[0, null], [32, null], [64, null], [1024, null], [16, REASONS.rotatedBlock], [96, REASONS.rotatedBlock], [2048, REASONS.rotatedBlock]]) {
      assert.equal(fitOf({ rotated: block }).unfit(), why, `a rotated basis of blocks of ${block}`);
    }
  }

  assert.equal(fitOf({}, {}, { gpuRoom: 1000 }, { size: 1 }).unfit(), null, "a model on the GPU alone is not held twice");
  assert.equal(fitOf({ layerNorm: true, gatedFfn: false }, { w3: null }).unfit(), null, "an FFN with no gate (GPT-2's, with its LayerNorms) has no w3");
  assert.equal(fitOf({ layerNorm: true, gatedFfn: false, activation: "gelu" }, { w3: null }).unfit(), null, "(whose activation is a GELU's, as the GPU's FFN without a gate has it)");
  // T261.4: a Gemma 3's prompts: each of what it has besides by itself, and all of them; T261.4.2: and its steps. The
  // norms behind are vectors the GPU reads
  // (T344: and a Spark-X2.5's exact GELU)
  for (const [shape, weights] of [[{ activation: "gelu" }, {}], [{ activation: "gelu_erf" }, {}], [{}, { attPost: 4096 }], [{}, { ffnPost: 4096 }], [{ local: true }, {}],
    [{ activation: "gelu", local: true, windows: [5, 0], locals: [0] }, { attPost: 4096, ffnPost: 8192, localCos: 53000, localSin: 54000 }]]) {
    assert.deepEqual([fitOf(shape, weights).unfit(), fitOf(shape, weights).tokensUnfit()], [null, null], JSON.stringify([shape, weights]));
  }
  assert.deepEqual(fitOf({}, { attPost: 4096, ffnPost: 8192 }).vectors(), { attention: { at: 50000, size: 8 }, ffn: { at: 50100, size: 8 }, attentionPost: { at: 4096, size: 8 },
    ffnPost: { at: 8192, size: 8 } });
  assert.deepEqual(Object.keys(fitOf({ layerNorm: true, gatedFfn: false }, { w3: null }).matrices()), ["wq", "wk", "wv", "wo", "w1", "w2"]);
  assert.equal(fitOf({}, { w1: matrixOf(24, 128, 0, { kind: "ternary", group: 128 }), w2: matrixOf(8, 128, 0, { kind: "ternary", group: 128 }) }).unfit(), null, "ternary weights in groups of 128");
  const steps = [
    [{}, { wcls: { rows: 100, n: 8, kind: "f32", layer: () => [0] } }, {}, /^a classifier of float weights is not on the GPU's tokens$/],
    [{}, { embedding: { kind: "f16", group: 32 } }, {}, /^a classifier of float weights is not on the GPU's tokens$/],
    // (T622: an int8 embedding in groups other than its packing's, a dim that is no whole groups of 32: llm's
    // groups of 8, which no EMBED reads)
    [{}, { embedding: { kind: "int8", group: 8, offset: 100, scales: 200 } }, {}, /^a classifier packed as this one is not on the GPU's tokens$/],
    [{}, { wcls: matrixOf(100, 8, 0, { kind: "made-up" }) }, {}, /^a classifier packed as this one is not on the GPU's tokens$/],
    [{}, {}, { gpuRoom: 20000 }, /^the classifier on the GPU as well \(0 MB with the layers\) would not leave this device enough memory$/],
  ];
  for (const [shape, weights, device, reason] of steps) assert.match(fitOf(shape, weights, device).tokensUnfit(), reason);
  // the bytes it counts: the layers' weights and vectors and its own keys and values, then the tables of the steps
  const weightsOf = (m) => SHAPE.layers * m.rows * m.n * 1.125, { wq, wk, wv, wo, w1, w2, w3 } = WEIGHTS;
  const layers = [wq, wk, wv, wo, w1, w2, w3].reduce((sum, m) => sum + weightsOf(m), 0) + 2 * SHAPE.layers * 8 * 4 + 2 * SHAPE.layers * SHAPE.seqLen * SHAPE.kvDim * 2;
  assert.deepEqual([fitOf({}, {}, { gpuRoom: layers }).unfit(), fitOf({}, {}, { gpuRoom: layers - 1 }).unfit() === null], [null, false], "the layers on the GPU, to the byte");
  // T334.2: a matrix no layer of a block has (a Gemma 4's wider FFN: its stack's places are -1 up to the last layer that
  // keeps keys and values) goes to the GPU with the steps alone, and the prompts' room does not count it
  {
    const shape = { stackPlaces: { w1_double: [-1, 0] }, layerShapes: SHAPE.layerShapes.map((each, l) => (l === 1 ? { ...each, kept: -1, reads: 0 } : each)) };
    const weights = { sized: { ...WEIGHTS.sized, matrices: { w1_double: matrixOf(48, 8, 60000) } } };
    assert.deepEqual([fitOf(shape, weights).matrices(), fitOf(shape, weights).matrices(true)].map((matrices) => Object.keys(matrices).includes("w1_double")), [false, true],
      "a matrix of the steps' alone goes up with them alone");
    assert.equal(fitOf(shape, weights, { gpuRoom: layers }).unfit(), null, "and the prompts' room does not count it");
    // (T334.2's review: nor the keys and values of a layer that reads another's: it keeps none on the GPU)
    const keys = 2 * SHAPE.seqLen * SHAPE.kvDim * 2;
    assert.deepEqual([fitOf(shape, weights, { gpuRoom: layers - keys }).unfit(), fitOf(shape, weights, { gpuRoom: layers - keys - 1 }).unfit() === null], [null, false],
      "the keys and values of the layers that keep their own alone, to the byte");
    // (and a matrix of the steps' alone that the GPU does not take as it is packed keeps the steps on the CPU, as one of the
    // prompts' keeps the prompts there)
    const floated = { sized: { ...WEIGHTS.sized, matrices: { w1_double: matrixOf(48, 8, 60000, { kind: "f32" }) } } };
    assert.deepEqual([fitOf(shape, floated).unfit(), fitOf(shape, floated).tokensUnfit()], [null, "float32 weights are not on the GPU yet"], "the steps' own matrices as they are packed");
    // (T334.3: a Gemma 4's steps are the GPU's on the GPU alone too, as beside the CPU)
    assert.deepEqual([fitOf({ perLayer: { width: 4 } }).tokensUnfit(), fitOf({ perLayer: { width: 4 } }, {}, {}, { size: 1 }).tokensUnfit()], [null, null]);
  }
  // T334.2's review: each attending layer's keys and values of its own heads' width (a Gemma 4's wide layers', in local
  // layers of their own: the tables are of one head's angles a kind)
  {
    const wide = { locals: [1], layerShapes: SHAPE.layerShapes.map((each, l) => (l === 1 ? { ...each, head: 8, turned: 8 } : each)) }, more = 2 * SHAPE.seqLen * (8 - 4) * 2;
    assert.deepEqual([fitOf(wide, {}, { gpuRoom: layers + more }).unfit(), fitOf(wide, {}, { gpuRoom: layers + more - 1 }).unfit() === null], [null, false],
      "a layer of wider heads' keys and values, to the byte");
  }
  // (T232: ternary weights are a quarter of a byte and a scale a group of 128, 0.28125 bytes a weight)
  const ternaryOf = Object.fromEntries(Object.entries({ wq, wk, wv, wo, w1, w2, w3 }).map(([name, m]) => [name, { ...m, kind: "ternary", group: 128 }]));
  const ternaryLayers = layers - [wq, wk, wv, wo, w1, w2, w3].reduce((sum, m) => sum + weightsOf(m), 0) * (1 - 0.28125 / 1.125);
  assert.deepEqual([fitOf({}, ternaryOf, { gpuRoom: ternaryLayers }).unfit(), fitOf({}, ternaryOf, { gpuRoom: ternaryLayers - 1 }).unfit() === null], [null, false], "ternary layers on the GPU, to the byte");
  const table = 100 * 8 * 1.125, tokens = layers + table + SHAPE.seqLen * SHAPE.headSize * 4 + 3 * 100 * 4;
  assert.deepEqual([fitOf({}, {}, { gpuRoom: tokens }).tokensUnfit(), fitOf({}, {}, { gpuRoom: tokens - 1 }).tokensUnfit() === null], [null, false], "and the steps' tables with them");
  // (T375.4, the review: and with ternary weights the classifier's table is a quarter of a byte a weight as well)
  const ternaryTokensOf = { ...ternaryOf, wcls: { ...WEIGHTS.wcls, kind: "ternary", group: 128 }, embedding: { ...WEIGHTS.embedding, kind: "ternary", group: 128 } };
  const ternaryTokens = ternaryLayers + 100 * 8 * 0.28125 + SHAPE.seqLen * SHAPE.headSize * 4 + 3 * 100 * 4;
  assert.deepEqual([fitOf({}, ternaryTokensOf, { gpuRoom: ternaryTokens }).tokensUnfit(), fitOf({}, ternaryTokensOf, { gpuRoom: ternaryTokens - 1 }).tokensUnfit() === null], [null, false],
    "the steps' tables of a ternary model, to the byte");
  // (T261.4.2: a Gemma 3's local layers' table of RoPE as well)
  const localTable = SHAPE.seqLen * SHAPE.headSize * 4;
  assert.deepEqual([fitOf({ local: true }, {}, { gpuRoom: tokens + localTable }).tokensUnfit(), fitOf({ local: true }, {}, { gpuRoom: tokens + localTable - 1 }).tokensUnfit() === null], [null, false],
    "a model with local layers holds their table of RoPE too");
  assert.deepEqual([fitOf({ sharedClassifier: false }, {}, { gpuRoom: tokens + table }).tokensUnfit(), fitOf({ sharedClassifier: false }, {}, { gpuRoom: tokens + table - 1 }).tokensUnfit() === null], [null, false],
    "an embedding that is another table counts twice");
  // the vectors: the norms' weights always, the rest where the model has them
  assert.deepEqual(Object.keys(fitOf({ layerNorm: true }, { attB: 1, ffnB: 2, bq: 3, bk: 4, bv: 5, bo: 6, b1: 7, b2: 8, qNorm: 9, kNorm: 10 }).vectors()),
    ["attention", "ffn", "attentionBias", "ffnBias", "bq", "bk", "bv", "qNorm", "kNorm", "bo", "b1", "b2"]);
  assert.deepEqual(fitOf({}, { bq: 3, bk: 4, bv: 5, qNorm: 9, kNorm: 10 }).vectors(), { attention: { at: 50000, size: 8 }, ffn: { at: 50100, size: 8 },
    // (T545: those of the attending layers alone say so, of: their places index them)
    bq: { at: 3, size: 8, of: "attention" }, bk: { at: 4, size: 4, of: "attention" }, bv: { at: 5, size: 4, of: "attention" }, qNorm: { at: 9, size: 4, of: "attention" },
    kNorm: { at: 10, size: 4, of: "attention" } });
}
console.log("ok: gpuFit() says why the GPU would not take a model or its steps, counts what it would hold to the byte, and names the vectors it reads");
process.exit(0);

}
