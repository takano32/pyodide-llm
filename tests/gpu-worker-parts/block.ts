// gpu-worker-parts/block.ts (T742): split from tests/gpu/gpu-worker-parts-check.ts.
import { HIDDEN, HEADS, HEAD, LAYERS, BATCH, CONTEXT, GROUP, KV_DIM, KV_ROW, ADD, DIM, FLASH_Q_TILE, HEAD_NORM, QUANTIZE, Q_DIM, RMSNORM, ROPE, SIZES, STORAGE, SWIGLU, assert, bindLayers, block, device_, end, getClosed, grow, handed, held, keysIn, openDevice, planned, posted, prepare, prompt, random, roomFor, runtimeUrl, same, standIn, upload, uploadLayers } from "./shared.ts";

export async function run_block({ gpu, plan, memory, m }: { gpu: any; plan: any; memoryBytes: any; memory: { buffer: SharedArrayBuffer }; m: any; opened: any; up: any }) {
// ---- T344's review: the gate of a gated FFN by the plan's activation, in the prompt's block (block.js's activation,
// which a token's step of gate and up apart dispatches too) and in a token's fused write of gate and up (tokens.js's
// glu): the exact GELU's (a Spark-X2.5's) is GEGLU_ERF and "geglu_erf", not the tanh GELU's GEGLU and "geglu" (the
// two differ by 9e-4, which no line of gpu-check sees: activations-check runs them, this holds which one is taken);
// and an activation none of the GPU's shaders has (a BitNet's squared ReLU) is refused, not taken as SwiGLU's
{
  const { tokenShape, tokenCandidates, tokenCodes } = await import(runtimeUrl("gpu/tokens.js"));
  const { ENGINE_SHADERS } = await import(runtimeUrl("shaders.js"));
  const { GEGLU, GEGLU_ERF } = await import(runtimeUrl("shaders/steps.js"));
  const rowOf = new Map<string, any>(ENGINE_SHADERS.map((row: any) => [row.text(), row]));
  const { GATED } = await import(runtimeUrl("forward/alone.js"));
  assert.deepEqual([...GATED], ["silu", "gelu", "gelu_erf"], "the activations of a gated FFN the GPU has (forward/alone.ts's GATED)");
  const blockOf = async (activation: string) => {
    standIn();
    const { plan: made, bytes } = planned({ activation });
    const opened = await openDevice(made);
    handed({ buffer: new SharedArrayBuffer(bytes) }, made);
    await upload(opened);
    const stand = (code: string) => ({ code, getBindGroupLayout: () => ({}) });
    opened.forms = { attention: { pipeline: stand("attention"), pipelines: { [HEAD]: stand("attention") } }, form: { pipeline: stand("tiles"), packed: true, tile: { rows: 4, tokens: 4 } }, tried: [] };
    return prepare(opened).then(() => opened.block.activation.code, (error: unknown) => error);
  };
  const shapeOf = (activation: string) => {
    const matrices = Object.fromEntries(["wq", "wk", "wv", "wo", "w1", "w2", "w3"].map((name) => [name, { rows: 64, n: 64, packing: "int8", layers: [] }]));
    const shaped = { plan: { kinds: ["attention"], matrices, vectors: {}, tokens: { classifier: matrices.wq }, activation, layerNorm: false }, own: null, weights: { matrices } };
    try { return tokenShape(shaped); } catch (error) { return error; }
  };
  for (const [activation, shader, glu] of [["silu", SWIGLU, "swiglu"], ["gelu", GEGLU, "geglu"], ["gelu_erf", GEGLU_ERF, "geglu_erf"]]) {
    assert.equal(await blockOf(activation), shader, `${activation}: the prompt's block's gate is its own shader`);
    const shape = shapeOf(activation);
    assert.equal(shape.glu, glu, `${activation}: a token's fused write of gate and up is its own`);
    for (const candidate of tokenCandidates({ own: null, features: { subgroups: true, packed: true }, plan: { layerNorm: false } })) {
      const [, code] = tokenCodes(candidate, shape).find(([key]: [string, string]) => key === "glu");
      assert.equal((rowOf.get(code) as any)?.given.output, glu, `${activation}, ${candidate.name}: the glu's text is the catalogue's row of ${glu}`);
    }
  }
  for (const activation of ["relu2", "a made-up one"]) {
    assert.match(String(await blockOf(activation)), /no gated FFN whose activation is/, `${activation}: refused by the prompt's block`);
    assert.match(String(shapeOf(activation)), /no gated FFN whose activation is/, `${activation}: refused by a token's shape`);
  }
  console.log("gpu-worker-parts-check: the gate of each activation the GPU has is its own (the exact GELU's GEGLU_ERF and geglu_erf, not the tanh GELU's) in the block and a token's write, and a squared ReLU is refused");
}
// ---- block.js: m.block, from the weights' record and a stand-in for the forms'
gpu.calls.length = 0;
// (forms.js makes m.forms once its checks have passed on a device that computes: here the test stands for it)
const attention: any = { name: "a stand-in attention", pipeline: { code: "attention", getBindGroupLayout: () => ({}) } };
attention.pipelines = { [HEAD]: attention.pipeline };  // (T334.1: the same of each size of heads, the model's one)
const form = { name: "a stand-in form", pipeline: { code: "tiles", getBindGroupLayout: () => ({}) }, packed: true, tile: { rows: 4, tokens: 4 } };
m.forms = { attention, form, tried: [] };
await prepare(m);
{
  const b = m.block;
  assert.deepEqual(gpu.calls.filter(([what]: any[]) => what === "pipeline").map(([, pipeline]: any[]) => pipeline.code), [RMSNORM, HEAD_NORM, ADD, ROPE, SWIGLU, QUANTIZE],
    "the small steps' shaders of a model with RMSNorm and a gate, each compiled once");
  assert.deepEqual([b.norm.code, b.headNorm.code, b.add.code, b.rope.code, b.activation.code, b.quantize.code], [RMSNORM, HEAD_NORM, ADD, ROPE, SWIGLU, QUANTIZE]);
  assert.deepEqual([b.x.size, b.xb.size, b.q.size, b.k.size, b.v.size, b.gate.size, b.up.size, b.angles.size, b.step.size, b.readback.size],
    [BATCH * DIM * 4, BATCH * DIM * 4, BATCH * Q_DIM * 4, BATCH * KV_DIM * 4, BATCH * KV_DIM * 4, BATCH * HIDDEN * 4, BATCH * HIDDEN * 4, BATCH * HEAD * 4, 16, 2 * LAYERS * BATCH * KV_ROW]);
  assert.equal(b.ffnInput, b.xb, "no buffer of its own for the FFN's input without a parallel residual");
  assert.equal(b.quantizeFfn, b.quantizeXb);
  assert.equal(new Set(Array.from({ length: LAYERS }, (_, l) => b.ropeOf(l))).size, 1, "no layer RoPE leaves alone: one RoPE's uniform for every layer (T334.1)");
  assert.deepEqual([b.ones, b.perLayer, b.scale], [null, null, null], "T334.1: none of a Gemma 4's");
  assert.deepEqual([b.embedRows, b.ids, b.embedGroups], [null, null, null], "the embedding is the CPU's but for a model on the GPU alone");
  assert.deepEqual([b.layers, b.cache], [null, null], "the layers' bind groups and the cache are not made yet");
}
bindLayers(m);
assert.equal(m.block.layers.length, LAYERS);
for (const layer of m.block.layers) {
  for (const name of ["gate", "up", "down"] as const) assert.deepEqual(layer[name].map((piece: any) => piece.rows), [(SIZES as Record<string, number[]>)[({ gate: "w1", up: "w3", down: "w2" } as const)[name]][0]], `a layer's ${name}: one piece of the matrix's rows`);
  assert.equal(layer.gate[0].group.entries[2].resource.buffer, m.block.xq, "a packed form reads the quantized input");
  assert.equal(layer.gate[0].group.entries.length, 7, "and its scales");
  assert.deepEqual([layer.gateBias, layer.downBias], [undefined, undefined], "no bias where the model has no such vector");
  assert.equal(typeof layer.step, "function", "the layer's kind's step (T568.2: gpu/kinds.js)");
}
assert.equal(m.held, null, "nothing is held for end() before the cache is made");
grow(m, 8);
const firstCache = m.block.cache;
assert.equal(firstCache.capacity, 8);
assert.equal(firstCache.keys.length, LAYERS);
assert.equal(firstCache.keys[0].size, 8 * KV_ROW);
assert.equal(m.held, firstCache.owned, "grow() tells device.js which buffers the cache has now");
// (T568.2: an attending layer's step, what it asks block.js to dispatch for it: its products in order, q's reading the
// quantized input; no bias and no norm of a head where the model has no such vector)
{
  const products: any[] = [], biases: any[] = [], dispatched: any[] = [], quantized: any[] = [];
  const pass: any = { setPipeline(pipeline: any) { pass.pipeline = pipeline; }, setBindGroup(_index: number, group: any) { pass.group = group; }, dispatchWorkgroups(x: number) { dispatched.push([pass.pipeline, pass.group, x]); } };
  const ended = m.block.layers[0].step({ pass, count: 5, last: false, multiplied: (pieces: any) => products.push(pieces), quantized: (input: any) => quantized.push(input),
    biased: (bias: any) => biases.push(bias), ffnNorm: () => assert.fail("no parallel residual") });
  assert.equal(ended, false, "a layer that is not the last does not end the block");
  assert.deepEqual(products.map((pieces: any[]) => pieces.map((piece: any) => piece.rows)), [[Q_DIM], [KV_DIM], [KV_DIM], [DIM]], "q, k, v, then o: one piece of each matrix's rows");
  assert.equal(products[0][0].group.entries[2].resource.buffer, m.block.xq, "q reads the quantized input");
  assert.deepEqual(quantized, [m.block.quantizeHeads[HEAD]], "o's input is the attention's output, quantized");
  assert.deepEqual(biases, [undefined], "no bias after o (and none of q, k and v asked for)");
  assert.deepEqual(dispatched.map(([pipeline, group]) => [pipeline, group]), [[m.block.rope, firstCache.rope[0]], [m.forms.attention.pipeline, firstCache.attention[0]]],
    "RoPE into the layer's cache, then the attention over it: no norm of a head");
  assert.equal(m.block.layers[1].step({ pass, count: 5, last: true, multiplied() {}, quantized() {}, biased() {}, ffnNorm() {} }), true, "the last layer ends the block after RoPE");
}
firstCache.keys[1].data.set(random(8 * KV_ROW));
firstCache.values[0].data.set(random(8 * KV_ROW).reverse());
roomFor(m, 8);
assert.equal(m.block.cache, firstCache, "roomFor(): nothing grows where the positions are held");
roomFor(m, 20);
const cache = m.block.cache;
assert.notEqual(cache, firstCache);
assert.equal(cache.capacity, 20, "twice the old capacity, or what is needed where that is more");
assert.ok(same(cache.keys[1].data.subarray(0, 8 * KV_ROW), firstCache.keys[1].data) && same(cache.values[0].data.subarray(0, 8 * KV_ROW), firstCache.values[0].data), "the old keys and values are copied to the new");
assert.ok(firstCache.owned.every((buffer: any) => buffer.destroyed), "the old cache's buffers are let go");
assert.equal(m.held, cache.owned, "and the new one's are the ones held");
assert.ok(cache.owned.every((buffer: any) => !buffer.destroyed));
console.log("gpu-worker-parts-check: block.js makes m.block from the weights' record and the forms', and the cache grows: copied, the old one let go, the new one's buffers held for end()");

// ---- block.js: a block of a prompt
{
  // a block past the cache grows it first, and its dispatches read the new one
  gpu.calls.length = 0;
  await block(m, 3, 19, () => false);
  assert.equal(m.block.cache.capacity, 40, "a block at positions past the cache grows it");
  assert.notEqual(m.block.cache, cache);
  assert.equal(gpu.calls.filter(([what]: any[]) => what === "dispatch").at(-1)[2], m.block.cache.rope[LAYERS - 1], "and writes its keys and values into the cache as it is now");
  assert.equal(m.held, m.block.cache.owned);
  roomFor(m, 1000);
  assert.equal(m.block.cache.capacity, CONTEXT, "never more than the context");
}
{
  const { cache: now, x, step, angles } = m.block, count = 5, pos = 3;
  const rows = new Float32Array(memory.buffer, plan.rows, count * DIM).map((_, i) => i / 7 - 3);
  new Float32Array(memory.buffer, plan.rows, count * DIM).set(rows);
  const cos = new Float32Array(memory.buffer, plan.cos, CONTEXT * HEAD / 2), sin = new Float32Array(memory.buffer, plan.sin, CONTEXT * HEAD / 2);
  cos.forEach((_, i) => { cos[i] = Math.cos(i); sin[i] = Math.sin(i); });
  // (what the layers "wrote" of these positions: the stand-in computes nothing, so the test puts them there)
  for (let l = 0; l < LAYERS; l++) {
    now.keys[l].data.set(random(now.capacity * KV_ROW).map((byte) => byte ^ (l + 1)));
    now.values[l].data.set(random(now.capacity * KV_ROW).map((byte) => byte ^ (0x80 + l)));
  }
  const staging = new Uint8Array(memory.buffer, plan.staging, 2 * LAYERS * BATCH * KV_ROW);
  staging.fill(0xee);
  gpu.calls.length = 0;
  await block(m, count, pos, () => false);
  assert.ok(staging.every((byte) => byte === 0xee), "a request given up writes nothing into the shared memory");
  const given = gpu.calls.filter(([what]: any[]) => what === "dispatch").length;
  gpu.calls.length = 0;
  await block(m, count, pos, () => true);
  assert.ok(same(new Float32Array(x.data.buffer, 0, count * DIM), rows), "the rows forward.js embedded go into x");
  assert.deepEqual([...new Uint32Array(step.data.buffer, 0, 4)], [count, pos, 0, 0], "the Step: how many tokens, from which position");
  const turned = new Float32Array(angles.data.buffer, 0, count * HEAD);
  assert.ok([...Array(count).keys()].every((t) => turned[t * HEAD] === cos[(pos + t) * HEAD / 2] && turned[t * HEAD + HEAD / 2] === sin[(pos + t) * HEAD / 2]),
    "the angles of the block's positions: a token's cos, then its sin");
  const dispatches = gpu.calls.filter(([what]: any[]) => what === "dispatch");
  // a layer: the norm, the quantizing, q, k, v, RoPE; and but for the last: the attention, its quantizing, o, the FFN's
  // norm, its quantizing, gate, up, SwiGLU, its quantizing, down
  assert.equal(dispatches.length, (LAYERS - 1) * 16 + 6, "the dispatches of a block of a packed form, a pass for all the layers");
  assert.equal(given, dispatches.length, "a request given up was dispatched all the same: only its answer is not written");
  assert.equal(dispatches.filter(([, pipeline]: any[]) => pipeline === attention.pipeline).length, LAYERS - 1, "the attention of every layer but the last");
  assert.deepEqual(dispatches.find(([, pipeline]: any[]) => pipeline === attention.pipeline).slice(3), [HEADS * Math.ceil(count / FLASH_Q_TILE), 1, 1]);
  assert.equal(dispatches.filter(([, pipeline]: any[]) => pipeline === form.pipeline).length, (LAYERS - 1) * 7 + 3, "the tiled shader: seven matrices a layer, three of the last");
  assert.deepEqual(dispatches[0].slice(1, 3), [m.block.norm, m.block.layers[0].attentionNorm], "the first dispatch: the first layer's norm");
  assert.equal(dispatches.at(-1)[2], now.rope[LAYERS - 1], "the last: the last layer's RoPE, into the cache");
  assert.equal(gpu.calls.filter(([what]: any[]) => what === "submit").length, 1, "one submission");
  for (let l = 0; l < LAYERS; l++) {
    assert.ok(same(staging.subarray(l * BATCH * KV_ROW, l * BATCH * KV_ROW + count * KV_ROW), now.keys[l].data.subarray(pos * KV_ROW, (pos + count) * KV_ROW)), `layer ${l}'s keys of the block's positions into the staging`);
    assert.ok(same(staging.subarray((LAYERS + l) * BATCH * KV_ROW, (LAYERS + l) * BATCH * KV_ROW + count * KV_ROW), now.values[l].data.subarray(pos * KV_ROW, (pos + count) * KV_ROW)), `layer ${l}'s values after all the keys`);
  }
}
// ---- block.js: keysIn(), forward.js's cache going up
{
  const { cache: now } = m.block, row = KV_ROW, capacity = 16, from = 2, pos = 7;
  const address = plan.rows;  // (any place of the memory: [keys, values] of LAYERS × capacity rows)
  // (T261.4.2: where each layer's are: here the blocks of a cache of LAYERS × capacity rows each)
  // (T334.2: and each one's bytes of a position)
  const placesOf = (bytes: number) => Array.from({ length: LAYERS }, (_, l) => ({ keys: address + l * capacity * bytes, values: address + (LAYERS + l) * capacity * bytes, ring: 0, row: bytes }));
  const halves = { places: placesOf(row), half: true };
  new Uint8Array(memory.buffer, address, 2 * LAYERS * capacity * row).set(random(2 * LAYERS * capacity * row));
  for (let l = 0; l < LAYERS; l++) { now.keys[l].data.fill(0); now.values[l].data.fill(0); }
  keysIn(m, halves, from, pos);
  for (let l = 0; l < LAYERS; l++) {
    assert.ok(same(now.keys[l].data.subarray(from * KV_ROW, pos * KV_ROW), new Uint8Array(memory.buffer, address + (l * capacity + from) * row, (pos - from) * KV_ROW)), `layer ${l}'s keys of positions ${from} to ${pos - 1} go up as they are (float16)`);
    assert.ok(same(now.values[l].data.subarray(from * KV_ROW, pos * KV_ROW), new Uint8Array(memory.buffer, address + ((LAYERS + l) * capacity + from) * row, (pos - from) * KV_ROW)), `and its values`);
    assert.ok(now.keys[l].data.subarray(0, from * KV_ROW).every((byte: number) => byte === 0) && now.keys[l].data.subarray(pos * KV_ROW).every((byte: number) => byte === 0), "no other position is written");
  }
  // a float32 cache (a grouped-query model's, T160): narrowed to float16 on the way up
  const floats = { places: placesOf(KV_DIM * 4), half: false };
  new Float32Array(memory.buffer, address, 2 * LAYERS * capacity * KV_DIM).forEach((_, i, all) => { all[i] = (i % 17) - 8; });
  keysIn(m, floats, from, pos);
  const half = (value: number) => { const view = new DataView(new ArrayBuffer(2)); view.setFloat16(0, value, true); return view.getUint16(0, true); };
  if (typeof DataView.prototype.setFloat16 === "function") {
    const got = new Uint16Array(now.values[1].data.buffer, from * KV_ROW, (pos - from) * KV_DIM);
    const want = new Float32Array(memory.buffer, floats.places[1].values + from * KV_DIM * 4, (pos - from) * KV_DIM);
    assert.ok(got.every((bits, i) => bits === half(want[i])), "a float32 cache's values go up as float16");
  }
  // T261.4.2: a layer whose window a ring of 3 positions holds (T510.1: position p at p mod 3 and at p mod 3 + 3): the
  // last three positions before pos and no more, from where the oldest of them is, wrapped or not
  for (const late of [7, 8]) {
    const ring = 3, rows = new Uint8Array(memory.buffer, address, 4 * ring * row);
    rows.set(random(4 * ring * row));
    const ringed = { places: [{ keys: address, values: address + 2 * ring * row, ring, row }, ...placesOf(row).slice(1)], half: true };
    for (let l = 0; l < LAYERS; l++) { now.keys[l].data.fill(0); now.values[l].data.fill(0); }
    keysIn(m, ringed, from, late);
    const slot = (late - ring) % ring;
    assert.ok(same(now.keys[0].data.subarray((late - ring) * KV_ROW, late * KV_ROW), rows.subarray(slot * row, (slot + ring) * row)), `positions ${late - ring} to ${late - 1} of a ring, from its slot ${slot}`);
    assert.ok(same(now.values[0].data.subarray((late - ring) * KV_ROW, late * KV_ROW), rows.subarray((2 * ring + slot) * row, (3 * ring + slot) * row)), "and their values");
    assert.ok(now.keys[0].data.subarray(0, (late - ring) * KV_ROW).every((byte: number) => byte === 0), "none older: the ring no longer holds them");
  }
  // T558.2 (T545.2's review): from past pos - ring (the GPU holds the ring's older positions already): from it alone,
  // at its own slot; and from at pos or past it: nothing goes up
  {
    const ring = 3, rows = new Uint8Array(memory.buffer, address, 4 * ring * row);
    rows.set(random(4 * ring * row));
    const ringed = { places: [{ keys: address, values: address + 2 * ring * row, ring, row }, ...placesOf(row).slice(1)], half: true };
    const clear = () => { for (let l = 0; l < LAYERS; l++) { now.keys[l].data.fill(0); now.values[l].data.fill(0); } };
    clear();
    keysIn(m, ringed, 7, 9);
    const slot = 7 % ring;
    assert.ok(same(now.keys[0].data.subarray(7 * KV_ROW, 9 * KV_ROW), rows.subarray(slot * row, (slot + 2) * row)), `positions 7 and 8 of a ring, from 7's slot ${slot}`);
    assert.ok(same(now.values[0].data.subarray(7 * KV_ROW, 9 * KV_ROW), rows.subarray((2 * ring + slot) * row, (2 * ring + slot + 2) * row)), "and their values");
    assert.ok(now.keys[0].data.subarray(0, 7 * KV_ROW).every((byte: number) => byte === 0) && now.keys[0].data.subarray(9 * KV_ROW).every((byte: number) => byte === 0), "nothing before from, nothing from pos on");
    // (and a float32 ring, a grouped-query model's (T160): narrowed to float16 on the way up, narrowIn() counting values
    // where copyIn() counts bytes)
    const wide = KV_DIM * 4, floatRing = { places: [{ keys: address, values: address + 2 * ring * wide, ring, row: wide }, ...placesOf(wide).slice(1)], half: false };
    new Float32Array(memory.buffer, address, 4 * ring * KV_DIM).forEach((_, i, all) => { all[i] = (i % 23) - 11; });
    clear();
    keysIn(m, floatRing, 7, 9);
    if (typeof DataView.prototype.setFloat16 === "function") {
      const halfOf = (value: number) => { const view = new DataView(new ArrayBuffer(2)); view.setFloat16(0, value, true); return view.getUint16(0, true); };
      const got = new Uint16Array(now.values[0].data.buffer, 7 * KV_ROW, 2 * KV_DIM);
      const want = new Float32Array(memory.buffer, address + (2 * ring + slot) * wide, 2 * KV_DIM);
      assert.ok(got.every((bits, i) => bits === halfOf(want[i])), "a float32 ring's values of positions 7 and 8 go up as float16, from 7's slot");
      assert.ok(now.values[0].data.subarray(9 * KV_ROW).every((byte: number) => byte === 0), "and nothing past them");
    }
    for (const [first, late] of [[9, 9], [10, 9]]) {
      clear();
      keysIn(m, ringed, first, late);
      assert.ok(now.keys.every((buffer: any) => buffer.data.every((byte: number) => byte === 0)) && now.values.every((buffer: any) => buffer.data.every((byte: number) => byte === 0)), `from ${first} at pos ${late}: nothing goes up`);
    }
  }
}
// T334.2: keysIn() puts each layer's keys and values of its own heads (a Gemma 4's: here a layer of narrower heads, of
// its own bytes of a position there and here), and none of a layer that reads another's
{
  const was = m.plan, { cache: now } = m.block, address = plan.rows, capacity = 16, narrow = KV_ROW / 2;
  const places = Array.from({ length: LAYERS }, (_, l) => ({ keys: address + l * capacity * KV_ROW, values: address + (LAYERS + l) * capacity * KV_ROW, ring: 0, row: l === 1 ? narrow : KV_ROW }));
  new Uint8Array(memory.buffer, address, 2 * LAYERS * capacity * KV_ROW).set(random(2 * LAYERS * capacity * KV_ROW));
  for (const [what, other] of ([["a layer of narrower heads", { head: HEAD / 2 }], ["a layer that reads another's keys and values", { kept: -1 }]] as any[])) {
    m.plan = { ...was, shapes: was.shapes.map((shape: any, l: number) => (l === 1 ? { ...shape, ...other } : shape)) };
    for (let l = 0; l < LAYERS; l++) { now.keys[l].data.fill(0); now.values[l].data.fill(0); }
    keysIn(m, { places, half: true }, 0, 4);
    m.plan = was;
    assert.ok(same(now.keys[0].data.subarray(0, 4 * KV_ROW), new Uint8Array(memory.buffer, places[0].keys, 4 * KV_ROW)), `with ${what}, the others' go up as they were`);
    if (other.kept) assert.ok(now.keys[1].data.every((byte: number) => byte === 0) && now.values[1].data.every((byte: number) => byte === 0), "nothing of a layer that reads another's");
    else {
      assert.ok(same(now.keys[1].data.subarray(0, 4 * narrow), new Uint8Array(memory.buffer, places[1].keys, 4 * narrow)), "a narrower layer's of its own row, dense");
      assert.ok(now.keys[1].data.subarray(4 * narrow).every((byte: number) => byte === 0), "and no more of it");
    }
  }
}
console.log("gpu-worker-parts-check: a block writes its rows, Step and angles, dispatches the layers in one submission, and answers into the staging only where it is still wanted; keysIn() puts forward.js's cache up, each layer's of its own heads");

// ---- requests.js: a prompt's block answered in the control area, by the model device.js holds now
{
  const now = standIn(), WORDS = { beat: 0, wanted: 1, failed: 2, done: 3 };
  const record = await openDevice({ ...plan, words: WORDS });
  handed(memory, record.plan);
  await upload(record);
  record.forms = { attention, form, tried: [] };
  await prepare(record);
  bindLayers(record);
  grow(record, 16);
  const words = new Int32Array(memory.buffer, 0, 4), staging = new Uint8Array(memory.buffer, plan.staging, 2 * LAYERS * BATCH * KV_ROW);
  const asked = async (serial: number, { wanted = serial } = {}) => {
    Atomics.store(words, WORDS.wanted, wanted);
    Atomics.store(words, WORDS.failed, 7);
    prompt({ serial, count: 4, pos: 0 });
    for (let i = 0; i < 50 && Atomics.load(words, WORDS.done) !== serial; i++) await new Promise((resolve) => setTimeout(resolve, 0));
    return { done: Atomics.load(words, WORDS.done), failed: Atomics.load(words, WORDS.failed) };
  };
  record.block.cache.keys[0].data.fill(0x11);
  staging.fill(0xee);
  posted.length = 0;
  assert.deepEqual(await asked(1), { done: 1, failed: 0 }, "a block is answered in the control area: done says its serial, failed 0");
  assert.equal(staging[0], 0x11, "with its keys and values in the staging");
  assert.deepEqual(posted, []);
  staging.fill(0xee);
  assert.deepEqual(await asked(2, { wanted: 3 }), { done: 1, failed: 7 }, "a request forward.js gave up is answered nowhere: the words are another request's by then");
  assert.ok(staging.every((byte) => byte === 0xee), "nor in the staging");
  // the device lost while the block is at work: read after the work as it is then
  (now.device as any).onSubmit = () => { (now.device as any).onSubmit = null; now.lose({ reason: "unknown", message: "" }); };
  assert.equal(device_.lost, null);
  assert.deepEqual(await asked(4), { done: 4, failed: 1 }, "a device lost during the work fails the request");
  assert.deepEqual(posted, [{ type: "lost", reason: "the GPU was lost (unknown)" }, { type: "failed", reason: "the GPU was lost (unknown)" }], "and says why");
  // and before it: nothing is asked of the device
  now.calls.length = 0;
  assert.deepEqual(await asked(5), { done: 5, failed: 1 }, "a request after the loss fails at once");
  assert.equal(now.calls.length, 0, "with nothing asked of the device that is gone");
}
console.log("gpu-worker-parts-check: requests.js answers a block in the control area, a request given up nowhere, and reads a device lost before or during the work as it is then");

// ---- device.js: the end, a stop, a device lost
{
  const owned = [...m.owned], kept = [...m.held];
  assert.ok(owned.length && kept.length);
  // (the record read as model is the one opened last: open this model's device again, for end() to let go of its buffers)
  const last = standIn();
  const again = await openDevice(plan);
  const buffers = [last.device.createBuffer({ size: 16, usage: STORAGE }), last.device.createBuffer({ size: 16, usage: STORAGE }), last.device.createBuffer({ size: 16, usage: STORAGE })];
  again.owned.push(buffers[0], buffers[1]);
  held(again, [buffers[2]]);
  last.calls.length = 0;
  posted.length = 0;
  end();
  assert.deepEqual(last.calls, [["destroy", buffers[0]], ["destroy", buffers[1]], ["destroy", buffers[2]], ["device gone"]],
    "end(): the model's own buffers, then the ones held last, then the device");
  assert.deepEqual(posted, [{ type: "ended" }]);
  assert.equal(getClosed(), 1, "and the worker ends");
  assert.equal(device_.model, null, "no record after the end");
  end();
  assert.deepEqual(posted, [{ type: "ended" }, { type: "ended" }], "an end with nothing on the GPU says so too");
}
{
  const lost = standIn();
  await openDevice(plan);
  lost.lose({ reason: "destroyed", message: "the driver went away" });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(device_.lost, "the GPU was lost (destroyed: the driver went away)", "why the device was lost last, with what the device said, for the modules that read it");
}
{
  const stopped = standIn();
  assert.equal(device_.stopping, false);
  device_.stopAsked();
  assert.equal(device_.stopping, true, "stopAsked(): the others read it as it is");
  posted.length = 0;
  assert.equal(await openDevice(plan), undefined, "a device opened after a stop was asked is none");
  assert.deepEqual(posted.map(({ type }) => type), ["ended"], "the worker ends where it was stopped");
  assert.equal(device_.model, null, "with nothing left on the GPU");
  assert.equal(stopped.calls.length, 0, "and nothing made on the device it was not given");
  // the weights going up end at their next step: one layer's, where the stop was asked before
  const one = await uploadLayers(m);
  assert.equal(one, Object.values(SIZES).reduce((sum, [rows, n]) => sum + rows * n + (rows * n / GROUP) * 4, 0), "uploadLayers() reads the stop as it is now: it ends after the layer it was at");
}
console.log("gpu-worker-parts-check: end() lets go of the model's own buffers, the ones held and the device, in that order; a stop asked and a device lost are read by all as device.js holds them");


}
