// gpu-worker-parts/weights.ts (T742): split from tests/gpu/gpu-worker-parts-check.ts.
import { HIDDEN, LAYERS, GROUP, KV_DIM, COPY_DST, COPY_SRC, DIM, Q_DIM, SIZES, STORAGE, assert, device_, handed, openDevice, planned, random, routed, runtimeUrl, same, standIn, tablesOn, unwritten, upload, uploadLayers } from "./shared.ts";

export async function run_weights() {
// ---- device.js: the record it makes, and what it is told
{
  const refused = standIn({ fallback: true }), said: string[] = [];
  assert.equal(await openDevice({ force: {}, matrices: {} }, (why: string) => { said.push(why); }), undefined);
  assert.deepEqual(said, ["a fallback adapter: the CPU in the GPU's place"]);
  assert.equal(refused.calls.length, 0, "nothing is made on an adapter that is refused");
  assert.equal(device_.model, null, "and there is no record of a model");
}
// ---- device.js: a step past its time is told as late (T380.1), which the checks of the forms throw on (it ends the whole
// attempt) where they note any other failure and go on to the next form: nothing here runs those 180 s, so the timer is a
// stand-in that is fired by hand
{
  const { within, isLate } = device_;
  const real = globalThis.setTimeout, timers: Array<[() => void, number]> = [];
  (globalThis as any).setTimeout = (callback: () => void, ms: number) => { timers.push([callback, ms]); return timers.length; };
  try {
    const late = within(new Promise(() => {}), "compiling a form");
    assert.deepEqual([timers.length, timers[0][1]], [1, 180000], "a step is given 180 s");
    timers[0][0]();
    const error = await late.then(() => undefined, (one: unknown) => one as Error);
    assert.deepEqual([isLate(error), error.name, error.message], [true, "Error", "compiling a form took more than 180 s"], "what is thrown is late, and says it by its sentence alone");
    for (const other of [new Error("compiling a form took more than 180 s"), new TypeError("a shader is wrong"), Object.assign(new Error("x"), { late: true }), undefined, null, "late"]) {
      assert.equal(isLate(other), false, `${String(other)} is none that took too long`);
    }
    const done = await within(Promise.resolve(7), "something quick");
    assert.equal(done, 7, "a step in time is its own value");
  } finally {
    globalThis.setTimeout = real;
  }
}
const gpu = standIn();
const { plan, bytes: memoryBytes } = planned();
const memory = { buffer: new SharedArrayBuffer(memoryBytes) };
new Uint8Array(memory.buffer).set(random(memoryBytes));
const m = await openDevice(plan);
assert.equal(m, device_.model, "openDevice() returns the record the other modules read as model");
assert.deepEqual(Object.keys(m).sort(), ["adapter", "device", "fallback", "features", "held", "info", "key", "limit", "memory", "now", "own", "owned", "plan", "remembered"],
  "what device.js puts in the model's record: the device and what it said of itself, the plan and the memory, the buffers owned and held; the records are their owners'");
assert.equal(m.device, gpu.device);
assert.equal(m.memory, null, "no memory until start() hands one");
assert.deepEqual(m.features, { half: false, shuffles: false, subgroups: false, packed: false }, "T642.3: the device's features and WGSL's, taken once: none here");
assert.equal(m.own, null, "no shaders of its own: an int8 model's (T547.2.3)");
assert.equal(m.remembered, null, "nothing remembered where the page kept nothing");
assert.equal(m.limit, 1 << 27, "the largest buffer the device binds");
assert.equal(m.now, device_.clock, "T642.4: the timings' clock, performance.now's where none is handed");
// (start()'s plan is another object than the one a model on the GPU alone was opened with)
const opened = m.plan;
handed(memory, { ...plan });
assert.equal(m.memory, memory, "handed(): the memory start() was given");
assert.notEqual(m.plan, opened, "and its plan");
assert.deepEqual(m.plan, plan);
handed(memory, plan);
{
  // (T642.3's review: features.subgroups is the device's feature and WGSL's subgroup_id together, features.packed WGSL's packed dot
  // alone; one of the two without the other is no subgroups, which the attention's forms and a token's would otherwise choose)
  for (const [device, id, subgroups] of [[true, true, true], [true, false, false], [false, true, false]] as const) {
    const there = standIn({ language: [...(id ? ["subgroup_id"] : []), "packed_4x8_integer_dot_product"] } as any);
    if (device) there.device.features.add("subgroups");
    const opened = await openDevice(plan);
    assert.deepEqual(opened.features, { half: false, shuffles: device, subgroups, packed: true }, `the device ${device ? "has" : "lacks"} subgroups and WGSL ${id ? "has" : "lacks"} subgroup_id: subgroups ${subgroups}`);
  }
}
{
  // (what the page kept counts for the same adapter and shaders alone)
  const again = standIn();
  const kept = await openDevice({ ...plan, remembered: { key: m.key, matrices: "a form" } });
  assert.deepEqual(kept.remembered, { key: m.key, matrices: "a form" });
  const other = await openDevice({ ...plan, remembered: { key: "another device's", matrices: "a form" } });
  assert.equal(other.remembered, null, "what the page kept of another device is not remembered");
  assert.equal(again.calls.length, 0);
  assert.equal(device_.model, other, "the record is the one opened last");
  assert.equal((await openDevice(plan, () => {}, () => 7)).now(), 7, "T642.4: the clock handed to openDevice() is the record's");
}
console.log("gpu-worker-parts-check: device.js makes the model's record of 14 fields, refuses a fallback adapter before anything is made, and takes the memory and the plan as handed()");

// ---- weights.js: m.weights, from the shared memory
const up = await upload(m);
{
  const W = m.weights;
  assert.deepEqual(Object.keys(W).sort(), ["angleTable", "finalBias", "finalNorm", "joined", "localAngleTable", "matrices", "partial", "positions", "routes", "signs", "tables", "together", "unjoined", "vectors", "widen"]);
  let expected = 0;
  for (const [name, [rows, n]] of Object.entries(SIZES)) {
    assert.deepEqual(W.matrices[name].pieces.map((piece: any) => [piece.first, piece.rows]), [[0, rows]], `${name} is one piece where it fits a buffer`);
    for (let l = 0; l < LAYERS; l++) {
      const [values, scales] = W.matrices[name].pieces[0].layers[l], [valuesAt, scalesAt] = plan.matrices[name].layers[l];
      assert.ok(same(values.data.subarray(0, rows * n), new Uint8Array(memory.buffer, valuesAt, rows * n)), `${name} of layer ${l}: its values as the memory holds them`);
      assert.ok(same(scales.data.subarray(0, (rows * n / GROUP) * 4), new Uint8Array(memory.buffer, scalesAt, (rows * n / GROUP) * 4)), `${name} of layer ${l}: its scales`);
      assert.equal(values.usage, STORAGE | COPY_DST, "no COPY_SRC where nothing is read back");
      expected += rows * n + (rows * n / GROUP) * 4;
    }
  }
  for (const [name, { at, size }] of Object.entries(plan.vectors)) {
    assert.ok(same(W.vectors[name].data.subarray(0, LAYERS * size * 4), new Uint8Array(memory.buffer, at, LAYERS * size * 4)), `the vector ${name}`);
    expected += LAYERS * size * 4;
  }
  assert.equal(up, expected, "upload() says the bytes it put up");
  assert.equal(W.routes, null, "no routes where the weights come from the shared memory");
  assert.equal(W.together, null, "no layer joined where no token goes on the GPU");
  assert.equal(W.unjoined, null);
  assert.equal(W.tables, null);
  assert.ok(m.owned.length >= 2 * LAYERS * 7 + 2 && m.owned.every((buffer: any) => !buffer.destroyed), "the buffers are the model's own, for end()");
}
// a matrix past a buffer: in pieces of whole rows, each from its rows of the memory
{
  standIn();
  const { plan: wide, bytes } = planned({ force: { pieceBytes: 2048 } }, { ...SIZES, w1: [160, DIM] });
  const wideMemory = { buffer: new SharedArrayBuffer(bytes) };
  new Uint8Array(wideMemory.buffer).set(random(bytes));
  const pieces = await openDevice(wide);
  handed(wideMemory, wide);
  await uploadLayers(pieces);
  // (a piece's first row is where the device binds its part of the output: a multiple of 256 / 4 rows)
  assert.deepEqual(pieces.weights.matrices.w1.pieces.map((piece: any) => [piece.first, piece.rows]), [[0, 64], [64, 64], [128, 32]], "w1's 160 rows of 32 bytes in pieces of 2048 bytes");
  assert.deepEqual(pieces.weights.matrices.wq.pieces.map((piece: any) => [piece.first, piece.rows]), [[0, Q_DIM]], "and a matrix that fits is one");
  for (const { first, rows, layers } of pieces.weights.matrices.w1.pieces) {
    const [values, scales] = layers[1], [valuesAt, scalesAt] = wide.matrices.w1.layers[1];
    assert.ok(same(values.data.subarray(0, rows * DIM), new Uint8Array(wideMemory.buffer, valuesAt + first * DIM, rows * DIM)), `the piece from row ${first}: its rows' values`);
    assert.ok(same(scales.data.subarray(0, rows * 4), new Uint8Array(wideMemory.buffer, scalesAt + first * 4, rows * 4)), "and their scales");
  }
}
{
  standIn();
  // (wk starts after wq's 1024 bytes, which is no multiple of the 256 a buffer binds at for the scales (128): not joined)
  const unbound = await openDevice({ ...plan, tokens: { classifier: { rows: 96, n: DIM, packing: "int8", at: [0, 0] } } });
  handed(memory, unbound.plan);
  await uploadLayers(unbound);
  assert.equal(unbound.weights.unjoined, "wk would not start where this GPU binds a buffer", "why a token's layer could not be joined is the weights' to say");
  assert.equal(unbound.weights.together, null);
  assert.deepEqual(unbound.weights.joined, []);
}
// T642.2, T642.15: a matrix a token's layer reads whole (one piece: linear.ts's and convolution.ts's steps read
// pieces[0]) past a buffer keeps the steps off: every matrix of the plan but q, k and v, and gate and up where there is
// a gate (tokensLayout() reads no kind's roles). The cases: each kind's matrices but q, k and v (gpu/kinds.ts's
// matrices(), with the gate of the output), the FFN's down, its up where it has no gate, and a matrix of no kind's roles
// (one a kind's gpu.matrices on the CPU's side would put on the GPU and its roles left out)
{
  const { GPU_KINDS } = await import(runtimeUrl("gpu/kinds.js"));
  const ownOf = (kind: string) => Object.entries(GPU_KINDS[kind].matrices({ matrices: { wg: {} } })).flatMap(([role, names]) => (role === "qkv" ? [] : names as string[]));
  const unrolled = Object.fromEntries(Object.entries(SIZES).filter(([name]) => name !== "w3"));
  const cases = [...Object.keys(GPU_KINDS).flatMap((kind) => ownOf(kind).map((name) => [kind, name, SIZES, []])),
    ["attention", "w2", SIZES, []], ["attention", "w1", unrolled, []], ["attention", "wnew", SIZES, ["wnew"]], ["linear", "wnew", SIZES, ["wnew"]]];
  assert.ok(cases.length >= 11, "every kind's matrices are among the cases");
  for (const [kind, name, sizes, more] of cases) {
    standIn();
    const own = Object.fromEntries([...ownOf(kind as string), ...(more as any[])].map((one) => [one, [DIM, DIM]]));
    const { plan: wide, bytes } = planned({ kinds: Array(LAYERS).fill(kind), force: { pieceBytes: 2048 },
      tokens: { classifier: { rows: 96, n: DIM, packing: "int8", at: [0, 0] } } }, { ...(sizes as any), ...own, [name as string]: [160, DIM] });
    const wideMemory = { buffer: new SharedArrayBuffer(bytes) };
    const pieced = await openDevice(wide);
    handed(wideMemory, wide);
    await uploadLayers(pieced);
    assert.equal(pieced.weights.matrices[name as string].pieces.length, 3, `${name} in pieces`);
    assert.equal(pieced.weights.unjoined, `${name} is past a buffer of this GPU`, `a ${kind} layer's ${name} in pieces keeps a token's steps off`);
  }
  console.log(`gpu-worker-parts-check: a token's ${cases.length} matrices read whole (the kinds', the FFN's and one of no kind's roles) past a buffer keep its steps off`);
}
// T547.3.1: a stack whose layers are each of a packing of its own (Saluki's): each layer's rows as its packing holds them,
// Q4_K's blocks without scales and int8's with, the model's own shaders Q4_K's, and no layer joined for a token's step
{
  standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
  const n = 256, { plan: base, bytes } = planned({ tokens: { classifier: { rows: 96, n: DIM, packing: "int8", at: [0, 0] } } });
  const at = Math.ceil(bytes / 256) * 256, q4k = Q_DIM * (n / 256) * 144, int8 = Q_DIM * n, scales = Q_DIM * (n / GROUP) * 4;
  const layeredMemory = { buffer: new SharedArrayBuffer(at + q4k + int8 + scales + 1024) };
  new Uint8Array(layeredMemory.buffer).set(random(layeredMemory.buffer.byteLength));
  const wq = { rows: Q_DIM, n, packing: "layers", packings: ["Q4_K", "int8"], layers: [[at, 0], [at + q4k, at + q4k + int8]] };
  const layered = await openDevice({ ...base, matrices: { ...base.matrices, wq } });
  assert.equal(layered.own, "blocks", "a stack's layer of Q4_K gives the model the shaders of llama.cpp's blocks");
  handed(layeredMemory, layered.plan);
  await uploadLayers(layered);
  const [first, second] = layered.weights.matrices.wq.pieces[0].layers;
  assert.equal(first[1], null, "the Q4_K layer has no scales apart: its blocks hold them");
  assert.ok(same(first[0].data.subarray(0, q4k), new Uint8Array(layeredMemory.buffer, at, q4k)), "and its blocks as the memory holds them");
  assert.ok(same(second[0].data.subarray(0, int8), new Uint8Array(layeredMemory.buffer, at + q4k, int8)), "the int8 layer its values");
  assert.ok(same(second[1].data.subarray(0, scales), new Uint8Array(layeredMemory.buffer, at + q4k + int8, scales)), "and its scales");
  // (T547.3.2: q, k and v apart, k after q's 32 rows: 128 bytes, where this device binds at 256)
  assert.equal(layered.weights.unjoined, "k would not start where this GPU binds a buffer, after q", "such a stack's q and k are apart, k after q");
}
// (T547.3.2's review: and where they start where the device binds: q, k and v apart, k after q's rows and v after
// both, and gate and up apart, each its own buffer and none of them joined)
{
  standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
  const n = 256, sizes = { ...SIZES, wq: [64, DIM], wk: [64, DIM], wv: [64, DIM] };
  const { plan: base, bytes } = planned({ heads: 4, kvHeads: 4, tokens: { classifier: { rows: 96, n: DIM, packing: "int8", at: [0, 0] } } }, sizes);
  const room = { buffer: new SharedArrayBuffer(bytes + 4 * 64 * 1024) };
  let at = Math.ceil(bytes / 256) * 256;
  const stack = (rows: number, packings: string[]) => ({ rows, n, packing: "layers", packings, layers: packings.map((packing) => {
    const here = [at, packing === "Q4_K" ? 0 : at + rows * n];
    at += rows * n + rows * (n / GROUP) * 4;
    return here;
  }) });
  const wq = stack(64, ["Q4_K", "int8"]), w1 = stack(HIDDEN, ["int8", "Q4_K"]);
  const apart = await openDevice({ ...base, dim: n, matrices: { ...base.matrices, wq, w1 } });
  handed(room, apart.plan);
  await uploadLayers(apart);
  const { together, unjoined, joined } = apart.weights;
  assert.equal(unjoined, null, "nothing keeps the steps off");
  assert.deepEqual([together.kAt, together.vAt, together.up], [256, 512, true], "k after q's 64 rows, v after both, gate and up apart");
  assert.deepEqual(together.homes, {}, "and none of them joined");
  assert.ok(joined.every((layer: Record<string, unknown>) => Object.keys(layer).length === 0), "no joined buffers");
}
// (the review: such a stack past a buffer, in pieces of the rows its widest layer's fit: each layer's piece from its own
// rows, as its packing holds them)
{
  standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
  const n = 256, rows = 160, { plan: base, bytes } = planned({ force: { pieceBytes: 64 * n } });
  const at = Math.ceil(bytes / 256) * 256, int8 = rows * n, scales = rows * (n / GROUP) * 4, q4k = rows * (n / 256) * 144;
  const piecedMemory = { buffer: new SharedArrayBuffer(at + int8 + scales + q4k + 1024) };
  new Uint8Array(piecedMemory.buffer).set(random(piecedMemory.buffer.byteLength));
  const w1 = { rows, n, packing: "layers", packings: ["int8", "Q4_K"], layers: [[at, at + int8], [at + int8 + scales, 0]] };
  const pieced = await openDevice({ ...base, matrices: { ...base.matrices, w1 } });
  handed(piecedMemory, pieced.plan);
  await uploadLayers(pieced);
  const { pieces } = pieced.weights.matrices.w1;
  assert.deepEqual(pieces.map((piece: any) => [piece.first, piece.rows]), [[0, 64], [64, 64], [128, 32]], "pieces of the int8 layer's rows");
  for (const { first, rows: count, layers: [[values, own], [blocks, none]] } of pieces) {
    assert.ok(same(values.data.subarray(0, count * n), new Uint8Array(piecedMemory.buffer, at + first * n, count * n)), `the int8 layer's piece from row ${first}`);
    assert.ok(same(own.data.subarray(0, count * 32), new Uint8Array(piecedMemory.buffer, at + int8 + first * 32, count * 32)), "and its scales");
    assert.ok(same(blocks.data.subarray(0, count * 144), new Uint8Array(piecedMemory.buffer, at + int8 + scales + first * 144, count * 144)), `the Q4_K layer's piece from row ${first}`);
    assert.equal(none, null);
  }
}
console.log("gpu-worker-parts-check: weights.js makes m.weights: every matrix and vector on the GPU as the shared memory holds it, and says why a token's layer is not joined");

// ---- weights.js: a model on the GPU alone, its checkpoint coming in stretches
{
  const alone = standIn();
  const { plan: direct, bytes: size } = planned({ tables: { classifier: { rows: 96, n: DIM, packing: "int8", at: [0, 0] } } });
  (direct as any).tables.classifier.at = [size, size + 96 * DIM];
  const checkpoint = random(size + 96 * DIM + (96 * DIM / GROUP) * 4 + 64);
  const a = await openDevice({ ...direct, tokens: true });
  const layersUp = await uploadLayers(a), tablesUp = tablesOn(a, (direct as any).tables);
  assert.equal(tablesUp, 96 * DIM + (96 * DIM / GROUP) * 4);
  assert.equal(layersUp + tablesUp, a.weights.routes.reduce((sum: number, [start, stop]: [number, number]) => sum + stop - start, 0), "every byte put up has a route");
  assert.ok(a.weights.routes.every(([start]: [number], i: number, routes: [number][]) => !i || routes[i - 1][0] <= start), "the routes in the checkpoint's order");
  assert.ok(a.weights.routes.every(([, , target]: [number, number, any]) => target.usage & COPY_SRC), "COPY_SRC: the first layer and the tables' rows are read back for the check");
  assert.equal(alone.calls.filter(([what]: any[]) => what === "write").length, 0, "nothing is written before a byte comes");
  assert.equal(unwritten(a), false);
  // stretches of any size: one that ends in the middle of a word leaves its bytes waiting
  const [first] = a.weights.routes;
  routed(a, first[0], checkpoint.subarray(first[0], first[0] + 6));
  assert.equal(unwritten(a), true, "two bytes of a word wait for the other two");
  assert.ok(same(first[2].data.subarray(0, 4), checkpoint.subarray(first[0], first[0] + 4)), "the whole word of the stretch is written");
  assert.ok(first[2].data.subarray(4, 8).every((byte: number) => byte === 0), "the half word is not");
  routed(a, first[0] + 6, checkpoint.subarray(first[0] + 6, first[0] + 9));
  assert.ok(same(first[2].data.subarray(4, 8), checkpoint.subarray(first[0] + 4, first[0] + 8)), "and is once its other bytes came");
  const steps = [1, 2, 3, 5, 7, 250, 1001, 4, 6, 4099];
  for (let offset = first[0] + 9, k = 0; offset < checkpoint.length; k++) {
    const length = Math.min(steps[k % steps.length], checkpoint.length - offset);
    routed(a, offset, checkpoint.subarray(offset, offset + length));
    offset += length;
  }
  routed(a, 0, checkpoint.subarray(0, first[0]));  // (what comes before the first route, last: nothing of it has a route)
  assert.equal(unwritten(a), false, "every word is whole once the checkpoint has come");
  for (const [start, stop, target, at] of a.weights.routes) {
    assert.ok(same(target.data.subarray(at, at + stop - start), checkpoint.subarray(start, stop)), `the stretch at ${start} of the checkpoint is on the GPU as it came`);
  }
  // (the same stretch twice writes the same bytes; a stretch outside every route writes nothing)
  const before = alone.calls.length;
  routed(a, checkpoint.length - 64, checkpoint.subarray(checkpoint.length - 64));
  assert.equal(alone.calls.length, before, "bytes of the checkpoint that no buffer holds are written nowhere");
}
console.log("gpu-worker-parts-check: a model on the GPU alone: routed() writes a checkpoint that comes in stretches of any size as whole words, and unwritten() says a word that waits");

// ---- weights.js, ternary (T533): the checkpoint holds a group's scale as a float16, the GPU as a float32 (the shaders
// read float32s: their text and the device's key are what they were). Widened as they go up from the shared memory,
// and as a model on the GPU alone's checkpoint comes, in stretches of any size: a half that a stretch cuts waits
// for its other byte, as a word does
{
  // (a half's value written here, not got from the code under test; NaN and infinity are in the random bytes, too)
  const widenedHalf = (h: number) => {
    const sign = h & 0x8000 ? -1 : 1, exponent = (h >> 10) & 31, fraction = h & 1023;
    return exponent === 0 ? sign * fraction * 2 ** -24 : exponent === 31 ? (fraction ? NaN : sign * Infinity) : sign * (1 + fraction / 1024) * 2 ** (exponent - 15);
  };
  const TERNARY = { wq: [Q_DIM, 256], wk: [KV_DIM, 256], wv: [KV_DIM, 256], wo: [DIM, 256], w1: [HIDDEN, 256], w3: [HIDDEN, 256], w2: [DIM, 256] };
  const ternary = (made: any) => ({ ...made, matrices: Object.fromEntries((Object.entries(made.matrices) as [string, any][]).map(([name, matrix]) => [name, { ...matrix, packing: "ternary" }])) });
  const floatsOf = (buffer: any, at: number, count: number) => new Float32Array(buffer.data.buffer, buffer.data.byteOffset + at, count);
  // from the shared memory (the CPU's side beside the GPU's, and a prompt on the GPU): the scales of a piece, widened
  {
    standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
    const { plan: made, bytes: size } = planned({}, TERNARY);
    const shared = { buffer: new SharedArrayBuffer(size) };
    new Uint8Array(shared.buffer).set(random(size));
    const model = await openDevice(ternary(made));
    handed(shared, model.plan);
    await uploadLayers(model);
    for (const [name, [rows, n]] of Object.entries(TERNARY)) {
      for (let l = 0; l < LAYERS; l++) {
        const [values, scales] = model.weights.matrices[name].pieces[0].layers[l], [valuesAt, scalesAt] = model.plan.matrices[name].layers[l];
        const groups = rows * n / 128, halves = new Uint16Array(shared.buffer, scalesAt, groups);
        assert.ok(same(values.data.subarray(0, rows * n / 4), new Uint8Array(shared.buffer, valuesAt, rows * n / 4)), `${name} of layer ${l}: its codes as the memory holds them`);
        assert.equal(scales.size ?? scales.data.length, groups * 4, `${name}: a float32 for each of the ${groups} halves`);
        assert.ok(floatsOf(scales, 0, groups).every((value, g) => Object.is(value, Math.fround(widenedHalf(halves[g])))), `${name} of layer ${l}: its scales, each half widened to a float32`);
      }
    }
  }
  // a model on the GPU alone: the checkpoint's stretches of any size (the steps are odd and even, so that a stretch
  // cuts a half in the middle and begins in one)
  {
    const alone = standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
    const { plan: made, bytes: size } = planned({ tables: { classifier: { rows: 96, n: 256, packing: "ternary", at: [0, 0] } } }, TERNARY);
    const direct = ternary(made);
    direct.tables.classifier.at = [size, size + 96 * 64];
    const checkpoint = random(size + 96 * 64 + 96 * 2 * 2 + 64);
    const a = await openDevice({ ...direct, tokens: true });
    const layersUp = await uploadLayers(a), tablesUp = tablesOn(a, direct.tables);
    const halved = a.weights.routes.filter(([, , , , way]: [number, number, any, number, string]) => way === "halves");
    assert.equal(halved.length, Object.keys(TERNARY).length * LAYERS + 1, "a route of halves for each ternary matrix of each layer, and the table's");
    assert.equal(tablesUp, 96 * 64 + 96 * 2 * 4, "the table: its codes, and its scales as the GPU holds them (float32)");
    assert.equal(layersUp + tablesUp, a.weights.routes.reduce((sum: number, [start, stop, , , way]: [number, number, any, number, string]) => sum + (stop - start) * (way === "halves" ? 2 : 1), 0), "every byte put up has a route, a half's twice");
    const steps = [1, 2, 3, 5, 7, 250, 1001, 4, 6, 4099, 1, 1];
    // (T299: and a byte at a time where the first byte of the first route of codes and of the first of halves comes
    // twice, before the rest of its word or half: counted, its word or half was written a byte short)
    const plainAt = a.weights.routes.find(([, , , , way]: [number, number, any, number, string]) => way !== "halves")[0], halfAt = a.weights.routes.find(([, , , , way]: [number, number, any, number, string]) => way === "halves")[0];
    for (const [step, twice] of [[steps, []], [[1], []], [[2], []], [[3], []], [[1], [plainAt, halfAt]]]) {
      for (const [, , target] of a.weights.routes) target.data.fill(0);
      a.weights.partial.clear();
      for (let offset = 0, k = 0; offset < checkpoint.length; k++) {
        const length = Math.min(step[k % step.length], checkpoint.length - offset);
        routed(a, offset, checkpoint.subarray(offset, offset + length));
        if (twice.includes(offset)) routed(a, offset, checkpoint.subarray(offset, offset + length));
        offset += length;
      }
      assert.equal(unwritten(a), false, `every half is whole once the checkpoint has come (stretches of ${step.slice(0, 3)}...)`);
      for (const [start, stop, target, at, way] of a.weights.routes) {
        if (way !== "halves") {
          assert.ok(same(target.data.subarray(at, at + stop - start), checkpoint.subarray(start, stop)), `the codes at ${start} are on the GPU as they came`);
          continue;
        }
        const count = (stop - start) / 2, got = floatsOf(target, at, count);
        for (let j = 0; j < count; j++) {
          const want = Math.fround(widenedHalf(checkpoint[start + 2 * j] | (checkpoint[start + 2 * j + 1] << 8)));
          assert.ok(Object.is(got[j], want), `the scale ${j} of the stretch at ${start} (stretches of ${step.slice(0, 3)}...): ${got[j]} for ${want}`);
        }
      }
    }
    // (T299: a byte that comes again after its word was written is written nowhere: it waits as a word of one byte, which
    // the start reads as the checkpoint not all come, rather than a word written a byte short)
    {
      const [again, , target, at] = a.weights.routes.find(([, , , , way]: [number, number, any, number, string]) => way !== "halves"), word = at - (at % 4);
      const before = target.data.slice(word, word + 4);
      routed(a, again, checkpoint.subarray(again, again + 1));
      assert.ok(same(target.data.subarray(word, word + 4), before) && unwritten(a), "a byte again after its word was written: nothing written, and the checkpoint is not all there");
      a.weights.partial.clear();
    }
    // a half that waits is told, and a stretch that begins in the middle of a half is held to its low byte
    for (const [, , target] of a.weights.routes) target.data.fill(0);
    const [start] = halved[0];
    routed(a, start + 1, checkpoint.subarray(start + 1, start + 2));
    assert.equal(unwritten(a), true, "the high byte of a half waits for the low one");
    routed(a, start, checkpoint.subarray(start, start + 1));
    assert.equal(unwritten(a), false, "and is widened and written once it came");
    assert.ok(Object.is(floatsOf(halved[0][2], halved[0][3], 1)[0], Math.fround(widenedHalf(checkpoint[start] | (checkpoint[start + 1] << 8)))), "the half's float32");
    assert.ok(alone.calls.some(([what]: any[]) => what === "write"));
  }
}
console.log("gpu-worker-parts-check: a ternary model's float16 scales go up as float32s, from the shared memory and as the checkpoint of a model on the GPU alone comes in stretches of any size");

// ---- weights.js, binary (T634.3): a binary checkpoint (one bit a weight, llm.pack_binary: weight 64 h + 4 c + p of
// a group of 128 at bit 4 h + p of its byte c, set for +1) goes up as ternary's codes (PQ2_0's order, the weight + 1: 0 or
// 2), which ternary's shaders multiply: twice its bytes on the GPU, from the shared memory and as a model on the GPU
// alone's checkpoint comes in stretches of any size (a group a stretch cuts goes a byte at a time, each byte of the codes
// one byte's of the checkpoint). The codes written out here weight by weight, apart from packings.ts's spread()
{
  const codesOf = (bits: Uint8Array) => {
    const out = new Uint8Array(bits.length * 2);
    for (let i = 0; i < bits.length * 8; i++) {
      const g = i >> 7, r = i & 127, bit = (bits[g * 16 + ((r >> 2) & 15)] >> ((((r >> 6) & 1) << 2) | (r & 3))) & 1;
      out[g * 32 + (r >> 2)] |= (2 * bit) << (2 * (r & 3));
    }
    return out;
  };
  // (T634.3's review: and a Qwen3.5's linear-attention layer's matrices, the 1-bit Bonsai 27B's form: layer 0 attends, layer
  // 1 is linear, each matrix of the layers of its kind, of and places)
  const BINARY = { wq: [Q_DIM, 256], wk: [KV_DIM, 256], wv: [KV_DIM, 256], wo: [DIM, 256], w1: [HIDDEN, 256], w3: [HIDDEN, 256], w2: [DIM, 256],
    wqkv: [3 * Q_DIM, 256], wz: [2 * Q_DIM, 256], wout: [DIM, 384] };
  const LINEAR = ["wqkv", "wz", "wout"], ATTENDING = ["wq", "wk", "wv", "wo"];
  const binary = (made: any) => ({ ...made, kinds: ["attention", "linear"], places: [0, 0],
    matrices: Object.fromEntries(Object.entries(made.matrices).map(([name, matrix]) => {
      const of = LINEAR.includes(name) ? "linear" : ATTENDING.includes(name) ? "attention" : null;
      return [name, { ...(matrix as any), packing: "binary", ...(of ? { of, layers: (matrix as any).layers.slice(0, 1) } : {}) }];
    })) });
  const placesOf = (name: string) => (LINEAR.includes(name) || ATTENDING.includes(name) ? 1 : LAYERS);
  {
    standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
    const { plan: made, bytes: size } = planned({}, BINARY);
    const shared = { buffer: new SharedArrayBuffer(size) };
    new Uint8Array(shared.buffer).set(random(size));
    const model = await openDevice(binary(made));
    assert.equal(model.own, "ternary", "a binary model is multiplied by ternary's shaders, with their device's key");
    assert.deepEqual(model.features, { half: false, shuffles: false, subgroups: false, packed: true }, "T642.3: WGSL's packed dot, said once in the record (the device has no subgroups)");
    handed(shared, model.plan);
    await uploadLayers(model);
    for (const [name, [rows, n]] of Object.entries(BINARY)) {
      assert.equal(model.weights.matrices[name].pieces[0].layers.length, placesOf(name), `${name}: a layer of its kind's each`);
      for (let l = 0; l < placesOf(name); l++) {
        const [values] = model.weights.matrices[name].pieces[0].layers[l], [valuesAt] = model.plan.matrices[name].layers[l];
        assert.equal(values.size ?? values.data.length, rows * n / 4, `${name}: ternary's codes, a quarter of a byte a weight`);
        assert.ok(same(values.data.subarray(0, rows * n / 4), codesOf(new Uint8Array(shared.buffer, valuesAt, rows * n / 8))), `${name} of layer ${l}: its bits as ternary's codes`);
      }
    }
  }
  {
    standIn({ language: ["packed_4x8_integer_dot_product"] } as any);
    const { plan: made, bytes: size } = planned({ tables: { classifier: { rows: 96, n: 256, packing: "binary", at: [0, 0] } } }, BINARY);
    const direct = binary(made);
    direct.tables.classifier.at = [size, size + 96 * 32];
    const checkpoint = random(size + 96 * 32 + 96 * 2 * 2 + 64);
    const a = await openDevice({ ...direct, tokens: true });
    const layersUp = await uploadLayers(a), tablesUp = tablesOn(a, direct.tables);
    const bits = a.weights.routes.filter(([, , , , kind]: [number, number, any, number, string]) => kind === "spread");
    assert.equal(bits.length, Object.keys(BINARY).reduce((sum, name) => sum + placesOf(name), 0) + 1, "a route of bits for each binary matrix of each layer of its kind, and the table's");
    assert.equal(tablesUp, 96 * 64 + 96 * 2 * 4, "the table: its codes, twice its bits, and its scales as the GPU holds them (float32)");
    assert.equal(layersUp + tablesUp, a.weights.routes.reduce((sum: number, [start, stop, , , kind]: [number, number, any, number, string]) => sum + (stop - start) * (kind === "copy" ? 1 : 2), 0), "every byte put up has a route, a bit's byte and a half's twice");
    for (const step of [[1, 2, 3, 5, 7, 250, 1001, 4, 6, 4099, 1, 1], [1], [15], [17], [16]]) {
      for (const [, , target] of a.weights.routes) target.data.fill(0);
      a.weights.partial.clear();
      for (let offset = 0, k = 0; offset < checkpoint.length; k++) {
        const length = Math.min(step[k % step.length], checkpoint.length - offset);
        routed(a, offset, checkpoint.subarray(offset, offset + length));
        offset += length;
      }
      assert.equal(unwritten(a), false, `every word is whole once the checkpoint has come (stretches of ${step.slice(0, 3)}...)`);
      for (const [start, stop, target, at] of bits) {
        assert.ok(same(target.data.subarray(at, at + 2 * (stop - start)), codesOf(checkpoint.subarray(start, stop))), `the bits at ${start} are on the GPU as ternary's codes (stretches of ${step.slice(0, 3)}...)`);
      }
    }
  }
}
console.log("gpu-worker-parts-check: a binary model's bits go up as ternary's codes, from the shared memory and as the checkpoint of a model on the GPU alone comes in stretches of any size");



  return { gpu, plan, memoryBytes, memory, m, opened, up };
}
