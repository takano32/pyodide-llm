// T760: second half of checks split from tests/kernels/kernel-registry-check.ts
// node tests/kernels/kernel-registry-check.ts
// T375.4: the two tables of src/runtime/jobs.ts by themselves, with stand-ins for the kernels (they write down what
// they are called with and compute nothing): no wasm, no model, no thread. About a second.
//
//   WORK    the kinds of jobs. Each kind's one call, its tile and its blocks against a second copy of what the kind is
//           (KINDS below: which module, which kernel, which of a job's arguments in which place; the blocks as
//           blockRows() cut them before the table); a kind of the relaxed module on a thread without one; that every
//           kernel a line calls is one of ADDRESSES, and takes its addresses as BigInt on a 64-bit memory; that warmUp()
//           calls every kernel of every line, on the scratch and nowhere else.
//   PACKED  how a matrix's weights are packed. Each packing's bytes of a row and every weight as the int8 it is against
//           Python's registry of the dtypes (engine/dtypes.py: what it packs, read back here); the kinds of its jobs;
//           its corrections' kernel; what makes the activations ready, with relaxed SIMD and without; and that its
//           names are the quantized kinds Python's plan says (contracts/plan.ts's Stored).
//
// And the engine on them (createForward() with kernels that write down their calls, Python's plans of a small model
// in each packing): what it asks is what the model's packing says.
//
// What it does not see: what the kernels compute (smoke, forward-check, kernels-in-browser).
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";
import { leave } from "../lib/leave.ts";
import { PACKED as _PACKED, KINDS } from "./kernel-registry-shared.ts";
const PACKED = _PACKED as Record<string, any>;

export async function runMore() {
{
  const { plans } = await import("../lib/plans.ts");
  const { createForward, keysInHalf } = await import(runtimeUrl("forward.js"));
  const { plansOf, planOf, FORM, empty } = plans(new URL("../..", import.meta.url));
  const header = [256, 512, 3, 8, 4, 2000, 300], form = { ...FORM, qk_norm: true, head_dim: 64 }, LAYERS = header[2], BLOCK = 5;
  // (a second copy again: [relaxed, plain] each. T314: first, the kernel of the first position's rows where it is
  // another (the packing's job of the activations as they are: int8's), which makes none of them ready)
  type AskedEntry = { sums: Array<string | null>; one: string[]; block: string[]; first?: string[]; bias: Array<number | null>; interleaved: boolean };
  const ASKED: Record<string, AskedEntry> = {
    int8: { sums: ["int8_sums", null], one: ["mul_mat_vec_q8", "mul_mat_vec_q8"], block: ["mul_mat_q8", "mul_mat_vec_q8"], first: ["mul_mat_vec_q8_f32", "mul_mat_vec_q8_f32"], bias: [64, 0], interleaved: false },
    int6: { sums: ["six_sums", null], one: ["mul_mat_vec_q6", "mul_mat_vec_q6"], block: ["mul_mat_vec_q6", "mul_mat_vec_q6"], bias: [64, 0], interleaved: false },
    ternary: { sums: [null, null], one: ["mul_mat_vec_t2", "mul_mat_vec_t2"], block: ["mul_mat_t2", "mul_mat_vec_t2"], bias: [0, 0], interleaved: true },
    binary: { sums: [null, null], one: ["mul_mat_vec_b1", "mul_mat_vec_b1"], block: ["mul_mat_b1", "mul_mat_vec_b1"], bias: [0, 0], interleaved: true },
    float32: { sums: [null, null], one: ["mul_mat_vec_f32", "mul_mat_vec_f32"], block: ["mul_mat_vec_f32", "mul_mat_vec_f32"], bias: [null, null], interleaved: false },
  };
  const named = (said: Array<[string, any[]]>, start: string) => [...new Set(said.map(([name]) => name).filter((name) => name.startsWith(start) || name.endsWith(start)))];
  let engines = 0;
  for (const p of plansOf(Object.keys(ASKED).map((dtype) => ({ header, form, dtype })))) {
    const asked = ASKED[p.dtype];
    [true, false].forEach((relaxed, i) => {
      const what = `${p.dtype}${relaxed ? ", relaxed" : ""}`, said: Array<[string, any[]]> = [];
      const kernels = () => new Proxy({}, { get: (_, name) => (...args: any[]) => { said.push([String(name), args]); return 0; } });
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed, halfKV: true, outliers: 8, gpu: false, shared: false };
      const memory = new WebAssembly.Memory({ initial: Math.ceil((64 + p.size) / 65536) + 1 });
      const engine = createForward({ memory, base: 64, size: p.size, kernels: { plain: empty, relaxed: relaxed ? empty : null, wide: false },
        plan: planOf(p, { relaxed, kvStart: 16, outliers: 8 }), halfKeys: keysInHalf(p.header, p.size, options), wrap: kernels });
      const made = said.splice(0);
      assert.deepEqual(named(made, "_sums"), asked.sums[i] ? [asked.sums[i]] : [], `${what}: the corrections, as the engine is made`);
      engine.forward(7, 0, true);
      const opening = said.splice(0);
      engine.forward(8, 1, true);
      const one = said.splice(0);
      engine.forwardMany(Array.from({ length: BLOCK }, (_, t) => 3 + t), 2);
      const block = said.splice(0);
      // (T314: a block from the first position: that position alone, then the rest a block from position 1, where the
      // first position has a kernel of its own)
      engine.forwardMany(Array.from({ length: BLOCK }, (_, t) => 3 + t), 0);
      const fromFirst = said.splice(0);
      engine.release();
      assert.deepEqual(named(opening, "mul_mat_"), [(asked.first ?? asked.one)[i]], `${what}: the kernel of the first position's rows`);
      assert.deepEqual(named(one, "mul_mat_"), [asked.one[i]], `${what}: the kernel of a token's rows`);
      assert.deepEqual(named(block, "mul_mat_"), [asked.block[i]], `${what}: the kernel of a block's rows`);
      assert.deepEqual(named(fromFirst, "mul_mat_"), asked.first ? [asked.first[i], asked.block[i]] : [asked.block[i]], `${what}: the kernels of a block from the first position`);
      assert.match(engine.backend, new RegExp(p.dtype === "float32" ? "^SIMD kernels, float32" : `^SIMD kernels, ${p.dtype}${relaxed ? ", relaxed SIMD" : ""}( |$)`), `${what}: what the status says`);
      // the corrections a relaxed kernel is handed are the ones the packing's kernel made for that matrix, a layer's
      // after the layer's before
      if (asked.sums[i]) {
        const sums = made.filter(([name]) => name === asked.sums[i]).map(([, [at, , groups]]) => ({ at, end: at + groups * 4, layers: new Set<number>() }));
        for (const [name, args] of one) {
          if (name !== asked.one[i]) continue;
          const of = sums.find(({ at, end }) => args[5] >= at && args[5] < end);
          assert.ok(of, `${what}: a matrix's corrections are among the ones made`);
          assert.equal((args[5] - of!.at) % 4, 0);
          of!.layers.add(args[5]);
        }
        assert.deepEqual([...new Set(sums.map(({ layers }) => layers.size))].sort(), [1, LAYERS], `${what}: every layer of a matrix has corrections of its own (and the classifier its one)`);
      }
      // the activations made ready: four inputs a layer (and the classifier's for a token's logits), every token of a
      // block, each a frame after the one before, before the input's matrices
      const ready = (said: Array<[string, any[]]>) => said.filter(([name]) => name === "quantize_x");
      if (asked.bias[i] === null) {
        assert.deepEqual([ready(opening), ready(one), ready(block), ready(fromFirst), named(one, "interleave"), named(block, "interleave")], [[], [], [], [], [], []], `${what}: float32 weights read the input as it is`);
      } else {
        // (T314: the first position's input as it is, where the packing has a kernel for that, none of it made ready)
        assert.equal(ready(opening).length, asked.first ? 0 : 4 * LAYERS + 1, `${what}: the first position's inputs made ready`);
        assert.equal(ready(fromFirst).length, (asked.first ? BLOCK - 1 : BLOCK) * 4 * LAYERS, `${what}: a block's inputs from the first position made ready`);
        assert.equal(ready(one).length, 4 * LAYERS + 1, `${what}: a token's inputs made ready`);
        assert.equal(ready(block).length, BLOCK * 4 * LAYERS, `${what}: a block's inputs made ready, every token's`);
        for (const [, args] of [...ready(one), ...ready(block)]) assert.equal(args[4], asked.bias[i], `${what}: the bias of the activations`);
        for (const said of [one, block]) {
          assert.equal(said.filter(([name]) => name === "interleave").length, asked.interleaved ? ready(said).length : 0, `${what}: the activations interleaved`);
          if (asked.interleaved) said.forEach(([name, args], at) => { if (name === "quantize_x") assert.deepEqual(said[at + 1], ["interleave", [args[0], args[1], args[3]]], `${what}: interleaved where they were quantized`); });
        }
        const first = block.findIndex(([name]) => name === "quantize_x"), tokens = block.slice(first).filter(([name]) => name === "quantize_x").slice(0, BLOCK).map(([, args]) => args);
        const frame = tokens[1][0] - tokens[0][0];
        assert.ok(frame > 0);
        tokens.forEach((args, t) => assert.deepEqual([args[0], args[1], args[2], args[3]], [tokens[0][0] + t * frame, tokens[0][1] + t * frame, tokens[0][2] + t * frame, tokens[0][3]], `${what}: token ${t} of a block made ready in its own frame`));
        // (and what the packing keeps of a group of activations in xs fits before the next token's frame begins)
        const [, [, x0]] = block.find(([name]) => name === "rms_norm")!;
        for (const [, [xq, xs, , n]] of ready(block)) {
          const t = (xq - tokens[0][0]) / frame;
          assert.ok(Number.isInteger(t) && t >= 0 && t < BLOCK, `${what}: a token's activations are in a frame`);
          assert.ok(xs + Math.ceil(n / 32) * PACKED[p.dtype].xs <= x0 + (t + 1) * frame, `${what}: the activations' scales of ${n} values fit token ${t}'s frame`);
        }
        // (and all of them before the first of the input's matrices is multiplied)
        const multiplied = block.findIndex(([name]) => name.startsWith("mul_mat_"));
        assert.ok(block.slice(0, multiplied).filter(([name]) => name === "quantize_x").length === BLOCK, `${what}: a block's tokens are ready before its rows are multiplied`);
      }
      engines += 1;
    });
  }
  // What JavaScript reads of a packed tensor one weight at a time, on a checkpoint of made-up bytes (the kernels do
  // nothing, so what the engine wrote is still where it wrote it): a token's embedding row and the outlier channels'
  // columns of the classifier in an engine that multiplies packed weights, and a matrix widened to float32 in one
  // that does not (?without=int8). Each is the weight as its packing reads it, times the scale of its group.
  let read = 0;
  // (the packings a file's dtype may be: llama.cpp's blocks are a row's alone, tests/kernels/blocks-forward-check.ts)
  for (const p of plansOf(Object.keys(PACKED).filter((name) => PACKED[name].tabled === undefined).map((dtype) => ({ header, form, dtype })))) {
    const packing = PACKED[p.dtype];
    for (const packed of [true, false]) {
      const what = `${p.dtype}, ${packed ? "multiplied packed" : "widened"}`, said: Array<[string, any[]]> = [], base = 64;
      const kernels = () => new Proxy({}, { get: (_, name) => (...args: any[]) => { said.push([String(name), args]); return 0; } });
      const memory = new WebAssembly.Memory({ initial: Math.ceil((base + p.size) / 65536) + 1 });
      const plan: any = { ...planOf(p, { relaxed: true, kvStart: 16, outliers: 8 }), int8: packed };
      // the checkpoint: every byte made up, then a scale for every group that says which group it is
      const U = new Uint8Array(memory.buffer), view = new DataView(memory.buffer);
      for (let i = 0; i < p.size; i++) U[base + i] = (i * 2654435761) >>> 24;
      const scaleOf = (g: number) => Math.fround((g % 61 + 1) / 64);
      for (const t of Object.values(plan.tensors) as any[]) {
        if (!Object.hasOwn(PACKED, t.kind)) continue;
        const groups = t.shape.reduce((a: number, b: number) => a * b, 1) / t.group;
        // (T533: a float16 where the packing keeps its scales so, ternary; every one of scaleOf()'s is a float16's too)
        for (let g = 0; g < groups; g++) {
          if (PACKED[t.kind].scale === 2) view.setFloat16(base + t.scales + g * 2, scaleOf(g), true);
          else view.setFloat32(base + t.scales + g * 4, scaleOf(g), true);
        }
      }
      const options = { ...p.form, dtype: p.dtype, int8: true, relaxed: true, halfKV: true, outliers: 8, gpu: false, shared: false };
      const engine = createForward({ memory, base, size: p.size, kernels: { plain: empty, relaxed: empty, wide: false }, plan, halfKeys: keysInHalf(p.header, p.size, options), wrap: kernels });
      const token = 7, dim = header[0], vocab = Math.abs(header[5]);
      engine.forward(token, 0, true);
      engine.release();
      const F = new Float32Array(memory.buffer), bytes = new Uint8Array(memory.buffer);
      const weight = (t: any, i: number) => Math.fround(packing.value(bytes, base + t.offset, i) * scaleOf((i / t.group) | 0));
      // the embedding's row: what the first norm reads
      const table = plan.tensors.token_embedding_table, [, [, x]] = said.find(([name]) => name === "rms_norm")!;
      assert.equal(table.kind, p.dtype);
      const row = Array.from({ length: dim }, (_, i) => F[x / 4 + i]);
      assert.deepEqual(row, Array.from({ length: dim }, (_, i) => weight(table, token * dim + i)), `${what}: the embedding's row of a token`);
      assert.ok(new Set(row).size > 3, `${what}: a row of several values`);
      if (packed) {
        // the outlier channels' columns of the classifier (shared with the embedding here), a column a channel
        const [, [, columns, , count]] = said.find(([name]) => name === "add_columns")!;
        assert.equal(count, plan.outliers.length);
        plan.outliers.forEach((c: number, i: number) => {
          assert.deepEqual(Array.from({ length: vocab }, (_, v) => F[columns / 4 + i * vocab + v]), Array.from({ length: vocab }, (_, v) => weight(table, v * dim + c)), `${what}: the column of outlier channel ${c}`);
        });
        // (T314: the first position's kernel, which takes the input as it is where the packing has one)
        const kIdx = packing.jobs.unrounded ?? packing.jobs.relaxed;
        assert.deepEqual(named(said, "mul_mat_"), [KINDS[kIdx][3].kernel ?? KINDS[kIdx][0]]);
      } else {
        // every matrix is float32 now: the first product's is the first layer's wq, widened where the engine put it
        assert.deepEqual(named(said, "mul_mat_"), ["mul_mat_vec_f32"], `${what}: float32 products`);
        const wq = plan.tensors.wq, [rows, n] = wq.shape.slice(-2), [, [, , w, width]] = said.find(([name]) => name === "mul_mat_vec_f32")!;
        assert.equal(width, n);
        assert.deepEqual(Array.from({ length: rows * n }, (_, i) => F[w / 4 + i]), Array.from({ length: rows * n }, (_, i) => weight(wq, i)), `${what}: a matrix widened to float32`);
      }
      read += 1;
    }
  }
  console.log(`ok: ${read} engines on made-up bytes: an embedding's row, the outlier channels' columns and a matrix widened to float32 are each weight as its packing reads it, times its group's scale`);
  console.log(`ok: ${engines} engines (int8, int6, ternary, binary and float32, with relaxed SIMD and without) ask of their kernels what the packing says: the corrections, the first position's kernel (T314), a token's and a block's, and every token of a block made ready in its frame`);
}
// ---- T686: the choice of the ternary products with the sums in int16 (forward/pairs.ts), on Python's plan of a small
// ternary model, the kernels the ones that write down their calls and, here, answer as an engine would: signed_dots
// the four lanes of x86's relaxed dot product (the second operand unsigned: 4 x 255 of 1 by 255) or of arm64's (signed:
// -4), and each product moving a made-up clock by its ms (the engine's clock). The int16 sums where they are faster by
// more than BETTER, on x86 alone; the tests' answer (trying) over the timing; no relaxed SIMD, none. What the timing
// took of the memory is given back: a token's calls are at the addresses of an engine that timed nothing.
{
  const { plans } = await import("../lib/plans.ts");
  const { createForward, keysInHalf } = await import(runtimeUrl("forward.js"));
  const { plansOf, planOf, FORM, empty } = plans(new URL("../..", import.meta.url));
  const header = [256, 512, 2, 8, 4, 2000, 300], form = { ...FORM, qk_norm: true, head_dim: 64 };
  const [p] = plansOf([{ header, form, dtype: "ternary" }]);
  const run = ({ dots, ms = { mul_mat_vec_t2: 2, mul_mat_vec_t2_i16: 1 }, relaxed = true, trying }: { dots?: number; ms?: Record<string, number | ((args: any[]) => number)>; relaxed?: boolean; trying?: Record<string, any> }) => {
    const said: Array<[string, any[]]> = [];
    let now = 0, memory: WebAssembly.Memory;
    const kernels = () => new Proxy({}, { get: (_, name) => (...args: any[]) => {
      said.push([String(name), args]);
      if (name === "signed_dots" && dots !== undefined) new Int32Array(memory.buffer).fill(dots, args[0] / 4, args[0] / 4 + 4);
      const cost = typeof name === "string" ? ms[name] : undefined;
      now += typeof cost === "function" ? cost(args) : cost ?? 0;
      return 0;
    } });
    const options = { ...p.form, dtype: p.dtype, int8: true, relaxed, halfKV: true, outliers: 8, gpu: false, shared: false };
    memory = new WebAssembly.Memory({ initial: Math.ceil((64 + p.size) / 65536) + 1 });
    const engine = createForward({ memory, base: 64, size: p.size, kernels: { plain: empty, relaxed: relaxed ? empty : null, wide: false },
      plan: planOf(p, { relaxed, kvStart: 16, outliers: 8 }), halfKeys: keysInHalf(p.header, p.size, options), wrap: kernels, clock: () => now, trying });
    const made = said.splice(0);
    engine.forward(8, 1, true);
    const one = said.splice(0);
    engine.forwardMany([3, 4, 5, 6, 7], 2);
    const block = said.splice(0);
    engine.release();
    // (the timed calls: the warm-up's of one row of 128 are not)
    const timed = made.filter(([name, args]) => name.startsWith("mul_mat_") && args[5] !== 128);
    return { pairs: engine.pairs, timed, one, block, products: (said: Array<[string, any[]]>) => [...new Set(said.map(([name]) => name).filter((name) => name.startsWith("mul_mat_")))] };
  };
  const X86 = 4 * 255, ARM = -4;
  const faster = run({ dots: X86 });
  assert.equal(faster.pairs, true, "x86, the int16 sums twice as fast: taken");
  assert.deepEqual([faster.products(faster.one), faster.products(faster.block)], [["mul_mat_vec_t2_i16"], ["mul_mat_t2_i16"]], "x86, taken: a token's and a block's products");
  // the timing: the same matrix and rows by either kernel, in turn, the order turned every round
  assert.ok(faster.timed.length >= 8, "timed several rounds");
  assert.deepEqual(faster.timed.map(([, args]) => args.slice(1).join()).filter((args, i, all) => all.indexOf(args) === i).length, 1, "the two kernels timed on the same matrix and activations");
  const order = faster.timed.map(([name]) => name).slice(-4);
  assert.ok(order.join() === "mul_mat_vec_t2,mul_mat_vec_t2_i16,mul_mat_vec_t2_i16,mul_mat_vec_t2" || order.join() === "mul_mat_vec_t2_i16,mul_mat_vec_t2,mul_mat_vec_t2,mul_mat_vec_t2_i16", `the order turned every round: ${order}`);
  const told = run({ dots: X86, trying: { pairs: true } });
  assert.deepEqual([told.pairs, told.timed.length], [true, 0], "the tests' answer: taken, nothing timed");
  assert.deepEqual(faster.one.filter(([name]) => name.startsWith("mul_mat_")), told.one.filter(([name]) => name.startsWith("mul_mat_")), "the timing gave back what it took of the memory: a token's products at the addresses of an engine that timed nothing");
  // the kernels cold at first: mul_mat_vec_t2_i16 slow for its first calls (its code not yet optimized), then twice as fast
  let cold = 0;
  const warming = run({ dots: X86, ms: { mul_mat_vec_t2: 2, mul_mat_vec_t2_i16: ([, , , , , n]: any[]) => (n === 128 ? 0 : cold++ < 7 ? 5 : 1) } });
  assert.equal(warming.pairs, true, "x86, the int16 sums slow in their first rounds and twice as fast after: taken");
  const slower = run({ dots: X86, ms: { mul_mat_vec_t2: 1, mul_mat_vec_t2_i16: 2 } });
  assert.deepEqual([slower.pairs, slower.products(slower.one), slower.products(slower.block)], [false, ["mul_mat_vec_t2"], ["mul_mat_t2"]], "x86, the int16 sums slower: not taken");
  const near = run({ dots: X86, ms: { mul_mat_vec_t2: 1, mul_mat_vec_t2_i16: 0.96 } });
  assert.equal(near.pairs, false, "x86, the int16 sums faster by less than the margin: not taken");
  const arm = run({ dots: ARM });
  assert.deepEqual([arm.pairs, arm.timed.length, arm.products(arm.one)], [false, 0, ["mul_mat_vec_t2"]], "arm64 (signed by signed), the int16 sums faster all the same: not taken, nothing timed");
  const neither = run({});
  assert.deepEqual([neither.pairs, neither.timed.length], [false, 0], "a dot product that answers neither x86's nor arm64's: not taken, nothing timed");
  const plain = run({ dots: X86, relaxed: false });
  assert.deepEqual([plain.pairs, plain.products(plain.one)], [false, ["mul_mat_vec_t2"]], "no relaxed SIMD: not taken");
  const toldNot = run({ dots: X86, trying: { pairs: false } });
  assert.deepEqual([toldNot.pairs, toldNot.timed.length], [false, 0], "the tests' answer not to: not taken, nothing timed");
  console.log("ok: T686's choice: the ternary products with the sums in int16 on x86 where they time faster by more than the margin, not on arm64, not without relaxed SIMD; the tests' answer over the timing; the memory as without it");
}
await leave(0);

}
