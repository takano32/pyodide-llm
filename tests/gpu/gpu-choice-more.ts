// T760: split from tests/gpu/gpu-choice-check.ts
// T148: how forward.js weighs a block of a prompt on the GPU against the CPU (promptTimes), in Node, without a GPU:
//   node tests/gpu/gpu-choice-check.ts
// Made-up times: the CPU's ms a token of its blocks, gpu.js's two blocks timed as it starts, the blocks the GPU then ran.
import assert from "node:assert/strict";
import fs from "node:fs";
const { aloneHolds, aloneVerdict, gpuOnlyPlan, gpuOnlyWeights, gpuHoles, layerWeightsOf, placer,
  USAGE_UNKNOWN } = await import(runtimeUrl("forward.js"));
const { cpuReadBytes, cpuOf } = await import(runtimeUrl("forward/alone.js"));
const { deviceKey, fusedDp4aMatVec, OUTLIERS_MOST, outliersOf, quantizedLikeCpu, ternaryValues, tiledOff, tokenAttentionData,
  tokenAttentionOff } = await import(runtimeUrl("shaders.js"));
import { usedAfter } from "../../src/bench.ts";
import { python as sources, runtimeUrl } from "../tree.ts";

export async function runMore() {
{
  // (T232, ternary: the matrices two bits a weight, a scale a group of 128)
  const tensor = (offset: number, shape: number[], int8: boolean, ternary = false) => ({ kind: !int8 ? "f32" : ternary ? "ternary" : "int8", offset, shape, group: !int8 ? 0 : ternary ? 128 : 32,
    scales: int8 ? offset + shape.reduce((a, b) => a * b, 1) / (ternary ? 4 : 1) : 0 });
  // a made-up Llama: 2 layers, dim 64, hidden 96, the tensors in file order
  let end = 28;
  const tensors: Record<string, any> = {};
  for (const [name, shape, int8] of ([["token_embedding_table", [100, 64], true], ["rms_att_weight", [2, 64], false], ["wq", [2, 64, 64], true],
    ["wk", [2, 32, 64], true], ["wv", [2, 32, 64], true], ["wo", [2, 64, 64], true], ["rms_ffn_weight", [2, 64], false], ["w1", [2, 96, 64], true],
    ["w2", [2, 64, 96], true], ["w3", [2, 96, 64], true], ["rms_final_weight", [64], false]] as Array<[string, number[], boolean]>)) {
    tensors[name] = tensor(end, shape, int8);
    const count = shape.reduce((a, b) => a * b, 1);
    end += int8 ? count + count / 8 : count * 4;
  }
  const size = end, holes = gpuHoles(tensors), place = placer(holes);
  // (T210: the embedding too, which is the classifier here: one stretch)
  assert.equal(holes.length, 8);
  assert.equal(gpuHoles({ ...tensors, wcls: tensors.token_embedding_table }).length, 8, "a shared classifier is one stretch");
  assert.equal(place(tensors.rms_att_weight.offset), 28, "the first norm goes where the embedding began");
  assert.equal(place(tensors.rms_ffn_weight.offset), 28 + 2 * 64 * 4, "the norm after wo goes after the first norm");
  const checkpoint = Uint8Array.from({ length: size }, (_, i) => (i * 7 + 3) & 255);
  const memory = new WebAssembly.Memory({ initial: 2, maximum: 4, shared: true }), base = 64;
  let flow: BigInt64Array<ArrayBuffer>;
  const posted = new Uint8Array(size), counts = new Uint8Array(size);
  const worker = {
    postMessage({ offset, bytes }: { offset: number; bytes: Uint8Array }) {
      posted.set(bytes, offset);
      for (let i = 0; i < bytes.length; i++) counts[offset + i]++;
      Atomics.add(flow, 0, BigInt(bytes.length));
    },
  };
  const weights = gpuOnlyWeights({ memory, base, size, tensors, worker });
  flow = new BigInt64Array(weights.flow);
  const steps = [1, 3, 4093, 17, 65536];
  for (let at = 0, k = 0; at < size; at += steps[k++ % steps.length]) weights.write(at, checkpoint.subarray(at, Math.min(size, at + steps[k % steps.length])));
  await weights.room();
  await weights.drained();
  const inHole = (i: number) => holes.some(([a, b]: [number, number]) => i >= a && i < b);
  const stored = new Uint8Array(memory.buffer, base, weights.stored);
  for (let i = 0; i < size; i++) {
    if (inHole(i)) assert.ok(counts[i] === 1 && posted[i] === checkpoint[i], `byte ${i} posted once`);
    else assert.ok(counts[i] === 0 && stored[place(i)] === checkpoint[i], `byte ${i} in memory at ${place(i)}`);
  }
  assert.equal(weights.stored, size - holes.reduce((sum: number, [a, b]: [number, number]) => sum + b - a, 0));
  // T334.3: a stretch apart from both (a Gemma 4's table of every layer's inputs, here the norms after wo, which stays
  // where the model is kept): no byte of it posted nor in the memory, and the memory packed without it as without the
  // GPU's
  {
    const apart = [tensors.rms_ffn_weight.offset, tensors.rms_ffn_weight.offset + 2 * 64 * 4];
    posted.fill(0);
    counts.fill(0);
    new Uint8Array(memory.buffer).fill(0);
    const without = gpuOnlyWeights({ memory, base, size, tensors, worker, apart });
    flow = new BigInt64Array(without.flow);
    for (let at = 0, k = 0; at < size; at += steps[k++ % steps.length]) without.write(at, checkpoint.subarray(at, Math.min(size, at + steps[k % steps.length])));
    await without.drained();
    const all = [...holes, apart].sort((a, b) => a[0] - b[0]), placed = placer(all), there = new Uint8Array(memory.buffer, base, without.stored);
    assert.equal(without.stored, weights.stored - (apart[1] - apart[0]));
    for (let i = 0; i < size; i++) {
      if (i >= apart[0] && i < apart[1]) assert.ok(counts[i] === 0, `byte ${i} of the stretch apart is not posted`);
      else if (inHole(i)) assert.ok(counts[i] === 1 && posted[i] === checkpoint[i], `byte ${i} posted once`);
      else assert.ok(counts[i] === 0 && there[placed(i)] === checkpoint[i], `byte ${i} in memory at ${placed(i)}`);
    }
    assert.equal(without.place(tensors.rms_final_weight.offset), placed(tensors.rms_final_weight.offset), "place() leaves the stretch apart out");
    assert.equal(new Uint8Array(memory.buffer, base + without.stored, apart[1] - apart[0]).every((byte: number) => byte === 0), true, "and nothing of it after the rest");
  }
  // what gpu.js opens with: each layer's values and scales where they start in the checkpoint
  const plan = gpuOnlyPlan([64, 96, 2, 4, 2, 100, 32], tensors);
  assert.deepEqual(plan.matrices.w2.layers[1], [tensors.w2.offset + 64 * 96, tensors.w2.scales + (64 * 96 / 32) * 4]);
  // T210: and the tables, where they start in the checkpoint (the embedding null where the classifier is it)
  const e = tensors.token_embedding_table;
  assert.deepEqual(plan.tables, { classifier: { rows: 100, n: 64, packing: "int8", at: [e.offset, e.scales] }, embedding: null });
  // T271.4, T568.4: a Qwen3.5's (its layers linear, attending, linear, attending): a matrix of the layers of a kind (the
  // kind's that names it, forward/kinds.ts's gpu.names) is theirs alone, its layers by their places; the FFN's every layer's
  {
    const linear = { every: 2, key_heads: 1, value_heads: 2, key_dim: 16, value_dim: 16, conv: 4 }, mixed = 2 * 16 + 32;
    let next = 28;
    const mixedTensors: Record<string, any> = Object.fromEntries((([["token_embedding_table", [100, 64]], ["wq", [2, 64, 64]], ["wk", [2, 32, 64]], ["wv", [2, 32, 64]], ["wo", [2, 64, 64]],
      ["wg", [2, 64, 64]], ["wqkv", [2, mixed, 64]], ["wz", [2, 32, 64]], ["wout", [2, 64, 32]], ["w1", [4, 96, 64]], ["w2", [4, 64, 96]], ["w3", [4, 96, 64]]] as Array<[string, number[]]>).map(([name, shape]) => {
      const made = tensor(next, shape, true);
      next = made.scales + (shape.reduce((a, b) => a * b, 1) / 32) * 4;
      return [name, made];
    })));
    const hybrid = gpuOnlyPlan([64, 96, 4, 4, 2, 100, 32], mixedTensors, {}, undefined, { arch: "qwen35", linear });
    assert.deepEqual([hybrid.kinds, hybrid.places], [["linear", "attention", "linear", "attention"], [0, 0, 1, 1]]);
    assert.deepEqual(Object.fromEntries(Object.entries(hybrid.matrices).map(([name, { of, layers }]: [string, any]) => [name, [of ?? null, layers.length]])),
      { wq: ["attention", 2], wk: ["attention", 2], wv: ["attention", 2], wo: ["attention", 2], w1: [null, 4], w2: [null, 4], w3: [null, 4], wqkv: ["linear", 2],
        wz: ["linear", 2], wout: ["linear", 2], wg: ["attention", 2] }, "each matrix of its kind's layers (or every layer's), as many layers as that");
    assert.deepEqual(hybrid.matrices.wout.layers[1], [mixedTensors.wout.offset + 64 * 32, mixedTensors.wout.scales + (64 * 32 / 32) * 4], "a linear layer's second at its place");
  }
  const apart = gpuOnlyPlan([64, 96, 2, 4, 2, 100, 32], { ...tensors, wcls: tensor(end, [100, 64], true) });
  assert.deepEqual(apart.tables, { classifier: { rows: 100, n: 64, packing: "int8", at: [end, end + 6400] }, embedding: { rows: 100, n: 64, packing: "int8", at: [e.offset, e.scales] } });
  assert.equal(gpuHoles({ ...tensors, wcls: tensor(end, [100, 64], true) }).length, 9, "a classifier of its own is a stretch of its own");
  // T232: a ternary model's: a layer of a matrix is a quarter of a byte a weight on, and its scales one a group of 128 (T533: float16s)
  let at = 28;
  const codes: Record<string, any> = {};
  for (const [name, shape, matrix] of ([["token_embedding_table", [100, 128], true], ["rms_att_weight", [2, 128], false], ["wq", [2, 128, 128], true],
    ["wk", [2, 64, 128], true], ["wv", [2, 64, 128], true], ["wo", [2, 128, 128], true], ["rms_ffn_weight", [2, 128], false], ["w1", [2, 256, 128], true],
    ["w2", [2, 128, 256], true], ["w3", [2, 256, 128], true], ["rms_final_weight", [128], false]] as Array<[string, number[], boolean]>)) {
    codes[name] = tensor(at, shape, matrix, true);
    const count = shape.reduce((a, b) => a * b, 1);
    at += matrix ? count / 4 + count / 64 : count * 4;
  }
  const ternary = gpuOnlyPlan([128, 256, 2, 4, 2, 100, 32], codes);
  assert.deepEqual(ternary.matrices.w2, { rows: 128, n: 256, packing: "ternary", layers: [[codes.w2.offset, codes.w2.scales],
    [codes.w2.offset + 128 * 256 / 4, codes.w2.scales + (128 * 256 / 128) * 2]] });
  assert.deepEqual(ternary.tables, { classifier: { rows: 100, n: 128, packing: "ternary", at: [codes.token_embedding_table.offset, codes.token_embedding_table.scales] }, embedding: null });
  // (its stretches: every matrix's codes and then its scales, to where the next tensor begins)
  assert.deepEqual(gpuHoles(codes).find(([start]: [number, number]) => start === codes.w1.offset), [codes.w1.offset, codes.w2.offset]);
  // (the review of T232: a ternary classifier apart from the embedding, as the 8B's: two tables, each its own codes and
  // scales, and a stretch of its own, its codes and then its scales; no gpu-check model was untied before)
  const wcls = tensor(at, [100, 128], true, true);
  const untied = gpuOnlyPlan([128, 256, 2, 4, 2, -100, 32], { ...codes, wcls });
  assert.deepEqual(untied.tables, { classifier: { rows: 100, n: 128, packing: "ternary", at: [wcls.offset, wcls.scales] },
    embedding: { rows: 100, n: 128, packing: "ternary", at: [codes.token_embedding_table.offset, codes.token_embedding_table.scales] } });
  assert.equal(gpuHoles({ ...codes, wcls }).length, gpuHoles(codes).length + 1, "a ternary classifier of its own is a stretch of its own");
  assert.deepEqual(gpuHoles({ ...codes, wcls }).at(-1), [wcls.offset, wcls.scales + ((100 * 128) / 128) * 2], "its codes, then its scales");

  // T377: a worker that counts nothing. The loops that write wait for it, a second at a time, and give up after 60 s
  // of nothing; a worker said to be gone (it did not start, or threw: whoever made it heard its "error") is waited for
  // no longer, and is posted nothing more. T491: either is why the model goes on the CPU (lost()), which every wait
  // throws from then on: the load gives up there. The clock is this check's: every wait takes as long as it asked for, at once
  {
    const real = { waitAsync: Atomics.waitAsync, now: performance.now };
    // (held: a wait ends only where it is woken, as one of a second does within a turn of this check)
    let clock = 0, waits = 0, held = false, wake = () => {}, jump = 0;
    performance.now = () => clock;
    Atomics.waitAsync = ((_array: any, _index: any, _value: any, ms: number) => ({ async: true, value: new Promise<string>((resolve) => {
      waits += 1;
      wake = () => resolve("ok");
      // (jump: the next wait takes this long, a frozen page's)
      if (!held) setImmediate(() => { clock += jump || ms; jump = 0; resolve("timed-out"); });
    }) })) as any;
    const realNotify = Atomics.notify;
    Atomics.notify = ((...args: any[]) => { wake(); return (realNotify as any)(...args); }) as any;
    try {
      const sent: number[] = [];
      const quiet = () => gpuOnlyWeights({ memory, base, size, tensors, worker: { postMessage: ({ bytes }: { bytes: Uint8Array }) => sent.push(bytes.length) } });
      const inWq = tensors.wq.offset;
      // (nothing waits where nothing was posted)
      const none = quiet();
      await none.drained();
      assert.deepEqual([clock, waits], [0, 0], "weights with nothing on their way waited for the GPU's worker");
      // a worker that takes nothing: the 60 s
      const stalled = quiet();
      stalled.write(inWq, checkpoint.subarray(inWq, inWq + 1000));
      await stalled.room();  // (1000 bytes ahead are within what may wait)
      assert.deepEqual([clock, sent], [0, [1000]]);
      assert.equal(stalled.lost(), undefined);
      await assert.rejects(stalled.drained(), /^Error: the GPU said nothing for 60 s$/);
      assert.ok(clock > 60000 && clock <= 62000, `a worker that took nothing was given up after ${clock / 1000} s, not after the 60 s`);
      assert.equal(stalled.lost(), "the GPU said nothing for 60 s", "T491: a worker that took nothing for 60 s is not why the model goes on the CPU");
      clock += 120000;
      await assert.rejects(stalled.room(), /^Error: the GPU said nothing for 60 s$/, "T491: the next wait waited again for a worker given up");
      // T491's review: a wait that took 90 s where it asked for 1 is the page frozen, not the worker silent: the 60 s of
      // nothing are counted from after it
      [clock, waits] = [0, 0];
      const frozen = quiet();
      frozen.write(inWq, checkpoint.subarray(inWq, inWq + 1000));
      jump = 90000;
      await assert.rejects(frozen.drained(), /^Error: the GPU said nothing for 60 s$/);
      assert.ok(clock >= 90000 + 60000 && clock <= 90000 + 62000, `a page frozen for 90 s was counted in the worker's 60 s of nothing: given up at ${clock / 1000} s`);
      // a worker gone while the weights wait for it: at once, with why
      [clock, waits] = [0, 0];
      const lost = quiet();
      lost.write(inWq, checkpoint.subarray(inWq, inWq + 1000));
      held = true;
      const waiting = lost.drained();
      await new Promise((resolve) => setImmediate(resolve));
      assert.equal(waits, 1, "the weights did not wait for a worker that had taken nothing yet");
      lost.gone("no such script");
      let timer;
      const ended = await Promise.race([waiting.then(() => "resolved", (error: Error) => error.message), new Promise((resolve) => { timer = setTimeout(() => resolve("still waiting"), 2000); })]);
      clearTimeout(timer);
      held = false;
      assert.deepEqual([ended, clock, waits], ["the GPU's worker did not start (no such script)", 0, 1],
        "the weights went on waiting for a worker that was gone, or did not throw why (T491: the load gives up at once, and goes on on the CPU)");
      // gone before anything waits: nothing waits, and what comes for the worker after it is not posted (the rest still
      // goes into the memory)
      [clock, waits] = [0, 0];
      sent.length = 0;
      const never = quiet();
      never.write(inWq, checkpoint.subarray(inWq, inWq + 1000));
      never.gone(undefined);
      const norm = tensors.rms_ffn_weight.offset;
      never.write(norm - 8, checkpoint.subarray(norm - 8, norm + 8));  // (the end of wo's scales and the start of a norm)
      await assert.rejects(never.room(), /^Error: the GPU's worker did not start \(an error\)$/);
      await assert.rejects(never.drained(), /^Error: the GPU's worker did not start \(an error\)$/);
      assert.deepEqual([clock, waits, sent], [0, 0, [1000]], "a worker that was gone was waited for, or posted more of the weights");
      assert.deepEqual([...new Uint8Array(memory.buffer, base + place(norm), 8)], [...checkpoint.subarray(norm, norm + 8)], "the bytes outside the holes did not go into the memory once the worker was gone");
    } finally {
      [Atomics.waitAsync, Atomics.notify, performance.now] = [real.waitAsync, realNotify, real.now];
    }
  }
}

// T156 (the owner, 2026-09-27): a model on the GPU alone weighed on the prompts too, by the page's use, and the verdict
// kept for the device and /benchmark/'s CPU reading
{
  // Llama 3.2 3B (dim 3072, hidden 8192, 28 layers, 24 heads, 8 of keys and values): 2.8 G multiply-adds a token
  const header = [3072, 8192, 28, 24, 8, 128256, 4096], weights = layerWeightsOf(header);
  assert.equal(weights, 28 * (2 * 3072 * 3072 + 2 * 1024 * 3072 + 3 * 8192 * 3072));
  const size = 3.6e9, cpu = { GBps: 28.7, promptGMACs: 40 };
  // the CPU's step 125 ms (3.6 GB at 28.7 GB/s), its prompt's token 70.6 ms (2.8 G at 40 G MAC/s)
  const slowStep = { stepMs: 160, promptMs: 14 };
  // the answers alone: the CPU faster (125 < 0.95 × 160)
  assert.equal(aloneVerdict({ size, layerWeights: weights, cpu: { GBps: 28.7 }, gpu: slowStep }).cpuFaster, true, "the steps alone: the CPU");
  // with the prompts, as many tokens: 125 + 70.6 against 160 + 14: the CPU still (195.6 < 165.3? no): the GPU
  const even = aloneVerdict({ size, layerWeights: weights, cpu, gpu: slowStep, usage: USAGE_UNKNOWN });
  assert.equal(even.cpuFaster, false, `as many prompt tokens as written: the GPU (${even.cpu} against ${even.gpu})`);
  // mostly writing (1 prompt token to 10 written): the CPU
  assert.equal(aloneVerdict({ size, layerWeights: weights, cpu, gpu: slowStep, usage: { prompt: 1, written: 10 } }).cpuFaster, true, "writing: the CPU");
  // nothing known of the CPU: the GPU stays
  assert.equal(aloneVerdict({ size, layerWeights: weights, cpu: {}, gpu: slowStep }).cpuFaster, false, "no /benchmark/: the GPU");
  // T232: the CPU's token of a ternary model is read as the same weights of int8 (144 / 34 times the checkpoint's bytes, T533:
  // its kernel is bound by its arithmetic, at about the int8 kernel's weights a second, T231)
  assert.equal(cpuReadBytes(1e9, "ternary"), 1e9 * 1.125 / 0.265625);
  assert.equal(cpuReadBytes(1e9, "int8"), 1e9);
  // T313 (C): where /benchmark/'s CPU section measured its ternary kernels against int8's, a ternary (and a binary) model's
  // CPU is that many times as fast as int8's reading; an int8 model's, and one where nothing was measured, as it is
  const measuredCpu = { GBps: 28.7, promptGMACs: 40, ternary: { token: 1.5, prompt: 0.8 } };
  assert.deepEqual(cpuOf(measuredCpu, "ternary"), { GBps: 28.7 * 1.5, promptGMACs: 40 * 0.8, ternary: measuredCpu.ternary });
  assert.deepEqual(cpuOf(measuredCpu, "binary"), cpuOf(measuredCpu, "ternary"));
  assert.equal(cpuOf(measuredCpu, "int8"), measuredCpu);
  assert.equal(cpuOf(cpu, "ternary"), cpu, "no ternary kernels measured: T232's estimate");
  assert.deepEqual(cpuOf({ GBps: 28.7, ternary: { token: 2 } }, "ternary"), { GBps: 57.4, ternary: { token: 2 } }, "a token's alone");
  assert.equal(cpuOf(undefined, "ternary"), undefined);
  // and the verdict moves with it: a ternary model whose GPU step is 0.9 times the CPU's int8 estimate stays on the GPU
  // by T232's estimate, and goes to the CPU where its kernels ran twice as fast as int8's
  const ternarySize = cpuReadBytes(0.5e9, "ternary"), stepMs = 0.9 * ternarySize / (28.7 * 1e6);
  assert.equal(aloneVerdict({ size: ternarySize, layerWeights: weights, cpu: cpuOf({ GBps: 28.7 }, "ternary"), gpu: { stepMs } }).cpuFaster, false);
  assert.equal(aloneVerdict({ size: ternarySize, layerWeights: weights, cpu: cpuOf({ GBps: 28.7, ternary: { token: 2 } }, "ternary"), gpu: { stepMs } }).cpuFaster, true);
  // the use kept: each generation's added to four fifths of what was there
  assert.deepEqual(usedAfter(usedAfter(undefined, 100, 50), 20, 200), { prompt: 100 * 0.8 + 20, written: 50 * 0.8 + 200 });
  // the key: the adapter as the device made of it (the same features and limits), another description another key;
  // the verdict holds for the same key and the same reading of /benchmark/'s CPU, and for nothing else
  const adapter = { info: { vendor: "arm", architecture: "valhall", device: "", description: "Mali-G615" },
    features: new Set(["shader-f16", "subgroups"]), limits: { maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256 } };
  const device = { features: new Set(adapter.features), limits: { ...adapter.limits } };
  const key = deviceKey(adapter);
  assert.equal(deviceKey(adapter, device), key, "the worker's key is gpu.js's");
  // T232: a model of ternary weights has a key of its own (its shaders' text after the others'), the worker's and
  // gpu.js's the same
  assert.notEqual(deviceKey(adapter, device, "ternary"), key, "a ternary model's key is not the others'");
  assert.equal(deviceKey(adapter, adapter, "ternary"), deviceKey(adapter, device, "ternary"), "the worker's ternary key is gpu.js's");
  assert.notEqual(deviceKey({ ...adapter, info: { ...adapter.info, description: "Mali-G715" } }), key, "another GPU");
  assert.notEqual(deviceKey({ ...adapter, features: new Set(["subgroups"]) }), key, "other shaders");
  const alone = { key, cpu };
  assert.equal(aloneHolds(alone, key, { ...cpu, threads: 4 }), true);
  assert.equal(aloneHolds(alone, key + "x", cpu), false, "another device, browser or shaders");
  assert.equal(aloneHolds(alone, key, { ...cpu, GBps: 30.1 }), false, "/benchmark/'s CPU measured again");
  assert.equal(aloneHolds(alone, key, undefined), false, "no /benchmark/ now");
  assert.equal(aloneHolds(undefined, key, cpu), false);
}
// T224's review: shaders.js's tokenAttentionOff (how far a token's attention from the GPU is from JavaScript's, the check
// of the engine and of /benchmark/) keeps a NaN. `if (!(off <= worst)) worst = off` let the next value take its place,
// and a NaN in one head, or in the first values of the last, was a pass (a reduce that wrote NaN for head 0 only: 4e-8)
{
  const dims = { heads: 4, kvHeads: 2, size: 8, positions: 40 };
  const data = tokenAttentionData({ ...dims, steep: [3] });
  // the answer in float64, apart from the function's: the weights of a head over its positions, then their values
  const half = (h: number) => (h & 0x8000 ? -1 : 1) * ((h >> 10) & 31 ? 2 ** (((h >> 10) & 31) - 15) * (1 + (h & 1023) / 1024) : 2 ** -14 * ((h & 1023) / 1024));
  const exact = new Float32Array(dims.heads * dims.size), kvDim = dims.kvHeads * dims.size;
  for (let h = 0; h < dims.heads; h++) {
    const kv = Math.floor(h / (dims.heads / dims.kvHeads)) * dims.size;
    const scores = Array.from({ length: dims.positions }, (_, p) => {
      let sum = 0;
      for (let d = 0; d < dims.size; d++) sum += data.q[h * dims.size + d] * half(data.keys[p * kvDim + kv + d]);
      return sum / Math.sqrt(dims.size);
    });
    const top = Math.max(...scores), weights = scores.map((s) => Math.exp(s - top)), total = weights.reduce((a, b) => a + b, 0);
    for (let d = 0; d < dims.size; d++) {
      exact[h * dims.size + d] = weights.reduce((sum, w, p) => sum + w * half(data.values[p * kvDim + kv + d]), 0) / total;
    }
  }
  assert.ok(tokenAttentionOff(exact, data, dims) < 1e-6, "the right answer is off by rounding to float32 only");
  const wrong = Float32Array.from(exact);
  wrong[5] += 0.5;
  assert.ok(tokenAttentionOff(wrong, data, dims) > 1e-2, "a value off by 0.5 is seen");
  const withNaN = (from: number, to: number) => Float32Array.from(exact).fill(NaN, from, to);
  for (const [where, got] of [["the first value", withNaN(0, 1)], ["all of head 0", withNaN(0, 8)], ["head 1's middle", withNaN(10, 12)],
    ["the first values of the last head", withNaN(24, 28)], ["the last value", withNaN(31, 32)]]) {
    assert.ok(Number.isNaN(tokenAttentionOff(got, data, dims)), `a NaN in ${where} stays`);
  }
}
// T232: the check of a tiled shader against JavaScript (shaders.js's tiledOff, gpu.js's checkForm) on ternary weights:
// their values are the codes less one, a scale covers 128 of them (four of the vector's groups of 32); and a product
// that is no number is wrong (a NaN is neither over a line nor under it: the check passed every form, the int8 ones
// too, while gpu.js handed it a group that was no number; CI's mutants of the ternary tiles found it)
{
  const rows = 9, n = 384, tokens = 3, group = 128;
  let seed = 232;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296);
  const stored = new Uint8Array((rows * n) / 4).map(() => (random() * 256) | 0), w = ternaryValues(stored);
  assert.deepEqual(Array.from(ternaryValues(new Uint8Array([0b11100100, 0b00000110]))), [-1, 0, 1, 2, 1, 0, -1, -1], "a byte's four codes, the lowest first, each less one");
  const s = new Float32Array((rows * n) / group).map(() => random() * 0.01), x = new Float32Array(tokens * n).map(() => random() * 2 - 1);
  const xq = new Int8Array(tokens * n), xs = new Float32Array(tokens * (n / 32));
  for (let t = 0; t < tokens; t++) {
    const q = quantizedLikeCpu(x.subarray(t * n, (t + 1) * n));
    xq.set(q.xq, t * n);
    xs.set(q.xs, t * (n / 32));
  }
  // the product twice (as the check adds it), by sign times the weights and the scale at scaleAt(row, group of 32)
  const product = (sign: number, scaleAt: (r: number, g: number) => number) => Float32Array.from({ length: tokens * rows }, (_, at) => {
    const t = Math.floor(at / rows), r = at % rows;
    let sum = 0;
    for (let g = 0; g < n / 32; g++) {
      let part = 0;
      for (let i = g * 32; i < (g + 1) * 32; i++) part += sign * w[r * n + i] * xq[t * n + i];
      sum += part * s[scaleAt(r, g)] * xs[t * (n / 32) + g];
    }
    return 2 * sum;
  });
  const right = (r: number, g: number) => r * (n / group) + Math.floor(g / 4);
  const off = (got: Float32Array, more: Record<string, any> = {}) => tiledOff({ w, s, x, got, quantized: { xq, xs }, rows, n, tokens, xStride: n, yStride: rows, half: false, group, ...more }).wrong;
  assert.equal(off(product(1, right)), null, "the right products");
  assert.match(off(product(-1, right)), /products/, "the codes' signs swapped");
  assert.match(off(product(1, (r: number, g: number) => r * (n / group) + Math.min(Math.floor(g / 4) + 1, 2))), /products/, "the scale of the next group of 128");
  assert.match(off(product(1, right).fill(NaN, 5, 6)), /products/, "one product that is no number");
  assert.match(off(product(1, right), { group: () => 128 }), /products/, "a group that is no number makes every product NaN: wrong, not right");
}
// T232's review, T379.1: fusedDp4aMatVec's text for ternary weights is its int8 text with the lines that read the weights
// and their scales changed (and ternary_packed after SDP8AI). One maker makes both, and its table of the packings
// (shaders/fused.ts's DP4A_WEIGHTS) holds what differs. That it holds nothing else is held here: every line but those
// that differ by design is the same in the two texts, for every output a layer writes
{
  const byDesign = [/var<storage, read> b: /, /var<storage, read> scales_b: /,
    /let K128 = /, /the scales of a row of the weights: one a group of 128/, /let own_scale_b = /, /let own_b = /, /let own_b1 = /, /let up_scale_b = /,
    /\+= SDP8AI\(own_a, (ternary_packed\()?b\[up_offset/];
  const lines = (text: string) => text.replace(/\/\/ T232: a word of 16 ternary codes[\s\S]*?\n}\n/, "").split("\n");
  const kept = (text: string) => lines(text).filter((line: string) => !byDesign.some((re) => re.test(line)));
  const different = (text: string) => lines(text).length - kept(text).length;
  const of = (weights: string, output: string) => fusedDp4aMatVec({ output, weights });
  // (what differs by design: 5 lines of the int8 text, 7 of the ternary one (the scales' K128 and its comment are two
  // lines more), and where SwiGLU reads up's rows 2 more in each. T379.2: until then the int8 text named its scale's
  // index block_idx, a line of its own)
  for (const [output, int8, ternary] of [["write", 5, 7], ["rope", 5, 7], ["add", 5, 7], ["swiglu", 7, 9]] as const) {
    assert.equal(different(of("int8", output)), int8, `${output}: the lines of fusedDp4aMatVec's int8 text that read the weights`);
    assert.equal(different(of("ternary", output)), ternary, `${output}: the lines of fusedDp4aMatVec's ternary text that read the weights`);
    assert.notEqual(of("ternary", output), of("int8", output), `${output}: the packing of the weights chooses a text`);
    assert.deepEqual(kept(of("ternary", output)), kept(of("int8", output)),
      `fusedDp4aMatVec(${output}): the ternary text differs from the int8 one in a line that is not the weights' reading`);
  }
  // and what is not by design is seen: one other line changed is not the same text
  const changed = of("ternary", "add").replace("var output_value = f32(0);", "var output_value = f32(1);");
  assert.notDeepEqual(kept(changed), kept(of("int8", "add")), "a changed line is a difference");
  // a packing the table has no row of is no text (the type says so before it runs)
  assert.throws(() => of("no such packing", "add"), TypeError, "a packing without a row of DP4A_WEIGHTS");
}
// T232's review: the outlier channels' two shaders take as many as OUTLIERS_MOST, and Python's OUTLIER_CHANNELS is that
// many (a ninth channel past the Outliers' room would throw as the plan is made: the GPU then lost for a model that
// has them): one number in two languages
{
  const python = fs.readFileSync(sources("engine/checkpoint.py"), "utf8");
  assert.equal(Number(/^OUTLIER_CHANNELS = (\d+)$/m.exec(python)?.[1]), OUTLIERS_MOST, "llm.OUTLIER_CHANNELS is shaders.js's OUTLIERS_MOST");
  const words = outliersOf([5, 70, 130, 255, 256, 300, 2047, 3], 151936, 2048);
  assert.deepEqual(Array.from(words), [8, 151936, 2048, 0, 5, 70, 130, 255, 256, 300, 2047, 3], "count, rows, n, a word of nothing, then the channels: 48 bytes of the uniform");
  assert.equal(outliersOf([1, 2]).length, 4 + OUTLIERS_MOST);
  assert.throws(() => outliersOf(Array.from({ length: OUTLIERS_MOST + 1 }, (_, i) => i)), RangeError, "a ninth channel has no room");
}
// T232's review: the check of a tiled shader sees a quantized scale that is no number and a form that writes nothing but NaN
{
  const rows = 4, n = 256, tokens = 2, group = 128, s = new Float32Array((rows * n) / group).fill(0.01), w = new Int8Array(rows * n).map((_, i) => (i % 3) - 1);
  const x = new Float32Array(tokens * n).map((_, i) => Math.sin(i)), xq = new Int8Array(tokens * n), xs = new Float32Array(tokens * (n / 32));
  for (let t = 0; t < tokens; t++) {
    const q = quantizedLikeCpu(x.subarray(t * n, (t + 1) * n));
    xq.set(q.xq, t * n);
    xs.set(q.xs, t * (n / 32));
  }
  const exact = Float32Array.from({ length: tokens * rows }, (_, at) => {
    const t = Math.floor(at / rows), r = at % rows;
    let sum = 0;
    for (let g = 0; g < n / 32; g++) {
      let part = 0;
      for (let i = g * 32; i < (g + 1) * 32; i++) part += w[r * n + i] * xq[t * n + i];
      sum += part * s[r * (n / group) + Math.floor(g / 4)] * xs[t * (n / 32) + g];
    }
    return 2 * sum;
  });
  const off = (got: Float32Array, more: Record<string, any> = {}) => tiledOff({ w, s, x, got, quantized: { xq, xs }, rows, n, tokens, xStride: n, yStride: rows, half: false, group, ...more }).wrong;
  assert.equal(off(exact), null);
  assert.match(off(new Float32Array(exact.length).fill(NaN)), /products/, "a form that writes only NaN is wrong, not right");
  assert.match(off(exact, { quantized: { xq, xs: Float32Array.from(xs, (v, i) => (i === 3 ? NaN : v)) } }), /products/, "a quantized scale that is a NaN is wrong");
  assert.match(off(exact.map((v, i) => (i === 2 ? Infinity : v))), /products/, "an infinity is wrong");
  // the f16 forms' line takes the same road
  assert.match(off(new Float32Array(exact.length).fill(NaN), { half: true }), /products/, "an f16 form that writes only NaN is wrong");
}

}
