// tests/gpu/gpu-block-audit-check.ts (T1804):
// Naga/Dawn WGSL compatibility audit, boundary dimensions, numerical accuracy,
// and leak-free buffer release verification for src/runtime/gpu/block.ts & block-logits.ts.
//   node tests/gpu/gpu-block-audit-check.ts
import assert from "node:assert/strict";
import {
  BATCH_CLASSIFIER_WGSL,
  block,
  computeBatchLogitsCpu,
  destroyBatchLogits,
  prepareBatchLogits,
  roomFor,
  runBatchClassifier,
  timeBlocks,
} from "../../src/runtime/gpu/block.ts";

// ---- 1. Naga/Dawn WGSL static compatibility audit on BATCH_CLASSIFIER_WGSL ----
{
  assert.match(BATCH_CLASSIFIER_WGSL, /@compute\s+@workgroup_size\(\s*64(\s*,\s*1\s*,\s*1)?\s*\)/, "workgroup_size must be Dawn/Apple-Metal-safe 64");
  assert.match(BATCH_CLASSIFIER_WGSL, /struct\s+\w+\s*\{[^}]*u32[^}]*u32[^}]*u32[^}]*u32[^}]*\}/s, "uniform struct must be 16-byte aligned (4 x u32)");
  assert.match(BATCH_CLASSIFIER_WGSL, /if\s*\([^)]*>=\s*params\.vocab/, "must bounds-check global_id against vocab");
  assert.ok(!/\b(f16|enable\s+f16)\b/.test(BATCH_CLASSIFIER_WGSL), "batch classifier must not require optional f16 extension");
  console.log("ok: BATCH_CLASSIFIER_WGSL naga/Dawn compatibility checks passed");
}

// ---- 2. prepareBatchLogits boundary dimensions & leak-free failure cleanup ----
{
  let destroyedCount = 0;
  let createdCount = 0;
  const makeMockDevice = (failPipeline = false, failBindGroup = false) => ({
    createBuffer({ size, usage }: { size: number; usage: number }) {
      createdCount++;
      const data = new ArrayBuffer(size);
      let destroyed = false;
      return {
        size,
        usage,
        _data: data,
        destroy() {
          if (!destroyed) { destroyed = true; destroyedCount++; }
        },
        async mapAsync() {},
        getMappedRange(offset = 0, length = size) { return data.slice(offset, offset + length); },
        unmap() {},
      };
    },
    createShaderModule() { return {}; },
    async createComputePipelineAsync() {
      if (failPipeline) throw new Error("mock pipeline compilation failed");
      return { getBindGroupLayout: () => ({}) };
    },
    createBindGroup() {
      if (failBindGroup) throw new Error("mock bindGroup creation failed");
      return {};
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
    createCommandEncoder() {
      return {
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        copyBufferToBuffer() {},
        finish: () => ({}),
      };
    },
  }) as unknown as GPUDevice;

  // Invalid dimensions rejected before any allocation
  const dev = makeMockDevice();
  for (const [b, d, v] of [[0, 4, 4], [1, 0, 4], [1, 4, 0], [-1, 4, 4], [1.5, 4, 4], [Number.NaN, 4, 4], [1, Number.POSITIVE_INFINITY, 4]]) {
    await assert.rejects(prepareBatchLogits(dev, b, d, v), /invalid batch logits dimensions/);
  }
  assert.equal(createdCount, 0, "invalid dimensions must not allocate any GPU buffers");

  // Pipeline failure must destroy all 5 allocated buffers (zero leaks)
  const failPipeDev = makeMockDevice(true, false);
  await assert.rejects(prepareBatchLogits(failPipeDev, 2, 4, 8), /mock pipeline compilation failed/);
  assert.equal(createdCount, 5);
  assert.equal(destroyedCount, 5, "all 5 GPU buffers must be destroyed if pipeline compilation fails");

  // BindGroup failure must also destroy all 5 allocated buffers (zero leaks)
  const failBgDev = makeMockDevice(false, true);
  await assert.rejects(prepareBatchLogits(failBgDev, 2, 4, 8), /mock bindGroup creation failed/);
  assert.equal(createdCount, 10);
  assert.equal(destroyedCount, 10, "all 5 GPU buffers must be destroyed if bindGroup creation fails");

  // Boundary 1x1x1 prepare + destroyBatchLogits exception-safe cleanup
  const state = await prepareBatchLogits(dev, 1, 1, 1);
  assert.equal(createdCount, 15);
  let extraDestroys = 0;
  const origHiddenDestroy = state.hiddenOut.destroy.bind(state.hiddenOut);
  state.hiddenOut.destroy = () => { origHiddenDestroy(); throw new Error("hidden destroy fault"); };
  const origParamsDestroy = state.paramsBuf.destroy.bind(state.paramsBuf);
  state.paramsBuf.destroy = () => { extraDestroys++; origParamsDestroy(); };
  assert.throws(() => destroyBatchLogits(state), /hidden destroy fault/);
  assert.equal(extraDestroys, 1, "destroyBatchLogits must still destroy remaining buffers after one throws");
  assert.equal(destroyedCount, 15, "all 5 buffers destroyed cleanly");
  console.log("ok: prepareBatchLogits & destroyBatchLogits boundary dimensions and zero-leak cleanup verified");
}

// ---- 3. runBatchClassifier validation & computeBatchLogitsCpu numerical accuracy ----
{
  const hidden = new Float32Array([1, -2, 3, 0.5, -0.5, 2, 1, -1]); // [2, 4]
  const classifier = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0.5, 0.5, 0.5, 0.5,
  ]); // [3, 4]
  const raw = computeBatchLogitsCpu(hidden, classifier, 2, 4, 3, 0);
  assert.deepEqual([...raw], [1, -2, 1.25, -0.5, 2, 0.75]);

  const capped = computeBatchLogitsCpu(hidden, classifier, 2, 4, 3, 2.0);
  for (let i = 0; i < raw.length; i++) {
    const expected = 2.0 * Math.tanh(raw[i] / 2.0);
    assert.ok(Math.abs(capped[i] - expected) < 1e-6, `softcap mismatch at ${i}: ${capped[i]} vs ${expected}`);
  }

  // runBatchClassifier rejects invalid count (0, >maxBatch, NaN, float)
  const dummyState = { maxBatch: 2, dim: 4, vocab: 3 } as Parameters<typeof runBatchClassifier>[1];
  const dummyDev = {} as GPUDevice;
  for (const badCount of [0, 3, -1, 1.5, Number.NaN]) {
    await assert.rejects(runBatchClassifier(dummyDev, dummyState, hidden, classifier, badCount), /out of range/);
  }
  console.log("ok: computeBatchLogitsCpu numerical accuracy (raw + softcap) and runBatchClassifier bounds verified");
}

// ---- 4. block(), roomFor(), timeBlocks() boundary dimension guards ----
{
  const mockModel = { plan: { batch: 4, seqLen: 0 }, device: {}, block: { cache: null } } as unknown as Parameters<typeof block>[0];
  for (const badCount of [0, -1, 5, 1.5, Number.NaN]) {
    await assert.rejects(block(mockModel, badCount, 0, () => false), /block: invalid token count/);
  }
  for (const badPos of [-1, 0.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    await assert.rejects(block(mockModel, 1, badPos, () => false), /block: invalid position/);
  }
  for (const badPositions of [-1, 1.5, Number.NaN]) {
    assert.throws(() => roomFor(mockModel, badPositions), /roomFor: invalid positions/);
  }
  const emptyTimes = await timeBlocks(mockModel);
  assert.deepEqual(emptyTimes, [], "timeBlocks must return [] when seqLen=0");
  console.log("ok: block(), roomFor(), timeBlocks() boundary dimension guards verified");
}
console.log("gpu-block-audit-check: ok");
