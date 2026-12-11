// src/runtime/gpu/block-logits.ts (T1056): batch all-position hidden state buffer,
// WGSL classifier projection, readback, cleanup, and exact CPU reference (split from gpu/block.ts).

import { STORAGE, COPY_SRC, COPY_DST, MAP_READ, UNIFORM } from "./device.ts";
import { ENGINE } from "../shaders/engine.ts";
import { layoutCacheFor } from "./pipeline-cache.ts";

// T911.1.1 & T911.1.2: Batch all-position hidden state buffer + WGSL classifier projection & readback
export const BATCH_CLASSIFIER_WGSL = ENGINE.BATCH_CLASSIFIER_WGSL;

export type BatchLogitsState = {
  maxBatch: number;
  dim: number;
  vocab: number;
  hiddenOut: GPUBuffer;
  classifierW: GPUBuffer;
  logitsOut: GPUBuffer;
  logitsReadback: GPUBuffer;
  paramsBuf: GPUBuffer;
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
};

/** T911.1.1: allocate GPU batch hidden-state, classifier, logits, and staging readback buffers. */
export async function prepareBatchLogits(
  device: GPUDevice,
  maxBatch: number,
  dim: number,
  vocab: number,
): Promise<BatchLogitsState> {
  if (maxBatch < 1 || dim < 1 || vocab < 1) {
    throw new Error(`invalid batch logits dimensions: maxBatch=${maxBatch}, dim=${dim}, vocab=${vocab}`);
  }
  const hiddenOut = device.createBuffer({
    size: maxBatch * dim * 4,
    usage: STORAGE | COPY_SRC | COPY_DST,
  });
  const classifierW = device.createBuffer({
    size: vocab * dim * 4,
    usage: STORAGE | COPY_DST,
  });
  const logitsOut = device.createBuffer({
    size: maxBatch * vocab * 4,
    usage: STORAGE | COPY_SRC,
  });
  const logitsReadback = device.createBuffer({
    size: maxBatch * vocab * 4,
    usage: MAP_READ | COPY_DST,
  });
  const paramsBuf = device.createBuffer({
    size: 16,
    usage: UNIFORM | COPY_DST,
  });
  const pipeline = await layoutCacheFor(device).createPipelineAsync(BATCH_CLASSIFIER_WGSL);
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: hiddenOut } },
      { binding: 1, resource: { buffer: classifierW } },
      { binding: 2, resource: { buffer: logitsOut } },
      { binding: 3, resource: { buffer: paramsBuf } },
    ],
  });
  return { maxBatch, dim, vocab, hiddenOut, classifierW, logitsOut, logitsReadback, paramsBuf, pipeline, bindGroup };
}

/** T911.1.2: run all-position batch classifier projection on GPU and read back `[count, vocab]` float32 logits. */
export async function runBatchClassifier(
  device: GPUDevice,
  state: BatchLogitsState,
  hidden: Float32Array<ArrayBuffer>,
  classifier: Float32Array<ArrayBuffer>,
  count: number,
  softcap = 0,
): Promise<Float32Array<ArrayBuffer>> {
  if (count < 1 || count > state.maxBatch) {
    throw new Error(`batch count ${count} out of range [1, ${state.maxBatch}]`);
  }
  if (hidden.length < count * state.dim) {
    throw new Error(`hidden length ${hidden.length} < count * dim (${count * state.dim})`);
  }
  if (classifier.length < state.vocab * state.dim) {
    throw new Error(`classifier length ${classifier.length} < vocab * dim (${state.vocab * state.dim})`);
  }
  const softcapArr = new Float32Array([softcap > 0 ? softcap : 0]);
  const softcapBits = new Uint32Array(softcapArr.buffer)[0] ?? 0;
  const params = new Uint32Array([count, state.dim, state.vocab, softcapBits]);
  device.queue.writeBuffer(state.hiddenOut, 0, hidden, 0, count * state.dim);
  device.queue.writeBuffer(state.classifierW, 0, classifier, 0, state.vocab * state.dim);
  device.queue.writeBuffer(state.paramsBuf, 0, params);

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(state.pipeline);
  pass.setBindGroup(0, state.bindGroup);
  pass.dispatchWorkgroups(Math.ceil(state.vocab / 64), count, 1);
  pass.end();
  const byteLength = count * state.vocab * 4;
  encoder.copyBufferToBuffer(state.logitsOut, 0, state.logitsReadback, 0, byteLength);
  device.queue.submit([encoder.finish()]);

  await state.logitsReadback.mapAsync(MAP_READ, 0, byteLength);
  try {
    const mapped = new Float32Array(state.logitsReadback.getMappedRange(0, byteLength));
    return new Float32Array(mapped);
  } finally {
    state.logitsReadback.unmap();
  }
}

/** T911.2.2: release all GPU buffers allocated by `prepareBatchLogits`. */
export function destroyBatchLogits(state: BatchLogitsState): void {
  state.hiddenOut.destroy();
  state.classifierW.destroy();
  state.logitsOut.destroy();
  state.logitsReadback.destroy();
  state.paramsBuf.destroy();
}

/** T911.1.3: exact CPU reference for all-position batch classifier projection `[count, dim] x [vocab, dim]^T`. */
export function computeBatchLogitsCpu(
  hidden: Float32Array,
  classifier: Float32Array,
  count: number,
  dim: number,
  vocab: number,
  softcap = 0,
): Float32Array<ArrayBuffer> {
  const out = new Float32Array(count * vocab);
  for (let b = 0; b < count; b++) {
    const hBase = b * dim;
    const oBase = b * vocab;
    for (let v = 0; v < vocab; v++) {
      const wBase = v * dim;
      let acc = 0;
      for (let i = 0; i < dim; i++) {
        acc += (hidden[hBase + i] ?? 0) * (classifier[wBase + i] ?? 0);
      }
      if (softcap > 0) acc = softcap * Math.tanh(acc / softcap);
      out[oBase + v] = acc;
    }
  }
  return out;
}
