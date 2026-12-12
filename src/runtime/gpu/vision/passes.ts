// src/runtime/gpu/vision/passes.ts (T1057): ViT scratch pool allocation/teardown and
// modular GPU pass encoders for patch embedding, attention/FFN blocks, and 2x2 spatial merger.

import { vitAttnParams, vitPatchParams } from "../../shaders/vit.ts";
import { f32Bits } from "./shaders.ts";
import type { GpuLayerBufs, VitConfig, VitPipelines, VitScratchPool } from "./shaders.ts";

export type VitPatchBuffers = {
  patchW: GPUBuffer;
  patchB: GPUBuffer;
  posEmbed: GPUBuffer;
};

export type VitProjectorBuffers = {
  postLnW: GPUBuffer;
  postLnB: GPUBuffer;
  mm0W: GPUBuffer;
  mm0B: GPUBuffer;
  mm2W: GPUBuffer;
  mm2B: GPUBuffer;
};

/** Dispatch one WebGPU compute pass with freshly bound group 0 buffers. */
export function dispatchVitPass(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipe: GPUComputePipeline,
  buffers: GPUBuffer[],
  dx: number,
  dy = 1,
  dz = 1,
): void {
  const group = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(dx, dy, dz);
  pass.end();
}

/** Encode ViT patch linear projection + optional positional embedding addition. */
export function encodePatchEmbed(
  device: GPUDevice,
  enc: GPUCommandEncoder,
  pipes: VitPipelines,
  patch: VitPatchBuffers,
  s: VitScratchPool,
  config: VitConfig,
  n: number,
): void {
  dispatchVitPass(
    device,
    enc,
    pipes.patch,
    [s.bPatches, patch.patchW, patch.patchB, patch.posEmbed, s.bX, s.uPatch],
    Math.ceil(config.embedDim / 64),
    n,
  );
}

/** Encode one ViT transformer block (LN1 -> QKV -> 2D RoPE -> Attn -> Merge -> Out -> LN2 -> FFN). */
export function encodeVitBlock(
  device: GPUDevice,
  enc: GPUCommandEncoder,
  pipes: VitPipelines,
  lw: GpuLayerBufs,
  s: VitScratchPool,
  config: VitConfig,
  n: number,
): void {
  const { embedDim, nHeads, headDim, ffnDim } = config;
  dispatchVitPass(device, enc, pipes.ln, [s.bX, lw.ln1W, lw.ln1B, s.bH, s.uLn], Math.ceil(n / 64));
  dispatchVitPass(device, enc, pipes.linear, [s.bH, lw.qkvW, lw.qkvB, s.bQkv, s.uQkv], Math.ceil((3 * embedDim) / 64), n);
  dispatchVitPass(device, enc, pipes.ropeSplit, [s.bQkv, s.bCos, s.bSin, s.bQ, s.bK, s.bV, s.uRope], Math.ceil(headDim / 64), n, nHeads);
  dispatchVitPass(device, enc, pipes.attn, [s.bQ, s.bK, s.bV, s.bAtt, s.uAttn], Math.ceil(headDim / 64), n, nHeads);
  dispatchVitPass(device, enc, pipes.merge, [s.bAtt, s.bAttFlat, s.uRope], Math.ceil(headDim / 64), n, nHeads);
  dispatchVitPass(device, enc, pipes.linear, [s.bAttFlat, lw.outW, lw.outB, s.bX, s.uOutRes], Math.ceil(embedDim / 64), n);
  dispatchVitPass(device, enc, pipes.ln, [s.bX, lw.ln2W, lw.ln2B, s.bH, s.uLn], Math.ceil(n / 64));
  dispatchVitPass(device, enc, pipes.linear, [s.bH, lw.ffnUpW, lw.ffnUpB, s.bFfn, s.uFfnUp], Math.ceil(ffnDim / 64), n);
  dispatchVitPass(device, enc, pipes.linear, [s.bFfn, lw.ffnDownW, lw.ffnDownB, s.bX, s.uFfnDown], Math.ceil(embedDim / 64), n);
}

/** Encode post-LN + 2x2 Spatial Merger MLP projector + copy to staging readback buffer. */
export function encodeSpatialMerger(
  device: GPUDevice,
  enc: GPUCommandEncoder,
  pipes: VitPipelines,
  proj: VitProjectorBuffers,
  s: VitScratchPool,
  config: VitConfig,
  n: number,
  numTokens: number,
  outBytes: number,
): void {
  const { mergerHiddenDim, projectionDim } = config;
  dispatchVitPass(device, enc, pipes.ln, [s.bX, proj.postLnW, proj.postLnB, s.bH, s.uLn], Math.ceil(n / 64));
  dispatchVitPass(device, enc, pipes.linear, [s.bH, proj.mm0W, proj.mm0B, s.bMm0, s.uMm0], Math.ceil(mergerHiddenDim / 64), numTokens);
  dispatchVitPass(device, enc, pipes.linear, [s.bMm0, proj.mm2W, proj.mm2B, s.bOut, s.uMm2], Math.ceil(projectionDim / 64), numTokens);
  enc.copyBufferToBuffer(s.bOut, 0, s.bRead, 0, outBytes);
}

/** Allocate intermediate GPU scratch + uniform buffers for a ViT run; destroys partial buffers on error. */
export function allocateVitScratch(
  device: GPUDevice,
  config: VitConfig,
  hasPosEmbed: boolean,
  n: number,
  numTokens: number,
  outBytes: number,
): VitScratchPool {
  const { embedDim, nHeads, headDim, ffnDim, eps, mergeSize, projectionDim, patchDim, mergerHiddenDim } = config;
  const mergedDim = mergeSize * mergeSize * embedDim;
  const all: GPUBuffer[] = [];
  const allocStorage = (bytes: number, extraUsage = 0): GPUBuffer => {
    const size = Math.max(16, Math.ceil(bytes / 16) * 16);
    const buf = device.createBuffer({ size, usage: 0x80 | 0x08 | extraUsage });
    all.push(buf);
    return buf;
  };
  const uploadUniform = (words: Uint32Array<ArrayBuffer>): GPUBuffer => {
    const size = Math.max(16, Math.ceil(words.byteLength / 16) * 16);
    const buf = device.createBuffer({ size, usage: 0x40 | 0x08 }); // UNIFORM | COPY_DST
    device.queue.writeBuffer(buf, 0, words);
    all.push(buf);
    return buf;
  };

  try {
    const bPatches = allocStorage(n * patchDim * 4);
    const bCos = allocStorage(n * headDim * 4);
    const bSin = allocStorage(n * headDim * 4);
    const bX = allocStorage(n * embedDim * 4);
    const bH = allocStorage(n * embedDim * 4);
    const bQkv = allocStorage(n * 3 * embedDim * 4);
    const bQ = allocStorage(n * embedDim * 4);
    const bK = allocStorage(n * embedDim * 4);
    const bV = allocStorage(n * embedDim * 4);
    const bAtt = allocStorage(n * embedDim * 4);
    const bAttFlat = allocStorage(n * embedDim * 4);
    const bFfn = allocStorage(n * ffnDim * 4);
    const bMm0 = allocStorage(numTokens * mergerHiddenDim * 4);
    const bOut = allocStorage(outBytes, 0x04); // COPY_SRC
    const bRead = device.createBuffer({ size: Math.max(16, Math.ceil(outBytes / 16) * 16), usage: 0x01 | 0x08 }); // MAP_READ | COPY_DST
    all.push(bRead);

    const uPatch = uploadUniform(vitPatchParams(n, patchDim, embedDim, hasPosEmbed));
    const uLn = uploadUniform(new Uint32Array([n, embedDim, f32Bits(eps), 0]));
    const uQkv = uploadUniform(new Uint32Array([n, embedDim, 3 * embedDim, 0]));
    const uRope = uploadUniform(new Uint32Array([n, nHeads, headDim, 0]));
    const uAttn = uploadUniform(vitAttnParams(n, nHeads, headDim));
    const uOutRes = uploadUniform(new Uint32Array([n, embedDim, embedDim, 2]));
    const uFfnUp = uploadUniform(new Uint32Array([n, embedDim, ffnDim, 1]));
    const uFfnDown = uploadUniform(new Uint32Array([n, ffnDim, embedDim, 2]));
    const uMm0 = uploadUniform(new Uint32Array([numTokens, mergedDim, mergerHiddenDim, 1]));
    const uMm2 = uploadUniform(new Uint32Array([numTokens, mergerHiddenDim, projectionDim, 0]));

    return {
      n, numTokens, outBytes, all,
      bPatches, bCos, bSin, bX, bH, bQkv, bQ, bK, bV, bAtt, bAttFlat, bFfn, bMm0, bOut, bRead,
      uPatch, uLn, uQkv, uRope, uAttn, uOutRes, uFfnUp, uFfnDown, uMm0, uMm2,
    };
  } catch (err) {
    for (const buf of all) {
      try { buf.destroy(); } catch (destroyErr) { console.warn(`vision scratch alloc cleanup failed: ${String(destroyErr)}`); }
    }
    all.length = 0;
    throw err;
  }
}

/** Destroy every GPU buffer in a ViT scratch pool. */
export function destroyVitScratch(scratch: VitScratchPool | null): void {
  if (!scratch) return;
  for (const buf of scratch.all) {
    try { buf.destroy(); } catch (err) { console.warn(`vision scratch destroy failed: ${String(err)}`); }
  }
  scratch.all.length = 0;
}
