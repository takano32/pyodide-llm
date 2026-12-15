// T1436: Next-gen benchmark section definitions & per-kernel runners split from src/runtime/benchmark/nextgen.ts.
import { errorMessage } from "../failure.ts";
import { ergoMoeLayerCpu } from "../forward/ergo.ts";
import { aggregateKeyBlocksCpu, selectSparseBlocksCpu, sparseAttentionCpu } from "../forward/sparse-attn.ts";
import {
  ERGO_MOE_ROUTER_TOPK,
  MOE_EXPERT_DOWN_ACCUM,
  moeExpertGateUpShader,
} from "../shaders/moe.ts";
import { MXFP4_MATVEC, matvecMxfp4LikeCpu, mxfp4Params } from "../shaders/mxfp4.ts";
import {
  SPARSE_BLOCK_INDEXER,
  SPARSE_FLASH_ATTN,
  sparseAttnParams,
  sparseIndexerParams,
} from "../shaders/sparse-attn.ts";
import {
  VIT_ATTN,
  VIT_PATCH_EMBED,
  vitAttnLikeCpu,
  vitAttnParams,
  vitPatchEmbedLikeCpu,
  vitPatchParams,
} from "../shaders/vit.ts";
import type { NextgenRow } from "../contracts/benchmark.ts";
import {
  STORAGE_BIT,
  UNIFORM_BIT,
  fillPattern,
  makeRow,
  measureCpu,
  runGpuDispatches,
} from "./nextgen-format.ts";
import type { GpuHandle } from "./nextgen-format.ts";

export type NextgenCaseContext = {
  handle: GpuHandle | undefined;
  gpuNoneReason: string | undefined;
  rounds: number;
  now: () => number;
  timeoutMs?: number;
};

export async function benchMxfp4(ctx: NextgenCaseContext): Promise<NextgenRow> {
  const { handle, gpuNoneReason, rounds, now, timeoutMs } = ctx;
  const r = 512;
  const c = 512;
  const blocksPerRow = c / 32;
  const blocks = new Uint32Array(r * blocksPerRow * 4).fill(0x12345678);
  const scales = new Uint32Array(Math.ceil((r * blocksPerRow) / 4)).fill(0x7f7f7f7f);
  const x = fillPattern(c, 0.05);
  const y = new Float32Array(r);
  const params = mxfp4Params(r, c, 1, false);
  const flops = 2 * r * c;
  let cpuMs: number | undefined;
  let cpuErr: string | undefined;
  try {
    cpuMs = measureCpu(() => matvecMxfp4LikeCpu(blocks, scales, x, r, c), rounds, now);
  } catch (e) {
    cpuErr = errorMessage(e);
  }
  let gpuMs: number | undefined;
  let gpuErr: string | undefined;
  if (handle) {
    try {
      gpuMs = await runGpuDispatches(
        handle.device,
        [{
          code: MXFP4_MATVEC,
          buffers: [
            { data: blocks, usage: STORAGE_BIT },
            { data: scales, usage: STORAGE_BIT },
            { data: x, usage: STORAGE_BIT },
            { data: y, usage: STORAGE_BIT },
            { data: params, usage: UNIFORM_BIT },
          ],
          workgroups: [Math.ceil(r / 64), 1, 1],
        }],
        rounds,
        now,
        timeoutMs,
      );
    } catch (e) {
      gpuErr = errorMessage(e);
    }
  }
  return (makeRow("mxfp4", "MXFP4 decode matvec", `${r}×${c}`, flops, cpuMs, cpuErr, gpuMs, gpuNoneReason, gpuErr));
}

export async function benchErgoMoe(ctx: NextgenCaseContext): Promise<NextgenRow> {
  const { handle, gpuNoneReason, rounds, now, timeoutMs } = ctx;
  const dim = 256;
  const expertDim = 512;
  const experts = 16;
  const topK = 2;
  const x = fillPattern(dim, 0.03);
  const routerW = fillPattern(experts * dim, 0.02);
  const routerBias = fillPattern(experts, 0.01);
  const expertW1 = fillPattern(experts * expertDim * dim, 0.01);
  const expertW2 = fillPattern(experts * dim * expertDim, 0.01);
  const expertW3 = fillPattern(experts * expertDim * dim, 0.01);
  const topkIdx = new Uint32Array(topK);
  const topkWeight = new Float32Array(topK);
  const hiddenBuf = new Float32Array(topK * expertDim);
  const outBuf = new Float32Array(dim);
  const flops = 2 * experts * dim + topK * 3 * 2 * dim * expertDim;

  let cpuMs: number | undefined;
  let cpuErr: string | undefined;
  try {
    cpuMs = measureCpu(
      () =>
        ergoMoeLayerCpu({
          x,
          layerIdx: 1,
          dim,
          expertDim,
          experts,
          topK,
          denseLayers: [0],
          routerW,
          routerBias,
          expertW1,
          expertW2,
          expertW3,
        }),
      rounds,
      now,
    );
  } catch (e) {
    cpuErr = errorMessage(e);
  }

  let gpuMs: number | undefined;
  let gpuErr: string | undefined;
  if (handle) {
    try {
      const routerParams = new Uint32Array(12);
      routerParams[0] = dim;
      routerParams[1] = experts;
      routerParams[2] = topK;
      routerParams[3] = 1; // norm_topk
      routerParams[4] = 0; // layer_offset
      routerParams[5] = dim; // x_stride
      routerParams[6] = 1; // tokens
      routerParams[7] = 1; // has_bias
      new Float32Array(routerParams.buffer, 32, 1)[0] = 1.0; // scaling_factor

      const gateParams = new Uint32Array([dim, expertDim, experts, topK, 0, dim, 1, 0, 0, 0, 0, 0]);
      const downParams = new Uint32Array([dim, expertDim, experts, topK, dim, 0, 1, 0, 0, 0, 0, 0]);
      const dummyBias = new Float32Array(4);

      gpuMs = await runGpuDispatches(
        handle.device,
        [
          {
            code: ERGO_MOE_ROUTER_TOPK,
            buffers: [
              { data: x, usage: STORAGE_BIT },
              { data: routerW, usage: STORAGE_BIT },
              { data: routerBias, usage: STORAGE_BIT },
              { data: topkIdx, usage: STORAGE_BIT },
              { data: topkWeight, usage: STORAGE_BIT },
              { data: routerParams, usage: UNIFORM_BIT },
            ],
            workgroups: [1, 1, 1],
          },
          {
            code: moeExpertGateUpShader({ activation: "silu" }),
            buffers: [
              { data: x, usage: STORAGE_BIT },
              { data: expertW1, usage: STORAGE_BIT },
              { data: expertW3, usage: STORAGE_BIT },
              { data: topkIdx, usage: STORAGE_BIT },
              { data: hiddenBuf, usage: STORAGE_BIT },
              { data: gateParams, usage: UNIFORM_BIT },
              { data: dummyBias, usage: STORAGE_BIT },
              { data: dummyBias, usage: STORAGE_BIT },
            ],
            workgroups: [Math.ceil(expertDim / 64), topK, 1],
          },
          {
            code: MOE_EXPERT_DOWN_ACCUM,
            buffers: [
              { data: hiddenBuf, usage: STORAGE_BIT },
              { data: expertW2, usage: STORAGE_BIT },
              { data: topkIdx, usage: STORAGE_BIT },
              { data: topkWeight, usage: STORAGE_BIT },
              { data: outBuf, usage: STORAGE_BIT },
              { data: downParams, usage: UNIFORM_BIT },
              { data: dummyBias, usage: STORAGE_BIT },
            ],
            workgroups: [Math.ceil(dim / 64), 1, 1],
          },
        ],
        rounds,
        now,
        timeoutMs,
      );
    } catch (e) {
      gpuErr = errorMessage(e);
    }
  }
  return makeRow(
      "ergo-moe",
      "Ergo Sparse MoE",
      `${experts}×${expertDim} (top-${topK})`,
      flops,
      cpuMs,
      cpuErr,
      gpuMs,
      gpuNoneReason,
      gpuErr,
    );
}

export async function benchSparseAttention(ctx: NextgenCaseContext): Promise<NextgenRow> {
  const { handle, gpuNoneReason, rounds, now, timeoutMs } = ctx;
  const nHeads = 8;
  const nKvHeads = 2;
  const headSize = 64;
  const seqLen = 256;
  const pos = seqLen - 1;
  const blockSize = 4;
  const topBlocks = 8;
  const numBlocks = Math.ceil((pos + 1) / blockSize);
  const indexHeads = 2;
  const indexDim = 32;

  const qIndex = fillPattern(indexHeads * indexDim, 0.04);
  const kIndex = fillPattern(seqLen * indexDim, 0.04);
  const kBlocks = aggregateKeyBlocksCpu(kIndex, pos, indexDim, blockSize);
  const q = fillPattern(nHeads * headSize, 0.03);
  const keys = fillPattern(nKvHeads * seqLen * headSize, 0.03);
  const values = fillPattern(nKvHeads * seqLen * headSize, 0.03);
  const blockScores = new Float32Array(numBlocks);
  const selectedGpu = new Uint32Array(topBlocks);
  for (let i = 0; i < topBlocks; i++) selectedGpu[i] = i;
  const attnOut = new Float32Array(nHeads * headSize);
  const flops =
    2 * numBlocks * indexHeads * indexDim +
    2 * nHeads * topBlocks * blockSize * headSize * 2;

  let cpuMs: number | undefined;
  let cpuErr: string | undefined;
  try {
    cpuMs = measureCpu(
      () => {
        const agg = aggregateKeyBlocksCpu(kIndex, pos, indexDim, blockSize);
        const selectedBlocks = selectSparseBlocksCpu(qIndex, agg, numBlocks, indexHeads, indexDim, topBlocks);
        return sparseAttentionCpu({
          q,
          keys,
          values,
          selectedBlocks,
          pos,
          seqLen,
          nHeads,
          nKvHeads,
          headSize,
          blockSize,
        });
      },
      rounds,
      now,
    );
  } catch (e) {
    cpuErr = errorMessage(e);
  }

  let gpuMs: number | undefined;
  let gpuErr: string | undefined;
  if (handle) {
    try {
      gpuMs = await runGpuDispatches(
        handle.device,
        [
          {
            code: SPARSE_BLOCK_INDEXER,
            buffers: [
              { data: qIndex, usage: STORAGE_BIT },
              { data: kBlocks, usage: STORAGE_BIT },
              { data: blockScores, usage: STORAGE_BIT },
              { data: sparseIndexerParams(numBlocks, indexHeads, indexDim, topBlocks), usage: UNIFORM_BIT },
            ],
            workgroups: [Math.ceil(numBlocks / 64), 1, 1],
          },
          {
            code: SPARSE_FLASH_ATTN,
            buffers: [
              { data: q, usage: STORAGE_BIT },
              { data: keys, usage: STORAGE_BIT },
              { data: values, usage: STORAGE_BIT },
              { data: selectedGpu, usage: STORAGE_BIT },
              { data: attnOut, usage: STORAGE_BIT },
              {
                data: sparseAttnParams(nHeads, nKvHeads, headSize, seqLen, pos, blockSize, topBlocks),
                usage: UNIFORM_BIT,
              },
            ],
            workgroups: [Math.ceil(headSize / 64), nHeads, 1],
          },
        ],
        rounds,
        now,
        timeoutMs,
      );
    } catch (e) {
      gpuErr = errorMessage(e);
    }
  }
  return makeRow(
      "sparse-attn",
      "Sparse Attention",
      `${seqLen} ctx · top-${topBlocks}×${blockSize}`,
      flops,
      cpuMs,
      cpuErr,
      gpuMs,
      gpuNoneReason,
      gpuErr,
    );
}

export async function benchVitEncoder(ctx: NextgenCaseContext): Promise<NextgenRow> {
  const { handle, gpuNoneReason, rounds, now, timeoutMs } = ctx;
  const numPatches = 64;
  const patchDim = 192;
  const embedDim = 256;
  const nHeads = 4;
  const headDim = 64;

  const patches = fillPattern(numPatches * patchDim, 0.02);
  const patchW = fillPattern(embedDim * patchDim, 0.02);
  const patchB = fillPattern(embedDim, 0.01);
  const posEmbed = fillPattern(numPatches * embedDim, 0.01);
  const embedOut = new Float32Array(numPatches * embedDim);
  const q = fillPattern(nHeads * numPatches * headDim, 0.02);
  const k = fillPattern(nHeads * numPatches * headDim, 0.02);
  const v = fillPattern(nHeads * numPatches * headDim, 0.02);
  const attnOut = new Float32Array(nHeads * numPatches * headDim);
  const flops =
    2 * numPatches * patchDim * embedDim +
    2 * nHeads * numPatches * numPatches * headDim * 2;

  let cpuMs: number | undefined;
  let cpuErr: string | undefined;
  try {
    cpuMs = measureCpu(
      () => {
        vitPatchEmbedLikeCpu(patches, patchW, patchB, posEmbed, numPatches, patchDim, embedDim);
        return vitAttnLikeCpu(q, k, v, numPatches, nHeads, headDim);
      },
      rounds,
      now,
    );
  } catch (e) {
    cpuErr = errorMessage(e);
  }

  let gpuMs: number | undefined;
  let gpuErr: string | undefined;
  if (handle) {
    try {
      gpuMs = await runGpuDispatches(
        handle.device,
        [
          {
            code: VIT_PATCH_EMBED,
            buffers: [
              { data: patches, usage: STORAGE_BIT },
              { data: patchW, usage: STORAGE_BIT },
              { data: patchB, usage: STORAGE_BIT },
              { data: posEmbed, usage: STORAGE_BIT },
              { data: embedOut, usage: STORAGE_BIT },
              { data: vitPatchParams(numPatches, patchDim, embedDim, true), usage: UNIFORM_BIT },
            ],
            workgroups: [Math.ceil(embedDim / 64), numPatches, 1],
          },
          {
            code: VIT_ATTN,
            buffers: [
              { data: q, usage: STORAGE_BIT },
              { data: k, usage: STORAGE_BIT },
              { data: v, usage: STORAGE_BIT },
              { data: attnOut, usage: STORAGE_BIT },
              { data: vitAttnParams(numPatches, nHeads, headDim), usage: UNIFORM_BIT },
            ],
            workgroups: [Math.ceil(headDim / 64), numPatches, nHeads],
          },
        ],
        rounds,
        now,
        timeoutMs,
      );
    } catch (e) {
      gpuErr = errorMessage(e);
    }
  }
  return makeRow(
      "vit",
      "ViT patch + attn",
      `${numPatches} patches · ${embedDim}d`,
      flops,
      cpuMs,
      cpuErr,
      gpuMs,
      gpuNoneReason,
      gpuErr,
    );
}
