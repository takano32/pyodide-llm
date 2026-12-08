// gpu/moe.ts (T836.4.2): WebGPU Sparse MoE buffer allocation, pipeline compilation, and per-layer pass dispatch.
import { ENGINE } from "../shaders/engine.ts";
import { ergoMoeRouterParams, moeDownParams, moeExpertParams, moeRouterParams } from "../shaders/moe.ts";
import { STORAGE, bind, buffer, pipelineOf, uniform } from "./device.ts";
import type { Bound, Model, Pass } from "./device.ts";
import type { Moe } from "../contracts/form.ts";

export type MoeGpuState = {
  moe: Moe;
  dim: number;
  batch: number;
  routerPipe: GPUComputePipeline;
  ergoRouter: boolean;
  emptyBias: GPUBuffer | null;
  gateUpPipe: GPUComputePipeline;
  downAccumPipe: GPUComputePipeline;
  topkIdx: GPUBuffer;
  topkWeight: GPUBuffer;
  expertHidden: GPUBuffer;
  moeOut: GPUBuffer;
};

function moeScratchSizes(moe: Moe, dim: number, batch: number) {
  return {
    topkBytes: Math.max(16, batch * moe.top_k * 4),
    hiddenBytes: Math.max(16, batch * moe.top_k * moe.expert_dim * 4),
    outBytes: Math.max(16, batch * dim * 4),
  };
}

/** Scratch buffer bytes required for Sparse MoE GPU execution of up to `batch` tokens. */
export function moeBufferBytes(moe: Moe, dim: number, batch: number): number {
  const { topkBytes, hiddenBytes, outBytes } = moeScratchSizes(moe, dim, batch);
  return topkBytes * 2 + hiddenBytes + outBytes;
}

/** Compile Sparse MoE WGSL pipelines and allocate scratch GPU buffers for a model. */
export async function prepareMoe(m: Model, moe: Moe, batch = m.plan.batch): Promise<MoeGpuState> {
  const { dim, activation } = m.plan;
  const ergoRouter = moe.router === "sigmoid";
  const [routerPipe, gateUpPipe, downAccumPipe] = await Promise.all([
    pipelineOf(m, ergoRouter ? ENGINE.ERGO_MOE_ROUTER_TOPK : ENGINE.MOE_ROUTER_TOPK),
    pipelineOf(m, ENGINE.moeExpertGateUpShader({ activation: activation === "gelu_erf" ? "gelu" : activation })),
    pipelineOf(m, ENGINE.MOE_EXPERT_DOWN_ACCUM),
  ]);
  const { topkBytes, hiddenBytes, outBytes } = moeScratchSizes(moe, dim, batch);
  return {
    moe,
    dim,
    batch,
    routerPipe,
    ergoRouter,
    emptyBias: ergoRouter ? buffer(m, Math.max(16, moe.experts * 4), STORAGE) : null,
    gateUpPipe,
    downAccumPipe,
    topkIdx: buffer(m, topkBytes, STORAGE),
    topkWeight: buffer(m, topkBytes, STORAGE),
    expertHidden: buffer(m, hiddenBytes, STORAGE),
    moeOut: buffer(m, outBytes, STORAGE),
  };
}

/** Build the ordered WebGPU compute passes for one layer's Sparse MoE FFN (router -> gate/up -> down+accum). */
export function moePasses(
  m: Model,
  state: MoeGpuState,
  opts: {
    layer: number;
    tokens: number;
    xBuf: GPUBuffer;
    routerBuf: GPUBuffer;
    biasBuf?: GPUBuffer;
    w1Buf: Bound;
    w2Buf: Bound;
    w3Buf: Bound;
    outBuf: GPUBuffer;
    addResidual: boolean;
  },
): Pass[] {
  const { moe, dim } = state;
  const { layer, tokens, xBuf, routerBuf, biasBuf, w1Buf, w2Buf, w3Buf, outBuf, addResidual } = opts;
  if (tokens > state.batch) throw new Error(`moePasses tokens (${tokens}) exceeds allocated batch (${state.batch}).`);
  const rp = state.ergoRouter
    ? uniform(m, ergoMoeRouterParams(dim, moe.experts, moe.top_k, moe.norm_topk, layer * moe.experts * dim, dim, tokens, Boolean(biasBuf), moe.routed_scaling_factor ?? 1))
    : uniform(m, moeRouterParams(dim, moe.experts, moe.top_k, moe.norm_topk, layer * moe.experts * dim, dim, tokens));
  const ep = uniform(m, moeExpertParams(dim, moe.expert_dim, moe.experts, moe.top_k, moe.experts * moe.expert_dim * dim, dim, tokens, layer));
  const dp = uniform(m, moeDownParams(dim, moe.expert_dim, moe.experts, moe.top_k, dim, addResidual, tokens, layer));

  const routerPass: Pass = [
    state.routerPipe,
    bind(m, state.routerPipe, (() => {
      const bias = biasBuf ?? state.emptyBias;
      return state.ergoRouter && bias ? [xBuf, routerBuf, bias, state.topkIdx, state.topkWeight, rp] : [xBuf, routerBuf, state.topkIdx, state.topkWeight, rp];
    })()),
    tokens,
    1,
  ];
  const gateUpPass: Pass = [
    state.gateUpPipe,
    bind(m, state.gateUpPipe, [xBuf, w1Buf, w3Buf, state.topkIdx, state.expertHidden, ep]),
    Math.ceil(moe.expert_dim / 64),
    tokens * moe.top_k,
  ];
  const downAccumPass: Pass = [
    state.downAccumPipe,
    bind(m, state.downAccumPipe, [state.expertHidden, w2Buf, state.topkIdx, state.topkWeight, outBuf, dp]),
    Math.ceil(dim / 64),
    tokens,
  ];
  return [routerPass, gateUpPass, downAccumPass];
}
