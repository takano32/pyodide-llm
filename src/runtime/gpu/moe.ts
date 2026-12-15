// gpu/moe.ts (T836.4.2, T1813): WebGPU Sparse MoE buffer allocation, pipeline compilation,
// boundary/dimension validation, buffer cleanup, and per-layer pass dispatch.
import type { Moe } from "../contracts/form.ts";
import { ENGINE } from "../shaders/engine.ts";
import { GPT_OSS_SWIGLU_ALPHA, ergoMoeRouterParams, moeDownParams, moeExpertParams, moeRouterParams } from "../shaders/moe.ts";
import type { Bound, Model, Pass } from "./device.ts";
import { STORAGE, bind, buffer, pipelineOf, uniform } from "./device.ts";

/** WebGPU guaranteed minimum for `maxComputeWorkgroupsPerDimension`. */
export const MOE_MAX_WORKGROUPS_PER_DIM = 65535;
const MAX_U32 = 0xffff_ffff;
const MIN_STORAGE_BUFFER_BYTES = 16;

export type DestroyableBuffer = {
  destroy(): void;
};

export type MoeScratchBuffers = {
  emptyBias: DestroyableBuffer | null;
  topkIdx: DestroyableBuffer;
  topkWeight: DestroyableBuffer;
  expertHidden: DestroyableBuffer;
  moeOut: DestroyableBuffer;
};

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

export type MoeDispatchGrid = {
  router: readonly [number, number];
  gateUp: readonly [number, number];
  downAccum: readonly [number, number];
};

function assertPositiveSafeInt(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`Invalid MoE ${label}: expected positive integer, got ${String(value)}.`);
  }
}

function assertNonNegativeSafeInt(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`Invalid MoE ${label}: expected non-negative integer, got ${String(value)}.`);
  }
}

function assertWorkgroupCount(count: number, label: string): void {
  if (!Number.isSafeInteger(count) || count < 1 || count > MOE_MAX_WORKGROUPS_PER_DIM) {
    throw new Error(
      `MoE ${label} workgroups (${String(count)}) out of WebGPU bounds [1, ${MOE_MAX_WORKGROUPS_PER_DIM}].`,
    );
  }
}

/** Validate Sparse MoE dimensions and numerical parameters before buffer allocation or dispatch. */
export function validateMoeConfig(moe: Moe, dim: number, batch: number): void {
  assertPositiveSafeInt(moe.experts, "experts");
  assertPositiveSafeInt(moe.top_k, "top_k");
  if (moe.top_k > moe.experts) {
    throw new Error(`Invalid MoE top_k (${moe.top_k}): exceeds experts (${moe.experts}).`);
  }
  assertPositiveSafeInt(moe.expert_dim, "expert_dim");
  assertPositiveSafeInt(dim, "dim");
  assertPositiveSafeInt(batch, "batch");
  if (moe.routed_scaling_factor !== undefined && !Number.isFinite(moe.routed_scaling_factor)) {
    throw new Error(`Invalid MoE routed_scaling_factor: expected finite number, got ${String(moe.routed_scaling_factor)}.`);
  }
  if (moe.swiglu_limit !== undefined && (!Number.isFinite(moe.swiglu_limit) || moe.swiglu_limit <= 0)) {
    throw new Error(`Invalid MoE swiglu_limit: expected positive finite number, got ${String(moe.swiglu_limit)}.`);
  }
  if (moe.swiglu_alpha !== undefined && (!Number.isFinite(moe.swiglu_alpha) || moe.swiglu_alpha <= 0)) {
    throw new Error(`Invalid MoE swiglu_alpha: expected positive finite number, got ${String(moe.swiglu_alpha)}.`);
  }
}

function moeScratchSizes(moe: Moe, dim: number, batch: number): {
  topkBytes: number;
  hiddenBytes: number;
  outBytes: number;
} {
  validateMoeConfig(moe, dim, batch);
  const topkBytes = Math.max(MIN_STORAGE_BUFFER_BYTES, batch * moe.top_k * 4);
  const hiddenBytes = Math.max(MIN_STORAGE_BUFFER_BYTES, batch * moe.top_k * moe.expert_dim * 4);
  const outBytes = Math.max(MIN_STORAGE_BUFFER_BYTES, batch * dim * 4);
  if (!Number.isSafeInteger(topkBytes) || !Number.isSafeInteger(hiddenBytes) || !Number.isSafeInteger(outBytes)) {
    throw new Error("MoE scratch buffer byte size overflows safe integer range.");
  }
  return { topkBytes, hiddenBytes, outBytes };
}

/** Scratch buffer bytes required for Sparse MoE GPU execution of up to `batch` tokens. */
export function moeBufferBytes(moe: Moe, dim: number, batch: number): number {
  const { topkBytes, hiddenBytes, outBytes } = moeScratchSizes(moe, dim, batch);
  const total = topkBytes * 2 + hiddenBytes + outBytes;
  if (!Number.isSafeInteger(total)) {
    throw new Error("MoE total scratch buffer size overflows safe integer range.");
  }
  return total;
}

/** Compute and validate WebGPU compute dispatch grids for router, gate/up, and down+accum passes. */
export function moeDispatchGrid(
  state: Pick<MoeGpuState, "moe" | "dim" | "batch">,
  tokens: number,
): MoeDispatchGrid {
  validateMoeConfig(state.moe, state.dim, state.batch);
  assertPositiveSafeInt(tokens, "tokens");
  if (tokens > state.batch) {
    throw new Error(`moePasses tokens (${tokens}) exceeds allocated batch (${state.batch}).`);
  }
  const gateUpX = Math.ceil(state.moe.expert_dim / 64);
  const gateUpY = tokens * state.moe.top_k;
  const downAccumX = Math.ceil(state.dim / 64);

  assertWorkgroupCount(tokens, "router.x");
  assertWorkgroupCount(gateUpX, "gateUp.x");
  assertWorkgroupCount(gateUpY, "gateUp.y");
  assertWorkgroupCount(downAccumX, "downAccum.x");
  assertWorkgroupCount(tokens, "downAccum.y");

  return {
    router: [tokens, 1],
    gateUp: [gateUpX, gateUpY],
    downAccum: [downAccumX, tokens],
  };
}

/** Safely destroy all scratch GPU buffers owned by a MoeGpuState. */
export function destroyMoe(state: MoeScratchBuffers | null | undefined): void {
  if (!state) return;
  const buffers: readonly (DestroyableBuffer | null | undefined)[] = [
    state.emptyBias,
    state.topkIdx,
    state.topkWeight,
    state.expertHidden,
    state.moeOut,
  ];
  for (const buf of buffers) {
    if (!buf) continue;
    try {
      buf.destroy();
    } catch (error) {
      console.warn(`gpu/moe: failed to destroy scratch buffer (${String(error)})`);
    }
  }
}

/** Compile Sparse MoE WGSL pipelines and allocate scratch GPU buffers for a model. */
export async function prepareMoe(m: Model, moe: Moe, batch = m.plan.batch): Promise<MoeGpuState> {
  const { dim, activation } = m.plan;
  const { topkBytes, hiddenBytes, outBytes } = moeScratchSizes(moe, dim, batch);
  const ergoRouter = moe.router === "sigmoid";
  const gateUpActivation = moe.swiglu_limit !== undefined ? "gpt_oss_swiglu" : activation === "gelu_erf" ? "gelu" : activation;
  const [routerPipe, gateUpPipe, downAccumPipe] = await Promise.all([
    pipelineOf(m, ergoRouter ? ENGINE.ERGO_MOE_ROUTER_TOPK : ENGINE.MOE_ROUTER_TOPK),
    pipelineOf(m, ENGINE.moeExpertGateUpShader({ activation: gateUpActivation })),
    pipelineOf(m, ENGINE.MOE_EXPERT_DOWN_ACCUM),
  ]);

  const allocated: GPUBuffer[] = [];
  const allocateTracked = (size: number): GPUBuffer => {
    const b = buffer(m, size, STORAGE);
    allocated.push(b);
    return b;
  };
  try {
    const emptyBias = allocateTracked(Math.max(MIN_STORAGE_BUFFER_BYTES, moe.experts * 4));
    const topkIdx = allocateTracked(topkBytes);
    const topkWeight = allocateTracked(topkBytes);
    const expertHidden = allocateTracked(hiddenBytes);
    const moeOut = allocateTracked(outBytes);
    return {
      moe,
      dim,
      batch,
      routerPipe,
      ergoRouter,
      emptyBias,
      gateUpPipe,
      downAccumPipe,
      topkIdx,
      topkWeight,
      expertHidden,
      moeOut,
    };
  } catch (error) {
    for (const buf of allocated) {
      const ownedIdx = m.owned.indexOf(buf);
      if (ownedIdx >= 0) m.owned.splice(ownedIdx, 1);
      try {
        buf.destroy();
      } catch (destroyError) {
        console.warn(`gpu/moe: cleanup after failed allocation threw (${String(destroyError)})`);
      }
    }
    throw error;
  }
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
    b1Buf?: GPUBuffer;
    b2Buf?: GPUBuffer;
    b3Buf?: GPUBuffer;
    outBuf: GPUBuffer;
    addResidual: boolean;
  },
): Pass[] {
  const { moe, dim } = state;
  const { layer, tokens, xBuf, routerBuf, biasBuf, w1Buf, w2Buf, w3Buf, b1Buf, b2Buf, b3Buf, outBuf, addResidual } = opts;
  assertNonNegativeSafeInt(layer, "layer");
  const grid = moeDispatchGrid(state, tokens);

  const routerLayerOffset = layer * moe.experts * dim;
  const expertLayerStride = moe.experts * moe.expert_dim * dim;
  if (!Number.isSafeInteger(routerLayerOffset) || routerLayerOffset > MAX_U32) {
    throw new Error(`MoE router layer offset (${String(routerLayerOffset)}) exceeds WebGPU u32 range.`);
  }
  if (!Number.isSafeInteger(expertLayerStride) || expertLayerStride > MAX_U32) {
    throw new Error(`MoE expert layer stride (${String(expertLayerStride)}) exceeds WebGPU u32 range.`);
  }
  const scalingFactor = moe.routed_scaling_factor ?? 1;
  if (!Number.isFinite(scalingFactor)) {
    throw new Error(`Invalid MoE routed_scaling_factor: expected finite number, got ${String(scalingFactor)}.`);
  }
  const fallbackBias = state.emptyBias;
  if (!fallbackBias && (!biasBuf || !b1Buf || !b2Buf || !b3Buf)) {
    throw new Error("MoE passes require either explicit bias buffers or an allocated emptyBias buffer.");
  }
  const hasExpertGateUpBias = Boolean(b1Buf && b3Buf);
  const hasExpertDownBias = Boolean(b2Buf);
  const swigluLimit = moe.swiglu_limit ?? 7.0;
  const swigluAlpha = moe.swiglu_alpha ?? GPT_OSS_SWIGLU_ALPHA;

  const rp = state.ergoRouter
    ? uniform(
        m,
        ergoMoeRouterParams(
          dim,
          moe.experts,
          moe.top_k,
          moe.norm_topk,
          routerLayerOffset,
          dim,
          tokens,
          Boolean(biasBuf),
          scalingFactor,
        ),
      )
    : uniform(m, moeRouterParams(dim, moe.experts, moe.top_k, moe.norm_topk, routerLayerOffset, dim, tokens, Boolean(biasBuf)));
  const ep = uniform(
    m,
    moeExpertParams(dim, moe.expert_dim, moe.experts, moe.top_k, expertLayerStride, dim, tokens, layer, hasExpertGateUpBias, swigluLimit, swigluAlpha),
  );
  const dp = uniform(
    m,
    moeDownParams(dim, moe.expert_dim, moe.experts, moe.top_k, dim, addResidual, tokens, layer, hasExpertDownBias),
  );

  const routerBias = biasBuf ?? fallbackBias;
  const b1 = b1Buf ?? fallbackBias;
  const b2 = b2Buf ?? fallbackBias;
  const b3 = b3Buf ?? fallbackBias;
  if (!routerBias || !b1 || !b2 || !b3) {
    throw new Error("MoE passes missing fallback bias buffer.");
  }

  const routerPass: Pass = [
    state.routerPipe,
    bind(
      m,
      state.routerPipe,
      state.ergoRouter
        ? [xBuf, routerBuf, routerBias, state.topkIdx, state.topkWeight, rp]
        : [xBuf, routerBuf, state.topkIdx, state.topkWeight, rp, routerBias],
    ),
    grid.router[0],
    grid.router[1],
  ];
  const gateUpPass: Pass = [
    state.gateUpPipe,
    bind(m, state.gateUpPipe, [xBuf, w1Buf, w3Buf, state.topkIdx, state.expertHidden, ep, b1, b3]),
    grid.gateUp[0],
    grid.gateUp[1],
  ];
  const downAccumPass: Pass = [
    state.downAccumPipe,
    bind(m, state.downAccumPipe, [state.expertHidden, w2Buf, state.topkIdx, state.topkWeight, outBuf, dp, b2]),
    grid.downAccum[0],
    grid.downAccum[1],
  ];
  return [routerPass, gateUpPass, downAccumPass];
}
