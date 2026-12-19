// gpu/moe.ts (T836.4.2, T1813): WebGPU Sparse MoE buffer allocation, pipeline compilation,
// boundary/dimension validation, buffer cleanup, and per-layer pass dispatch.
import type { Moe } from "../contracts/form.ts";
import { ENGINE } from "../shaders/engine.ts";
import { GPT_OSS_SWIGLU_ALPHA, MOE_INDIRECT_BUFFER_BYTES, MOE_INDIRECT_DOWN_ACCUM_OFFSET, MOE_INDIRECT_GATE_UP_OFFSET, ergoMoeRouterParams, moeDownParams, moeExpertParams, moeIndirectArgsParams, moeRouterParams, moeSharedDownParams, moeSharedGateUpParams } from "../shaders/moe.ts";
import { moeSigmoidGroupTopkParams } from "../shaders/extended-kernels-2.ts";
import type { Bound, Model, Pass } from "./device.ts";
import { COPY_DST, COPY_SRC, INDIRECT, STORAGE, bind, buffer, pipelineOf, uniform } from "./device.ts";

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
  sharedHidden?: DestroyableBuffer | null;
};

export type MoeGpuState = {
  moe: Moe;
  dim: number;
  batch: number;
  routerPipe: GPUComputePipeline;
  ergoRouter: boolean;
  groupRouterPipe?: GPUComputePipeline;
  emptyBias: GPUBuffer | null;
  gateUpPipe: GPUComputePipeline;
  downAccumPipe: GPUComputePipeline;
  sharedGateUpPipe?: GPUComputePipeline;
  sharedDownAccumPipe?: GPUComputePipeline;
  topkIdx: GPUBuffer;
  topkWeight: GPUBuffer;
  expertHidden: GPUBuffer;
  moeOut: GPUBuffer;
  sharedHidden?: GPUBuffer;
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
    state.sharedHidden,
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
  const useGroupRouter = ergoRouter && (moe.n_group ?? 0) > 1 && (moe.topk_group ?? 0) > 0;
  let gateUpActivation: "silu" | "gelu" | "relu2" | "gpt_oss_swiglu";
  if (moe.swiglu_limit !== undefined) gateUpActivation = "gpt_oss_swiglu";
  else if (activation === "gelu_erf" || activation === "gelu") gateUpActivation = "gelu";
  else if (activation === "silu" || activation === "relu2") gateUpActivation = activation;
  else throw new Error(`gpu/moe: unsupported MoE activation ${JSON.stringify(activation)}`);
  const hasShared = moe.shared > 0 && moe.shared_dim > 0;
  const [routerPipe, gateUpPipe, downAccumPipe, groupRouterPipe, sharedGateUpPipe, sharedDownAccumPipe] = await Promise.all([
    pipelineOf(m, ergoRouter ? ENGINE.ERGO_MOE_ROUTER_TOPK : ENGINE.MOE_ROUTER_TOPK),
    pipelineOf(m, ENGINE.moeExpertGateUpShader({ activation: gateUpActivation })),
    pipelineOf(m, ENGINE.MOE_EXPERT_DOWN_ACCUM),
    useGroupRouter ? pipelineOf(m, ENGINE.MOE_SIGMOID_GROUP_TOPK) : Promise.resolve(undefined),
    hasShared ? pipelineOf(m, ENGINE.moeSharedExpertGateUpShader({ activation: gateUpActivation })) : Promise.resolve(undefined),
    hasShared ? pipelineOf(m, ENGINE.MOE_SHARED_EXPERT_DOWN_ACCUM) : Promise.resolve(undefined),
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
    const sharedHidden = hasShared ? allocateTracked(Math.max(MIN_STORAGE_BUFFER_BYTES, batch * moe.shared_dim * 4)) : undefined;
    return {
      moe,
      dim,
      batch,
      routerPipe,
      ergoRouter,
      ...(groupRouterPipe ? { groupRouterPipe } : {}),
      emptyBias,
      gateUpPipe,
      downAccumPipe,
      ...(sharedGateUpPipe ? { sharedGateUpPipe } : {}),
      ...(sharedDownAccumPipe ? { sharedDownAccumPipe } : {}),
      topkIdx,
      topkWeight,
      expertHidden,
      moeOut,
      ...(sharedHidden ? { sharedHidden } : {}),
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
    routerBuf: Bound;
    biasBuf?: GPUBuffer;
    w1Buf: Bound;
    w2Buf: Bound;
    w3Buf: Bound;
    b1Buf?: GPUBuffer;
    b2Buf?: GPUBuffer;
    b3Buf?: GPUBuffer;
    outBuf: GPUBuffer;
    addResidual: boolean;
    sharedW1Buf?: Bound;
    sharedW2Buf?: Bound;
    sharedW3Buf?: Bound;
    sharedGateBuf?: GPUBuffer;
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
  const passes: Pass[] = [routerPass, gateUpPass, downAccumPass];
  if (
    moe.shared > 0 &&
    moe.shared_dim > 0 &&
    opts.sharedW1Buf &&
    opts.sharedW2Buf &&
    opts.sharedW3Buf &&
    state.sharedGateUpPipe &&
    state.sharedDownAccumPipe &&
    state.sharedHidden
  ) {
    passes.push(
      ...moeSharedExpertPasses(m, state, {
        layer,
        tokens,
        xBuf,
        sharedW1Buf: opts.sharedW1Buf,
        sharedW2Buf: opts.sharedW2Buf,
        sharedW3Buf: opts.sharedW3Buf,
        ...(opts.sharedGateBuf ? { sharedGateBuf: opts.sharedGateBuf } : {}),
        outBuf,
      }),
    );
  }
  return passes;
}

/** T3139.2.2: Build WebGPU compute passes for MoE shared expert (gate/up -> down + optional sigmoid gate accumulate). */
export function moeSharedExpertPasses(
  m: Model,
  state: MoeGpuState,
  opts: {
    layer: number;
    tokens: number;
    xBuf: GPUBuffer;
    sharedW1Buf: Bound;
    sharedW2Buf: Bound;
    sharedW3Buf: Bound;
    sharedGateBuf?: GPUBuffer;
    outBuf: GPUBuffer;
  },
): Pass[] {
  const { moe, dim } = state;
  const gateUpPipe = state.sharedGateUpPipe;
  const downAccumPipe = state.sharedDownAccumPipe;
  const sharedHidden = state.sharedHidden;
  if (!gateUpPipe || !downAccumPipe || !sharedHidden || moe.shared <= 0 || moe.shared_dim <= 0) {
    throw new Error("moeSharedExpertPasses: shared expert pipelines/buffer not initialized (requires moe.shared > 0 and shared_dim > 0).");
  }
  assertNonNegativeSafeInt(opts.layer, "layer");
  assertPositiveSafeInt(opts.tokens, "tokens");
  if (opts.tokens > state.batch) {
    throw new Error(`moeSharedExpertPasses tokens (${opts.tokens}) exceeds allocated batch (${state.batch}).`);
  }
  const sharedDim = moe.shared_dim;
  const swigluLimit = moe.swiglu_limit ?? 7.0;
  const swigluAlpha = moe.swiglu_alpha ?? GPT_OSS_SWIGLU_ALPHA;
  const gateBuf = opts.sharedGateBuf ?? state.emptyBias;
  if (!gateBuf) {
    throw new Error("moeSharedExpertPasses: missing sharedGateBuf or emptyBias fallback buffer.");
  }
  const gp = uniform(m, moeSharedGateUpParams(dim, sharedDim, dim, opts.tokens, opts.layer, swigluLimit, swigluAlpha));
  const dp = uniform(m, moeSharedDownParams(dim, sharedDim, dim, dim, opts.tokens, opts.layer, Boolean(opts.sharedGateBuf)));
  const gateUpPass: Pass = [
    gateUpPipe,
    bind(m, gateUpPipe, [opts.xBuf, opts.sharedW1Buf, opts.sharedW3Buf, sharedHidden, gp]),
    Math.ceil(sharedDim / 64),
    opts.tokens,
  ];
  const downAccumPass: Pass = [
    downAccumPipe,
    bind(m, downAccumPipe, [sharedHidden, opts.sharedW2Buf, opts.xBuf, gateBuf, opts.outBuf, dp]),
    Math.ceil(dim / 64),
    opts.tokens,
  ];
  return [gateUpPass, downAccumPass];
}

/** T3139.1.1: Build compute pass for DeepSeek-V3 group-limited sigmoid Top-K MoE router (`MOE_SIGMOID_GROUP_TOPK`). */
export function moeGroupRouterPass(
  m: Model,
  state: MoeGpuState,
  opts: {
    logitsBuf: Bound;
    biasBuf?: GPUBuffer;
  },
): Pass {
  const pipe = state.groupRouterPipe;
  if (!pipe) {
    throw new Error("moeGroupRouterPass: groupRouterPipe is not initialized (requires sigmoid router with n_group > 1 and topk_group > 0).");
  }
  const { moe } = state;
  const nGroups = moe.n_group ?? 1;
  const topkGroups = moe.topk_group ?? 1;
  const bias = opts.biasBuf ?? state.emptyBias;
  if (!bias) {
    throw new Error("moeGroupRouterPass: missing bias or emptyBias buffer.");
  }
  const params = uniform(
    m,
    moeSigmoidGroupTopkParams(moe.experts, nGroups, topkGroups, moe.top_k, moe.routed_scaling_factor ?? 1.0),
  );
  return [pipe, bind(m, pipe, [opts.logitsBuf, bias, state.topkIdx, state.topkWeight, params]), 1, 1];
}

/** WebGPU minimum `minUniformBufferOffsetAlignment` guarantee (256 bytes). */
export const DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT = 256;

export type DynamicUniformSlab = {
  readonly data: Uint8Array<ArrayBuffer>;
  readonly offsets: readonly number[];
  readonly stride: number;
};

export type MoeIndirectPassEncoder = {
  setPipeline(pipeline: GPUComputePipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup, dynamicOffsets?: Iterable<number>): void;
  dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void;
  dispatchWorkgroupsIndirect(indirectBuffer: GPUBuffer, indirectOffset: number): void;
};

/** Round `bytes` up to a multiple of WebGPU's `minUniformBufferOffsetAlignment` (power-of-two >= 32). */
export function alignDynamicOffset(bytes: number, alignment = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT): number {
  assertNonNegativeSafeInt(bytes, "dynamic offset bytes");
  assertPositiveSafeInt(alignment, "dynamic offset alignment");
  if ((alignment & (alignment - 1)) !== 0) {
    throw new Error(`Dynamic buffer offset alignment must be a power of two, got ${alignment}.`);
  }
  return Math.ceil(bytes / alignment) * alignment;
}

/**
 * Pack multiple uniform parameter payloads into a single aligned slab for Dynamic Buffer Offsets,
 * allowing one `GPUBindGroup` with `hasDynamicOffset: true` to serve all MoE layers/steps.
 */
export function buildDynamicUniformSlab(
  entries: readonly Uint8Array[],
  minAlignment = DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT,
): DynamicUniformSlab {
  if (entries.length === 0) {
    return { data: new Uint8Array(new ArrayBuffer(0)), offsets: [], stride: alignDynamicOffset(16, minAlignment) };
  }
  let maxEntryBytes = 0;
  for (const entry of entries) {
    if (entry.byteLength > maxEntryBytes) maxEntryBytes = entry.byteLength;
  }
  const stride = alignDynamicOffset(Math.max(16, maxEntryBytes), minAlignment);
  const totalBytes = stride * entries.length;
  if (!Number.isSafeInteger(totalBytes)) {
    throw new Error("Dynamic uniform slab byte size overflows safe integer range.");
  }
  const data = new Uint8Array(new ArrayBuffer(totalBytes));
  const offsets: number[] = [];
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    const off = i * stride;
    offsets.push(off);
    if (entry && entry.byteLength > 0) {
      data.set(entry, off);
    }
  }
  return { data, offsets, stride };
}

/** Allocate the 32-byte GPU indirect dispatch argument buffer for Sparse MoE passes. */
export function allocateMoeIndirectBuffer(m: Model): GPUBuffer {
  return buffer(m, MOE_INDIRECT_BUFFER_BYTES, STORAGE | INDIRECT | COPY_SRC | COPY_DST);
}

/** Compile the `MOE_INDIRECT_ARGS` compute pipeline for GPU-driven indirect dispatch. */
export async function prepareMoeIndirectArgs(m: Model): Promise<GPUComputePipeline> {
  return pipelineOf(m, ENGINE.MOE_INDIRECT_ARGS);
}

/** Build the compute pass (`MOE_INDIRECT_ARGS`) that populates indirect dispatch counts on the GPU. */
export function moeIndirectArgsPass(
  m: Model,
  indirectArgsPipe: GPUComputePipeline,
  topkIdxBuf: GPUBuffer,
  indirectBuf: GPUBuffer,
  opts: { tokens: number; topK: number; experts: number; expertDim: number; dim: number },
): Pass {
  const params = uniform(m, moeIndirectArgsParams(opts.tokens, opts.topK, opts.experts, opts.expertDim, opts.dim));
  return [indirectArgsPipe, bind(m, indirectArgsPipe, [topkIdxBuf, indirectBuf, params]), 1, 1];
}

function recordDirectPass(
  pass: MoeIndirectPassEncoder,
  target: Pass,
  dynamicOffsets: readonly number[] | undefined,
  allowDynamic: boolean,
): boolean {
  const [pipe, group, x, y] = target;
  pass.setPipeline(pipe);
  const used = bindPassGroup(pass, group, dynamicOffsets, allowDynamic);
  pass.dispatchWorkgroups(x, y, 1);
  return used;
}

function recordIndirectPass(
  pass: MoeIndirectPassEncoder,
  pipeline: GPUComputePipeline,
  group: GPUBindGroup,
  indirectBuffer: GPUBuffer,
  indirectOffset: number,
  dynamicOffsets: readonly number[] | undefined,
  allowDynamic: boolean,
): boolean {
  pass.setPipeline(pipeline);
  const used = bindPassGroup(pass, group, dynamicOffsets, allowDynamic);
  pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset);
  return used;
}

/**
 * Record a full GPU-driven Sparse MoE layer (router -> indirect args -> indirect gate/up -> indirect down+accum)
 * with optional Dynamic Buffer Offsets, eliminating CPU readback stalls between router and expert dispatches.
 */
export function encodeMoeIndirectPasses(
  pass: MoeIndirectPassEncoder,
  opts: {
    routerPass: Pass;
    indirectArgsPass: Pass;
    gateUpPipeline: GPUComputePipeline;
    gateUpBindGroup: GPUBindGroup;
    downAccumPipeline: GPUComputePipeline;
    downAccumBindGroup: GPUBindGroup;
    indirectBuffer: GPUBuffer;
    routerDynamicOffsets?: readonly number[];
    gateUpDynamicOffsets?: readonly number[];
    downAccumDynamicOffsets?: readonly number[];
  },
): void {
  recordDirectPass(pass, opts.routerPass, opts.routerDynamicOffsets, true);
  recordDirectPass(pass, opts.indirectArgsPass, undefined, false);
  recordIndirectPass(
    pass,
    opts.gateUpPipeline,
    opts.gateUpBindGroup,
    opts.indirectBuffer,
    MOE_INDIRECT_GATE_UP_OFFSET,
    opts.gateUpDynamicOffsets,
    true,
  );
  recordIndirectPass(
    pass,
    opts.downAccumPipeline,
    opts.downAccumBindGroup,
    opts.indirectBuffer,
    MOE_INDIRECT_DOWN_ACCUM_OFFSET,
    opts.downAccumDynamicOffsets,
    true,
  );
}

/** WebGPU minimum `minStorageBufferOffsetAlignment` guarantee (256 bytes). */
export const DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT = 256;

export type MoeOffsetAlignments = {
  readonly minUniformBufferOffsetAlignment: number;
  readonly minStorageBufferOffsetAlignment: number;
};

export type MoeDispatchMode = "indirect" | "direct";

export type MoeFallbackResult = {
  readonly mode: MoeDispatchMode;
  readonly usedDynamicOffsets: boolean;
  readonly fallbackReason?: string;
};

/** Resolve WebGPU dynamic buffer offset alignments from device limits, defaulting to 256 B. */
export function resolveMoeOffsetAlignments(
  device?: {
    limits?: {
      minUniformBufferOffsetAlignment?: number;
      minStorageBufferOffsetAlignment?: number;
    };
  },
): MoeOffsetAlignments {
  const validPow2 = (v: number | undefined, fallback: number): number => (
    typeof v === "number" && Number.isSafeInteger(v) && v >= 32 && (v & (v - 1)) === 0 ? v : fallback
  );
  return {
    minUniformBufferOffsetAlignment: validPow2(device?.limits?.minUniformBufferOffsetAlignment, DEFAULT_MIN_UNIFORM_OFFSET_ALIGNMENT),
    minStorageBufferOffsetAlignment: validPow2(device?.limits?.minStorageBufferOffsetAlignment, DEFAULT_MIN_STORAGE_OFFSET_ALIGNMENT),
  };
}

/** Determine whether active-expert `dispatchWorkgroupsIndirect` can be used on the given compute pass. */
export function canUseMoeIndirectDispatch(
  pass: Partial<Pick<MoeIndirectPassEncoder, "dispatchWorkgroupsIndirect">>,
  opts?: { enabled?: boolean; hasIndirectBuffer?: boolean; hasIndirectArgsPass?: boolean },
): boolean {
  return opts?.enabled !== false
    && opts?.hasIndirectBuffer !== false
    && opts?.hasIndirectArgsPass !== false
    && typeof pass.dispatchWorkgroupsIndirect === "function";
}

function bindPassGroup(
  pass: MoeIndirectPassEncoder,
  group: GPUBindGroup,
  dynamicOffsets: readonly number[] | undefined,
  allowDynamic: boolean,
): boolean {
  if (allowDynamic && dynamicOffsets && dynamicOffsets.length > 0) {
    pass.setBindGroup(0, group, dynamicOffsets);
    return true;
  }
  pass.setBindGroup(0, group);
  return false;
}

/**
 * Record a Sparse MoE layer using GPU-driven `dispatchWorkgroupsIndirect` and optional Dynamic Buffer Offsets,
 * automatically falling back to direct `dispatchWorkgroups` and static bindings when unsupported or disabled.
 */
export function encodeMoePassesWithFallback(
  pass: MoeIndirectPassEncoder,
  opts: {
    routerPass: Pass;
    gateUpPass: Pass;
    downAccumPass: Pass;
    indirectArgsPass?: Pass;
    indirectBuffer?: GPUBuffer;
    preferIndirect?: boolean;
    useDynamicOffsets?: boolean;
    routerDynamicOffsets?: readonly number[];
    gateUpDynamicOffsets?: readonly number[];
    downAccumDynamicOffsets?: readonly number[];
  },
): MoeFallbackResult {
  const allowDynamic = opts.useDynamicOffsets !== false;
  const preferIndirect = opts.preferIndirect !== false;
  const hasIndirectFn = typeof pass.dispatchWorkgroupsIndirect === "function";
  const canIndirect = preferIndirect && hasIndirectFn && Boolean(opts.indirectArgsPass) && Boolean(opts.indirectBuffer);

  if (canIndirect && opts.indirectArgsPass && opts.indirectBuffer) {
    const d0 = recordDirectPass(pass, opts.routerPass, opts.routerDynamicOffsets, allowDynamic);
    recordDirectPass(pass, opts.indirectArgsPass, undefined, false);
    const d1 = recordIndirectPass(pass, opts.gateUpPass[0], opts.gateUpPass[1], opts.indirectBuffer, MOE_INDIRECT_GATE_UP_OFFSET, opts.gateUpDynamicOffsets, allowDynamic);
    const d2 = recordIndirectPass(pass, opts.downAccumPass[0], opts.downAccumPass[1], opts.indirectBuffer, MOE_INDIRECT_DOWN_ACCUM_OFFSET, opts.downAccumDynamicOffsets, allowDynamic);
    return { mode: "indirect", usedDynamicOffsets: d0 || d1 || d2 };
  }

  const fallbackReason = !preferIndirect
    ? "indirect_disabled"
    : !hasIndirectFn
      ? "indirect_unsupported"
      : !opts.indirectArgsPass
        ? "missing_indirect_args_pass"
        : "missing_indirect_buffer";

  const d0 = recordDirectPass(pass, opts.routerPass, opts.routerDynamicOffsets, allowDynamic);
  const d1 = recordDirectPass(pass, opts.gateUpPass, opts.gateUpDynamicOffsets, allowDynamic);
  const d2 = recordDirectPass(pass, opts.downAccumPass, opts.downAccumDynamicOffsets, allowDynamic);
  return { mode: "direct", usedDynamicOffsets: d0 || d1 || d2, fallbackReason };
}

