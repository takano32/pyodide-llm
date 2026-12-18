// gpu/extended-shaders.ts (T3139.1.1, T3139.1.2): WebGPU pipeline compilation and compute pass builders
// for the 7 extended kernels (extended-kernels-1.ts + extended-kernels-2.ts), MLX4 affine matvec,
// DeepSeek MLA decode attention (baseline & subgroup-accelerated), and Llama 4 attention.
import { ENGINE } from "../shaders/engine.ts";
import {
  bitnetTernaryDequantDotParams,
  depthwiseCausalConv1dParams,
  wkv7StepParams,
} from "../shaders/extended-kernels-1.ts";
import {
  bidirectionalAttnMaskParams,
  mlaCompressedKvProjParams,
  moeSigmoidGroupTopkParams,
  vitPatchEmbedProjParams,
} from "../shaders/extended-kernels-2.ts";
import { llama4AttnParams } from "../shaders/llama4.ts";
import { mlaAttnParams } from "../shaders/mla.ts";
import { MLX4_GROUP, mlx4MatvecParams } from "../shaders/mlx4.ts";
import { mamba2StepParams } from "../shaders/stateful.ts";
import type { Bound, Model, Pass } from "./device.ts";
import { COPY_DST, UNIFORM, bind, buffer, pipelineOf, uniform } from "./device.ts";

export type ExtendedKernelKey =
  | "depthwise_causal_conv1d"
  | "wkv7_step"
  | "bitnet_ternary_dequant_dot"
  | "mla_compressed_kv_proj"
  | "moe_sigmoid_group_topk"
  | "bidirectional_attn_mask"
  | "vit_patch_embed_proj";

export type ExtendedShaderDispatchEntry = {
  readonly kernel: ExtendedKernelKey | "mlx4_matvec" | "mla_attn" | "mla_attn_subgroup" | "llama4_attn" | "kv_q8_0_attn" | "mxfp4_matmul" | "mxfp4_interleaved" | "mamba2_step";
  readonly engineKey: keyof typeof ENGINE;
  readonly workgroupSize: number;
  readonly requiresSubgroups: boolean;
};

/** Dispatch metadata table for all extended TS kernels and WGSL attention/quantization kernels. */
export const EXTENDED_SHADER_DISPATCH_TABLE: readonly ExtendedShaderDispatchEntry[] = [
  { kernel: "depthwise_causal_conv1d", engineKey: "DEPTHWISE_CAUSAL_CONV1D", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "wkv7_step", engineKey: "WKV7_STEP", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "bitnet_ternary_dequant_dot", engineKey: "BITNET_TERNARY_DEQUANT_DOT", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mla_compressed_kv_proj", engineKey: "MLA_COMPRESSED_KV_PROJ", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "moe_sigmoid_group_topk", engineKey: "MOE_SIGMOID_GROUP_TOPK", workgroupSize: 1, requiresSubgroups: false },
  { kernel: "bidirectional_attn_mask", engineKey: "BIDIRECTIONAL_ATTN_MASK", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "vit_patch_embed_proj", engineKey: "VIT_PATCH_EMBED_PROJ", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mlx4_matvec", engineKey: "MLX4_MATVEC", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mla_attn", engineKey: "MLA_ATTN", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mla_attn_subgroup", engineKey: "MLA_ATTN_SUBGROUP", workgroupSize: 64, requiresSubgroups: true },
  { kernel: "llama4_attn", engineKey: "LLAMA4_ATTN", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "kv_q8_0_attn", engineKey: "KV_Q8_0_ATTN", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mxfp4_matmul", engineKey: "MXFP4_MATMUL", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mxfp4_interleaved", engineKey: "MXFP4_INTERLEAVED_MATVEC", workgroupSize: 64, requiresSubgroups: false },
  { kernel: "mamba2_step", engineKey: "MAMBA2_STEP", workgroupSize: 64, requiresSubgroups: false },
] as const;

export type ExtendedShadersGpuState = {
  depthwiseCausalConv1d?: GPUComputePipeline;
  wkv7Step?: GPUComputePipeline;
  bitnetTernaryDequantDot?: GPUComputePipeline;
  mlaCompressedKvProj?: GPUComputePipeline;
  moeSigmoidGroupTopk?: GPUComputePipeline;
  bidirectionalAttnMask?: GPUComputePipeline;
  vitPatchEmbedProj?: GPUComputePipeline;
};

export type ExtendedShadersSelection = {
  readonly depthwiseCausalConv1d?: boolean;
  readonly wkv7Step?: boolean;
  readonly bitnetTernaryDequantDot?: boolean;
  readonly mlaCompressedKvProj?: boolean;
  readonly moeSigmoidGroupTopk?: boolean;
  readonly bidirectionalAttnMask?: boolean;
  readonly vitPatchEmbedProj?: boolean;
};

export type Mlx4GpuState = {
  matvecPipe: GPUComputePipeline;
  group: number;
};

export type MlaAttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
  subgroups: boolean;
};

export type Llama4AttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};

/** Compile requested subset (or all 7 when omitted) of the extended WGSL compute pipelines. */
export async function prepareExtendedShaders(
  m: Model,
  selection?: ExtendedShadersSelection,
): Promise<ExtendedShadersGpuState> {
  const all = selection === undefined;
  const [
    depthwiseCausalConv1d,
    wkv7Step,
    bitnetTernaryDequantDot,
    mlaCompressedKvProj,
    moeSigmoidGroupTopk,
    bidirectionalAttnMask,
    vitPatchEmbedProj,
  ] = await Promise.all([
    all || selection.depthwiseCausalConv1d ? pipelineOf(m, ENGINE.DEPTHWISE_CAUSAL_CONV1D) : Promise.resolve(undefined),
    all || selection.wkv7Step ? pipelineOf(m, ENGINE.WKV7_STEP) : Promise.resolve(undefined),
    all || selection.bitnetTernaryDequantDot ? pipelineOf(m, ENGINE.BITNET_TERNARY_DEQUANT_DOT) : Promise.resolve(undefined),
    all || selection.mlaCompressedKvProj ? pipelineOf(m, ENGINE.MLA_COMPRESSED_KV_PROJ) : Promise.resolve(undefined),
    all || selection.moeSigmoidGroupTopk ? pipelineOf(m, ENGINE.MOE_SIGMOID_GROUP_TOPK) : Promise.resolve(undefined),
    all || selection.bidirectionalAttnMask ? pipelineOf(m, ENGINE.BIDIRECTIONAL_ATTN_MASK) : Promise.resolve(undefined),
    all || selection.vitPatchEmbedProj ? pipelineOf(m, ENGINE.VIT_PATCH_EMBED_PROJ) : Promise.resolve(undefined),
  ]);
  return {
    depthwiseCausalConv1d,
    wkv7Step,
    bitnetTernaryDequantDot,
    mlaCompressedKvProj,
    moeSigmoidGroupTopk,
    bidirectionalAttnMask,
    vitPatchEmbedProj,
  };
}

/** Build compute pass for depthwise causal 1D convolution (`DEPTHWISE_CAUSAL_CONV1D`). */
export function depthwiseCausalConv1dPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    xBuf: Bound;
    weightBuf: Bound;
    biasBuf: Bound;
    outBuf: GPUBuffer;
    seqLen: number;
    channels: number;
    kernelSize: number;
    hasBias?: boolean;
    applySilu?: boolean;
  },
): Pass {
  const params = uniform(
    m,
    depthwiseCausalConv1dParams(opts.seqLen, opts.channels, opts.kernelSize, {
      hasBias: opts.hasBias ?? true,
      applySilu: opts.applySilu ?? false,
    }),
  );
  return [
    pipe,
    bind(m, pipe, [opts.xBuf, opts.weightBuf, opts.biasBuf, opts.outBuf, params]),
    Math.ceil((opts.seqLen * opts.channels) / 64),
    1,
  ];
}

/** Build compute pass for RWKV-7 Generalized Delta Rule step (`WKV7_STEP`). */
export function wkv7StepPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    stateBuf: GPUBuffer;
    wBuf: Bound;
    kkBuf: Bound;
    aBuf: Bound;
    vBuf: Bound;
    kTildeBuf: Bound;
    rBuf: Bound;
    yBuf: GPUBuffer;
    nHeads: number;
    headDim: number;
  },
): Pass {
  const params = uniform(m, wkv7StepParams(opts.nHeads, opts.headDim));
  return [
    pipe,
    bind(m, pipe, [
      opts.stateBuf,
      opts.wBuf,
      opts.kkBuf,
      opts.aBuf,
      opts.vBuf,
      opts.kTildeBuf,
      opts.rBuf,
      opts.yBuf,
      params,
    ]),
    Math.ceil((opts.nHeads * opts.headDim) / 64),
    1,
  ];
}

/** Build compute pass for BitNet 2-bit ternary dequant-dot (`BITNET_TERNARY_DEQUANT_DOT`). */
export function bitnetTernaryDequantDotPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    packedCodesBuf: Bound;
    xBuf: Bound;
    outBuf: GPUBuffer;
    numElems: number;
    scale: number;
  },
): Pass {
  const params = uniform(m, bitnetTernaryDequantDotParams(opts.numElems, opts.scale));
  return [pipe, bind(m, pipe, [opts.packedCodesBuf, opts.xBuf, opts.outBuf, params]), 1, 1];
}

/** Build compute pass for DeepSeek MLA compressed KV + RoPE key projection (`MLA_COMPRESSED_KV_PROJ`). */
export function mlaCompressedKvProjPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    xBuf: Bound;
    wDkvBuf: Bound;
    wKrBuf: Bound;
    cKvBuf: GPUBuffer;
    kRopeBuf: GPUBuffer;
    dim: number;
    kvLoraRank: number;
    qkRopeHeadDim: number;
  },
): Pass {
  const params = uniform(m, mlaCompressedKvProjParams(opts.dim, opts.kvLoraRank, opts.qkRopeHeadDim));
  return [
    pipe,
    bind(m, pipe, [opts.xBuf, opts.wDkvBuf, opts.wKrBuf, opts.cKvBuf, opts.kRopeBuf, params]),
    Math.ceil((opts.kvLoraRank + opts.qkRopeHeadDim) / 64),
    1,
  ];
}

/** Build compute pass for DeepSeek-V3 sigmoid + bias group-limited Top-K MoE router (`MOE_SIGMOID_GROUP_TOPK`). */
export function moeSigmoidGroupTopkPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    logitsBuf: Bound;
    biasBuf: Bound;
    outIndicesBuf: GPUBuffer;
    outWeightsBuf: GPUBuffer;
    nExperts: number;
    nGroups: number;
    topkGroups: number;
    topK: number;
    routedScaling?: number;
  },
): Pass {
  const params = uniform(
    m,
    moeSigmoidGroupTopkParams(opts.nExperts, opts.nGroups, opts.topkGroups, opts.topK, opts.routedScaling ?? 1.0),
  );
  return [
    pipe,
    bind(m, pipe, [opts.logitsBuf, opts.biasBuf, opts.outIndicesBuf, opts.outWeightsBuf, params]),
    1,
    1,
  ];
}

/** Build compute pass for bidirectional encoder attention padding mask (`BIDIRECTIONAL_ATTN_MASK`). */
export function bidirectionalAttnMaskPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    scoresBuf: GPUBuffer;
    paddingMaskBuf: Bound;
    nHeads: number;
    seqLen: number;
    maskValue?: number;
  },
): Pass {
  const params = uniform(m, bidirectionalAttnMaskParams(opts.nHeads, opts.seqLen, opts.maskValue ?? -1e9));
  return [
    pipe,
    bind(m, pipe, [opts.scoresBuf, opts.paddingMaskBuf, params]),
    Math.ceil((opts.nHeads * opts.seqLen * opts.seqLen) / 64),
    1,
  ];
}

/** Build compute pass for ViT flattened patch embedding linear projection (`VIT_PATCH_EMBED_PROJ`). */
export function vitPatchEmbedProjPass(
  m: Model,
  pipe: GPUComputePipeline,
  opts: {
    patchesBuf: Bound;
    weightBuf: Bound;
    biasBuf: Bound;
    outBuf: GPUBuffer;
    numPatches: number;
    patchDim: number;
    hiddenDim: number;
    hasBias?: boolean;
  },
): Pass {
  const params = uniform(
    m,
    vitPatchEmbedProjParams(opts.numPatches, opts.patchDim, opts.hiddenDim, opts.hasBias ?? true),
  );
  return [
    pipe,
    bind(m, pipe, [opts.patchesBuf, opts.weightBuf, opts.biasBuf, opts.outBuf, params]),
    Math.ceil((opts.numPatches * opts.hiddenDim) / 64),
    1,
  ];
}

/** Compile MLX 4-bit affine group-64 matrix-vector pipeline (`MLX4_MATVEC`). */
export async function prepareMlx4(m: Model): Promise<Mlx4GpuState> {
  const matvecPipe = await pipelineOf(m, ENGINE.MLX4_MATVEC);
  return { matvecPipe, group: MLX4_GROUP };
}

/** Build WebGPU compute pass for MLX 4-bit affine group-64 matrix-vector multiply. */
export function mlx4MatvecPass(
  m: Model,
  state: Mlx4GpuState,
  opts: {
    wBuf: Bound;
    scalesBuf: Bound;
    biasesBuf: Bound;
    xBuf: Bound;
    yBuf: GPUBuffer;
    rows: number;
    cols: number;
  },
): Pass {
  const params = uniform(m, mlx4MatvecParams(opts.rows, opts.cols, state.group));
  return [
    state.matvecPipe,
    bind(m, state.matvecPipe, [params, opts.wBuf, opts.scalesBuf, opts.biasesBuf, opts.xBuf, opts.yBuf]),
    Math.ceil(opts.rows / 64),
    1,
  ];
}

/**
 * T3139.1.2: Compile DeepSeek MLA decode attention pipeline, selecting subgroup-accelerated
 * `MLA_ATTN_SUBGROUP` when device subgroups are supported and `MLA_ATTN` otherwise.
 */
export async function prepareMlaAttn(m: Model, useSubgroups?: boolean): Promise<MlaAttnGpuState> {
  const subgroups = useSubgroups ?? Boolean(m.features?.subgroups);
  const attnPipe = await pipelineOf(m, subgroups ? ENGINE.MLA_ATTN_SUBGROUP : ENGINE.MLA_ATTN);
  const paramsBuf = buffer(m, 32, UNIFORM | COPY_DST);
  return { attnPipe, paramsBuf, subgroups };
}

/** T3139.1.2: Build WebGPU compute pass for DeepSeek MLA decode attention. */
export function mlaAttnPass(
  m: Model,
  state: MlaAttnGpuState,
  opts: {
    qAbsBuf: Bound;
    qRopeBuf: Bound;
    kvCacheBuf: Bound;
    latentOutBuf: GPUBuffer;
    nHeads: number;
    kvLoraRank: number;
    qkRopeHeadDim: number;
    qkHeadDim: number;
    pos: number;
  },
): Pass {
  const words = mlaAttnParams(opts.nHeads, opts.kvLoraRank, opts.qkRopeHeadDim, opts.qkHeadDim, opts.pos);
  m.device.queue.writeBuffer(state.paramsBuf, 0, words);
  return [
    state.attnPipe,
    bind(m, state.attnPipe, [opts.qAbsBuf, opts.qRopeBuf, opts.kvCacheBuf, opts.latentOutBuf, state.paramsBuf]),
    Math.ceil(opts.kvLoraRank / 64),
    opts.nHeads,
  ];
}

/** T3139.1.2: Compile Llama 4 attention pipeline (`LLAMA4_ATTN`). */
export async function prepareLlama4Attn(m: Model): Promise<Llama4AttnGpuState> {
  const attnPipe = await pipelineOf(m, ENGINE.LLAMA4_ATTN);
  const paramsBuf = buffer(m, 32, UNIFORM | COPY_DST);
  return { attnPipe, paramsBuf };
}

/** T3139.1.2: Build WebGPU compute pass for Llama 4 attention (NoPE temperature scaling or RoPE chunked local). */
export function llama4AttnPass(
  m: Model,
  state: Llama4AttnGpuState,
  opts: {
    qBuf: Bound;
    kCacheBuf: Bound;
    vCacheBuf: Bound;
    outBuf: GPUBuffer;
    nHeads?: number;
    nKvHeads?: number;
    headDim?: number;
    pos: number;
    chunkSize: number;
    isNope: boolean;
    floorScale?: number;
    attnScale?: number;
  },
): Pass {
  const nHeads = opts.nHeads ?? m.plan.heads;
  const nKvHeads = opts.nKvHeads ?? m.plan.kvHeads;
  const headDim = opts.headDim ?? m.plan.headSize;
  const bytes = llama4AttnParams(
    nHeads,
    nKvHeads,
    headDim,
    opts.pos,
    opts.chunkSize,
    opts.isNope,
    opts.floorScale ?? 8192,
    opts.attnScale ?? 0.1,
  );
  m.device.queue.writeBuffer(state.paramsBuf, 0, bytes);
  return [
    state.attnPipe,
    bind(m, state.attnPipe, [state.paramsBuf, opts.qBuf, opts.kCacheBuf, opts.vCacheBuf, opts.outBuf]),
    Math.ceil(nHeads / 64),
    1,
  ];
}

export type Mamba2GpuState = {
  stepPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};

/** T3139.2.1: Compile WebGPU Mamba-2 SSD recurrent step pipeline and uniform buffer. */
export async function prepareMamba2(m: Model): Promise<Mamba2GpuState> {
  const stepPipe = await pipelineOf(m, ENGINE.MAMBA2_STEP);
  const paramsBuf = buffer(m, 16, UNIFORM | COPY_DST);
  return { stepPipe, paramsBuf };
}

/** T3139.2.1: Build WebGPU compute pass for Mamba-2 State Space Duality (SSD) step (`MAMBA2_STEP`). */
export function mamba2StepPass(
  m: Model,
  state: Mamba2GpuState,
  opts: {
    xBuf: Bound;
    bBuf: Bound;
    cBuf: Bound;
    dtBuf: Bound;
    aLogBuf: Bound;
    skipDBuf: Bound;
    stateBuf: GPUBuffer;
    outBuf: GPUBuffer;
    nHeads: number;
    headDim: number;
    stateDim: number;
    nGroups?: number;
  },
): Pass {
  const words = mamba2StepParams(opts.nHeads, opts.headDim, opts.stateDim, opts.nGroups ?? 1);
  m.device.queue.writeBuffer(state.paramsBuf, 0, words);
  return [
    state.stepPipe,
    bind(m, state.stepPipe, [
      opts.xBuf,
      opts.bBuf,
      opts.cBuf,
      opts.dtBuf,
      opts.aLogBuf,
      opts.skipDBuf,
      opts.stateBuf,
      opts.outBuf,
      state.paramsBuf,
    ]),
    Math.ceil((opts.nHeads * opts.headDim) / 64),
    1,
  ];
}
