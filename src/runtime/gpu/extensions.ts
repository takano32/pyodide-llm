// gpu/extensions.ts (T873.3.2, T884.1): WebGPU buffer allocation, pipeline compilation, and pass builders
// for Qwen Sparse Attention, Gated Residuals, Amazon Ergo per-dim residual add, and MXFP4 matvec/matmul.
import { ENGINE } from "../shaders/engine.ts";
import { sparseAttnParams, sparseIndexerParams } from "../shaders/sparse-attn.ts";
import { ergoResidualParams, gatedResidualParams } from "../shaders/gated-residual.ts";
import { STORAGE, bind, buffer, pipelineOf, uniform } from "./device.ts";
import { prepareMxfp4 } from "./mxfp4.ts";
import type { Mxfp4GpuState } from "./mxfp4.ts";
import type { Bound, Model, Pass } from "./device.ts";
import type { GatedResidual, SparseAttn } from "../contracts/form.ts";

export type SparseAttnGpuState = {
  spec: SparseAttn;
  blockIndexerPipe: GPUComputePipeline;
  sparseAttnPipe: GPUComputePipeline;
  blockScores: GPUBuffer;
  selectedBlocks: GPUBuffer;
  maxBlocks: number;
};

export type GatedResidualGpuState = {
  spec: GatedResidual;
  mixPipe: GPUComputePipeline;
  streamsOut: GPUBuffer;
};

export type ErgoResidualGpuState = {
  residualPipe: GPUComputePipeline;
};

export type GpuExtensionBindings = {
  sparseAttn?: { qIndexBuf: Bound; kBlocksBuf: Bound; selectedBuf?: Bound };
  gatedResidual?: { streamsIn: Bound; betaBuf: Bound; mixBuf: Bound; streamsOut?: GPUBuffer };
  ergoResidual?: { normOutBuf: Bound; gateBuf: Bound; useSigmoid?: boolean };
  mxfp4?: { blocksBuf: Bound; scalesBuf: Bound; rows: number; cols: number; addResidual?: boolean };
};

export type GpuExtensionsState = {
  sparseAttn?: SparseAttnGpuState;
  gatedResidual?: GatedResidualGpuState;
  ergoResidual?: ErgoResidualGpuState;
  mxfp4?: Mxfp4GpuState;
  bindings?: GpuExtensionBindings;
};

/** Compile Sparse Attention WGSL pipelines and allocate scratch GPU buffers. */
export async function prepareSparseAttn(m: Model, spec: SparseAttn): Promise<SparseAttnGpuState> {
  const [blockIndexerPipe, sparseAttnPipe] = await Promise.all([
    pipelineOf(m, ENGINE.SPARSE_BLOCK_INDEXER),
    pipelineOf(m, ENGINE.SPARSE_FLASH_ATTN),
  ]);
  const maxBlocks = Math.max(1, Math.ceil(m.plan.seqLen / spec.block_size));
  return {
    spec,
    blockIndexerPipe,
    sparseAttnPipe,
    blockScores: buffer(m, Math.max(16, maxBlocks * 4), STORAGE),
    selectedBlocks: buffer(m, Math.max(16, spec.top_blocks * 4), STORAGE),
    maxBlocks,
  };
}

/** Build ordered WebGPU compute passes for Sparse Attention (block indexer -> selected-block flash attention). */
export function sparseAttnPasses(
  m: Model,
  state: SparseAttnGpuState,
  opts: {
    qIndexBuf: Bound;
    kBlocksBuf: Bound;
    qBuf: Bound;
    kBuf: Bound;
    vBuf: Bound;
    outBuf: GPUBuffer;
    pos: number;
    numSelected: number;
    selectedBuf?: Bound;
  },
): Pass[] {
  const { spec } = state;
  const { plan } = m;
  const numBlocks = Math.max(1, Math.ceil((opts.pos + 1) / spec.block_size));
  const idxParams = uniform(m, sparseIndexerParams(numBlocks, spec.index_heads, spec.index_dim, spec.top_blocks));
  const attnParams = uniform(m, sparseAttnParams(plan.heads, plan.kvHeads, plan.headSize, plan.seqLen, opts.pos, spec.block_size, opts.numSelected));

  const indexerPass: Pass = [
    state.blockIndexerPipe,
    bind(m, state.blockIndexerPipe, [opts.qIndexBuf, opts.kBlocksBuf, state.blockScores, idxParams]),
    Math.ceil(numBlocks / 64),
    1,
  ];
  const attnPass: Pass = [
    state.sparseAttnPipe,
    bind(m, state.sparseAttnPipe, [opts.qBuf, opts.kBuf, opts.vBuf, opts.selectedBuf ?? state.selectedBlocks, opts.outBuf, attnParams]),
    Math.ceil(plan.headSize / 64),
    plan.heads,
  ];
  return [indexerPass, attnPass];
}

/** Compile Gated Residuals WGSL pipeline and allocate multi-stream output scratch buffer. */
export async function prepareGatedResidual(m: Model, spec: GatedResidual): Promise<GatedResidualGpuState> {
  const mixPipe = await pipelineOf(m, ENGINE.GATED_RESIDUAL_MIX);
  const streamsOut = buffer(m, Math.max(16, spec.streams * m.plan.dim * 4), STORAGE);
  return { spec, mixPipe, streamsOut };
}

/** Build WebGPU compute pass for Gated Residuals multi-stream mixing and gated write. */
export function gatedResidualPass(
  m: Model,
  state: GatedResidualGpuState,
  opts: {
    streamsIn: Bound;
    sublayerOut: Bound;
    betaBuf: Bound;
    mixBuf: Bound;
    streamsOut?: GPUBuffer;
  },
): Pass {
  const { spec } = state;
  const params = uniform(m, gatedResidualParams(m.plan.dim, spec.streams));
  return [
    state.mixPipe,
    bind(m, state.mixPipe, [opts.streamsIn, opts.sublayerOut, opts.betaBuf, opts.mixBuf, opts.streamsOut ?? state.streamsOut, params]),
    Math.ceil(m.plan.dim / 64),
    spec.streams,
  ];
}

/** Compile Amazon Ergo post-sublayer RMSNorm + per-dim learned gate residual add WGSL pipeline. */
export async function prepareErgoResidual(m: Model): Promise<ErgoResidualGpuState> {
  const residualPipe = await pipelineOf(m, ENGINE.ERGO_PER_DIM_RESIDUAL);
  return { residualPipe };
}

/** Build WebGPU compute pass for Ergo post-sublayer RMSNorm + per-dim gated residual add. */
export function ergoResidualPass(
  m: Model,
  state: ErgoResidualGpuState,
  opts: {
    residualBuf: GPUBuffer;
    sublayerBuf: Bound;
    normOutBuf: Bound;
    gateBuf: Bound;
    useSigmoid?: boolean;
  },
): Pass {
  const params = uniform(m, ergoResidualParams(m.plan.dim, m.plan.eps, opts.useSigmoid ?? true));
  return [
    state.residualPipe,
    bind(m, state.residualPipe, [opts.residualBuf, opts.sublayerBuf, opts.normOutBuf, opts.gateBuf, params]),
    1,
    1,
  ];
}

/** Prepare all next-gen architecture WebGPU extension states requested by the model plan. */
export async function prepareGpuExtensions(m: Model): Promise<GpuExtensionsState | undefined> {
  const { plan } = m;
  const wantErgo = Boolean(plan.moe && (plan.moe.router === "sigmoid" || plan.moe.expert_norm));
  if (!plan.sparseAttn && !plan.gatedResidual && !wantErgo) return undefined;
  const [sparseAttn, gatedResidual, ergoResidual, mxfp4] = await Promise.all([
    plan.sparseAttn ? prepareSparseAttn(m, plan.sparseAttn) : Promise.resolve(undefined),
    plan.gatedResidual ? prepareGatedResidual(m, plan.gatedResidual) : Promise.resolve(undefined),
    wantErgo ? prepareErgoResidual(m) : Promise.resolve(undefined),
    wantErgo ? prepareMxfp4(m) : Promise.resolve(undefined),
  ]);
  return { sparseAttn, gatedResidual, ergoResidual, mxfp4 };
}
