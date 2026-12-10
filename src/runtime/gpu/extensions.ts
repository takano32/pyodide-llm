// gpu/extensions.ts (T873.3.2, T884.1, T908.1.2, T908.2.3): WebGPU buffer allocation, pipeline compilation,
// single-encoder submit helpers, and Policy-9 CPU/GPU auto-routing for Qwen Sparse Attention,
// Gated Residuals, Amazon Ergo per-dim residual add, and MXFP4 matvec/matmul.
import { ENGINE } from "../shaders/engine.ts";
import { sparseAttnParams, sparseIndexerParams } from "../shaders/sparse-attn.ts";
import { kvQ8_0AttnParams } from "../shaders/kv-q8-0.ts";
import { ergoResidualParams, gatedResidualParams } from "../shaders/gated-residual.ts";
import {
  aggregateKeyBlocksCpu,
  selectSparseBlocksCpu,
  shouldUseSparseAttnGpu,
  sparseAttentionCpu,
} from "../forward/sparse-attn.ts";
import type { SparseAttnGpuThresholds, SparseAttnRouteDecision } from "../forward/sparse-attn.ts";
import { COPY_DST, STORAGE, UNIFORM, bind, buffer, dispatch, pipelineOf, uniform } from "./device.ts";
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
  idxParamsBuf: GPUBuffer;
  attnParamsBuf: GPUBuffer;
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
  sparseAttn?: {
    qIndexBuf: Bound;
    kBlocksBuf: Bound;
    selectedBuf?: Bound;
    autoRoute?: boolean;
    measuredGpuToCpuRatio?: number | null;
    forceBackend?: "cpu" | "gpu";
    thresholds?: Partial<SparseAttnGpuThresholds>;
  };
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

export type SparseAttnPassOptions = {
  qIndexBuf: Bound;
  kBlocksBuf: Bound;
  qBuf: Bound;
  kBuf: Bound;
  vBuf: Bound;
  outBuf: GPUBuffer;
  pos: number;
  numSelected: number;
  selectedBuf?: Bound;
  autoRoute?: boolean;
  measuredGpuToCpuRatio?: number | null;
  forceBackend?: "cpu" | "gpu";
  thresholds?: Partial<SparseAttnGpuThresholds>;
};

export type SparseAttnCpuFallbackInput = {
  qIndex: Float32Array;
  kIndex: Float32Array;
  q: Float32Array;
  keys: Float32Array;
  values: Float32Array;
};

export type SparseAttnAutoDispatchResult =
  | { backend: "gpu"; reason: string; passes: Pass[] }
  | { backend: "cpu"; reason: string; passes: Pass[]; output?: Float32Array };

/** Compile Sparse Attention WGSL pipelines and allocate reusable scratch + uniform GPU buffers. */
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
    idxParamsBuf: buffer(m, 16, UNIFORM | COPY_DST),
    attnParamsBuf: buffer(m, 32, UNIFORM | COPY_DST),
    maxBlocks,
  };
}

function sparseAttnRouteOf(state: SparseAttnGpuState, opts: SparseAttnPassOptions): SparseAttnRouteDecision {
  return shouldUseSparseAttnGpu({
    pos: opts.pos,
    numSelected: opts.numSelected,
    blockSize: state.spec.block_size,
    measuredGpuToCpuRatio: opts.measuredGpuToCpuRatio,
    forceBackend: opts.forceBackend,
    thresholds: opts.thresholds,
  });
}

/** Build ordered WebGPU compute passes for Sparse Attention (block indexer -> selected-block flash attention). */
export function sparseAttnPasses(
  m: Model,
  state: SparseAttnGpuState,
  opts: SparseAttnPassOptions,
): Pass[] {
  const routingActive =
    opts.autoRoute === true || opts.forceBackend !== undefined || opts.measuredGpuToCpuRatio !== undefined;
  if (routingActive && !sparseAttnRouteOf(state, opts).useGpu) {
    return [];
  }
  const { spec } = state;
  const { plan } = m;
  const numBlocks = Math.max(1, Math.ceil((opts.pos + 1) / spec.block_size));
  const idxWords = sparseIndexerParams(numBlocks, spec.index_heads, spec.index_dim, spec.top_blocks);
  const attnWords = sparseAttnParams(
    plan.heads,
    plan.kvHeads,
    plan.headSize,
    plan.seqLen,
    opts.pos,
    spec.block_size,
    opts.numSelected,
  );
  m.device.queue.writeBuffer(state.idxParamsBuf, 0, idxWords);
  m.device.queue.writeBuffer(state.attnParamsBuf, 0, attnWords);

  const indexerPass: Pass = [
    state.blockIndexerPipe,
    bind(m, state.blockIndexerPipe, [opts.qIndexBuf, opts.kBlocksBuf, state.blockScores, state.idxParamsBuf]),
    Math.ceil(numBlocks / 64),
    1,
  ];
  const attnPass: Pass = [
    state.sparseAttnPipe,
    bind(m, state.sparseAttnPipe, [opts.qBuf, opts.kBuf, opts.vBuf, opts.selectedBuf ?? state.selectedBlocks, opts.outBuf, state.attnParamsBuf]),
    Math.ceil(plan.headSize / 64),
    plan.heads,
  ];
  return [indexerPass, attnPass];
}

/**
 * T908.1.2: Policy-9 Sparse Attention auto-routing dispatcher.
 * Automatically selects CPU execution below context/block/speedup thresholds and builds GPU passes above them.
 */
export function dispatchSparseAttnAuto(
  m: Model,
  state: SparseAttnGpuState,
  opts: SparseAttnPassOptions & { cpuInput?: SparseAttnCpuFallbackInput },
): SparseAttnAutoDispatchResult {
  const decision = sparseAttnRouteOf(state, opts);
  if (!decision.useGpu) {
    let output: Float32Array | undefined;
    if (opts.cpuInput) {
      const { spec } = state;
      const { plan } = m;
      const numBlocks = Math.max(1, Math.ceil((opts.pos + 1) / spec.block_size));
      const kBlocks = aggregateKeyBlocksCpu(opts.cpuInput.kIndex, opts.pos, spec.index_dim, spec.block_size);
      const selectedBlocks = selectSparseBlocksCpu(
        opts.cpuInput.qIndex,
        kBlocks,
        numBlocks,
        spec.index_heads,
        spec.index_dim,
        Math.max(1, Math.min(opts.numSelected, numBlocks)),
      );
      output = sparseAttentionCpu({
        q: opts.cpuInput.q,
        keys: opts.cpuInput.keys,
        values: opts.cpuInput.values,
        selectedBlocks,
        pos: opts.pos,
        seqLen: plan.seqLen,
        nHeads: plan.heads,
        nKvHeads: plan.kvHeads,
        headSize: plan.headSize,
        blockSize: spec.block_size,
      });
    }
    return { backend: "cpu", reason: decision.reason, passes: [], output };
  }
  const passes = sparseAttnPasses(m, state, { ...opts, autoRoute: false, forceBackend: "gpu" });
  return { backend: "gpu", reason: decision.reason, passes };
}

/**
 * T908.2.3: Encode Sparse Attention (block indexer + selected-block Flash Attention) into a single
 * GPUCommandEncoder and submit once (each dependent step in its own compute pass for barrier safety).
 */
export function encodeSparseAttnSingleSubmit(
  m: Model,
  state: SparseAttnGpuState,
  opts: SparseAttnPassOptions,
): { submitted: boolean; passes: number; reason: string } {
  const routingActive =
    opts.autoRoute === true || opts.forceBackend !== undefined || opts.measuredGpuToCpuRatio !== undefined;
  const decision = routingActive ? sparseAttnRouteOf(state, opts) : { useGpu: true, reason: "direct-gpu" };
  if (!decision.useGpu) {
    return { submitted: false, passes: 0, reason: decision.reason };
  }
  const passes = sparseAttnPasses(m, state, { ...opts, autoRoute: false, forceBackend: "gpu" });
  if (passes.length === 0) {
    return { submitted: false, passes: 0, reason: decision.reason };
  }
  const encoder = m.device.createCommandEncoder();
  for (const [pipe, group, dx, dy] of passes) {
    const pass = encoder.beginComputePass();
    dispatch(pass, pipe, group, dx, dy);
    pass.end();
  }
  m.device.queue.submit([encoder.finish()]);
  return { submitted: true, passes: passes.length, reason: decision.reason };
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

export type KvQ8AttnGpuState = {
  attnPipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
};

/** T909.2.2: Compile WebGPU Q8_0 KV decode attention pipeline and allocate reusable uniform buffer. */
export async function prepareKvQ8Attn(m: Model): Promise<KvQ8AttnGpuState> {
  const attnPipe = await pipelineOf(m, ENGINE.KV_Q8_0_ATTN);
  const paramsBuf = buffer(m, 32, UNIFORM | COPY_DST);
  return { attnPipe, paramsBuf };
}

/** T909.2.2: Build WebGPU compute pass for single-token Q8_0 KV decode attention. */
export function kvQ8AttnPass(
  m: Model,
  state: KvQ8AttnGpuState,
  opts: {
    qBuf: Bound;
    kQuantsBuf: Bound;
    kScalesBuf: Bound;
    vQuantsBuf: Bound;
    vScalesBuf: Bound;
    outBuf: GPUBuffer;
    pos: number;
  },
): Pass {
  const { plan } = m;
  const words = kvQ8_0AttnParams(plan.heads, plan.kvHeads, plan.headSize, opts.pos);
  m.device.queue.writeBuffer(state.paramsBuf, 0, words);
  return [
    state.attnPipe,
    bind(m, state.attnPipe, [
      opts.qBuf,
      opts.kQuantsBuf,
      opts.kScalesBuf,
      opts.vQuantsBuf,
      opts.vScalesBuf,
      opts.outBuf,
      state.paramsBuf,
    ]),
    Math.ceil(plan.headSize / 64),
    plan.heads,
  ];
}
