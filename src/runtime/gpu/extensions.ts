// gpu/extensions.ts (T873.3.2, T884.1, T908.1.2, T908.2.3): WebGPU buffer allocation, pipeline compilation,
// single-encoder submit helpers, and Policy-9 CPU/GPU auto-routing for Qwen Sparse Attention,
// Gated Residuals, Amazon Ergo per-dim residual add, and MXFP4 matvec/matmul.
import { ENGINE } from "../shaders/engine.ts";
import { sparseAttnParams, sparseIndexerParams, sparseIndexerProjectParams } from "../shaders/sparse-attn.ts";
import { kvQ8_0AttnParams } from "../shaders/kv-q8-0.ts";
import { kvQ4_0AttnParams, kvQ4_0QuantizeParams } from "../shaders/kv-q4-0.ts";
import { ergoResidualParams, gatedResidualParams, hyperConnectionCombineParams, hyperConnectionMixParams, ngramPleStepParams } from "../shaders/gated-residual.ts";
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
import {
  capabilitiesFromPlan,
  loadExtendedShaders,
  releaseExtensionResources,
  selectRequiredShaderFamilies,
} from "./lazy-extensions.ts";
import type {
  ChunkLoadResult,
  DestroyableResource,
  ExtensionChunkName,
  ShaderFamily,
} from "./lazy-extensions.ts";
import type {
  ExtendedShadersGpuState,
  ExtendedShadersSelection,
  Llama4AttnGpuState,
  Mamba2GpuState,
  MlaAttnGpuState,
  Mlx4GpuState,
} from "./extended-shaders.ts";
import type { Bound, Model, Pass } from "./device.ts";
import type { GatedResidual, NgramPle, SparseAttn } from "../contracts/form.ts";

export type SparseAttnGpuState = {
  spec: SparseAttn;
  blockIndexerPipe: GPUComputePipeline;
  sparseAttnPipe: GPUComputePipeline;
  indexerProjectPipe?: GPUComputePipeline;
  indexerParamsBuf?: GPUBuffer;
  qIndexBuf?: GPUBuffer;
  kCacheBuf?: GPUBuffer;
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
  hcMixPipe?: GPUComputePipeline;
  hcCombinePipe?: GPUComputePipeline;
  hcMixedOut?: GPUBuffer;
  hcInjectOut?: GPUBuffer;
};

export type NgramPleGpuState = {
  spec: NgramPle;
  stepPipe: GPUComputePipeline;
  convState: GPUBuffer;
  outBuf: GPUBuffer;
  paramsBuf: GPUBuffer;
  pleDim: number;
  vDim: number;
  embedDim: number;
  convKernel: number;
};

export type ErgoResidualGpuState = {
  residualPipe: GPUComputePipeline;
};

export type GpuExtensionBindings = {
  sparseAttn?: {
    qIndexBuf: Bound;
    kBlocksBuf: Bound;
    selectedBuf?: Bound;
    indexerWeights?: {
      xbBuf: Bound;
      qProjBuf: Bound;
      kProjBuf: Bound;
      qkNormBuf: Bound;
      hasQNorm?: boolean;
      hasKNorm?: boolean;
    };
    autoRoute?: boolean;
    measuredGpuToCpuRatio?: number | null;
    forceBackend?: "cpu" | "gpu";
    thresholds?: Partial<SparseAttnGpuThresholds>;
  };
  gatedResidual?: { streamsIn: Bound; betaBuf: Bound; mixBuf: Bound; streamsOut?: GPUBuffer };
  hyperConnections?: {
    streamsBuf: Bound;
    hcNormBuf: Bound;
    hcDownInjectBuf: Bound;
    hcUpBuf: Bound;
    hasInject?: boolean;
    mixedOutBuf?: GPUBuffer;
    injectOutBuf?: GPUBuffer;
    streamsOutBuf?: GPUBuffer;
  };
  ngramPle?: {
    pleEmbBuf: Bound;
    pleKvBuf: Bound;
    pleConv1dBuf: Bound;
    pleNormsBuf: Bound;
    convStateBuf?: GPUBuffer;
    outBuf?: GPUBuffer;
  };
  mamba2?: {
    bBuf: Bound;
    cBuf: Bound;
    dtBuf: Bound;
    aLogBuf: Bound;
    skipDBuf: Bound;
    stateBuf: GPUBuffer;
    nHeads: number;
    headDim: number;
    stateDim: number;
    nGroups?: number;
  };
  rwkv7?: {
    stateBuf: GPUBuffer;
    wBuf: Bound;
    kkBuf: Bound;
    aBuf: Bound;
    vBuf: Bound;
    kTildeBuf: Bound;
    rBuf: Bound;
    nHeads: number;
    headDim: number;
  };
  ergoResidual?: { normOutBuf: Bound; gateBuf: Bound; useSigmoid?: boolean };
  mxfp4?: { blocksBuf: Bound; scalesBuf: Bound; rows: number; cols: number; addResidual?: boolean };
  mxfp4Interleaved?: { rawBuf: Bound; rows: number; cols: number; expert?: number; baseByteOffset?: number; addResidual?: boolean };
  mlx4?: { wBuf: Bound; scalesBuf: Bound; biasesBuf: Bound; rows: number; cols: number };
  kvQ8Attn?: { kQuantsBuf: Bound; kScalesBuf: Bound; vQuantsBuf: Bound; vScalesBuf: Bound };
  kvQ4Attn?: {
    kQuantsBuf: Bound;
    kScalesBuf: Bound;
    vQuantsBuf: Bound;
    vScalesBuf: Bound;
    kSrcBuf?: Bound;
    vSrcBuf?: Bound;
  };
  mlaAttn?: {
    qAbsBuf: Bound;
    qRopeBuf: Bound;
    kvCacheBuf: Bound;
    latentOutBuf: GPUBuffer;
    nHeads: number;
    kvLoraRank: number;
    qkRopeHeadDim: number;
    qkHeadDim: number;
  };
  llama4Attn?: {
    kCacheBuf: Bound;
    vCacheBuf: Bound;
    chunkSize: number;
    isNope: boolean;
    floorScale?: number;
    attnScale?: number;
  };
};

export type LazyExtensionFallback = {
  readonly chunk: ExtensionChunkName;
  readonly reason: string;
  readonly userMessage: string;
  readonly fallback: "cpu";
};

export type GpuExtensionsState = {
  families?: ShaderFamily[];
  sparseAttn?: SparseAttnGpuState;
  gatedResidual?: GatedResidualGpuState;
  ergoResidual?: ErgoResidualGpuState;
  mxfp4?: Mxfp4GpuState;
  mlx4?: Mlx4GpuState;
  kvQ8Attn?: KvQ8AttnGpuState;
  kvQ4Attn?: KvQ4AttnGpuState;
  mlaAttn?: MlaAttnGpuState;
  llama4Attn?: Llama4AttnGpuState;
  ngramPle?: NgramPleGpuState;
  mamba2?: Mamba2GpuState;
  extended?: ExtendedShadersGpuState;
  lazyFallbacks?: readonly LazyExtensionFallback[];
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
  indexerWeights?: {
    xbBuf: Bound;
    qProjBuf: Bound;
    kProjBuf: Bound;
    qkNormBuf: Bound;
    hasQNorm?: boolean;
    hasKNorm?: boolean;
  };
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
  const [blockIndexerPipe, sparseAttnPipe, indexerProjectPipe] = await Promise.all([
    pipelineOf(m, ENGINE.SPARSE_BLOCK_INDEXER),
    pipelineOf(m, ENGINE.SPARSE_FLASH_ATTN),
    spec.weights ? pipelineOf(m, ENGINE.SPARSE_INDEXER_PROJECT) : Promise.resolve(undefined),
  ]);
  const maxBlocks = Math.max(1, Math.ceil(m.plan.seqLen / spec.block_size));
  return {
    spec,
    blockIndexerPipe,
    sparseAttnPipe,
    ...(indexerProjectPipe
      ? {
          indexerProjectPipe,
          indexerParamsBuf: buffer(m, 32, UNIFORM | COPY_DST),
          qIndexBuf: buffer(m, Math.max(16, spec.index_heads * spec.index_dim * 4), STORAGE),
          kCacheBuf: buffer(m, Math.max(16, m.plan.seqLen * spec.index_dim * 4), STORAGE),
        }
      : {}),
    blockScores: buffer(m, Math.max(16, maxBlocks * 4), STORAGE),
    selectedBlocks: buffer(m, Math.max(16, spec.top_blocks * 4), STORAGE),
    idxParamsBuf: buffer(m, 16, UNIFORM | COPY_DST),
    attnParamsBuf: buffer(m, 32, UNIFORM | COPY_DST),
    maxBlocks,
  };
}

/** T3139.2.3: Build WebGPU compute pass for weighted Sparse Attention learned Q/K indexer projection. */
export function sparseIndexerProjectPass(
  m: Model,
  state: SparseAttnGpuState,
  opts: {
    xbBuf: Bound;
    qProjBuf: Bound;
    kProjBuf: Bound;
    qkNormBuf: Bound;
    qIndexOutBuf?: GPUBuffer;
    kCacheOutBuf?: GPUBuffer;
    pos: number;
    hasQNorm?: boolean;
    hasKNorm?: boolean;
  },
): Pass {
  const pipe = state.indexerProjectPipe;
  const paramsBuf = state.indexerParamsBuf;
  const qOut = opts.qIndexOutBuf ?? state.qIndexBuf;
  const kOut = opts.kCacheOutBuf ?? state.kCacheBuf;
  if (!pipe || !paramsBuf || !qOut || !kOut) {
    throw new Error("sparseIndexerProjectPass: weighted sparse indexer pipeline/buffers not initialized (requires spec.weights).");
  }
  const { spec } = state;
  const { plan } = m;
  const bytes = sparseIndexerProjectParams(
    plan.dim,
    spec.index_heads,
    spec.index_dim,
    opts.pos,
    plan.seqLen,
    plan.eps,
    opts.hasQNorm ?? false,
    opts.hasKNorm ?? false,
  );
  m.device.queue.writeBuffer(paramsBuf, 0, bytes);
  return [
    pipe,
    bind(m, pipe, [opts.xbBuf, opts.qProjBuf, opts.kProjBuf, opts.qkNormBuf, qOut, kOut, paramsBuf]),
    spec.index_heads + 1,
    1,
  ];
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

function isSparseAttnRoutingActive(opts: SparseAttnPassOptions): boolean {
  return opts.autoRoute === true || opts.forceBackend !== undefined || opts.measuredGpuToCpuRatio !== undefined;
}

/** Build ordered WebGPU compute passes for Sparse Attention (block indexer -> selected-block flash attention). */
export function sparseAttnPasses(
  m: Model,
  state: SparseAttnGpuState,
  opts: SparseAttnPassOptions,
): Pass[] {
  if (isSparseAttnRoutingActive(opts) && !sparseAttnRouteOf(state, opts).useGpu) {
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

  const passes: Pass[] = [];
  let qIndexForBlock: Bound = opts.qIndexBuf;
  if (opts.indexerWeights && state.indexerProjectPipe && state.qIndexBuf) {
    passes.push(
      sparseIndexerProjectPass(m, state, {
        xbBuf: opts.indexerWeights.xbBuf,
        qProjBuf: opts.indexerWeights.qProjBuf,
        kProjBuf: opts.indexerWeights.kProjBuf,
        qkNormBuf: opts.indexerWeights.qkNormBuf,
        pos: opts.pos,
        hasQNorm: opts.indexerWeights.hasQNorm,
        hasKNorm: opts.indexerWeights.hasKNorm,
      }),
    );
    qIndexForBlock = state.qIndexBuf;
  }
  const indexerPass: Pass = [
    state.blockIndexerPipe,
    bind(m, state.blockIndexerPipe, [qIndexForBlock, opts.kBlocksBuf, state.blockScores, state.idxParamsBuf]),
    Math.ceil(numBlocks / 64),
    1,
  ];
  const attnPass: Pass = [
    state.sparseAttnPipe,
    bind(m, state.sparseAttnPipe, [opts.qBuf, opts.kBuf, opts.vBuf, opts.selectedBuf ?? state.selectedBlocks, opts.outBuf, state.attnParamsBuf]),
    Math.ceil(plan.headSize / 64),
    plan.heads,
  ];
  passes.push(indexerPass, attnPass);
  return passes;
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
  const decision = isSparseAttnRoutingActive(opts) ? sparseAttnRouteOf(state, opts) : { useGpu: true, reason: "direct-gpu" };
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
  const [mixPipe, hcMixPipe, hcCombinePipe] = await Promise.all([
    pipelineOf(m, ENGINE.GATED_RESIDUAL_MIX),
    spec.hyper_connections ? pipelineOf(m, ENGINE.HYPER_CONNECTION_MIX) : Promise.resolve(undefined),
    spec.hyper_connections ? pipelineOf(m, ENGINE.HYPER_CONNECTION_COMBINE) : Promise.resolve(undefined),
  ]);
  const streamsOut = buffer(m, Math.max(16, spec.streams * m.plan.dim * 4), STORAGE);
  return {
    spec,
    mixPipe,
    streamsOut,
    ...(hcMixPipe && hcCombinePipe
      ? {
          hcMixPipe,
          hcCombinePipe,
          hcMixedOut: buffer(m, Math.max(16, m.plan.dim * 4), STORAGE),
          hcInjectOut: buffer(m, Math.max(16, spec.streams * 4), STORAGE),
        }
      : {}),
  };
}

/** T3139.2.3: Build WebGPU compute pass for Qwen4 Hyper-Connections low-rank stream mix (`HYPER_CONNECTION_MIX`). */
export function hyperConnectionMixPass(
  m: Model,
  state: GatedResidualGpuState,
  opts: {
    streamsBuf: Bound;
    hcNormBuf: Bound;
    hcDownInjectBuf: Bound;
    hcUpBuf: Bound;
    hasInject?: boolean;
    mixedOutBuf?: GPUBuffer;
    injectOutBuf?: GPUBuffer;
  },
): Pass {
  const pipe = state.hcMixPipe;
  const mixedOut = opts.mixedOutBuf ?? state.hcMixedOut;
  const injectOut = opts.injectOutBuf ?? state.hcInjectOut;
  if (!pipe || !mixedOut || !injectOut) {
    throw new Error("hyperConnectionMixPass: hyper-connections pipeline/buffers not initialized (requires spec.hyper_connections).");
  }
  const { spec } = state;
  const params = uniform(m, hyperConnectionMixParams(spec.streams, m.plan.dim, spec.rank, m.plan.eps, opts.hasInject ?? true));
  return [
    pipe,
    bind(m, pipe, [opts.streamsBuf, opts.hcNormBuf, opts.hcDownInjectBuf, opts.hcUpBuf, mixedOut, injectOut, params]),
    Math.ceil(Math.max(m.plan.dim, spec.streams) / 64),
    1,
  ];
}

/** T3139.2.3: Build WebGPU compute pass for Qwen4 Hyper-Connections stream injection (`HYPER_CONNECTION_COMBINE`). */
export function hyperConnectionCombinePass(
  m: Model,
  state: GatedResidualGpuState,
  opts: {
    streamsInBuf: Bound;
    sublayerOutBuf: Bound;
    injectBuf?: Bound;
    streamsOutBuf?: GPUBuffer;
  },
): Pass {
  const pipe = state.hcCombinePipe;
  const inject = opts.injectBuf ?? state.hcInjectOut;
  if (!pipe || !inject) {
    throw new Error("hyperConnectionCombinePass: hyper-connections combine pipeline/inject buffer not initialized.");
  }
  const { spec } = state;
  const params = uniform(m, hyperConnectionCombineParams(spec.streams, m.plan.dim));
  return [
    pipe,
    bind(m, pipe, [opts.streamsInBuf, opts.sublayerOutBuf, inject, opts.streamsOutBuf ?? state.streamsOut, params]),
    Math.ceil(m.plan.dim / 64),
    spec.streams,
  ];
}

/** T3139.2.3: Compile Qwen4 N-gram PLE WGSL pipeline and allocate conv state + output buffers. */
export async function prepareNgramPle(m: Model, spec: NgramPle): Promise<NgramPleGpuState> {
  const stepPipe = await pipelineOf(m, ENGINE.NGRAM_PLE_STEP);
  const vDim = m.plan.dim;
  const pleDim = m.plan.gatedResidual?.hyper_connections ? m.plan.gatedResidual.streams * vDim : vDim;
  const embedDim = spec.proj_dim ?? spec.embed_dim ?? spec.dim;
  const convKernel = spec.conv_kernel ?? 4;
  const stateElems = Math.max(1, Math.max(0, convKernel - 1) * pleDim);
  return {
    spec,
    stepPipe,
    convState: buffer(m, Math.max(16, stateElems * 4), STORAGE),
    outBuf: buffer(m, Math.max(16, pleDim * 4), STORAGE),
    paramsBuf: buffer(m, 32, UNIFORM | COPY_DST),
    pleDim,
    vDim,
    embedDim,
    convKernel,
  };
}

/** T3139.2.3: Build WebGPU compute pass for Qwen4 N-gram PLE conditional memory step (`NGRAM_PLE_STEP`). */
export function ngramPleStepPass(
  m: Model,
  state: NgramPleGpuState,
  opts: {
    hiddenBuf: Bound;
    pleEmbBuf: Bound;
    pleKvBuf: Bound;
    pleConv1dBuf: Bound;
    pleNormsBuf: Bound;
    convStateBuf?: GPUBuffer;
    outBuf?: GPUBuffer;
  },
): Pass {
  const bytes = ngramPleStepParams(state.pleDim, state.vDim, state.embedDim, state.convKernel, m.plan.eps);
  m.device.queue.writeBuffer(state.paramsBuf, 0, bytes);
  return [
    state.stepPipe,
    bind(m, state.stepPipe, [
      opts.hiddenBuf,
      opts.pleEmbBuf,
      opts.pleKvBuf,
      opts.pleConv1dBuf,
      opts.pleNormsBuf,
      opts.convStateBuf ?? state.convState,
      opts.outBuf ?? state.outBuf,
      state.paramsBuf,
    ]),
    Math.ceil(state.pleDim / 64),
    1,
  ];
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

type ExtendedShadersLoadResult = Awaited<ReturnType<typeof loadExtendedShaders>>;
export type ExtendedShadersModule = Extract<ExtendedShadersLoadResult, { ok: true }>["module"];
export type ExtendedShadersLoader = () => Promise<ChunkLoadResult<ExtendedShadersModule>>;

let cachedExtendedShaders: ExtendedShadersModule | null = null;
let pendingExtendedShaders: Promise<ChunkLoadResult<ExtendedShadersModule>> | null = null;

/** Returns true once the lazy extended-shaders chunk has been loaded into memory. */
export function isExtendedShadersLoaded(): boolean {
  return cachedExtendedShaders !== null;
}

/** Reset cached lazy extension chunk state (intended for tests and GPU device reset). */
export function resetLazyExtensionCache(): void {
  cachedExtendedShaders = null;
  pendingExtendedShaders = null;
}

/** Lazily load and cache the extended GPU shaders module via `lazy-extensions.ts` with CPU fallback on failure. */
export async function ensureExtendedShaders(
  loader?: ExtendedShadersLoader,
): Promise<ChunkLoadResult<ExtendedShadersModule>> {
  if (loader !== undefined) {
    const res = await loader();
    if (res.ok) {
      cachedExtendedShaders = res.module;
    }
    return res;
  }
  if (cachedExtendedShaders !== null) {
    return { ok: true, chunk: "extensions", module: cachedExtendedShaders };
  }
  if (pendingExtendedShaders !== null) {
    return pendingExtendedShaders;
  }
  const request = loadExtendedShaders()
    .then((res) => {
      if (res.ok) {
        cachedExtendedShaders = res.module;
      }
      return res;
    })
    .finally(() => {
      if (pendingExtendedShaders === request) {
        pendingExtendedShaders = null;
      }
    });
  pendingExtendedShaders = request;
  return request;
}

async function requireExtendedShaders(loader?: ExtendedShadersLoader): Promise<ExtendedShadersModule> {
  const res = await ensureExtendedShaders(loader);
  if (!res.ok) {
    throw new Error(res.userMessage);
  }
  return res.module;
}

function getLoadedExtendedShaders(caller: string): ExtendedShadersModule {
  if (cachedExtendedShaders === null) {
    throw new Error(`${caller}: extended shaders chunk is not loaded; call prepareGpuExtensions() or the corresponding prepare*() first.`);
  }
  return cachedExtendedShaders;
}

/** Release all GPU buffers owned by a `GpuExtensionsState` safely via `releaseExtensionResources`. */
export function releaseGpuExtensions(state: GpuExtensionsState | null | undefined): number {
  if (!state) return 0;
  const resources: (DestroyableResource | null | undefined)[] = [
    state.sparseAttn?.indexerParamsBuf,
    state.sparseAttn?.qIndexBuf,
    state.sparseAttn?.kCacheBuf,
    state.sparseAttn?.blockScores,
    state.sparseAttn?.selectedBlocks,
    state.sparseAttn?.idxParamsBuf,
    state.sparseAttn?.attnParamsBuf,
    state.gatedResidual?.streamsOut,
    state.gatedResidual?.hcMixedOut,
    state.gatedResidual?.hcInjectOut,
    state.ngramPle?.convState,
    state.ngramPle?.outBuf,
    state.ngramPle?.paramsBuf,
    state.kvQ8Attn?.paramsBuf,
    state.kvQ4Attn?.paramsBuf,
    state.kvQ4Attn?.quantizeParamsBuf,
    state.mlaAttn?.paramsBuf,
    state.llama4Attn?.paramsBuf,
    state.mamba2?.paramsBuf,
  ];
  return releaseExtensionResources(resources);
}

/** Prepare all next-gen architecture WebGPU extension states requested by the model plan. */
export async function prepareGpuExtensions(
  m: Model,
  opts?: {
    readonly kvQ8Attn?: boolean;
    readonly kvQ4Attn?: boolean;
    readonly mlaAttn?: boolean;
    readonly llama4Attn?: boolean;
    readonly mlx4?: boolean;
    readonly mamba2?: boolean;
    readonly rwkv7?: boolean;
    readonly extended?: boolean;
    readonly loadExtended?: ExtendedShadersLoader;
  },
): Promise<GpuExtensionsState | undefined> {
  const { plan } = m;
  const families = selectRequiredShaderFamilies({
    ...capabilitiesFromPlan(plan),
    ...(opts?.mlaAttn ? { hasMla: true } : {}),
  });
  const wantErgo = Boolean(plan.moe && (plan.moe.router === "sigmoid" || plan.moe.expert_norm));
  const wantMxfp4 = families.includes("mxfp4") || wantErgo;
  const wantKvQ8 = Boolean(opts?.kvQ8Attn);
  const wantKvQ4 = Boolean(opts?.kvQ4Attn);
  const wantMla = Boolean(opts?.mlaAttn);
  const wantLlama4 = Boolean(opts?.llama4Attn);
  const wantMlx4 = Boolean(opts?.mlx4);
  const wantNgramPle = Boolean(plan.ngramPle);
  const planKinds: readonly string[] = Array.isArray(plan.kinds) ? plan.kinds : [];
  const wantMamba2 = Boolean(opts?.mamba2 || planKinds.includes("mamba2"));
  const wantExtended = Boolean(opts?.extended || opts?.rwkv7 || planKinds.includes("rwkv7"));
  if (
    ![
      plan.sparseAttn, plan.gatedResidual, wantErgo, wantKvQ8, wantKvQ4,
      wantMla, wantLlama4, wantMlx4, wantNgramPle, wantMamba2, wantExtended,
    ].some(Boolean)
  ) {
    return undefined;
  }
  const needExtendedChunk = wantMlx4 || wantMla || wantLlama4 || wantMamba2 || wantExtended;
  const lazyFallbacks: LazyExtensionFallback[] = [];
  let extMod: ExtendedShadersModule | null = null;
  if (needExtendedChunk) {
    const extChunkRes = await ensureExtendedShaders(opts?.loadExtended);
    if (extChunkRes.ok) {
      extMod = extChunkRes.module;
    } else {
      lazyFallbacks.push({
        chunk: extChunkRes.chunk,
        reason: extChunkRes.reason,
        userMessage: extChunkRes.userMessage,
        fallback: extChunkRes.fallback,
      });
    }
  }
  const [sparseAttn, gatedResidual, ergoResidual, mxfp4, mlx4, kvQ8Attn, kvQ4Attn, mlaAttn, llama4Attn, ngramPle, mamba2, extended] = await Promise.all([
    plan.sparseAttn ? prepareSparseAttn(m, plan.sparseAttn) : Promise.resolve(undefined),
    plan.gatedResidual ? prepareGatedResidual(m, plan.gatedResidual) : Promise.resolve(undefined),
    wantErgo ? prepareErgoResidual(m) : Promise.resolve(undefined),
    wantMxfp4 ? prepareMxfp4(m) : Promise.resolve(undefined),
    wantMlx4 && extMod ? extMod.prepareMlx4(m) : Promise.resolve(undefined),
    wantKvQ8 ? prepareKvQ8Attn(m) : Promise.resolve(undefined),
    wantKvQ4 ? prepareKvQ4Attn(m) : Promise.resolve(undefined),
    wantMla && extMod ? extMod.prepareMlaAttn(m) : Promise.resolve(undefined),
    wantLlama4 && extMod ? extMod.prepareLlama4Attn(m) : Promise.resolve(undefined),
    plan.ngramPle ? prepareNgramPle(m, plan.ngramPle) : Promise.resolve(undefined),
    wantMamba2 && extMod ? extMod.prepareMamba2(m) : Promise.resolve(undefined),
    wantExtended && extMod ? extMod.prepareExtendedShaders(m, opts?.extended ? undefined : { wkv7Step: true }) : Promise.resolve(undefined),
  ]);
  return {
    families,
    sparseAttn,
    gatedResidual,
    ergoResidual,
    mxfp4,
    mlx4,
    kvQ8Attn,
    kvQ4Attn,
    mlaAttn,
    llama4Attn,
    ngramPle,
    mamba2,
    extended,
    ...(lazyFallbacks.length > 0 ? { lazyFallbacks } : {}),
  };
}

export async function prepareExtendedShaders(
  m: Model,
  selection?: ExtendedShadersSelection,
): Promise<ExtendedShadersGpuState> {
  const mod = await requireExtendedShaders();
  return mod.prepareExtendedShaders(m, selection);
}

export async function prepareLlama4Attn(m: Model): Promise<Llama4AttnGpuState> {
  const mod = await requireExtendedShaders();
  return mod.prepareLlama4Attn(m);
}

export async function prepareMamba2(m: Model): Promise<Mamba2GpuState> {
  const mod = await requireExtendedShaders();
  return mod.prepareMamba2(m);
}

export async function prepareMlaAttn(m: Model, useSubgroups?: boolean): Promise<MlaAttnGpuState> {
  const mod = await requireExtendedShaders();
  return mod.prepareMlaAttn(m, useSubgroups);
}

export async function prepareMlx4(m: Model): Promise<Mlx4GpuState> {
  const mod = await requireExtendedShaders();
  return mod.prepareMlx4(m);
}

export function llama4AttnPass(...args: Parameters<ExtendedShadersModule["llama4AttnPass"]>): Pass {
  return getLoadedExtendedShaders("llama4AttnPass").llama4AttnPass(...args);
}

export function mamba2StepPass(...args: Parameters<ExtendedShadersModule["mamba2StepPass"]>): Pass {
  return getLoadedExtendedShaders("mamba2StepPass").mamba2StepPass(...args);
}

export function mlaAttnPass(...args: Parameters<ExtendedShadersModule["mlaAttnPass"]>): Pass {
  return getLoadedExtendedShaders("mlaAttnPass").mlaAttnPass(...args);
}

export function mlx4MatvecPass(...args: Parameters<ExtendedShadersModule["mlx4MatvecPass"]>): Pass {
  return getLoadedExtendedShaders("mlx4MatvecPass").mlx4MatvecPass(...args);
}

export function wkv7StepPass(...args: Parameters<ExtendedShadersModule["wkv7StepPass"]>): Pass {
  return getLoadedExtendedShaders("wkv7StepPass").wkv7StepPass(...args);
}

export type { ExtendedShadersGpuState, Llama4AttnGpuState, Mamba2GpuState, MlaAttnGpuState, Mlx4GpuState };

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

export type KvQ4AttnGpuState = {
  attnPipe: GPUComputePipeline;
  quantizePipe: GPUComputePipeline;
  paramsBuf: GPUBuffer;
  quantizeParamsBuf: GPUBuffer;
};

/** Compile WebGPU Q4_0 KV quantize + decode attention pipelines and allocate reusable uniform buffers. */
export async function prepareKvQ4Attn(m: Model): Promise<KvQ4AttnGpuState> {
  const [attnPipe, quantizePipe] = await Promise.all([
    pipelineOf(m, ENGINE.KV_Q4_0_ATTN),
    pipelineOf(m, ENGINE.KV_Q4_0_QUANTIZE),
  ]);
  const paramsBuf = buffer(m, 32, UNIFORM | COPY_DST);
  const quantizeParamsBuf = buffer(m, 32, UNIFORM | COPY_DST);
  return { attnPipe, quantizePipe, paramsBuf, quantizeParamsBuf };
}

/** T3160.1.1: Build WebGPU compute pass to quantize one token's fp32 K or V vector into a Q4_0 KV cache at `pos`. */
export function kvQ4QuantizePass(
  m: Model,
  state: KvQ4AttnGpuState,
  opts: {
    srcBuf: Bound;
    quantsBuf: Bound;
    scalesBuf: Bound;
    pos: number;
    nKvHeads?: number;
    headSize?: number;
  },
): Pass {
  const { plan } = m;
  const nKvHeads = opts.nKvHeads ?? plan.kvHeads;
  const headSize = opts.headSize ?? plan.headSize;
  const words = kvQ4_0QuantizeParams(nKvHeads, headSize, opts.pos);
  m.device.queue.writeBuffer(state.quantizeParamsBuf, 0, words);
  const totalBlocks = nKvHeads * (headSize >> 5);
  const blockPairs = Math.ceil(totalBlocks / 2);
  return [
    state.quantizePipe,
    bind(m, state.quantizePipe, [opts.srcBuf, opts.quantsBuf, opts.scalesBuf, state.quantizeParamsBuf]),
    Math.ceil(blockPairs / 64),
    1,
  ];
}

/** T3160.1.1: Build WebGPU compute pass for single-token Q4_0 KV decode attention. */
export function kvQ4AttnPass(
  m: Model,
  state: KvQ4AttnGpuState,
  opts: {
    qBuf: Bound;
    kQuantsBuf: Bound;
    kScalesBuf: Bound;
    vQuantsBuf: Bound;
    vScalesBuf: Bound;
    outBuf: GPUBuffer;
    pos: number;
    nHeads?: number;
    nKvHeads?: number;
    headSize?: number;
  },
): Pass {
  const { plan } = m;
  const nHeads = opts.nHeads ?? plan.heads;
  const nKvHeads = opts.nKvHeads ?? plan.kvHeads;
  const headSize = opts.headSize ?? plan.headSize;
  const words = kvQ4_0AttnParams(nHeads, nKvHeads, headSize, opts.pos);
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
    Math.ceil(headSize / 64),
    nHeads,
  ];
}
