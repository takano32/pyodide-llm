import { formatGpuScopeError } from "./pipeline-cache.ts";
// gpu/tokenrun.ts (T740, T884.1): GPU token dispatch and step execution split from gpu/tokens.ts.
import { MAP_READ, bind, dispatch, dispatchDynamic, dispatchIndirect, widestHead } from "./device.ts";
import { GROUP } from "../shaders/common.ts";
import { flashVecSplits } from "../shaders/attentionvec.ts";
import { MUL_MAT_VEC_ROWS, ORT_DP4A_MATVEC_ROWS } from "../shaders/fused.ts";
import { STATE_NOT_FINITE, STATE_BYTES } from "../shaders/run.ts";
import { PACKINGS } from "./packings.ts";
import { moePasses } from "./moe.ts";
import { mxfp4InterleavedPass, mxfp4MatvecPass } from "./mxfp4.ts";
import { ergoResidualPass, gatedResidualPass, hyperConnectionCombinePass, hyperConnectionMixPass, kvQ4AttnPass, kvQ4QuantizePass, kvQ8AttnPass, llama4AttnPass, mamba2StepPass, mlaAttnPass, mlx4MatvecPass, ngramPleStepPass, sparseAttnPasses, wkv7StepPass } from "./extensions.ts";
import type { Model, Pass } from "./device.ts";
import type { TablePiece } from "./weights.ts";
import { attendingOf } from "./kinds.ts";
import type { TensorName } from "../contracts/plan.ts";
import { bindAt, floatHead, idsBytesOf } from "./tokens.ts";
import { isCpuFfnLayer } from "./hybrid-ffn.ts";
import type { Entry, Feed, Held, Ran, Run, TokenForm, TokenRole } from "./tokens.ts";

type WeightVectors = NonNullable<Model["weights"]["vectors"]>;
type TokenTables = NonNullable<Model["weights"]["tables"]>;

type TokenPassOps = {
  matrix: (role: TokenRole, held: Held, input: Entry[], params: GPUBuffer, count: number, output: Entry[]) => Pass;
  quantize: (x: GPUBuffer, params: GPUBuffer, n: number) => Pass;
  normed: (weights: GPUBuffer, bias: GPUBuffer | null | undefined, params: GPUBuffer, floats?: boolean, taken?: Pass[] | null) => Feed;
  plain: (x: GPUBuffer, params: GPUBuffer, n: number) => Omit<Feed, "norm">;
  added: (to: GPUBuffer, bias: GPUBuffer, shape: GPUBuffer, n: number) => Pass;
  biased: (to: GPUBuffer, name: "bo" | "b1" | "b2", l: number) => Pass[];
  held: (name: TensorName, l: number) => Held;
};

// the workgroups of rows by the fused shaders' rows a workgroup, over x and then y (they number them so)
function spread(m: Model, rows: number, perGroup: number): [number, number] {
  const groups = Math.ceil(rows / perGroup), across = Math.min(groups, m.device.limits.maxComputeWorkgroupsPerDimension);
  return [across, Math.ceil(groups / across)];
}

function createTokenPassOps(m: Model, form: TokenForm, V: WeightVectors): TokenPassOps {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, W = m.weights, b = m.block, P = form.pipes;
  const rows = form.dp4a ? ORT_DP4A_MATVEC_ROWS : MUL_MAT_VEC_ROWS;
  // (T547.2.3: no scales where a matrix's blocks hold them, Q4_K's)
  // (T547.2.4: a matrix of no scales apart, Q4_K's blocks, by the pipeline's counterpart for them)
  // (T547.3.3: by the type of its blocks, the third of what it is held as: weights.ts's Piece and Joined)
  const matrix = (role: TokenRole, [w, s, packing]: Held, input: Entry[], params: GPUBuffer, count: number, output: Entry[]): Pass => {
    // (T642.14: by what the GPU holds it as: binary's as ternary's)
    const on = packing && PACKINGS[packing].on, key = on && on !== "int8" ? `${role}:${on}` : role, pipeline = form.pipes[key];
    // (T579's review: a matrix of a role or a packing no kind's matrices() says has no pipeline: said here, not as a bind
    // group of none)
    if (!pipeline) throw new Error(`a token's step has no pipeline for ${key}: no kind's matrices() says a matrix of it`);
    return [pipeline, bindAt(m, pipeline, [[0, w], ...(s ? [[1, s] satisfies Entry] : []), ...input, [3, params], ...output]), ...spread(m, count, rows)];
  };
  // (T271.1: in a rotated basis R of the vector, quantized: ROTATE_QUANTIZE with the signs of its width)
  const quantize = (x: GPUBuffer, params: GPUBuffer, n: number): Pass => (b.rotate && W.signs && g.u.rotate && plan.rotated
    ? [b.rotate.quantize, bindAt(m, b.rotate.quantize, [[0, x], [1, g.xq], [2, g.xs], [3, W.signs[n]], [4, g.u.rotate[n]]]), n / plan.rotated.block, 1]
    : [b.quantize, bindAt(m, b.quantize, [[0, x], [1, g.xq], [2, g.xs], [3, params], [4, g.step]]), Math.ceil(n / GROUP / 64), 1]);
  // What a matrix reads: { norm, quantize, input }, the dispatches before it (the stream's norm where it is one of its
  // own, the quantizing of DP4A's vector: T175) and its bindings of the vector.
  // The stream normed, for a matrix of floats (T150's; T226: the classifier of a model with outlier channels on DP4A
  // too) or of DP4A: RMSNorm on the read of T150's matrices, or with DP4A's quantizer (NORM_QUANTIZE); else a dispatch
  // of its own into xb (the prompt's RMSNORM, T175's form with the norms apart; T226: the prompt's LAYER_NORM with its
  // bias, T154), which the matrix reads as it is or quantized
  // (T232, taken: what changes the normed stream before it is quantized, a ternary classifier's outlier channels
  // taken out of it: the norm is then a dispatch of its own whatever the form)
  const normed = (weights: GPUBuffer, bias: GPUBuffer | null | undefined, params: GPUBuffer, floats = !form.dp4a, taken: Pass[] | null = null): Feed => {
    const apart = (): Pass[] => [[b.norm, bind(m, b.norm, plan.layerNorm && bias ? [g.h, weights, bias, g.xb, params, g.step] : [g.h, weights, g.xb, params, g.step]), 1, 1], ...(taken ?? [])];
    if (floats) return plan.layerNorm ? { norm: apart(), quantize: [], input: [[2, g.xb]] } : { norm: [], quantize: [], input: [[2, g.h], [4, weights]] };
    if (!form.normApart && !plan.layerNorm && !taken) {
      return { norm: [[P.normQuantize, bindAt(m, P.normQuantize, [[0, g.h], [1, weights], [2, g.xq], [3, g.xs], [4, params], [5, g.step]]), 1, 1]],
        quantize: [], input: [[2, g.xq], [4, g.xs]] };
    }
    return { norm: apart(), quantize: [quantize(g.xb, g.u.quantizeNormed, plan.dim)], input: [[2, g.xq], [4, g.xs]] };
  };
  // a vector as it is (the attention's output, the activation's)
  const plain = (x: GPUBuffer, params: GPUBuffer, n: number): Omit<Feed, "norm"> => (form.dp4a ? { quantize: [quantize(x, params, n)], input: [[2, g.xq], [4, g.xs]] } : { quantize: [], input: [[2, x]] });
  // T226: a bias added after a matrix (ADD: Qwen2's of q, k and v as one vector; T154's after o, w1 and w2)
  const added = (to: GPUBuffer, bias: GPUBuffer, shape: GPUBuffer, n: number): Pass => [b.add, bind(m, b.add, [to, bias, shape, g.step]), Math.ceil(n / 64), 1];
  const biased = (to: GPUBuffer, name: "bo" | "b1" | "b2", l: number) => {
    const vec = V[name], spec = plan.vectors[name];
    return vec && spec && g.u.biases ? [added(to, vec, g.u.biases[l][name], spec.size)] : [];
  };
  // (T334.1: a matrix of a stack of some layers at the layer's place in it, a Gemma 4's; else at the layer)
  const held = (name: TensorName, l: number) => {
    const mat = W.matrices[name], spec = plan.matrices[name];
    if (!mat || !spec) throw new Error(`missing matrix ${name}`);
    return mat.pieces[0].layers[spec.at?.[l] ?? l];
  };
  return { matrix, quantize, normed, plain, added, biased, held };
}

function buildEmbedPasses(m: Model, V: WeightVectors, tables: TokenTables, ops: TokenPassOps): Pass[] {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, W = m.weights, b = m.block;
  // (T209: a dispatch a piece of the table, each writing the row where the token is in its rows)
  const list: Pass[] = tables.embedding.map((piece, i): Pass =>
    // (T547.3.6: a table of blocks binds no scales, or (an IQ type) the codebooks there)
    [g.embed, bindAt(m, g.embed, [[0, piece.values], ...(piece.scales ? [[1, piece.scales] satisfies Entry] : []), [2, g.state], [3, g.h], [4, g.u.embed[i]]]), 1, 1]);
  // T226: GPT-2's learned positions: the row of the Step's position added to the embedding's (the CPU's embed())
  if (W.positions && g.u.positions) list.push(ops.added(g.h, W.positions, g.u.positions, plan.dim));
  // T271.1: the embedding of a rotated basis holds R^-1 of its rows: turned back (UNROTATE)
  if (b.rotate && W.signs && g.u.rotate && plan.rotated) {
    list.push([b.rotate.unrotate, bindAt(m, b.rotate.unrotate, [[0, g.h], [1, W.signs[plan.dim]], [2, g.u.rotate[plan.dim]]]), plan.dim / plan.rotated.block, 1]);
  }
  // T334.2: a Gemma 4's inputs of every layer, of the embedded row and the table's rows the CPU read (as a block's: the
  // projection of the stream as it is, then PER_LAYER_INPUTS' norm and the rows added, a layer at a time)
  const pl = g.perLayer;
  if (pl && b.perLayer && V.perLayerNorm && W.matrices.per_layer_projection) {
    const stream = ops.plain(g.h, g.u.quantizeNormed, plan.dim);
    list.push(...stream.quantize, ops.matrix("write", W.matrices.per_layer_projection.pieces[0].layers[0], stream.input, pl.u.project, plan.layers * pl.width, [[5, pl.projected]]),
      [b.perLayer.pipeline, bind(m, b.perLayer.pipeline, [pl.projected, V.perLayerNorm, pl.rows, pl.inputs, pl.u.norm, g.step]), plan.layers, 1]);
  }
  return list;
}

function buildAttnExtensionPasses(m: Model, l: number, place: number, positions: number): Pass[] {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, b = m.block, ext = b.extensions, extBind = ext?.bindings;
  if (!ext || !extBind || plan.kinds[l] !== "attention") return [];
  const list: Pass[] = [];
  const pos = Math.max(0, positions - 1);
  // T884.1.2: Sparse Attention decode dispatch (block indexer -> selected-block flash attention)
  if (ext.sparseAttn && extBind.sparseAttn && b.cache) {
    const numBlocks = Math.max(1, Math.ceil((pos + 1) / ext.sparseAttn.spec.block_size));
    list.push(...sparseAttnPasses(m, ext.sparseAttn, {
      qIndexBuf: extBind.sparseAttn.qIndexBuf,
      kBlocksBuf: extBind.sparseAttn.kBlocksBuf,
      qBuf: g.q,
      kBuf: b.cache.keys[place],
      vBuf: b.cache.values[place],
      outBuf: g.att,
      pos,
      numSelected: Math.min(ext.sparseAttn.spec.top_blocks, numBlocks),
      selectedBuf: extBind.sparseAttn.selectedBuf,
      indexerWeights: extBind.sparseAttn.indexerWeights,
      autoRoute: extBind.sparseAttn.autoRoute,
      measuredGpuToCpuRatio: extBind.sparseAttn.measuredGpuToCpuRatio,
      forceBackend: extBind.sparseAttn.forceBackend,
      thresholds: extBind.sparseAttn.thresholds,
    }));
  }
  // T3139.1.2, T3160.1.1: Q8_0 KV, Q4_0 KV, DeepSeek MLA, and Llama 4 attention decode dispatches
  if (ext.kvQ8Attn && extBind.kvQ8Attn) {
    list.push(kvQ8AttnPass(m, ext.kvQ8Attn, {
      qBuf: g.q,
      kQuantsBuf: extBind.kvQ8Attn.kQuantsBuf,
      kScalesBuf: extBind.kvQ8Attn.kScalesBuf,
      vQuantsBuf: extBind.kvQ8Attn.vQuantsBuf,
      vScalesBuf: extBind.kvQ8Attn.vScalesBuf,
      outBuf: g.att,
      pos,
    }));
  }
  if (ext.kvQ4Attn && extBind.kvQ4Attn) {
    if (extBind.kvQ4Attn.kSrcBuf) {
      list.push(kvQ4QuantizePass(m, ext.kvQ4Attn, {
        srcBuf: extBind.kvQ4Attn.kSrcBuf,
        quantsBuf: extBind.kvQ4Attn.kQuantsBuf,
        scalesBuf: extBind.kvQ4Attn.kScalesBuf,
        pos,
      }));
    }
    if (extBind.kvQ4Attn.vSrcBuf) {
      list.push(kvQ4QuantizePass(m, ext.kvQ4Attn, {
        srcBuf: extBind.kvQ4Attn.vSrcBuf,
        quantsBuf: extBind.kvQ4Attn.vQuantsBuf,
        scalesBuf: extBind.kvQ4Attn.vScalesBuf,
        pos,
      }));
    }
    list.push(kvQ4AttnPass(m, ext.kvQ4Attn, {
      qBuf: g.q,
      kQuantsBuf: extBind.kvQ4Attn.kQuantsBuf,
      kScalesBuf: extBind.kvQ4Attn.kScalesBuf,
      vQuantsBuf: extBind.kvQ4Attn.vQuantsBuf,
      vScalesBuf: extBind.kvQ4Attn.vScalesBuf,
      outBuf: g.att,
      pos,
    }));
  }
  if (ext.mlaAttn && extBind.mlaAttn) {
    list.push(mlaAttnPass(m, ext.mlaAttn, {
      qAbsBuf: extBind.mlaAttn.qAbsBuf,
      qRopeBuf: extBind.mlaAttn.qRopeBuf,
      kvCacheBuf: extBind.mlaAttn.kvCacheBuf,
      latentOutBuf: extBind.mlaAttn.latentOutBuf,
      nHeads: extBind.mlaAttn.nHeads,
      kvLoraRank: extBind.mlaAttn.kvLoraRank,
      qkRopeHeadDim: extBind.mlaAttn.qkRopeHeadDim,
      qkHeadDim: extBind.mlaAttn.qkHeadDim,
      pos,
    }));
  }
  if (ext.llama4Attn && extBind.llama4Attn) {
    list.push(llama4AttnPass(m, ext.llama4Attn, {
      qBuf: g.q,
      kCacheBuf: extBind.llama4Attn.kCacheBuf,
      vCacheBuf: extBind.llama4Attn.vCacheBuf,
      outBuf: g.att,
      pos,
      chunkSize: extBind.llama4Attn.chunkSize,
      isNope: extBind.llama4Attn.isNope,
      floorScale: extBind.llama4Attn.floorScale,
      attnScale: extBind.llama4Attn.attnScale,
    }));
  }
  return list;
}

function ffnPreNormPass(m: Model, V: WeightVectors, l: number): Pass {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, b = m.block;
  return [b.norm, bind(m, b.norm, plan.layerNorm && V.ffnBias ? [g.h, V.ffn, V.ffnBias, g.xb, g.u.norm[l], g.step] : [g.h, V.ffn, g.xb, g.u.norm[l], g.step]), 1, 1];
}

function buildLayerFfnPasses(
  m: Model,
  V: WeightVectors,
  ops: TokenPassOps,
  l: number,
  hidden: number,
  double: boolean,
  gated: boolean,
  ffn: Feed,
  activated: Omit<Feed, "norm">,
  joining: (post: GPUBuffer | undefined, held: Held, input: Entry[], params: GPUBuffer) => Pass[],
): Pass[] {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, W = m.weights, b = m.block, ext = b.extensions, extBind = ext?.bindings;
  const list: Pass[] = [];
  // T884.1.1, T3012: Sparse MoE FFN decode dispatch (with dense_layers fallback to standard FFN)
  const isDenseLayer = Boolean(b.moe?.moe.dense_layers?.includes(l));
  const mRouter = W.matrices.moe_router?.pieces[0]?.layers[0]?.[0];
  const mw1 = W.matrices.moe_w1?.pieces[0]?.layers[0]?.[0];
  const mw2 = W.matrices.moe_w2?.pieces[0]?.layers[0]?.[0];
  const mw3 = W.matrices.moe_w3?.pieces[0]?.layers[0]?.[0];
  if (b.moe && !isDenseLayer && mRouter && mw1 && mw2 && mw3) {
    if (!plan.parallel) list.push(ffnPreNormPass(m, V, l));
    const sw1 = W.matrices.moe_shared_w1?.pieces[0]?.layers[0]?.[0];
    const sw2 = W.matrices.moe_shared_w2?.pieces[0]?.layers[0]?.[0];
    const sw3 = W.matrices.moe_shared_w3?.pieces[0]?.layers[0]?.[0];
    list.push(...moePasses(m, b.moe, {
      layer: l,
      tokens: 1,
      xBuf: g.xb,
      routerBuf: mRouter,
      ...(V.moeRouterBias ? { biasBuf: V.moeRouterBias } : {}),
      w1Buf: mw1,
      w2Buf: mw2,
      w3Buf: mw3,
      ...(V.moeB1 ? { b1Buf: V.moeB1 } : {}),
      ...(V.moeB2 ? { b2Buf: V.moeB2 } : {}),
      ...(V.moeB3 ? { b3Buf: V.moeB3 } : {}),
      ...(sw1 && sw2 && sw3 ? { sharedW1Buf: sw1, sharedW2Buf: sw2, sharedW3Buf: sw3 } : {}),
      ...(V.moeSharedGate ? { sharedGateBuf: V.moeSharedGate } : {}),
      outBuf: g.h,
      addResidual: true,
    }));
  } else if (ext?.mxfp4 && extBind?.mxfp4) {
    // T884.1.1: MXFP4 row-vector multiply decode dispatch
    if (!plan.parallel) list.push(ffnPreNormPass(m, V, l));
    list.push(mxfp4MatvecPass(m, ext.mxfp4, {
      blocksBuf: extBind.mxfp4.blocksBuf,
      scalesBuf: extBind.mxfp4.scalesBuf,
      xBuf: g.xb,
      yBuf: g.h,
      rows: extBind.mxfp4.rows,
      cols: extBind.mxfp4.cols,
      addResidual: extBind.mxfp4.addResidual ?? true,
    }));
  } else if (ext?.mxfp4 && extBind?.mxfp4Interleaved) {
    // T3139.1.2: GGML type 39 interleaved MXFP4 decode dispatch
    if (!plan.parallel) list.push(ffnPreNormPass(m, V, l));
    list.push(mxfp4InterleavedPass(m, ext.mxfp4, {
      rawBuf: extBind.mxfp4Interleaved.rawBuf,
      xBuf: g.xb,
      yBuf: g.h,
      rows: extBind.mxfp4Interleaved.rows,
      cols: extBind.mxfp4Interleaved.cols,
      tokens: 1,
      expert: extBind.mxfp4Interleaved.expert,
      baseByteOffset: extBind.mxfp4Interleaved.baseByteOffset,
      addResidual: extBind.mxfp4Interleaved.addResidual ?? true,
    }));
  } else if (ext?.mlx4 && extBind?.mlx4) {
    // T3139.1.1: MLX 4-bit affine group-64 decode matvec dispatch
    if (!plan.parallel) list.push(ffnPreNormPass(m, V, l));
    list.push(mlx4MatvecPass(m, ext.mlx4, {
      wBuf: extBind.mlx4.wBuf,
      scalesBuf: extBind.mlx4.scalesBuf,
      biasesBuf: extBind.mlx4.biasesBuf,
      xBuf: g.xb,
      yBuf: g.h,
      rows: extBind.mlx4.rows,
      cols: extBind.mlx4.cols,
    }));
  } else {
    list.push(
      ...(plan.parallel ? [] : ffn.norm), ...ffn.quantize,
      // gate and up as one matrix with SwiGLU on its write; or (T154: no gate) w1, its bias and GELU; or (T547.3.2) gate
      // and up apart, of two packings, each written as it is and joined by the prompt's SWIGLU (GEGLU)
      ...(g.up ? [ops.matrix("glu", ops.held("w1", l), ffn.input, g.u.gateUp[l], hidden, [[5, g.gate]]),
        ops.matrix("glu", ops.held("w3", l), ffn.input, g.u.gateUp[l], hidden, [[5, g.up]]),
        [b.activation, bind(m, b.activation, [g.gate, g.up, g.u.hidden[hidden], g.step]), Math.ceil(hidden / 64), 1]] satisfies Pass[]
      : gated ? [ops.matrix("glu", W.joined[l][double ? "gateUpDouble" : "gateUp"], ffn.input, g.u.gateUp[l], hidden, [[5, g.gate]])]
        : [ops.matrix("glu", ops.held("w1", l), ffn.input, g.u.gateUp[l], hidden, [[5, g.gate]]), ...ops.biased(g.gate, "b1", l),
          [b.activation, bind(m, b.activation, [g.gate, g.u.hidden[hidden], g.step]), Math.ceil(hidden / 64), 1]] satisfies Pass[]),
      ...activated.quantize, ...joining(V.ffnPost, ops.held(double ? "w2_double" : "w2", l), activated.input, g.u.down[hidden]), ...ops.biased(g.h, "b2", l));
  }
  return list;
}

function buildPostFfnExtensionPasses(m: Model, V: WeightVectors, ops: TokenPassOps, l: number): Pass[] {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, b = m.block, ext = b.extensions, extBind = ext?.bindings, pl = g.perLayer;
  const list: Pass[] = [];
  // T884.1.2: Gated Residuals & Ergo per-dim gated residual decode dispatch
  if (ext?.gatedResidual && extBind?.gatedResidual) {
    list.push(gatedResidualPass(m, ext.gatedResidual, {
      streamsIn: extBind.gatedResidual.streamsIn,
      sublayerOut: g.xb,
      betaBuf: extBind.gatedResidual.betaBuf,
      mixBuf: extBind.gatedResidual.mixBuf,
      streamsOut: extBind.gatedResidual.streamsOut,
    }));
  }
  if (ext?.ergoResidual && extBind?.ergoResidual) {
    list.push(ergoResidualPass(m, ext.ergoResidual, {
      residualBuf: g.h,
      sublayerBuf: g.xb,
      normOutBuf: extBind.ergoResidual.normOutBuf,
      gateBuf: extBind.ergoResidual.gateBuf,
      useSigmoid: extBind.ergoResidual.useSigmoid,
    }));
  }
  if (ext?.gatedResidual?.hcMixPipe && ext.gatedResidual.hcCombinePipe && extBind?.hyperConnections) {
    const hc = extBind.hyperConnections;
    list.push(
      hyperConnectionMixPass(m, ext.gatedResidual, {
        streamsBuf: hc.streamsBuf,
        hcNormBuf: hc.hcNormBuf,
        hcDownInjectBuf: hc.hcDownInjectBuf,
        hcUpBuf: hc.hcUpBuf,
        hasInject: hc.hasInject,
        mixedOutBuf: hc.mixedOutBuf,
        injectOutBuf: hc.injectOutBuf,
      }),
      hyperConnectionCombinePass(m, ext.gatedResidual, {
        streamsInBuf: hc.streamsBuf,
        sublayerOutBuf: g.xb,
        injectBuf: hc.injectOutBuf,
        streamsOutBuf: hc.streamsOutBuf,
      }),
    );
  }
  if (ext?.ngramPle && extBind?.ngramPle) {
    const ple = extBind.ngramPle;
    list.push(ngramPleStepPass(m, ext.ngramPle, {
      hiddenBuf: g.h,
      pleEmbBuf: ple.pleEmbBuf,
      pleKvBuf: ple.pleKvBuf,
      pleConv1dBuf: ple.pleConv1dBuf,
      pleNormsBuf: ple.pleNormsBuf,
      convStateBuf: ple.convStateBuf,
      outBuf: ple.outBuf,
    }));
  }
  if (ext?.mamba2 && extBind?.mamba2) {
    const mb = extBind.mamba2;
    list.push(mamba2StepPass(m, ext.mamba2, {
      xBuf: g.xb,
      bBuf: mb.bBuf,
      cBuf: mb.cBuf,
      dtBuf: mb.dtBuf,
      aLogBuf: mb.aLogBuf,
      skipDBuf: mb.skipDBuf,
      stateBuf: mb.stateBuf,
      outBuf: g.h,
      nHeads: mb.nHeads,
      headDim: mb.headDim,
      stateDim: mb.stateDim,
      nGroups: mb.nGroups,
    }));
  }
  if (ext?.extended?.wkv7Step && extBind?.rwkv7) {
    const rw = extBind.rwkv7;
    list.push(wkv7StepPass(m, ext.extended.wkv7Step, {
      stateBuf: rw.stateBuf,
      wBuf: rw.wBuf,
      kkBuf: rw.kkBuf,
      aBuf: rw.aBuf,
      vBuf: rw.vBuf,
      kTildeBuf: rw.kTildeBuf,
      rBuf: rw.rBuf,
      yBuf: g.h,
      nHeads: rw.nHeads,
      headDim: rw.headDim,
    }));
  }
  // T334.2: a Gemma 4's input of the layer, after the FFN as a block's (block.ts) and the CPU's (forward/perlayer.ts):
  // gelu(gate · the stream) times the layer's slice of the inputs (the prompt's GEGLU), projected back into xb and its
  // norm added to the stream (RMSNORM_ADD); then its number of the layer (the prompt's SCALE)
  if (pl && b.normAdd && V.plePost) {
    const stream = ops.plain(g.h, g.u.quantizeNormed, plan.dim), gate = ops.plain(pl.gate, pl.u.quantize, pl.width);
    list.push(...stream.quantize, ops.matrix("write", ops.held("ple_gate", l), stream.input, pl.u.gate, pl.width, [[5, pl.gate]]),
      [b.activation, bind(m, b.activation, [pl.gate, { buffer: pl.inputs, offset: l * pl.stride * pl.width * 4, size: pl.width * 4 }, pl.u.size, g.step]), Math.ceil(pl.width / 64), 1],
      ...gate.quantize, ops.matrix("write", ops.held("ple_proj", l), gate.input, pl.u.back, plan.dim, [[5, g.xb]]),
      [b.normAdd, bind(m, b.normAdd, [g.xb, V.plePost, g.h, g.u.norm[l], g.step]), 1, 1]);
  }
  if (g.u.scales && b.scale && V.layerScale) list.push([b.scale, bind(m, b.scale, [g.h, V.layerScale, g.u.scales[l], g.step]), Math.ceil(plan.dim / 64), 1]);
  return list;
}

function buildHeadPasses(m: Model, form: TokenForm, tables: TokenTables, ops: TokenPassOps): Pass[] {
  const g = m.tokens;
  if (!g) throw new Error("GPU token state is not initialized");
  const { plan } = m, W = m.weights;
  if (!W.finalNorm || !plan.tokens) throw new Error("missing token head state");
  const classifierPacking = plan.tokens.classifier.packing;
  // T232: a ternary classifier's outlier channels go out of the normed stream before it is quantized (TAKE_OUTLIERS),
  // and their columns are added to the piece's logits after its matrix (TERNARY_COLUMNS), as the CPU has them
  const take: Pass[] | null = g.take && g.picked && g.u.take ? [[g.take, bind(m, g.take, [g.xb, g.picked, g.u.take]), 1, 1]] : null;
  const final = ops.normed(W.finalNorm, W.finalBias, g.u.final, !form.dp4a || floatHead(m), take);
  const logitsOf = (piece: TablePiece) => ({ buffer: g.logits, offset: piece.first * 4, size: piece.rows * 4 });
  return [
    ...final.norm, ...final.quantize,
    // (T209: a piece at a time into its range of the logits: its first row is where the device binds, piecesOf)
    // (T547.3.6: a classifier of blocks by its type's pipeline)
    ...tables.classifier.flatMap((piece, i): Pass[] => [ops.matrix("classifier", [piece.values, piece.scales, classifierPacking], final.input, g.u.classifier[i], piece.rows, [[5, logitsOf(piece)]]),
      ...(take && g.columns && piece.scales && g.picked && g.u.columns
        ? [[g.columns, bind(m, g.columns, [piece.values, piece.scales, g.picked, logitsOf(piece), g.u.columns[i]]), ...spread(m, piece.rows, 256)]] satisfies Pass[] : [])]),
    // (T334.2: a Gemma 4's logits capped, as the CPU caps them before it samples)
    ...(g.softcap && g.u.softcap ? [[g.softcap, bind(m, g.softcap, [g.logits, g.u.softcap]), Math.min(Math.ceil(g.vocab / 64), m.device.limits.maxComputeWorkgroupsPerDimension), 1]] satisfies Pass[] : []),
    [g.sample, bindAt(m, g.sample, [[0, g.logits], [1, g.probs], [2, g.order], [3, g.state], [4, g.chosen], [5, g.randoms], [6, g.settings]]), 1, 1],
  ];
}

// The dispatches of one step in a form: EMBED, the layers (from, to: those of a check), the head (the final norm and
// the classifier) and SAMPLE, [pipeline, bind group, x, y] each. positions: how many the attention reads at the most
// (T224: flash_attn_vec's parts a head go by it)
export function tokenPass(m: Model, form: TokenForm, { from = 0, to = m.plan.layers, head = true, embed = true, positions = m.block.cache?.capacity ?? 0, skipFfnAt }: { from?: number; to?: number; head?: boolean;
  embed?: boolean; positions?: number; skipFfnAt?: number } = {}) {
  const { plan } = m, g = m.tokens, W = m.weights, b = m.block, V = W.vectors;
  if (!g || !V) throw new Error("GPU token state is not initialized");
  const tables = W.tables;
  if (!tables) throw new Error("missing token tables");
  const ops = createTokenPassOps(m, form, V);
  const list: Pass[] = embed ? buildEmbedPasses(m, V, tables, ops) : [];
  const gated = Boolean(W.matrices.w3);
  for (let l = from; l < to; l++) {
    // (T545.2: a matrix of the layers of a kind, an LFM2's, at the layer's place among them: an attending layer's keys
    // and values too; every layer's place where there is one kind)
    // (T334.2: and the FFN of the layer's width, a Gemma 4's wider one's of the stacks named _double)
    const place = plan.places[l], double = plan.shapes[l]?.double ?? false, hidden = double && plan.matrices.w1_double ? plan.matrices.w1_double.rows : plan.hidden;
    const attention = ops.normed(V.attention, V.attentionBias, g.u.norm[l]), ffn = ops.normed(V.ffn, V.ffnBias, g.u.norm[l]);
    const activated = ops.plain(g.gate, g.u.quantizeGate[hidden], hidden);
    // T261.4.2: what joins the stream after a matrix: added on its write, or (a Gemma 3's norm behind it) written as it
    // is into xb, which nothing reads by then, and normed into the stream there (RMSNORM_ADD, as a prompt's block)
    const joining = (post: GPUBuffer | undefined, held: Held, input: Entry[], params: GPUBuffer): Pass[] => (post && b.normAdd
      ? [ops.matrix("write", held, input, params, plan.dim, [[5, g.xb]]), [b.normAdd, bind(m, b.normAdd, [g.xb, post, g.h, g.u.norm[l], g.step]), 1, 1]]
      : [ops.matrix("add", held, input, params, plan.dim, [[5, g.h]])]);
    // T568.2: the layer's kind's dispatches (gpu/kinds.ts), from the stream as it is (the kind norms it: attention.norm and
    // quantize, or a dispatch of its own) to what joins it
    const kind = g.kinds[plan.kinds[l]];
    if (!kind) throw new Error(`missing token kind ${plan.kinds[l]}`);
    list.push(...kind.step({ l, place, matrix: ops.matrix, plain: ops.plain, joining, normed: attention, ffnNorm: ffn.norm, biased: ops.biased, positions,
      bindAt: (pipeline, entries) => bindAt(m, pipeline, entries) }));
    list.push(...buildAttnExtensionPasses(m, l, place, positions));
    if (!isCpuFfnLayer(plan.matrices, l, double) && skipFfnAt !== l) {
      list.push(...buildLayerFfnPasses(m, V, ops, l, hidden, double, gated, ffn, activated, joining));
    }
    list.push(...buildPostFfnExtensionPasses(m, V, ops, l));
  }
  if (head) list.push(...buildHeadPasses(m, form, tables, ops));
  return list;
}
// a form's whole step for a run that reads up to positions, made again when the cache has grown (its buffers are others
// then); T224: one a count of the attention's parts a head (flash_attn_vec's nwg goes by the positions)
// (T334.2's review: the counts of every size of heads the layers have, a Gemma 4's narrow and wide: each its own nwg)
export function tokenStep(m: Model, form: TokenForm, positions: number) {
  const ta = m.tokenAttention, { cache } = m.block;
  if (!ta) throw new Error("missing token attention");
  const a = ta.attention;
  const parts = a.tiles ? "" : Object.values(a.sizes).map(({ shape }) => flashVecSplits(shape, positions)).join(" ");
  if (form.steps?.cache !== cache) form.steps = { cache, lists: new Map() };
  let passes = form.steps.lists.get(parts);
  if (!passes) {
    passes = tokenPass(m, form, { positions });
    form.steps.lists.set(parts, passes);
  }
  return passes;
}
// count steps of the dispatches from the state given (with the settings and a random number a step), in one
// submission, and read back: the ids and the state's words, and (keep) the keys and values of the positions pos to
// pos + count - 1. extra(encoder): what a check copies out besides. Returns { ids, sampled, stopped, notFinite (T219:
// the sampler refused the step after the sampled ones: its logits were not finite), kv: [keys, values][layer], the
// positions' rows of float16 as bytes }
// T545.2: kv by the attending layers' places; state (keep), the state of the layers that keep one after the last step
// (T271.2: of the last step alone: steps that stopped before it leave no state of their position, and the CPU goes on
// from position 0 then, forward/gpuside.ts)
// (T334.2: each layer's of its own heads, in a place of the widest's, a Gemma 4's: kv[side][l] holds its count positions
// of its own width, and nothing of a layer that reads another's keys and values)
/** Optional extended token dispatch descriptor supporting Dynamic Buffer Offsets and `dispatchWorkgroupsIndirect`. */
export type TokenDispatchDescriptor = {
  readonly pipeline: GPUComputePipeline;
  readonly group: GPUBindGroup;
  readonly x: number;
  readonly y: number;
  readonly z?: number;
  readonly dynamicOffsets?: readonly number[];
  readonly indirectBuffer?: GPUBuffer;
  readonly indirectOffset?: number;
};

export type TokenDispatchItem = Pass | TokenDispatchDescriptor;

export type TokenDispatchMode = "indirect" | "dynamic" | "direct";

/**
 * Dispatch a single token compute op using `dispatchWorkgroupsIndirect` when `indirectBuffer` is provided
 * and supported, `dispatchDynamic` when `dynamicOffsets` are provided, or direct `dispatchWorkgroups` fallback.
 */
export function dispatchTokenItem(
  pass: GPUComputePassEncoder,
  item: TokenDispatchItem,
  opts?: { allowIndirect?: boolean; allowDynamicOffsets?: boolean },
): TokenDispatchMode {
  if (Array.isArray(item)) {
    const [pipeline, group, x, y] = item;
    dispatch(pass, pipeline, group, x, y);
    return "direct";
  }
  const allowIndirect = opts?.allowIndirect !== false;
  const allowDynamic = opts?.allowDynamicOffsets !== false;
  const dynOffsets = allowDynamic && item.dynamicOffsets && item.dynamicOffsets.length > 0 ? item.dynamicOffsets : undefined;
  const canIndirect = allowIndirect && Boolean(item.indirectBuffer) && typeof pass.dispatchWorkgroupsIndirect === "function";

  if (canIndirect && item.indirectBuffer) {
    dispatchIndirect(pass, item.pipeline, item.group, item.indirectBuffer, item.indirectOffset ?? 0, dynOffsets);
    return "indirect";
  }
  if (dynOffsets) {
    dispatchDynamic(pass, item.pipeline, item.group, dynOffsets, item.x, item.y, item.z ?? 1);
    return "dynamic";
  }
  dispatch(pass, item.pipeline, item.group, item.x, item.y, item.z ?? 1);
  return "direct";
}

export async function runTokens(m: Model, dispatches: Pass[], { count, pos, state, settings, randoms, keep = false, extra }: Run) {
  const { device, plan } = m, g = m.tokens, { cache, states } = m.block;
  if (!g || !cache) throw new Error("missing token buffers or cache");
  const kvRow = plan.kvHeads * widestHead(plan) * 2, idsBytes = idsBytesOf(g.most);
  const attending = attendingOf(plan), rowOf = (p: number) => (plan.shapes[attending[p]].kept < 0 ? 0 : (plan.shapes[attending[p]].kvHeads ?? plan.kvHeads) * plan.shapes[attending[p]].head * 2);
  const layers = cache.keys.length, stateBytes = keep && !m.plan.direct ? m.block.stateBytes : 0, stateAt = idsBytes + STATE_BYTES + 2 * layers * g.most * kvRow;
  if (pos + count > cache.capacity) throw new Error(`positions to ${pos + count} are past the GPU's cache`);
  const kvAt = idsBytes + STATE_BYTES;
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let invalid: GPUError | null = null, full: GPUError | null = null;
  try {
    device.queue.writeBuffer(g.state, 0, state);
    device.queue.writeBuffer(g.step, 0, state, 0, 4);
    if (settings) device.queue.writeBuffer(g.settings, 0, settings);
    device.queue.writeBuffer(g.randoms, 0, randoms ?? new Float32Array(count));
    const encoder = device.createCommandEncoder();
    for (let i = 0; i < count; i++) {
      const pass = encoder.beginComputePass();
      for (const entry of dispatches) dispatchTokenItem(pass, entry);
      pass.end();
      // the Step of the next pass: the state's first four words
      encoder.copyBufferToBuffer(g.state, 0, g.step, 0, 16);
    }
    if (stateBytes) {
      let at = stateAt;
      for (const { buffer: from, bytes } of states) {
        encoder.copyBufferToBuffer(from, 0, g.readback, at, bytes);
        at += bytes;
      }
    }
    encoder.copyBufferToBuffer(g.chosen, 0, g.readback, 0, count * 4);
    encoder.copyBufferToBuffer(g.state, 0, g.readback, idsBytes, STATE_BYTES);
    if (keep) {
      for (let l = 0; l < layers; l++) {
        const own = rowOf(l);
        if (!own) continue;
        encoder.copyBufferToBuffer(cache.keys[l], pos * own, g.readback, kvAt + l * g.most * kvRow, count * own);
        encoder.copyBufferToBuffer(cache.values[l], pos * own, g.readback, kvAt + (layers + l) * g.most * kvRow, count * own);
      }
    }
    extra?.(encoder);
    device.queue.submit([encoder.finish()]);
  } finally {
    [invalid, full] = await Promise.all([device.popErrorScope(), device.popErrorScope()]);
  }
  const diag = formatGpuScopeError("token dispatch", invalid, full);
  if (diag) throw new Error(`the GPU refused a token (${diag})`);
  await g.readback.mapAsync(MAP_READ);
  try {
    const words = new Uint32Array(g.readback.getMappedRange(0, idsBytes + STATE_BYTES).slice(0));
    const after = words.subarray(idsBytes / 4);
    const out: Ran = { ids: words.slice(0, count), sampled: after[5], stopped: after[7], notFinite: after[STATE_NOT_FINITE] };
    if (keep) {
      const bytes = new Uint8Array(g.readback.getMappedRange(kvAt, 2 * layers * g.most * kvRow + stateBytes).slice(0));
      out.kv = [0, 1].map((side) => [...Array(layers)].map((_, l) => {
        const at = (side * layers + l) * g.most * kvRow;
        return bytes.subarray(at, at + count * rowOf(l));
      }));
      if (stateBytes) out.state = bytes.subarray(stateAt - kvAt, stateAt - kvAt + stateBytes);
    }
    return out;
  } finally {
    g.readback.unmap();
  }
}
