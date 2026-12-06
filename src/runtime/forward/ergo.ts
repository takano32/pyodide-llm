// forward/ergo.ts (T845.1.3): CPU implementation of Amazon Ergo MoE extensions
// (Sigmoid routing with selection-only bias, routed_scaling_factor, per-expert RMSNorm, and dense_layers dispatch).

const sigmoid = (x: number) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x))));

function rmsNormInPlace(v: Float32Array, weight: Float32Array, weightOff: number, eps: number): void {
  const n = v.length;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += v[i] * v[i];
  const inv = 1 / Math.sqrt(ss / n + eps);
  for (let i = 0; i < n; i++) v[i] = Math.fround(v[i] * inv * weight[weightOff + i]);
}

export type ErgoRouteResult = {
  indices: Int32Array;
  weights: Float32Array;
};

/** Route one token's logits [E] using softmax or sigmoid (+ optional selection-only bias, norm_topk, scalingFactor). */
export function ergoRouteCpu(
  logits: Float32Array,
  topK: number,
  opts: {
    router?: "softmax" | "sigmoid";
    bias?: Float32Array | null;
    normTopK?: boolean;
    scalingFactor?: number;
  } = {},
): ErgoRouteResult {
  const { router = "sigmoid", bias = null, normTopK = true, scalingFactor = 1 } = opts;
  const n = logits.length;
  const kCount = Math.min(Math.max(0, topK), n);
  if (n === 0 || kCount === 0) return { indices: new Int32Array(0), weights: new Float32Array(0) };
  const probs = new Float32Array(n);
  if (router === "sigmoid") {
    for (let e = 0; e < n; e++) probs[e] = sigmoid(logits[e]);
  } else {
    let maxV = logits[0];
    for (let e = 1; e < n; e++) if (logits[e] > maxV) maxV = logits[e];
    let sum = 0;
    for (let e = 0; e < n; e++) {
      const p = Math.exp(logits[e] - maxV);
      probs[e] = p;
      sum += p;
    }
    const inv = sum > 0 ? 1 / sum : 0;
    for (let e = 0; e < n; e++) probs[e] *= inv;
  }

  const sel = new Float32Array(n);
  for (let e = 0; e < n; e++) sel[e] = bias ? probs[e] + bias[e] : probs[e];

  const indices = new Int32Array(kCount);
  const weights = new Float32Array(kCount);
  let wSum = 0;
  for (let k = 0; k < kCount; k++) {
    let bestE = 0;
    let bestS = -Infinity;
    for (let e = 0; e < n; e++) {
      if (sel[e] > bestS) {
        bestS = sel[e];
        bestE = e;
      }
    }
    indices[k] = bestE;
    weights[k] = probs[bestE];
    wSum += probs[bestE];
    sel[bestE] = -Infinity;
  }
  if (normTopK && wSum > 0) {
    const inv = 1 / wSum;
    for (let k = 0; k < kCount; k++) weights[k] *= inv;
  }
  if (scalingFactor !== 1) {
    for (let k = 0; k < kCount; k++) weights[k] *= scalingFactor;
  }
  return { indices, weights };
}

/** Compute one Ergo FFN layer on CPU (Dense MLP on denseLayers, otherwise Sigmoid Sparse MoE + per-expert RMSNorm). */
export function ergoMoeLayerCpu(opts: {
  x: Float32Array;
  layerIdx: number;
  dim: number;
  expertDim: number;
  experts: number;
  topK: number;
  denseLayers?: readonly number[];
  denseMlp?: (x: Float32Array) => Float32Array;
  routerW?: Float32Array;
  routerBias?: Float32Array | null;
  expertW1?: Float32Array;
  expertW2?: Float32Array;
  expertW3?: Float32Array;
  expertNorms?: Float32Array | null;
  sharedMlp?: ((x: Float32Array) => Float32Array) | null;
  router?: "softmax" | "sigmoid";
  normTopK?: boolean;
  scalingFactor?: number;
  eps?: number;
}): Float32Array {
  const {
    x, layerIdx, dim, expertDim, experts, topK,
    denseLayers = [0], denseMlp,
    routerW, routerBias = null, expertW1, expertW2, expertW3, expertNorms = null,
    sharedMlp = null, router = "sigmoid", normTopK = true, scalingFactor = 1, eps = 1e-6,
  } = opts;
  if (denseLayers.includes(layerIdx)) {
    if (!denseMlp) throw new Error(`Layer ${layerIdx} is dense but denseMlp is missing.`);
    return denseMlp(x);
  }
  if (!routerW || !expertW1 || !expertW2 || !expertW3) {
    throw new Error("ergoMoeLayerCpu requires routerW and expertW1..3.");
  }

  const logits = new Float32Array(experts);
  for (let e = 0; e < experts; e++) {
    const row = e * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += routerW[row + d] * x[d];
    logits[e] = acc;
  }
  const { indices, weights } = ergoRouteCpu(logits, topK, { router, bias: routerBias, normTopK, scalingFactor });

  const out = new Float32Array(dim);
  const h = new Float32Array(expertDim);
  const eOut = new Float32Array(dim);
  for (let k = 0; k < topK; k++) {
    const eid = indices[k];
    const w = weights[k];
    const w1Base = eid * expertDim * dim;
    const w3Base = eid * expertDim * dim;
    const w2Base = eid * dim * expertDim;
    for (let r = 0; r < expertDim; r++) {
      let g = 0;
      let u = 0;
      const off = r * dim;
      for (let d = 0; d < dim; d++) {
        g += expertW1[w1Base + off + d] * x[d];
        u += expertW3[w3Base + off + d] * x[d];
      }
      const rg = g > 0 ? g : 0;
      h[r] = rg * rg * u;
    }
    for (let d = 0; d < dim; d++) {
      let acc = 0;
      const off = d * expertDim;
      for (let r = 0; r < expertDim; r++) acc += expertW2[w2Base + off + r] * h[r];
      eOut[d] = acc;
    }
    if (expertNorms) rmsNormInPlace(eOut, expertNorms, eid * dim, eps);
    for (let d = 0; d < dim; d++) out[d] += w * eOut[d];
  }
  if (sharedMlp) {
    const sh = sharedMlp(x);
    for (let d = 0; d < dim; d++) out[d] += sh[d];
  }
  return out;
}

/** T845.2.2: Post-sublayer RMSNorm + per-dim learned gate addition to FP32 residual stream. */
export function ergoPerDimResidualAddCpu(
  residual: Float32Array,
  sublayerOut: Float32Array,
  normOut: Float32Array,
  gate: Float32Array,
  eps = 1e-6,
  useSigmoid = true,
): Float32Array {
  const dim = residual.length;
  const yNorm = new Float32Array(sublayerOut);
  rmsNormInPlace(yNorm, normOut, 0, eps);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    const g = useSigmoid ? sigmoid(gate[i]) : gate[i];
    out[i] = Math.fround(residual[i] + Math.fround(g * yNorm[i]));
  }
  return out;
}
