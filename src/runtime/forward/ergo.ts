// forward/ergo.ts (T845.1.3): CPU implementation of Amazon Ergo MoE extensions
// (Sigmoid routing with selection-only bias, routed_scaling_factor, per-expert RMSNorm, and dense_layers dispatch).

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x))));

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer, got ${value}.`);
  }
}

function assertNonNegativeInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`${name} must be a non-negative integer, got ${value}.`);
  }
}

function assertFiniteNonNegative(value: number, name: string): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new Error(`${name} must be a finite non-negative number, got ${value}.`);
  }
}

function assertFiniteNumber(value: number, name: string): void {
  if (!Number.isFinite(value)) {
    throw new Error(`${name} must be a finite number, got ${value}.`);
  }
}

function assertMinLength(buf: Float32Array, minLen: number, name: string): void {
  if (buf.length < minLen) {
    throw new Error(`${name} length (${buf.length}) is smaller than required (${minLen}).`);
  }
}

function assertAllFinite(buf: Float32Array, len: number, name: string): void {
  for (let i = 0; i < len; i++) {
    if (!Number.isFinite(buf[i])) {
      throw new Error(`${name}[${i}] must be finite, got ${buf[i]}.`);
    }
  }
}

function rmsNormInPlace(v: Float32Array, weight: Float32Array, weightOff: number, eps: number): void {
  const n = v.length;
  if (n === 0) return;
  assertFiniteNonNegative(eps, "eps");
  assertNonNegativeInt(weightOff, "weightOff");
  if (weightOff + n > weight.length) {
    throw new Error(`RMSNorm weight slice [${weightOff}, ${weightOff + n}) exceeds weight length (${weight.length}).`);
  }
  let ss = 0;
  for (let i = 0; i < n; i++) ss += v[i] * v[i];
  const denom = ss / n + eps;
  const inv = denom > 0 ? 1 / Math.sqrt(denom) : 0;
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
  if (router !== "sigmoid" && router !== "softmax") {
    throw new Error(`Unsupported router: ${String(router)}.`);
  }
  assertNonNegativeInt(topK, "topK");
  assertFiniteNumber(scalingFactor, "scalingFactor");
  const n = logits.length;
  if (bias !== null && bias.length !== n) {
    throw new Error(`router bias length (${bias.length}) must match logits length (${n}).`);
  }
  const kCount = Math.min(topK, n);
  if (n === 0 || kCount === 0) return { indices: new Int32Array(0), weights: new Float32Array(0) };

  assertAllFinite(logits, n, "logits");
  if (bias !== null) assertAllFinite(bias, n, "bias");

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
    x,
    layerIdx,
    dim,
    expertDim,
    experts,
    topK,
    denseLayers = [0],
    denseMlp,
    routerW,
    routerBias = null,
    expertW1,
    expertW2,
    expertW3,
    expertNorms = null,
    sharedMlp = null,
    router = "sigmoid",
    normTopK = true,
    scalingFactor = 1,
    eps = 1e-6,
  } = opts;
  assertNonNegativeInt(layerIdx, "layerIdx");
  assertPositiveInt(dim, "dim");
  assertMinLength(x, dim, "x");

  if (denseLayers.includes(layerIdx)) {
    if (!denseMlp) throw new Error(`Layer ${layerIdx} is dense but denseMlp is missing.`);
    const denseOut = denseMlp(x);
    assertMinLength(denseOut, dim, "denseMlp output");
    return denseOut;
  }
  if (!routerW || !expertW1 || !expertW2 || !expertW3) {
    throw new Error("ergoMoeLayerCpu requires routerW and expertW1..3.");
  }
  assertPositiveInt(expertDim, "expertDim");
  assertPositiveInt(experts, "experts");
  assertNonNegativeInt(topK, "topK");
  assertFiniteNonNegative(eps, "eps");
  assertFiniteNumber(scalingFactor, "scalingFactor");
  assertMinLength(routerW, experts * dim, "routerW");
  if (routerBias !== null && routerBias.length !== experts) {
    throw new Error(`routerBias length (${routerBias.length}) must match experts (${experts}).`);
  }
  assertMinLength(expertW1, experts * expertDim * dim, "expertW1");
  assertMinLength(expertW2, experts * dim * expertDim, "expertW2");
  assertMinLength(expertW3, experts * expertDim * dim, "expertW3");
  if (expertNorms !== null) {
    assertMinLength(expertNorms, experts * dim, "expertNorms");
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
  for (let k = 0; k < indices.length; k++) {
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
    assertMinLength(sh, dim, "sharedMlp output");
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
  assertFiniteNonNegative(eps, "eps");
  const dim = residual.length;
  if (sublayerOut.length !== dim) {
    throw new Error(`sublayerOut length (${sublayerOut.length}) must match residual length (${dim}).`);
  }
  if (normOut.length !== dim) {
    throw new Error(`normOut length (${normOut.length}) must match residual length (${dim}).`);
  }
  if (gate.length !== dim) {
    throw new Error(`gate length (${gate.length}) must match residual length (${dim}).`);
  }
  if (dim === 0) return new Float32Array(0);
  const yNorm = new Float32Array(sublayerOut);
  rmsNormInPlace(yNorm, normOut, 0, eps);
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i++) {
    const g = useSigmoid ? sigmoid(gate[i]) : gate[i];
    out[i] = Math.fround(residual[i] + Math.fround(g * yNorm[i]));
  }
  return out;
}
