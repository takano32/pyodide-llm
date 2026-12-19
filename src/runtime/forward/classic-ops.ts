// forward/classic-ops.ts (T3115): CPU implementations of classic LLM operations matching
// src/python/engine/classic_ops.py and src/python/engine/layers.py:
// - ALiBi (Attention with Linear Biases) slopes, bias tensors, and additive-bias attention
// - Squared ReLU (`relu2`) and xIELU (`xielu`) activations (plain and gated)
// - Non-parametric LayerNorm (mean/variance normalization with optional weight/bias)
// - Pure Post-Norm residual update (`x = norm(x + sublayer(x))`)
// - QKV projection clipping (`clip_qkv`)

export const DEFAULT_ALIBI_BIAS_MAX = 8.0;
export const DEFAULT_XIELU_ALPHA_P = 0.8;
export const DEFAULT_XIELU_ALPHA_N = 0.8;
export const DEFAULT_XIELU_BETA = 0.5;
export const DEFAULT_XIELU_EPS = -1e-6;

export type XieluParams = {
  alphaP?: number;
  alphaN?: number;
  beta?: number;
  eps?: number;
};

export type AlibiConfig = {
  enabled?: boolean;
  biasMax?: number;
  slopes?: Float32Array | null;
};

export type ClassicOpsConfig = {
  alibi?: AlibiConfig | boolean | null;
  activation?: "relu2" | "xielu" | null;
  xielu?: XieluParams | null;
  postNorm?: boolean;
  nonParametricLayerNorm?: boolean;
  clipQkv?: number;
};

export function assertPositiveInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value <= 0) {
    throw new Error(`${name} must be a positive integer, got ${value}.`);
  }
}

export function assertNonNegativeInt(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 0) {
    throw new Error(`${name} must be a non-negative integer, got ${value}.`);
  }
}

function assertFiniteFloat(value: number, name: string, strictlyPositive = false): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`${name} must be finite, got ${String(value)}.`);
  }
  if (strictlyPositive && value <= 0) {
    throw new Error(`${name} must be > 0, got ${value}.`);
  }
  return value;
}

function softplus(x: number): number {
  return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
}

function pow2Slopes(n: number, biasMax: number): number[] {
  const start = 2 ** -(2 ** -(Math.log2(n) - Math.log2(biasMax)));
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = start * start ** i;
  return out;
}

/** Press et al. (2021) ALiBi geometric slopes for `nHeads` heads, matching `classic_ops.alibi_slopes`. */
export function alibiSlopes(nHeads: number, biasMax = DEFAULT_ALIBI_BIAS_MAX): Float32Array {
  assertPositiveInt(nHeads, "nHeads");
  const maxBias = assertFiniteFloat(biasMax, "biasMax", true);
  const closest = 2 ** Math.floor(Math.log2(nHeads));
  if (closest === nHeads) return Float32Array.from(pow2Slopes(nHeads, maxBias));
  const base = pow2Slopes(closest, maxBias);
  const extra = pow2Slopes(2 * closest, maxBias);
  const out = new Float32Array(nHeads);
  for (let i = 0; i < closest; i++) out[i] = base[i];
  const rem = nHeads - closest;
  for (let i = 0; i < rem; i++) out[closest + i] = extra[i * 2];
  return out;
}

/** Resolve ALiBi slopes from `ClassicOpsConfig["alibi"]`, or null when ALiBi is disabled. */
export function resolveAlibiSlopes(alibi: ClassicOpsConfig["alibi"], nHeads: number): Float32Array | null {
  if (!alibi) return null;
  if (alibi === true) return alibiSlopes(nHeads, DEFAULT_ALIBI_BIAS_MAX);
  if (alibi.enabled === false) return null;
  if (alibi.slopes) {
    if (alibi.slopes.length !== nHeads) {
      throw new Error(`ALiBi slopes length (${alibi.slopes.length}) must match nHeads (${nHeads}).`);
    }
    return alibi.slopes;
  }
  return alibiSlopes(nHeads, alibi.biasMax ?? DEFAULT_ALIBI_BIAS_MAX);
}

/** Additive ALiBi attention bias of flattened shape `(nHeads, seqLen, seqLen)`, matching `classic_ops.alibi_bias`. */
export function alibiBias(
  nHeads: number,
  seqLen: number,
  opts: { causal?: boolean; biasMax?: number; offset?: number } = {},
): Float32Array {
  assertPositiveInt(seqLen, "seqLen");
  const causal = opts.causal ?? true;
  const biasMax = opts.biasMax ?? DEFAULT_ALIBI_BIAS_MAX;
  const offset = opts.offset ?? 0;
  assertNonNegativeInt(offset, "offset");

  const slopes = alibiSlopes(nHeads, biasMax);
  const out = new Float32Array(nHeads * seqLen * seqLen);
  for (let h = 0; h < nHeads; h++) {
    const slope = slopes[h];
    const hOff = h * seqLen * seqLen;
    for (let q = 0; q < seqLen; q++) {
      const qPos = offset + q;
      const rowOff = hOff + q * seqLen;
      for (let k = 0; k < seqLen; k++) {
        out[rowOff + k] = causal && k > qPos ? Number.NEGATIVE_INFINITY : Math.fround(slope * (k - qPos));
      }
    }
  }
  return out;
}

/** CPU multi-head attention with additive ALiBi positional bias (supports GQA, sliding window, softcap, sinks). */
export function alibiAttentionCpu(params: {
  out: Float32Array;
  outOff: number;
  q: Float32Array;
  qOff: number;
  keys: Float32Array;
  values: Float32Array;
  keyOffOf: (p: number) => number;
  valOffOf: (p: number) => number;
  from: number;
  pos: number;
  nHeads: number;
  nKvHeads: number;
  headSize: number;
  slopes: Float32Array;
  scoreSoftcap?: number;
  attnSinks?: Float32Array | null;
  attnSinksOff?: number;
}): void {
  const {
    out, outOff, q, qOff, keys, values, keyOffOf, valOffOf,
    from, pos, nHeads, nKvHeads, headSize, slopes,
    scoreSoftcap = 0, attnSinks = null, attnSinksOff = 0,
  } = params;
  const len = pos - from + 1;
  const scale = Math.fround(1 / Math.sqrt(headSize));
  const scores = new Float32Array(len);
  const kvMul = Math.floor(nHeads / nKvHeads);

  for (let h = 0; h < nHeads; h++) {
    const kvHead = Math.floor(h / kvMul);
    const qHeadOff = qOff + h * headSize;
    const kvHeadDisp = kvHead * headSize;
    const slope = slopes[h];
    let maxScore = Number.NEGATIVE_INFINITY;

    for (let i = 0; i < len; i++) {
      const p = from + i;
      const kOff = keyOffOf(p) + kvHeadDisp;
      let dot = 0;
      for (let d = 0; d < headSize; d++) dot += q[qHeadOff + d] * keys[kOff + d];
      let s = Math.fround(Math.fround(dot * scale) + Math.fround(slope * (p - pos)));
      if (scoreSoftcap > 0) {
        const cap = Math.fround(scoreSoftcap);
        s = Math.fround(cap * Math.tanh(Math.fround(s / cap)));
      }
      scores[i] = s;
      if (s > maxScore) maxScore = s;
    }

    const sink = attnSinks ? attnSinks[attnSinksOff + h] : Number.NEGATIVE_INFINITY;
    if (attnSinks && sink > maxScore) maxScore = sink;

    let sum = 0;
    for (let i = 0; i < len; i++) {
      const w = Math.exp(scores[i] - maxScore);
      scores[i] = w;
      sum += w;
    }
    if (attnSinks) sum += Math.exp(sink - maxScore);
    const invSum = sum > 0 ? 1 / sum : 0;

    const outHeadOff = outOff + h * headSize;
    for (let d = 0; d < headSize; d++) out[outHeadOff + d] = 0;
    for (let i = 0; i < len; i++) {
      const w = scores[i] * invSum;
      const vOff = valOffOf(from + i) + kvHeadDisp;
      for (let d = 0; d < headSize; d++) out[outHeadOff + d] += w * values[vOff + d];
    }
  }
}

/** Squared ReLU `max(x, 0)^2` in float32, matching `classic_ops.relu2`. */
export function relu2(x: Float32Array): Float32Array {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (!Number.isFinite(v)) throw new Error(`x[${i}] must be finite, got ${v}.`);
    const r = v > 0 ? Math.fround(v) : 0;
    const sq = Math.fround(r * r);
    if (!Number.isFinite(sq)) throw new Error("relu2 output overflowed float32 range.");
    out[i] = sq;
  }
  return out;
}

/** In-place squared ReLU on `F[off .. off + len)`. */
export function relu2InPlace(F: Float32Array, off: number, len: number): void {
  for (let j = 0; j < len; j++) {
    const v = F[off + j];
    const r = v > 0 ? v : 0;
    F[off + j] = Math.fround(r * r);
  }
}

/** In-place gated squared ReLU: `gate[j] = relu2(gate[j]) * up[j]` on `F[gateOff .. gateOff + len)`. */
export function reglu2InPlace(F: Float32Array, gateOff: number, upOff: number, len: number): void {
  for (let j = 0; j < len; j++) {
    const g = F[gateOff + j];
    const r = g > 0 ? g : 0;
    F[gateOff + j] = Math.fround(Math.fround(r * r) * F[upOff + j]);
  }
}

function resolveXieluCoeffs(params?: XieluParams | null): { ap: number; an: number; b: number; e: number } {
  const alphaP = assertFiniteFloat(params?.alphaP ?? DEFAULT_XIELU_ALPHA_P, "alphaP");
  const alphaN = assertFiniteFloat(params?.alphaN ?? DEFAULT_XIELU_ALPHA_N, "alphaN");
  const b = assertFiniteFloat(params?.beta ?? DEFAULT_XIELU_BETA, "beta");
  const e = assertFiniteFloat(params?.eps ?? DEFAULT_XIELU_EPS, "eps");
  return { ap: softplus(alphaP), an: softplus(alphaN), b, e };
}

function evalXieluScalar(xf: number, ap: number, an: number, b: number, e: number): number {
  if (xf > 0) return Math.fround(ap * xf * xf + b * xf);
  const clipped = xf < e ? xf : e;
  const clamped = clipped < -80 ? -80 : clipped > 80 ? 80 : clipped;
  return Math.fround(an * (Math.exp(clamped) - 1.0 - xf) + b * xf);
}

/** xIELU activation used by Apertus (Swiss AI) in float32, matching `classic_ops.xielu`. */
export function xielu(x: Float32Array, params?: XieluParams | null): Float32Array {
  const { ap, an, b, e } = resolveXieluCoeffs(params);
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (!Number.isFinite(v)) throw new Error(`x[${i}] must be finite, got ${v}.`);
    const y = evalXieluScalar(Math.fround(v), ap, an, b, e);
    if (!Number.isFinite(y)) throw new Error("xielu output overflowed float32 range.");
    out[i] = y;
  }
  return out;
}

/** In-place xIELU on `F[off .. off + len)`. */
export function xieluInPlace(F: Float32Array, off: number, len: number, params?: XieluParams | null): void {
  const { ap, an, b, e } = resolveXieluCoeffs(params);
  for (let j = 0; j < len; j++) {
    F[off + j] = evalXieluScalar(F[off + j], ap, an, b, e);
  }
}

/** In-place gated xIELU: `gate[j] = xielu(gate[j]) * up[j]` on `F[gateOff .. gateOff + len)`. */
export function xieluGatedInPlace(
  F: Float32Array,
  gateOff: number,
  upOff: number,
  len: number,
  params?: XieluParams | null,
): void {
  const { ap, an, b, e } = resolveXieluCoeffs(params);
  for (let j = 0; j < len; j++) {
    F[gateOff + j] = Math.fround(evalXieluScalar(F[gateOff + j], ap, an, b, e) * F[upOff + j]);
  }
}

/** In-place QKV projection clipping to `[-limit, limit]` (OLMo 1 / OLMoE `clip_qkv`). */
export function clipQkvInPlace(F: Float32Array, off: number, len: number, limit: number): void {
  if (limit <= 0) return;
  const lim = Math.fround(assertFiniteFloat(limit, "clipQkv", true));
  const negLim = -lim;
  for (let j = 0; j < len; j++) {
    const v = F[off + j];
    if (v > lim) F[off + j] = lim;
    else if (v < negLim) F[off + j] = negLim;
  }
}

/** LayerNorm on CPU with optional weight and bias (non-parametric when both omitted), matching `layers.layernorm`.
 * Supports in-place execution (`out === input && outOff === inOff`). */
export function layerNormCpu(
  out: Float32Array,
  outOff: number,
  input: Float32Array,
  inOff: number,
  dim: number,
  eps: number,
  weight: Float32Array | null = null,
  weightOff = 0,
  bias: Float32Array | null = null,
  biasOff = 0,
): void {
  if (dim <= 0) return;
  let sum = 0;
  for (let i = 0; i < dim; i++) sum += input[inOff + i];
  const mean = sum / dim;
  let sqSum = 0;
  for (let i = 0; i < dim; i++) {
    const d = input[inOff + i] - mean;
    sqSum += d * d;
  }
  const inv = 1 / Math.sqrt(sqSum / dim + eps);
  for (let i = 0; i < dim; i++) {
    let v = (input[inOff + i] - mean) * inv;
    if (weight) v *= weight[weightOff + i];
    if (bias) v += bias[biasOff + i];
    out[outOff + i] = Math.fround(v);
  }
}

/** Convenience non-parametric LayerNorm (no learnable weight or bias) returning a new Float32Array. */
export function nonParametricLayerNorm(x: Float32Array, eps = 1e-5): Float32Array {
  const out = new Float32Array(x.length);
  layerNormCpu(out, 0, x, 0, x.length, eps);
  return out;
}

/** Pure Post-Norm residual update: `x = norm(x + sublayerOut)` in-place on `F[xOff .. xOff + dim)`. */
export function postNormResidualInPlace(
  F: Float32Array,
  xOff: number,
  subOff: number,
  dim: number,
  applyNorm: (off: number) => void,
): void {
  for (let i = 0; i < dim; i++) F[xOff + i] = Math.fround(F[xOff + i] + F[subOff + i]);
  applyNorm(xOff);
}

// Shared forward-layer validation, linear-algebra, and state-snapshot helpers (T3162.2.2).
export function assertAllFinite(buf: Float32Array, len: number, name: string): void {
  for (let i = 0; i < len; i++) {
    if (!Number.isFinite(buf[i])) {
      throw new Error(`${name}[${i}] must be finite, got ${buf[i]}.`);
    }
  }
}

export function requirePositiveInt(value: number, label: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
}

export function requireNonNegativeInt(value: number, label: string): number {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
}

export function requireAlignedOffset(value: number, label: string): number {
  const offset = requireNonNegativeInt(value, label);
  if (offset % 4 !== 0) {
    throw new Error(`${label} must be 4-byte aligned, got ${offset}.`);
  }
  return offset;
}

export function checkedProduct(a: number, b: number, label: string): number {
  const product = a * b;
  if (!Number.isSafeInteger(product)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return product;
}

export function checkedSum(a: number, b: number, label: string): number {
  const sum = a + b;
  if (!Number.isSafeInteger(sum)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return sum;
}

export function requireMemoryRange(byteLength: number, offset: number, bytes: number, label: string): void {
  const end = offset + bytes;
  if (offset < 0 || bytes < 0 || !Number.isSafeInteger(end) || end > byteLength) {
    throw new Error(`${label} range [${offset}, ${end}) exceeds room memory (${byteLength} bytes).`);
  }
}

export function matvecAdd(
  weight: Float32Array,
  input: Float32Array,
  rows: number,
  cols: number,
  out: Float32Array,
  bias?: Float32Array | null,
): void {
  for (let r = 0; r < rows; r++) {
    const rowBase = r * cols;
    let acc = 0;
    for (let c = 0; c < cols; c++) {
      acc += weight[rowBase + c] * input[c];
    }
    if (bias) acc += bias[r];
    out[r] = Math.fround(acc);
  }
}

export function withRoomStateSnapshot(
  room: { F: Float32Array; U: Uint8Array },
  baseByte: number,
  byteLen: number,
  label: string,
  fn: (start: number, end: number) => void,
): void {
  requireMemoryRange(room.U.byteLength, baseByte, byteLen, label);
  const start = baseByte / 4;
  const end = (baseByte + byteLen) / 4;
  const snapshot = room.F.slice(start, end);
  try {
    fn(start, end);
  } catch (err) {
    if (baseByte + byteLen <= room.U.byteLength) {
      room.F.set(snapshot, start);
    }
    throw err;
  }
}
