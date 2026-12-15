// forward/gated-residual.ts (T838.2.1): CPU implementation of Gated Residuals
// (multi-stream low-rank gate projection, pre-sublayer collapse, and post-sublayer residual mix).

export const MAX_RESIDUAL_STREAMS = 1024;
export const MAX_RESIDUAL_ELEMENTS = 67_108_864;

const sigmoid = (x: number): number => {
  if (!Number.isFinite(x)) {
    throw new Error(`gated-residual: non-finite gate logit (${String(x)})`);
  }
  return 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x))));
};

function assertPositiveInt(value: number, name: string, max?: number): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`gated-residual: ${name} must be a positive safe integer, got ${String(value)}`);
  }
  if (max !== undefined && value > max) {
    throw new Error(`gated-residual: ${name} (${value}) exceeds limit (${max})`);
  }
}

function assertBuffer(buf: Float32Array, minLength: number, name: string): void {
  if (!(buf instanceof Float32Array)) {
    throw new Error(`gated-residual: ${name} must be a Float32Array`);
  }
  if (minLength > MAX_RESIDUAL_ELEMENTS) {
    throw new Error(`gated-residual: ${name} required length (${minLength}) exceeds MAX_RESIDUAL_ELEMENTS (${MAX_RESIDUAL_ELEMENTS})`);
  }
  if (buf.length < minLength) {
    throw new Error(`gated-residual: ${name} length (${buf.length}) is smaller than required (${minLength})`);
  }
  for (let i = 0; i < minLength; i++) {
    const v = buf[i];
    if (v === undefined || !Number.isFinite(v)) {
      throw new Error(`gated-residual: ${name}[${i}] is non-finite (${String(v)})`);
    }
  }
}

export type ResidualGates = {
  alpha: Float32Array;
  beta: Float32Array;
  mix: Float32Array;
};

/** Compute low-rank residual gates from `streams` [streams * dim]. */
export function computeResidualGatesCpu(opts: {
  streams: Float32Array;
  wDown: Float32Array;
  wRead: Float32Array;
  wWrite: Float32Array;
  wMix: Float32Array;
  numStreams: number;
  dim: number;
  rank: number;
}): ResidualGates {
  const { streams, wDown, wRead, wWrite, wMix, numStreams, dim, rank } = opts;
  assertPositiveInt(numStreams, "numStreams", MAX_RESIDUAL_STREAMS);
  assertPositiveInt(dim, "dim", MAX_RESIDUAL_ELEMENTS);
  assertPositiveInt(rank, "rank", MAX_RESIDUAL_ELEMENTS);

  const streamElems = numStreams * dim;
  const downElems = rank * dim;
  const rwElems = numStreams * rank;
  const mixElems = numStreams * numStreams * rank;

  assertBuffer(streams, streamElems, "streams");
  assertBuffer(wDown, downElems, "wDown");
  assertBuffer(wRead, rwElems, "wRead");
  assertBuffer(wWrite, rwElems, "wWrite");
  assertBuffer(wMix, mixElems, "wMix");

  const mean = new Float64Array(dim);
  const invS = 1 / numStreams;
  for (let s = 0; s < numStreams; s++) {
    const off = s * dim;
    for (let d = 0; d < dim; d++) mean[d] += streams[off + d] ?? 0;
  }
  for (let d = 0; d < dim; d++) mean[d] *= invS;

  const h = new Float64Array(rank);
  for (let r = 0; r < rank; r++) {
    const row = r * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += (wDown[row + d] ?? 0) * (mean[d] ?? 0);
    if (!Number.isFinite(acc)) {
      throw new Error(`gated-residual: low-rank projection overflowed at rank ${r}`);
    }
    h[r] = acc;
  }

  const alpha = new Float32Array(numStreams);
  const beta = new Float32Array(numStreams);
  for (let s = 0; s < numStreams; s++) {
    const row = s * rank;
    let a = 0;
    let b = 0;
    for (let r = 0; r < rank; r++) {
      const hr = h[r] ?? 0;
      a += (wRead[row + r] ?? 0) * hr;
      b += (wWrite[row + r] ?? 0) * hr;
    }
    alpha[s] = sigmoid(a);
    beta[s] = sigmoid(b);
  }

  const mix = new Float32Array(numStreams * numStreams);
  const rowLogits = new Float64Array(numStreams);
  for (let i = 0; i < numStreams; i++) {
    let maxV = Number.NEGATIVE_INFINITY;
    for (let j = 0; j < numStreams; j++) {
      const row = (i * numStreams + j) * rank;
      let acc = 0;
      for (let r = 0; r < rank; r++) acc += (wMix[row + r] ?? 0) * (h[r] ?? 0);
      if (!Number.isFinite(acc)) {
        throw new Error(`gated-residual: mix logit overflowed at (${i}, ${j})`);
      }
      rowLogits[j] = acc;
      if (acc > maxV) maxV = acc;
    }
    let sum = 0;
    for (let j = 0; j < numStreams; j++) {
      const e = Math.exp((rowLogits[j] ?? 0) - maxV);
      rowLogits[j] = e;
      sum += e;
    }
    const inv = sum > 0 && Number.isFinite(sum) ? 1 / sum : 0;
    for (let j = 0; j < numStreams; j++) mix[i * numStreams + j] = (rowLogits[j] ?? 0) * inv;
  }

  return { alpha, beta, mix };
}

/** Collapse `streams` [numStreams * dim] into a single sublayer input [dim]. */
export function gatedResidualReadCpu(streams: Float32Array, alpha: Float32Array, numStreams: number, dim: number): Float32Array {
  assertPositiveInt(numStreams, "numStreams", MAX_RESIDUAL_STREAMS);
  assertPositiveInt(dim, "dim", MAX_RESIDUAL_ELEMENTS);
  assertBuffer(streams, numStreams * dim, "streams");
  assertBuffer(alpha, numStreams, "alpha");

  const out = new Float32Array(dim);
  for (let s = 0; s < numStreams; s++) {
    const a = alpha[s] ?? 0;
    const off = s * dim;
    for (let d = 0; d < dim; d++) {
      out[d] = (out[d] ?? 0) + a * (streams[off + d] ?? 0);
    }
  }
  return out;
}

/** Mix `streams` [numStreams * dim] by `mix` [numStreams * numStreams] and add gated `sublayerOut` [dim]. */
export function gatedResidualWriteCpu(
  streams: Float32Array,
  sublayerOut: Float32Array,
  beta: Float32Array,
  mix: Float32Array,
  numStreams: number,
  dim: number,
): Float32Array {
  assertPositiveInt(numStreams, "numStreams", MAX_RESIDUAL_STREAMS);
  assertPositiveInt(dim, "dim", MAX_RESIDUAL_ELEMENTS);
  const streamElems = numStreams * dim;
  assertBuffer(streams, streamElems, "streams");
  assertBuffer(sublayerOut, dim, "sublayerOut");
  assertBuffer(beta, numStreams, "beta");
  assertBuffer(mix, numStreams * numStreams, "mix");

  const out = new Float32Array(streamElems);
  for (let i = 0; i < numStreams; i++) {
    const outOff = i * dim;
    const b = beta[i] ?? 0;
    for (let d = 0; d < dim; d++) {
      let acc = b * (sublayerOut[d] ?? 0);
      for (let j = 0; j < numStreams; j++) {
        acc += (mix[i * numStreams + j] ?? 0) * (streams[j * dim + d] ?? 0);
      }
      out[outOff + d] = acc;
    }
  }
  return out;
}

export type HyperConnectionMixResult = {
  mixed: Float32Array;
  inject: Float32Array | null;
};

/** T3009.2: Qwen4 4-stream low-rank Hyper-Connection mix (replaces RMSNorm / output_norm). */
export function hyperConnectionMixCpu(opts: {
  streams: Float32Array;
  hcNorm: Float32Array;
  hcDownInject: Float32Array;
  hcUp: Float32Array;
  numStreams: number;
  dim: number;
  rank: number;
  eps: number;
  hasInject: boolean;
}): HyperConnectionMixResult {
  const { streams, hcNorm, hcDownInject, hcUp, numStreams, dim, rank, eps, hasInject } = opts;
  assertPositiveInt(numStreams, "numStreams", MAX_RESIDUAL_STREAMS);
  assertPositiveInt(dim, "dim", MAX_RESIDUAL_ELEMENTS);
  assertPositiveInt(rank, "rank", MAX_RESIDUAL_ELEMENTS);
  if (!Number.isFinite(eps) || eps <= 0) {
    throw new Error(`gated-residual: eps must be a positive finite number, got ${String(eps)}`);
  }

  const hcDim = numStreams * dim;
  const downRows = hasInject ? rank + numStreams : rank;
  assertBuffer(streams, hcDim, "streams");
  assertBuffer(hcNorm, hcDim, "hcNorm");
  assertBuffer(hcDownInject, downRows * hcDim, "hcDownInject");
  assertBuffer(hcUp, hcDim * rank, "hcUp");

  // 1. Per-stream RMSNorm
  const normed = new Float32Array(hcDim);
  for (let s = 0; s < numStreams; s++) {
    const off = s * dim;
    let ss = 0;
    for (let d = 0; d < dim; d++) {
      const v = streams[off + d] ?? 0;
      ss += v * v;
    }
    const invRms = 1 / Math.sqrt(ss / dim + eps);
    for (let d = 0; d < dim; d++) {
      normed[off + d] = (streams[off + d] ?? 0) * invRms * (hcNorm[off + d] ?? 0);
    }
  }

  // 2. Low-rank down (+ optional inject) projection scaled by 1 / numStreams
  const invS = 1 / numStreams;
  const downSilu = new Float32Array(rank);
  for (let r = 0; r < rank; r++) {
    const row = r * hcDim;
    let acc = 0;
    for (let j = 0; j < hcDim; j++) acc += (hcDownInject[row + j] ?? 0) * (normed[j] ?? 0);
    const scaled = acc * invS;
    if (!Number.isFinite(scaled)) {
      throw new Error(`gated-residual: hcDown overflowed at rank ${r}`);
    }
    downSilu[r] = scaled * sigmoid(scaled);
  }

  let inject: Float32Array | null = null;
  if (hasInject) {
    inject = new Float32Array(numStreams);
    for (let s = 0; s < numStreams; s++) {
      const row = (rank + s) * hcDim;
      let acc = 0;
      for (let j = 0; j < hcDim; j++) acc += (hcDownInject[row + j] ?? 0) * (normed[j] ?? 0);
      const scaled = acc * invS;
      inject[s] = 2 * sigmoid(scaled);
    }
  }

  // 3. Up-projection + sigmoid gate + stream mean
  const mixed = new Float32Array(dim);
  for (let s = 0; s < numStreams; s++) {
    const sOff = s * dim;
    for (let d = 0; d < dim; d++) {
      const idx = sOff + d;
      const row = idx * rank;
      let acc = 0;
      for (let r = 0; r < rank; r++) acc += (hcUp[row + r] ?? 0) * (downSilu[r] ?? 0);
      const g = sigmoid(acc);
      mixed[d] = (mixed[d] ?? 0) + g * (normed[idx] ?? 0);
    }
  }
  for (let d = 0; d < dim; d++) {
    mixed[d] = (mixed[d] ?? 0) * invS;
  }
  return { mixed, inject };
}

/** T3009.2: Inject `sublayerOut` [dim] into `streams` [numStreams * dim] via per-stream `inject` [numStreams]. */
export function hyperConnectionCombineCpu(
  streams: Float32Array,
  sublayerOut: Float32Array,
  inject: Float32Array,
  numStreams: number,
  dim: number,
): Float32Array {
  assertPositiveInt(numStreams, "numStreams", MAX_RESIDUAL_STREAMS);
  assertPositiveInt(dim, "dim", MAX_RESIDUAL_ELEMENTS);
  const hcDim = numStreams * dim;
  assertBuffer(streams, hcDim, "streams");
  assertBuffer(sublayerOut, dim, "sublayerOut");
  assertBuffer(inject, numStreams, "inject");

  const out = new Float32Array(hcDim);
  for (let s = 0; s < numStreams; s++) {
    const off = s * dim;
    const w = inject[s] ?? 0;
    for (let d = 0; d < dim; d++) {
      out[off + d] = (streams[off + d] ?? 0) + w * (sublayerOut[d] ?? 0);
    }
  }
  return out;
}
