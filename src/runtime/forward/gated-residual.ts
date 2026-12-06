// forward/gated-residual.ts (T838.2.1): CPU implementation of Gated Residuals
// (multi-stream low-rank gate projection, pre-sublayer collapse, and post-sublayer residual mix).

const sigmoid = (x: number) => 1 / (1 + Math.exp(-Math.max(-60, Math.min(60, x))));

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
  if (numStreams < 1) throw new Error("numStreams must be >= 1");
  const mean = new Float32Array(dim);
  const invS = 1 / numStreams;
  for (let s = 0; s < numStreams; s++) {
    const off = s * dim;
    for (let d = 0; d < dim; d++) mean[d] += streams[off + d];
  }
  for (let d = 0; d < dim; d++) mean[d] *= invS;

  const h = new Float32Array(rank);
  for (let r = 0; r < rank; r++) {
    const row = r * dim;
    let acc = 0;
    for (let d = 0; d < dim; d++) acc += wDown[row + d] * mean[d];
    h[r] = acc;
  }

  const alpha = new Float32Array(numStreams);
  const beta = new Float32Array(numStreams);
  for (let s = 0; s < numStreams; s++) {
    const row = s * rank;
    let a = 0;
    let b = 0;
    for (let r = 0; r < rank; r++) {
      a += wRead[row + r] * h[r];
      b += wWrite[row + r] * h[r];
    }
    alpha[s] = sigmoid(a);
    beta[s] = sigmoid(b);
  }

  const mix = new Float32Array(numStreams * numStreams);
  for (let i = 0; i < numStreams; i++) {
    let maxV = -Infinity;
    for (let j = 0; j < numStreams; j++) {
      const row = (i * numStreams + j) * rank;
      let acc = 0;
      for (let r = 0; r < rank; r++) acc += wMix[row + r] * h[r];
      mix[i * numStreams + j] = acc;
      if (acc > maxV) maxV = acc;
    }
    let sum = 0;
    for (let j = 0; j < numStreams; j++) {
      const e = Math.exp(mix[i * numStreams + j] - maxV);
      mix[i * numStreams + j] = e;
      sum += e;
    }
    const inv = sum > 0 ? 1 / sum : 0;
    for (let j = 0; j < numStreams; j++) mix[i * numStreams + j] *= inv;
  }

  return { alpha, beta, mix };
}

/** Collapse `streams` [numStreams * dim] into a single sublayer input [dim]. */
export function gatedResidualReadCpu(streams: Float32Array, alpha: Float32Array, numStreams: number, dim: number): Float32Array {
  const out = new Float32Array(dim);
  for (let s = 0; s < numStreams; s++) {
    const a = alpha[s];
    const off = s * dim;
    for (let d = 0; d < dim; d++) out[d] += a * streams[off + d];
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
  const out = new Float32Array(numStreams * dim);
  for (let i = 0; i < numStreams; i++) {
    const outOff = i * dim;
    const b = beta[i];
    for (let d = 0; d < dim; d++) {
      let acc = b * sublayerOut[d];
      for (let j = 0; j < numStreams; j++) {
        acc += mix[i * numStreams + j] * streams[j * dim + d];
      }
      out[outOff + d] = acc;
    }
  }
  return out;
}
