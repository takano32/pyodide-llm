// kernels/kernel/nextgen.ts (T886.2.1): WASM SIMD128 helpers for Sparse Attention block aggregation
// & scoring, Gated Residuals multi-stream mixing, and Ergo Sigmoid Router probabilities.
// Zero static data and zero std math (safe for Emscripten side-module, plain, shared, and memory64).
import { fexp, hsum, vexp } from "./math";

/** Aggregate per-token indexer keys [len, indexDim] into block means [ceil(len/blockSize), indexDim]. */
export function sparse_block_mean(
  outBlocks: usize,
  kIndex: usize,
  len: i32,
  indexDim: i32,
  blockSize: i32,
): void {
  const numBlocks = (len + blockSize - 1) / blockSize;
  const rowBytes: usize = <usize>indexDim << 2;
  for (let b = 0; b < numBlocks; b++) {
    const start = b * blockSize;
    const end = start + blockSize < len ? start + blockSize : len;
    const inv: f32 = <f32>1.0 / <f32>(end - start);
    const vInv = f32x4.splat(inv);
    const outAt = outBlocks + (<usize>b) * rowBytes;

    let d = 0;
    for (; d + 4 <= indexDim; d += 4) {
      let acc = f32x4.splat(0.0);
      const dBytes: usize = <usize>d << 2;
      for (let t = start; t < end; t++) {
        acc = f32x4.add(acc, v128.load(kIndex + (<usize>t) * rowBytes + dBytes));
      }
      v128.store(outAt + dBytes, f32x4.mul(acc, vInv));
    }
    for (; d < indexDim; d++) {
      let acc: f32 = 0.0;
      const dBytes: usize = <usize>d << 2;
      for (let t = start; t < end; t++) {
        acc += load<f32>(kIndex + (<usize>t) * rowBytes + dBytes);
      }
      store<f32>(outAt + dBytes, acc * inv);
    }
  }
}

/** Compute Sparse Attention block indexer scores [numBlocks] from qIndex [indexHeads, indexDim] and kBlocks [numBlocks, indexDim]. */
export function sparse_block_scores(
  outScores: usize,
  qIndex: usize,
  kBlocks: usize,
  numBlocks: i32,
  indexHeads: i32,
  indexDim: i32,
): void {
  const rowBytes: usize = <usize>indexDim << 2;
  const scale: f32 = (<f32>1.0 / Mathf.sqrt(<f32>indexDim)) / <f32>indexHeads;
  for (let b = 0; b < numBlocks; b++) {
    const kAt = kBlocks + (<usize>b) * rowBytes;
    let total: f32 = 0.0;
    for (let h = 0; h < indexHeads; h++) {
      const qAt = qIndex + (<usize>h) * rowBytes;
      let acc = f32x4.splat(0.0);
      let d = 0;
      for (; d + 4 <= indexDim; d += 4) {
        const off: usize = <usize>d << 2;
        acc = f32x4.add(acc, f32x4.mul(v128.load(qAt + off), v128.load(kAt + off)));
      }
      let dot = hsum(acc);
      for (; d < indexDim; d++) {
        const off: usize = <usize>d << 2;
        dot += load<f32>(qAt + off) * load<f32>(kAt + off);
      }
      total += dot;
    }
    store<f32>(outScores + (<usize>b << 2), total * scale);
  }
}

/** Mix multi-stream residual [numStreams, dim] by mix [numStreams, numStreams] and add beta[i] * sublayerOut[dim]. */
export function gated_residual_mix(
  streamsOut: usize,
  streamsIn: usize,
  sublayerOut: usize,
  beta: usize,
  mix: usize,
  numStreams: i32,
  dim: i32,
): void {
  const rowBytes: usize = <usize>dim << 2;
  for (let i = 0; i < numStreams; i++) {
    const outAt = streamsOut + (<usize>i) * rowBytes;
    const bVal = load<f32>(beta + (<usize>i << 2));
    const vBeta = f32x4.splat(bVal);
    const mixRow = mix + (<usize>(i * numStreams) << 2);

    let d = 0;
    for (; d + 4 <= dim; d += 4) {
      const off: usize = <usize>d << 2;
      let acc = f32x4.mul(vBeta, v128.load(sublayerOut + off));
      for (let j = 0; j < numStreams; j++) {
        const mVal = load<f32>(mixRow + (<usize>j << 2));
        acc = f32x4.add(acc, f32x4.mul(f32x4.splat(mVal), v128.load(streamsIn + (<usize>j) * rowBytes + off)));
      }
      v128.store(outAt + off, acc);
    }
    for (; d < dim; d++) {
      const off: usize = <usize>d << 2;
      let acc: f32 = bVal * load<f32>(sublayerOut + off);
      for (let j = 0; j < numStreams; j++) {
        const mVal = load<f32>(mixRow + (<usize>j << 2));
        acc += mVal * load<f32>(streamsIn + (<usize>j) * rowBytes + off);
      }
      store<f32>(outAt + off, acc);
    }
  }
}

/** Compute vectorized sigmoid probabilities 1 / (1 + exp(-logits[i])) for Ergo Sigmoid MoE router. */
export function ergo_sigmoid_probs(outProbs: usize, logits: usize, n: i32): void {
  const ones = f32x4.splat(1.0);
  let i = 0;
  for (; i + 4 <= n; i += 4) {
    const off: usize = <usize>i << 2;
    const v = v128.load(logits + off);
    const e = vexp(f32x4.neg(v));
    v128.store(outProbs + off, f32x4.div(ones, f32x4.add(ones, e)));
  }
  for (; i < n; i++) {
    const off: usize = <usize>i << 2;
    const v = load<f32>(logits + off);
    store<f32>(outProbs + off, <f32>1.0 / (<f32>1.0 + fexp(-v)));
  }
}
