// forward/cross-attention.ts (T3114, T3140.1.1): Cross-Attention layer kind.
// Attends decoder queries over a persistent per-layer encoder KV memory buffer (encK, encV).
// Memory is allocated once per layer, preserved across decoder steps, and zeroed on clear().
// Supports full Python-parity CPU execution via `extensions.crossAttention` (Q/K/V/O projections,
// lazy encoder KV caching matching `engine/seq2seq.py`'s `CrossAttentionKVCache`, GQA, and
// configurable scale such as 1.0 for T5 or 1/sqrt(headDim) for BART/Marian) plus a room-backed
// fallback when omitted.
// A kind of layer of forward/kinds.ts's table; a module of src/runtime/forward.ts.
import type { CrossAttentionExtensionConfig, CrossAttentionLayerWeights } from "./engine-types.ts";
import type { Kind, Layers } from "./kinds.ts";
import type { Sizes } from "./sizes.ts";

export type { CrossAttentionExtensionConfig, CrossAttentionLayerWeights };

export const DEFAULT_CROSS_ATTN_MAX_ENC_LEN = 16;

export type CrossAttentionConfig = {
  readonly dim: number;
  readonly nHeads: number;
  readonly headDim: number;
  readonly maxEncLen: number;
  /** Optional score scale (defaults to 1 / sqrt(headDim)). */
  readonly scale?: number;
};

export type CrossAttentionState = {
  readonly config: CrossAttentionConfig;
  /** Encoder key cache [maxEncLen * dim]. */
  readonly encK: Float32Array;
  /** Encoder value cache [maxEncLen * dim]. */
  readonly encV: Float32Array;
  encLen: number;
  decoderSteps: number;
};

const requirePositiveInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireNonNegativeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
};

const requireAlignedOffset = (value: number, label: string): number => {
  const offset = requireNonNegativeInt(value, label);
  if (offset % 4 !== 0) {
    throw new Error(`${label} must be 4-byte aligned, got ${offset}.`);
  }
  return offset;
};

const checkedProduct = (a: number, b: number, label: string): number => {
  const product = a * b;
  if (!Number.isSafeInteger(product)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return product;
};

const requireMemoryRange = (byteLength: number, offset: number, bytes: number, label: string): void => {
  const end = offset + bytes;
  if (offset < 0 || bytes < 0 || !Number.isSafeInteger(end) || end > byteLength) {
    throw new Error(`${label} range [${offset}, ${end}) exceeds room memory (${byteLength} bytes).`);
  }
};

function matvecAdd(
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

function projectSequence(
  seq: Float32Array,
  seqLen: number,
  inDim: number,
  weight: Float32Array,
  outDim: number,
  bias?: Float32Array | null,
): Float32Array {
  const out = new Float32Array(seqLen * outDim);
  for (let s = 0; s < seqLen; s++) {
    matvecAdd(weight, seq.subarray(s * inDim, (s + 1) * inDim), outDim, inDim, out.subarray(s * outDim, (s + 1) * outDim), bias);
  }
  return out;
}

export const crossAttentionStateFloats = (sizes: Pick<Sizes, "dim" | "heads">): number => {
  const dim = requirePositiveInt(sizes.dim, "sizes.dim");
  const heads = requirePositiveInt(sizes.heads, "sizes.heads");
  if (dim % heads !== 0) {
    throw new Error(`cross_attention dim (${dim}) must be divisible by heads (${heads}).`);
  }
  // Encoder K + Encoder V buffers of shape [DEFAULT_CROSS_ATTN_MAX_ENC_LEN, dim]
  return checkedProduct(2, checkedProduct(DEFAULT_CROSS_ATTN_MAX_ENC_LEN, dim, "cross_attention kv elements"), "cross_attention state elements");
};

const crossAttentionStateBytes = (sizes: Sizes): number =>
  checkedProduct(crossAttentionStateFloats(sizes), 4, "cross_attention state bytes");

export function createCrossAttentionState(config: CrossAttentionConfig): CrossAttentionState {
  const dim = requirePositiveInt(config.dim, "cross_attention.dim");
  const nHeads = requirePositiveInt(config.nHeads, "cross_attention.nHeads");
  const headDim = requirePositiveInt(config.headDim, "cross_attention.headDim");
  const maxEncLen = requirePositiveInt(config.maxEncLen, "cross_attention.maxEncLen");
  if (nHeads * headDim !== dim) {
    throw new Error(`cross_attention nHeads (${nHeads}) * headDim (${headDim}) must equal dim (${dim}).`);
  }
  const elements = checkedProduct(maxEncLen, dim, "cross_attention kv elements");
  return {
    config: { ...config, dim, nHeads, headDim, maxEncLen },
    encK: new Float32Array(elements),
    encV: new Float32Array(elements),
    encLen: 0,
    decoderSteps: 0,
  };
}

export function setCrossAttentionEncoderKv(
  state: CrossAttentionState,
  encK: Float32Array,
  encV: Float32Array,
  encLen: number,
): void {
  const { dim, maxEncLen } = state.config;
  const len = requireNonNegativeInt(encLen, "cross_attention.encLen");
  if (len > maxEncLen) {
    throw new Error(`cross_attention encLen (${len}) exceeds maxEncLen (${maxEncLen}).`);
  }
  const needed = checkedProduct(len, dim, "cross_attention kv write elements");
  if (encK.length < needed || encV.length < needed) {
    throw new Error(`cross_attention encoder K/V buffers must have length >= ${needed}.`);
  }
  state.encK.fill(0);
  state.encV.fill(0);
  if (needed > 0) {
    state.encK.set(encK.subarray(0, needed), 0);
    state.encV.set(encV.subarray(0, needed), 0);
  }
  state.encLen = len;
}

export function resetCrossAttentionState(state: CrossAttentionState): void {
  state.encK.fill(0);
  state.encV.fill(0);
  state.encLen = 0;
  state.decoderSteps = 0;
}

/**
 * Execute one multi-head scaled dot-product cross-attention step
 * over the persisted encoder K/V cache.
 */
export function crossAttentionStep(
  state: CrossAttentionState,
  q: Float32Array,
  out: Float32Array,
  scale?: number,
): void {
  const { dim, nHeads, headDim } = state.config;
  if (q.length < dim) throw new Error(`crossAttentionStep q length ${q.length} < dim ${dim}.`);
  if (out.length < dim) throw new Error(`crossAttentionStep out length ${out.length} < dim ${dim}.`);
  if (state.encLen === 0) {
    out.fill(0, 0, dim);
    state.decoderSteps += 1;
    return;
  }
  const sVal = scale ?? state.config.scale ?? 1 / Math.sqrt(headDim);
  const scores = new Float32Array(state.encLen);
  for (let h = 0; h < nHeads; h++) {
    const headBase = h * headDim;
    let maxScore = Number.NEGATIVE_INFINITY;
    for (let s = 0; s < state.encLen; s++) {
      const kvBase = s * dim + headBase;
      let dot = 0;
      for (let d = 0; d < headDim; d++) {
        dot += q[headBase + d] * state.encK[kvBase + d];
      }
      const scaled = dot * sVal;
      scores[s] = scaled;
      if (scaled > maxScore) maxScore = scaled;
    }
    let sumExp = 0;
    for (let s = 0; s < state.encLen; s++) {
      const w = Math.exp(scores[s] - maxScore);
      scores[s] = w;
      sumExp += w;
    }
    const invSum = sumExp > 0 ? 1 / sumExp : 0;
    for (let d = 0; d < headDim; d++) {
      let acc = 0;
      for (let s = 0; s < state.encLen; s++) {
        acc += scores[s] * invSum * state.encV[s * dim + headBase + d];
      }
      out[headBase + d] = Math.fround(acc);
    }
  }
  state.decoderSteps += 1;
}

export const crossAttention: Kind = {
  frame(sizes) {
    const dim = requirePositiveInt(sizes.dim, "sizes.dim");
    const qBytes = checkedProduct(dim, 4, "cross_attention q bytes");
    return { arrays: [["cross_attn_q", qBytes]] };
  },
  state: (sizes, count) => {
    const layerCount = requireNonNegativeInt(count, "cross_attention layer count");
    return [checkedProduct(layerCount, crossAttentionStateBytes(sizes), "cross_attention state bytes")];
  },
  make({ plan, sizes, room, at, S, extensions }, count): Layers {
    const layerCount = requireNonNegativeInt(count, "cross_attention layer count");
    const dim = requirePositiveInt(plan.dim, "plan.dim");
    const sizesDim = requirePositiveInt(sizes.dim, "sizes.dim");
    if (dim !== sizesDim) {
      throw new Error(`Cross-Attention plan.dim (${dim}) does not match sizes.dim (${sizesDim}).`);
    }
    const frameStride = requireAlignedOffset(S, "frame stride S");
    const xb = requireAlignedOffset(at.xb, "at.xb");
    const xb2 = requireAlignedOffset(at.xb2, "at.xb2");

    // Full Python-parity Cross-Attention execution path when extension config is provided
    const ext = extensions?.crossAttention ?? null;
    if (ext) {
      const nHeads = requirePositiveInt(ext.nHeads ?? sizes.heads, "cross_attention.nHeads");
      const kvHeads = requirePositiveInt(ext.kvHeads ?? nHeads, "cross_attention.kvHeads");
      if (nHeads % kvHeads !== 0) {
        throw new Error(`Cross-Attention nHeads (${nHeads}) must be divisible by kvHeads (${kvHeads}).`);
      }
      const headDim = requirePositiveInt(ext.headDim ?? dim / nHeads, "cross_attention.headDim");
      const encDim = requirePositiveInt(ext.encDim ?? dim, "cross_attention.encDim");
      const encLen = requireNonNegativeInt(ext.encLen, "cross_attention.encLen");
      const qDim = checkedProduct(nHeads, headDim, "cross_attention qDim");
      const kvDim = checkedProduct(kvHeads, headDim, "cross_attention kvDim");
      const kvMul = nHeads / kvHeads;
      const scale = ext.scale ?? 1.0 / Math.sqrt(headDim);

      const cachedKv: ({ k: Float32Array; v: Float32Array } | null)[] = Array.from({ length: layerCount }, () => null);
      const qBuf = new Float32Array(qDim);
      const attBuf = new Float32Array(qDim);
      const scores = new Float32Array(Math.max(1, encLen));

      const resolveLayerKv = (layerIndex: number): { k: Float32Array; v: Float32Array } => {
        const hit = cachedKv[layerIndex];
        if (hit) return hit;
        const lw = ext.layers?.[layerIndex] ?? null;
        if (lw?.encK && lw?.encV) {
          const needed = checkedProduct(encLen, kvDim, "cross_attention encKV elements");
          if (lw.encK.length < needed || lw.encV.length < needed) {
            throw new Error(`Cross-Attention layer ${layerIndex} encK/encV length < ${needed}.`);
          }
          const pair = { k: lw.encK, v: lw.encV };
          cachedKv[layerIndex] = pair;
          return pair;
        }
        if (ext.encoderHidden && lw?.wk && lw?.wv) {
          const encNeeded = checkedProduct(encLen, encDim, "cross_attention encoderHidden elements");
          if (ext.encoderHidden.length < encNeeded) {
            throw new Error(`Cross-Attention encoderHidden length ${ext.encoderHidden.length} < ${encNeeded}.`);
          }
          const k = projectSequence(ext.encoderHidden, encLen, encDim, lw.wk, kvDim, lw.bk);
          const v = projectSequence(ext.encoderHidden, encLen, encDim, lw.wv, kvDim, lw.bv);
          const pair = { k, v };
          cachedKv[layerIndex] = pair;
          return pair;
        }
        if (ext.encoderHidden && kvDim === encDim) {
          const pair = { k: ext.encoderHidden, v: ext.encoderHidden };
          cachedKv[layerIndex] = pair;
          return pair;
        }
        throw new Error(`Cross-Attention layer ${layerIndex} requires either precomputed encK/encV or encoderHidden + wk/wv.`);
      };

      return {
        clear() {
          for (let i = 0; i < layerCount; i++) cachedKv[i] = null;
        },
        layer: (place) => {
          const layerIndex = requireNonNegativeInt(place, "cross_attention layer index");
          if (layerIndex >= layerCount) {
            throw new Error(`Cross-Attention layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
          }
          const lw = ext.layers?.[layerIndex] ?? null;
          return (tokensCount) => {
            const tokens = requireNonNegativeInt(tokensCount, "token count");
            if (tokens === 0) return;
            const { F } = room;
            if (encLen === 0) {
              for (let t = 0; t < tokens; t++) {
                const stepOffset = checkedProduct(t, frameStride, "token frame offset");
                const yBase = (xb2 + stepOffset) / 4;
                F.fill(0, yBase, yBase + dim);
              }
              return;
            }
            const { k: encK, v: encV } = resolveLayerKv(layerIndex);
            for (let t = 0; t < tokens; t++) {
              const stepOffset = checkedProduct(t, frameStride, "token frame offset");
              const xBase = (xb + stepOffset) / 4;
              const yBase = (xb2 + stepOffset) / 4;
              const xVec = F.subarray(xBase, xBase + dim);

              if (lw?.wq) {
                matvecAdd(lw.wq, xVec, qDim, dim, qBuf, lw.bq);
              } else {
                qBuf.set(xVec.subarray(0, qDim));
              }

              for (let h = 0; h < nHeads; h++) {
                const qHeadBase = h * headDim;
                const kvHeadBase = Math.floor(h / kvMul) * headDim;
                let maxScore = Number.NEGATIVE_INFINITY;
                for (let s = 0; s < encLen; s++) {
                  const kSlot = s * kvDim + kvHeadBase;
                  let dot = 0;
                  for (let d = 0; d < headDim; d++) {
                    dot += qBuf[qHeadBase + d] * encK[kSlot + d];
                  }
                  const scaled = dot * scale;
                  scores[s] = scaled;
                  if (scaled > maxScore) maxScore = scaled;
                }
                let sumExp = 0;
                for (let s = 0; s < encLen; s++) {
                  const w = Math.exp(scores[s] - maxScore);
                  scores[s] = w;
                  sumExp += w;
                }
                const invSum = sumExp > 0 ? 1 / sumExp : 0;
                for (let d = 0; d < headDim; d++) {
                  let acc = 0;
                  for (let s = 0; s < encLen; s++) {
                    acc += scores[s] * invSum * encV[s * kvDim + kvHeadBase + d];
                  }
                  attBuf[qHeadBase + d] = Math.fround(acc);
                }
              }

              if (lw?.wo) {
                matvecAdd(lw.wo, attBuf, dim, qDim, F.subarray(yBase, yBase + dim), lw.bo);
              } else {
                F.set(attBuf.subarray(0, dim), yBase);
              }
            }
          };
        },
      };
    }

    // Synthetic room-backed fallback when no extension config is supplied
    const nHeads = requirePositiveInt(sizes.heads, "sizes.heads");
    if (dim % nHeads !== 0) {
      throw new Error(`Cross-Attention dim (${dim}) must be divisible by heads (${nHeads}).`);
    }
    const headDim = dim / nHeads;
    const maxEncLen = DEFAULT_CROSS_ATTN_MAX_ENC_LEN;
    const kvFloats = checkedProduct(maxEncLen, dim, "cross_attention kv elements");
    const layerFloats = checkedProduct(2, kvFloats, "cross_attention layer floats");
    const layerBytes = checkedProduct(layerFloats, 4, "cross_attention layer bytes");
    const totalBytes = checkedProduct(layerCount, layerBytes, "cross_attention total state bytes");
    const stateOffset = requireAlignedOffset(room.alloc(totalBytes), "cross_attention state offset");
    requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "cross_attention state");
    if (totalBytes > 0) {
      room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
    }

    const scale = 1 / Math.sqrt(headDim);
    const scores = new Float32Array(maxEncLen);

    return {
      clear() {
        requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "cross_attention state");
        if (totalBytes > 0) {
          room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
        }
      },
      layer: (place) => {
        const layerIndex = requireNonNegativeInt(place, "cross_attention layer index");
        if (layerIndex >= layerCount) {
          throw new Error(`Cross-Attention layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
        }
        return (tokensCount) => {
          const tokens = requireNonNegativeInt(tokensCount, "token count");
          if (tokens === 0) return;
          const baseByte = stateOffset + layerIndex * layerBytes;
          requireMemoryRange(room.U.byteLength, baseByte, layerBytes, "cross_attention layer state");
          const kBase = baseByte / 4;
          const vBase = kBase + kvFloats;
          const { F } = room;
          for (let t = 0; t < tokens; t++) {
            const stepOffset = checkedProduct(t, frameStride, "token frame offset");
            const qBase = (xb + stepOffset) / 4;
            const yBase = (xb2 + stepOffset) / 4;
            for (let h = 0; h < nHeads; h++) {
              const headBase = h * headDim;
              let maxScore = Number.NEGATIVE_INFINITY;
              for (let s = 0; s < maxEncLen; s++) {
                const slot = kBase + s * dim + headBase;
                let dot = 0;
                for (let d = 0; d < headDim; d++) {
                  dot += F[qBase + headBase + d] * F[slot + d];
                }
                const scaled = dot * scale;
                scores[s] = scaled;
                if (scaled > maxScore) maxScore = scaled;
              }
              let sumExp = 0;
              for (let s = 0; s < maxEncLen; s++) {
                const w = Math.exp(scores[s] - maxScore);
                scores[s] = w;
                sumExp += w;
              }
              const invSum = sumExp > 0 ? 1 / sumExp : 0;
              for (let d = 0; d < headDim; d++) {
                let acc = 0;
                for (let s = 0; s < maxEncLen; s++) {
                  acc += scores[s] * invSum * F[vBase + s * dim + headBase + d];
                }
                F[yBase + headBase + d] = acc;
              }
            }
          }
        };
      },
    };
  },
};
