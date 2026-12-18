// forward/lightning-attn.ts (T3114, T3140.1.1): Lightning Attention layer kind.
// Linear attention with per-head exponential decay slopes:
//   S[h, i, j] = exp(-slope[h]) * S[h, i, j] + K[h, i] * V[h, j]
//   O[h, j]    = (sum_i Q[h, i] * S[h, i, j]) * scale
// Keeps a constant-size per-layer recurrent KV state matrix [nHeads, headDim, headDim]; zeroed on clear().
// Supports full Python-parity CPU execution via `extensions.lightningAttn` (Q/K/V/O projections, GQA,
// per-layer decay slopes, and 1/sqrt(d_k) scaling) plus a room-backed fallback when omitted.
// A kind of layer of forward/kinds.ts's table; a module of src/runtime/forward.ts.
import type { LightningAttnExtensionConfig, LightningAttnLayerWeights } from "./engine-types.ts";
import type { Kind, Layers } from "./kinds.ts";
import type { Sizes } from "./sizes.ts";

export type { LightningAttnExtensionConfig, LightningAttnLayerWeights };

export type LightningAttnConfig = {
  readonly dim: number;
  readonly nHeads: number;
  readonly headDim: number;
  /** Optional per-head decay slopes (non-negative). Defaults to Lightning Attention geometric slope schedule. */
  readonly slopes?: Float32Array;
  /** Optional attention output scale (defaults to 1.0 in synthetic step; 1/sqrt(headDim) in Python-parity dispatch). */
  readonly scale?: number;
};

export type LightningAttnState = {
  readonly config: LightningAttnConfig;
  /** Recurrent KV state matrix [nHeads * headDim * headDim]. */
  readonly kv: Float32Array;
  readonly slopes: Float32Array;
  position: number;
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

/**
 * Compute per-head decay slopes following the MiniMax-01 / Lightning Attention-2 schedule
 * matching `engine/lightning_attn.py`'s `compute_lightning_decay_slopes`:
 *   base_h = 2 ** (-8 * (h + 1) / nHeads)
 *   layer_scale = 1 - layerIdx / numLayers
 *   slope_h = base_h * layer_scale
 */
export function lightningAttnHeadSlopes(
  nHeads: number,
  options?: { layerIdx?: number; numLayers?: number },
): Float32Array {
  const heads = requirePositiveInt(nHeads, "lightning_attn.nHeads");
  const layerIdx = options?.layerIdx === undefined ? 0 : requireNonNegativeInt(options.layerIdx, "lightning_attn.layerIdx");
  const numLayers = options?.numLayers === undefined ? 1 : requirePositiveInt(options.numLayers, "lightning_attn.numLayers");
  if (layerIdx >= numLayers) {
    throw new Error(`lightning_attn layerIdx (${layerIdx}) must be < numLayers (${numLayers}).`);
  }
  const layerScale = 1.0 - layerIdx / numLayers;
  const slopes = new Float32Array(heads);
  for (let h = 0; h < heads; h++) {
    slopes[h] = Math.fround(Math.pow(2.0, (-8.0 * (h + 1)) / heads) * layerScale);
  }
  return slopes;
}

export const lightningAttnStateFloats = (sizes: Pick<Sizes, "dim" | "heads">): number => {
  const dim = requirePositiveInt(sizes.dim, "sizes.dim");
  const heads = requirePositiveInt(sizes.heads, "sizes.heads");
  if (dim % heads !== 0) {
    throw new Error(`lightning_attn dim (${dim}) must be divisible by heads (${heads}).`);
  }
  const headDim = dim / heads;
  return checkedProduct(checkedProduct(heads, headDim, "lightning_attn head elements"), headDim, "lightning_attn state elements");
};

const lightningAttnStateBytes = (sizes: Sizes): number =>
  checkedProduct(lightningAttnStateFloats(sizes), 4, "lightning_attn state bytes");

export function createLightningAttnState(config: LightningAttnConfig): LightningAttnState {
  const dim = requirePositiveInt(config.dim, "lightning_attn.dim");
  const nHeads = requirePositiveInt(config.nHeads, "lightning_attn.nHeads");
  const headDim = requirePositiveInt(config.headDim, "lightning_attn.headDim");
  if (nHeads * headDim !== dim) {
    throw new Error(`lightning_attn nHeads (${nHeads}) * headDim (${headDim}) must equal dim (${dim}).`);
  }
  const slopes = config.slopes ? new Float32Array(config.slopes) : lightningAttnHeadSlopes(nHeads);
  if (slopes.length < nHeads) {
    throw new Error(`lightning_attn slopes length (${slopes.length}) < nHeads (${nHeads}).`);
  }
  const elements = checkedProduct(checkedProduct(nHeads, headDim, "lightning_attn head elements"), headDim, "lightning_attn state elements");
  return {
    config: { ...config, dim, nHeads, headDim },
    kv: new Float32Array(elements),
    slopes,
    position: 0,
  };
}

export function resetLightningAttnState(state: LightningAttnState): void {
  state.kv.fill(0);
  state.position = 0;
}

/**
 * Execute one Lightning Attention recurrent step:
 *   S[h, i, j] = exp(-slope[h]) * S[h, i, j] + K[h, i] * V[h, j]
 *   O[h, j]    = (sum_i Q[h, i] * S[h, i, j]) * scale
 */
export function lightningAttnStep(
  state: LightningAttnState,
  q: Float32Array,
  k: Float32Array,
  v: Float32Array,
  out: Float32Array,
  scale?: number,
): void {
  const { dim, nHeads, headDim } = state.config;
  if (q.length < dim || k.length < dim || v.length < dim || out.length < dim) {
    throw new Error(`lightningAttnStep vectors must each have length >= dim (${dim}).`);
  }
  const sVal = Math.fround(scale ?? state.config.scale ?? 1.0);
  const kvBuf = state.kv;
  const headMat = headDim * headDim;
  for (let h = 0; h < nHeads; h++) {
    const decay = Math.fround(Math.exp(-state.slopes[h]));
    const vecBase = h * headDim;
    const matBase = h * headMat;
    for (let i = 0; i < headDim; i++) {
      const ki = k[vecBase + i];
      const rowBase = matBase + i * headDim;
      for (let j = 0; j < headDim; j++) {
        kvBuf[rowBase + j] = Math.fround(decay * kvBuf[rowBase + j] + ki * v[vecBase + j]);
      }
    }
    for (let j = 0; j < headDim; j++) {
      let acc = 0;
      for (let i = 0; i < headDim; i++) {
        acc += q[vecBase + i] * kvBuf[matBase + i * headDim + j];
      }
      out[vecBase + j] = Math.fround(acc * sVal);
    }
  }
  state.position += 1;
}

export const lightningAttn: Kind = {
  frame(sizes) {
    const dim = requirePositiveInt(sizes.dim, "sizes.dim");
    const qkvBytes = checkedProduct(checkedProduct(3, dim, "lightning_attn qkv elements"), 4, "lightning_attn qkv bytes");
    return { arrays: [["lightning_attn_qkv", qkvBytes]] };
  },
  state: (sizes, count) => {
    const layerCount = requireNonNegativeInt(count, "lightning_attn layer count");
    return [checkedProduct(layerCount, lightningAttnStateBytes(sizes), "lightning_attn state bytes")];
  },
  make({ plan, sizes, room, at, S, extensions }, count): Layers {
    const layerCount = requireNonNegativeInt(count, "lightning_attn layer count");
    const dim = requirePositiveInt(plan.dim, "plan.dim");
    const sizesDim = requirePositiveInt(sizes.dim, "sizes.dim");
    if (dim !== sizesDim) {
      throw new Error(`Lightning Attention plan.dim (${dim}) does not match sizes.dim (${sizesDim}).`);
    }
    const frameStride = requireAlignedOffset(S, "frame stride S");
    const xb = requireAlignedOffset(at.xb, "at.xb");
    const xb2 = requireAlignedOffset(at.xb2, "at.xb2");

    // Full Python-parity Lightning Attention execution path when extension config is provided
    const ext = extensions?.lightningAttn ?? null;
    if (ext) {
      const nHeads = requirePositiveInt(ext.nHeads ?? sizes.heads, "lightning_attn.nHeads");
      const kvHeads = requirePositiveInt(ext.kvHeads ?? nHeads, "lightning_attn.kvHeads");
      if (nHeads % kvHeads !== 0) {
        throw new Error(`Lightning Attention nHeads (${nHeads}) must be divisible by kvHeads (${kvHeads}).`);
      }
      const headDim = requirePositiveInt(ext.headDim ?? dim / nHeads, "lightning_attn.headDim");
      const qDim = checkedProduct(nHeads, headDim, "lightning_attn qDim");
      const kvDim = checkedProduct(kvHeads, headDim, "lightning_attn kvDim");
      const kvMul = nHeads / kvHeads;
      const headMat = checkedProduct(headDim, headDim, "lightning_attn headMat");
      const stateFloats = checkedProduct(nHeads, headMat, "lightning_attn state elements");
      const scale = Math.fround(ext.scale ?? 1.0 / Math.sqrt(headDim));
      const numLayers = requirePositiveInt(ext.numLayers ?? Math.max(plan.n_layers ?? layerCount, layerCount), "lightning_attn.numLayers");

      const kvStates = Array.from({ length: layerCount }, () => new Float32Array(stateFloats));
      const layerSlopes = Array.from({ length: layerCount }, (_, idx) => {
        const lw = ext.layers?.[idx];
        const raw = lw?.slopes ?? ext.slopes ?? null;
        if (raw) {
          if (raw.length < nHeads) {
            throw new Error(`Lightning Attention slopes length (${raw.length}) < nHeads (${nHeads}).`);
          }
          return new Float32Array(raw);
        }
        return lightningAttnHeadSlopes(nHeads, { layerIdx: lw?.layerIdx ?? idx, numLayers });
      });

      const qBuf = new Float32Array(qDim);
      const kBuf = new Float32Array(kvDim);
      const vBuf = new Float32Array(kvDim);
      const attBuf = new Float32Array(qDim);

      return {
        clear() {
          for (const st of kvStates) st.fill(0);
        },
        layer: (place) => {
          const layerIndex = requireNonNegativeInt(place, "lightning_attn layer index");
          if (layerIndex >= layerCount) {
            throw new Error(`Lightning Attention layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
          }
          const lw = ext.layers?.[layerIndex] ?? null;
          const kvBuf = kvStates[layerIndex];
          const slopes = layerSlopes[layerIndex];
          return (tokensCount) => {
            const tokens = requireNonNegativeInt(tokensCount, "token count");
            if (tokens === 0) return;
            const snapshot = kvBuf.slice();
            try {
              const { F } = room;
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
                if (lw?.wk) {
                  matvecAdd(lw.wk, xVec, kvDim, dim, kBuf, lw.bk);
                } else {
                  kBuf.set(xVec.subarray(0, kvDim));
                }
                if (lw?.wv) {
                  matvecAdd(lw.wv, xVec, kvDim, dim, vBuf, lw.bv);
                } else {
                  vBuf.set(xVec.subarray(0, kvDim));
                }

                for (let h = 0; h < nHeads; h++) {
                  const decay = Math.fround(Math.exp(-slopes[h]));
                  const qBase = h * headDim;
                  const kvHeadBase = Math.floor(h / kvMul) * headDim;
                  const matBase = h * headMat;
                  for (let i = 0; i < headDim; i++) {
                    const ki = kBuf[kvHeadBase + i];
                    const rowBase = matBase + i * headDim;
                    for (let j = 0; j < headDim; j++) {
                      kvBuf[rowBase + j] = Math.fround(decay * kvBuf[rowBase + j] + ki * vBuf[kvHeadBase + j]);
                    }
                  }
                  for (let j = 0; j < headDim; j++) {
                    let acc = 0;
                    for (let i = 0; i < headDim; i++) {
                      acc += qBuf[qBase + i] * kvBuf[matBase + i * headDim + j];
                    }
                    attBuf[qBase + j] = Math.fround(acc * scale);
                  }
                }

                if (lw?.wo) {
                  matvecAdd(lw.wo, attBuf, dim, qDim, F.subarray(yBase, yBase + dim), lw.bo);
                } else {
                  F.set(attBuf.subarray(0, dim), yBase);
                }
              }
            } catch (err) {
              kvBuf.set(snapshot);
              throw err;
            }
          };
        },
      };
    }

    // Synthetic room-backed fallback when no extension config is supplied
    const nHeads = requirePositiveInt(sizes.heads, "sizes.heads");
    if (dim % nHeads !== 0) {
      throw new Error(`Lightning Attention dim (${dim}) must be divisible by heads (${nHeads}).`);
    }
    const headDim = dim / nHeads;
    const headMat = checkedProduct(headDim, headDim, "lightning_attn head matrix elements");
    const slopes = lightningAttnHeadSlopes(nHeads);
    const layerFloats = lightningAttnStateFloats(sizes);
    const layerBytes = checkedProduct(layerFloats, 4, "lightning_attn layer bytes");
    const totalBytes = checkedProduct(layerCount, layerBytes, "lightning_attn total state bytes");
    const stateOffset = requireAlignedOffset(room.alloc(totalBytes), "lightning_attn state offset");
    requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "lightning_attn state");
    if (totalBytes > 0) {
      room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
    }

    return {
      clear() {
        requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "lightning_attn state");
        if (totalBytes > 0) {
          room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
        }
      },
      layer: (place) => {
        const layerIndex = requireNonNegativeInt(place, "lightning_attn layer index");
        if (layerIndex >= layerCount) {
          throw new Error(`Lightning Attention layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
        }
        return (tokensCount) => {
          const tokens = requireNonNegativeInt(tokensCount, "token count");
          if (tokens === 0) return;
          const baseByte = stateOffset + layerIndex * layerBytes;
          requireMemoryRange(room.U.byteLength, baseByte, layerBytes, "lightning_attn layer state");
          const start = baseByte / 4;
          const end = start + layerFloats;
          const snapshot = room.F.slice(start, end);
          try {
            const { F } = room;
            for (let t = 0; t < tokens; t++) {
              const stepOffset = checkedProduct(t, frameStride, "token frame offset");
              const xBase = (xb + stepOffset) / 4;
              const yBase = (xb2 + stepOffset) / 4;
              for (let h = 0; h < nHeads; h++) {
                const decay = Math.exp(-slopes[h]);
                const vecBase = h * headDim;
                const matBase = start + h * headMat;
                for (let i = 0; i < headDim; i++) {
                  const ki = F[xBase + vecBase + i];
                  const rowBase = matBase + i * headDim;
                  for (let j = 0; j < headDim; j++) {
                    F[rowBase + j] = decay * F[rowBase + j] + ki * F[xBase + vecBase + j];
                  }
                }
                for (let j = 0; j < headDim; j++) {
                  let acc = 0;
                  for (let i = 0; i < headDim; i++) {
                    acc += F[xBase + vecBase + i] * F[matBase + i * headDim + j];
                  }
                  F[yBase + vecBase + j] = acc;
                }
              }
            }
          } catch (err) {
            if (baseByte + layerBytes <= room.U.byteLength) {
              room.F.set(snapshot, start);
            }
            throw err;
          }
        };
      },
    };
  },
};
