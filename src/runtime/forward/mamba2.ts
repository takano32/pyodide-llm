// forward/mamba2.ts (T3114, T3140.1.1): Mamba-2 State Space Duality (SSD) layer kind.
// Keeps a constant-size per-layer recurrent SSM state (h: [nHeads, headDim, stateDim])
// and optional causal depthwise convolution ring state; zeroed on clear().
// Supports full Python-parity Mamba-2 SSD execution via `extensions.mamba2` and a
// lightweight room-backed synthetic fallback when no extension weights are supplied.
// A kind of layer of forward/kinds.ts's table; a module of src/runtime/forward.ts.
import type { Mamba2ExtensionConfig, Mamba2LayerWeights } from "./engine-types.ts";
import type { Kind, Layers } from "./kinds.ts";
import type { Sizes } from "./sizes.ts";

export type { Mamba2ExtensionConfig, Mamba2LayerWeights };

export const DEFAULT_MAMBA2_STATE_DIM = 16;

export type Mamba2Config = {
  readonly dim: number;
  readonly nHeads: number;
  readonly headDim: number;
  readonly stateDim: number;
  /** Per-head log-decay rate (negative values decay state each step). */
  readonly decayA?: Float32Array;
  /** Per-head dt step scale (positive). */
  readonly dt?: Float32Array;
  /** Optional input projection gain (D skip connection per channel). */
  readonly skipD?: Float32Array;
};

export type Mamba2State = {
  readonly config: Mamba2Config;
  /** Recurrent SSM state [nHeads * headDim * stateDim]. */
  readonly h: Float32Array;
  position: number;
};

export type Mamba2FullConfig = {
  readonly dModel: number;
  readonly nHeads: number;
  readonly headDim: number;
  readonly stateSize: number;
  readonly nGroups: number;
  readonly convKernel: number;
  readonly rmsNormEps: number;
  readonly normBeforeGate: boolean;
  readonly dtLimit: readonly [number, number] | null;
};

export type Mamba2FullState = {
  readonly config: Mamba2FullConfig;
  /** Causal depthwise conv1d ring state [(convKernel - 1) * convDim]. */
  readonly convState: Float32Array;
  /** Recurrent SSM state [nHeads * headDim * stateSize]. */
  readonly ssmState: Float32Array;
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

function siluScalar(x: number): number {
  const neg = -x;
  const clamped = neg < -80 ? -80 : neg > 80 ? 80 : neg;
  return Math.fround(x / (1.0 + Math.exp(clamped)));
}

function softplusScalar(x: number): number {
  return Math.fround((x > 0 ? x : 0) + Math.log1p(Math.exp(-Math.abs(x))));
}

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

/** Group RMSNorm over a 1D vector `(dInner,)`, matching `engine/mamba2.py`'s `group_rmsnorm`. */
export function groupRmsNorm(
  x: Float32Array,
  weight: Float32Array,
  nGroups: number,
  eps: number,
  out: Float32Array,
): void {
  const dInner = weight.length;
  if (nGroups < 1 || dInner % nGroups !== 0) {
    throw new Error(`dInner (${dInner}) must be divisible by positive nGroups (${nGroups}).`);
  }
  const groupSize = dInner / nGroups;
  for (let g = 0; g < nGroups; g++) {
    const base = g * groupSize;
    let sumSq = 0;
    for (let i = 0; i < groupSize; i++) {
      const v = x[base + i];
      sumSq += v * v;
    }
    const invRms = 1.0 / Math.sqrt(sumSq / groupSize + eps);
    for (let i = 0; i < groupSize; i++) {
      const idx = base + i;
      out[idx] = Math.fround(x[idx] * invRms * weight[idx]);
    }
  }
}

/** Gated Group RMSNorm matching `engine/mamba2.py`'s `gated_group_rmsnorm`. */
export function gatedGroupRmsNorm(
  y: Float32Array,
  gate: Float32Array,
  weight: Float32Array,
  nGroups: number,
  eps: number,
  normBeforeGate: boolean,
  out: Float32Array,
): void {
  const dInner = weight.length;
  if (normBeforeGate) {
    groupRmsNorm(y, weight, nGroups, eps, out);
    for (let i = 0; i < dInner; i++) {
      out[i] = Math.fround(out[i] * siluScalar(gate[i]));
    }
  } else {
    const gated = new Float32Array(dInner);
    for (let i = 0; i < dInner; i++) {
      gated[i] = Math.fround(y[i] * siluScalar(gate[i]));
    }
    groupRmsNorm(gated, weight, nGroups, eps, out);
  }
}

export function resolveMamba2FullConfig(cfg: Mamba2ExtensionConfig, fallbackEps = 1e-5): Mamba2FullConfig {
  const dModel = requirePositiveInt(cfg.dModel, "mamba2.dModel");
  const nHeads = requirePositiveInt(cfg.nHeads, "mamba2.nHeads");
  const headDim = requirePositiveInt(cfg.headDim, "mamba2.headDim");
  const stateSize = requirePositiveInt(cfg.stateSize, "mamba2.stateSize");
  const nGroups = requirePositiveInt(cfg.nGroups ?? 1, "mamba2.nGroups");
  const convKernel = requirePositiveInt(cfg.convKernel ?? 4, "mamba2.convKernel");
  if (nHeads % nGroups !== 0) {
    throw new Error(`mamba2 nHeads (${nHeads}) must be divisible by nGroups (${nGroups}).`);
  }
  const rmsNormEps = cfg.rmsNormEps ?? fallbackEps;
  if (!Number.isFinite(rmsNormEps) || rmsNormEps <= 0) {
    throw new Error(`mamba2 rmsNormEps must be positive finite, got ${String(rmsNormEps)}.`);
  }
  return {
    dModel,
    nHeads,
    headDim,
    stateSize,
    nGroups,
    convKernel,
    rmsNormEps,
    normBeforeGate: Boolean(cfg.normBeforeGate),
    dtLimit: cfg.dtLimit ?? null,
  };
}

export function createMamba2FullState(config: Mamba2FullConfig): Mamba2FullState {
  const dInner = checkedProduct(config.nHeads, config.headDim, "mamba2 dInner");
  const convDim = dInner + checkedProduct(2, checkedProduct(config.nGroups, config.stateSize, "mamba2 gn"), "mamba2 2*gn");
  const convStateLen = Math.max(0, config.convKernel - 1);
  return {
    config,
    convState: new Float32Array(checkedProduct(convStateLen, convDim, "mamba2 conv state elements")),
    ssmState: new Float32Array(checkedProduct(dInner, config.stateSize, "mamba2 ssm state elements")),
    position: 0,
  };
}

/**
 * Full Python-parity Mamba-2 SSD single-token forward step matching `engine/mamba2.py`'s `mamba2_step`.
 * Mutates `convState` and `ssmState` in place and writes `(dModel,)` into `out`.
 */
export function mamba2FullStep(
  x: Float32Array,
  weights: Mamba2LayerWeights,
  cfg: Mamba2FullConfig,
  convState: Float32Array,
  ssmState: Float32Array,
  out: Float32Array,
): void {
  const { dModel, nHeads, headDim, stateSize, nGroups, convKernel, rmsNormEps, normBeforeGate, dtLimit } = cfg;
  const dInner = nHeads * headDim;
  const gn = nGroups * stateSize;
  const convDim = dInner + 2 * gn;
  const projDim = dInner + convDim + nHeads;

  if (x.length < dModel) throw new Error(`mamba2FullStep input length ${x.length} < dModel ${dModel}.`);
  if (out.length < dModel) throw new Error(`mamba2FullStep output length ${out.length} < dModel ${dModel}.`);
  if (weights.inProj.length < projDim * dModel) {
    throw new Error(`mamba2FullStep inProj length ${weights.inProj.length} < ${projDim * dModel}.`);
  }
  if (weights.outProj.length < dModel * dInner) {
    throw new Error(`mamba2FullStep outProj length ${weights.outProj.length} < ${dModel * dInner}.`);
  }

  // 1. Input projection: [z, x_bc, dt]
  const proj = new Float32Array(projDim);
  matvecAdd(weights.inProj, x, projDim, dModel, proj, weights.inProjBias);
  const z = proj.subarray(0, dInner);
  const xBc = proj.subarray(dInner, dInner + convDim);
  const dtRaw = proj.subarray(dInner + convDim, projDim);

  // 2. Causal depthwise conv1d + SiLU
  const kMinus1 = Math.max(0, convKernel - 1);
  const convW = weights.conv1dWeight;
  const convBias = weights.conv1dBias ?? null;
  const transposed = Boolean(weights.conv1dTransposed);
  const xBcAct = new Float32Array(convDim);
  for (let c = 0; c < convDim; c++) {
    const lastW = transposed ? convW[c * convKernel + (convKernel - 1)] : convW[(convKernel - 1) * convDim + c];
    let acc = lastW * xBc[c];
    for (let k = 0; k < kMinus1; k++) {
      const wVal = transposed ? convW[c * convKernel + k] : convW[k * convDim + c];
      acc += wVal * convState[k * convDim + c];
    }
    if (convBias) acc += convBias[c];
    xBcAct[c] = siluScalar(Math.fround(acc));
  }
  if (kMinus1 > 1) {
    convState.copyWithin(0, convDim, kMinus1 * convDim);
  }
  if (kMinus1 > 0) {
    convState.set(xBc, (kMinus1 - 1) * convDim);
  }

  // 3. Discretized SSM update (SSD step core)
  const repeat = nHeads / nGroups;
  const skipPerChannel = weights.skipD.length === dInner;
  const y = new Float32Array(dInner);
  for (let h = 0; h < nHeads; h++) {
    let dtSoft = softplusScalar(Math.fround(dtRaw[h] + weights.dtBias[h]));
    if (dtLimit) {
      const [lo, hi] = dtLimit;
      if (dtSoft < lo) dtSoft = Math.fround(lo);
      else if (dtSoft > hi) dtSoft = Math.fround(hi);
    }
    const aVal = -Math.exp(weights.aLog[h]);
    const dA = Math.exp(aVal * dtSoft);
    const gIdx = Math.floor(h / repeat);
    const bOff = dInner + gIdx * stateSize;
    const cOff = dInner + gn + gIdx * stateSize;
    for (let p = 0; p < headDim; p++) {
      const ch = h * headDim + p;
      const xVal = xBcAct[ch];
      const sBase = ch * stateSize;
      const skipW = skipPerChannel ? weights.skipD[ch] : weights.skipD[h];
      let acc = skipW * xVal;
      for (let n = 0; n < stateSize; n++) {
        const idx = sBase + n;
        const nextH = Math.fround(dA * ssmState[idx] + dtSoft * xVal * xBcAct[bOff + n]);
        ssmState[idx] = nextH;
        acc += nextH * xBcAct[cOff + n];
      }
      y[ch] = Math.fround(acc);
    }
  }

  // 4. Gated Group RMSNorm + output projection
  const yNorm = new Float32Array(dInner);
  gatedGroupRmsNorm(y, z, weights.normWeight, nGroups, rmsNormEps, normBeforeGate, yNorm);
  matvecAdd(weights.outProj, yNorm, dModel, dInner, out, weights.outProjBias);
}

export const mamba2StateFloats = (sizes: Pick<Sizes, "dim" | "heads">): number => {
  const dim = requirePositiveInt(sizes.dim, "sizes.dim");
  const heads = requirePositiveInt(sizes.heads, "sizes.heads");
  if (dim % heads !== 0) {
    throw new Error(`mamba2 dim (${dim}) must be divisible by heads (${heads}).`);
  }
  return checkedProduct(dim, DEFAULT_MAMBA2_STATE_DIM, "mamba2 state elements");
};

const mamba2StateBytes = (sizes: Sizes): number =>
  checkedProduct(mamba2StateFloats(sizes), 4, "mamba2 state bytes");

export function createMamba2State(config: Mamba2Config): Mamba2State {
  const dim = requirePositiveInt(config.dim, "mamba2.dim");
  const nHeads = requirePositiveInt(config.nHeads, "mamba2.nHeads");
  const headDim = requirePositiveInt(config.headDim, "mamba2.headDim");
  const stateDim = requirePositiveInt(config.stateDim, "mamba2.stateDim");
  if (nHeads * headDim !== dim) {
    throw new Error(`mamba2 nHeads (${nHeads}) * headDim (${headDim}) must equal dim (${dim}).`);
  }
  const elements = checkedProduct(dim, stateDim, "mamba2 state elements");
  return {
    config: { ...config, dim, nHeads, headDim, stateDim },
    h: new Float32Array(elements),
    position: 0,
  };
}

export function resetMamba2State(state: Mamba2State): void {
  state.h.fill(0);
  state.position = 0;
}

/**
 * Execute one synthetic Mamba-2 SSD recurrent step:
 *   h[h, d, n] = exp(dt[h] * A[h]) * h[h, d, n] + dt[h] * B[n] * x[h, d]
 *   y[h, d]    = sum_n C[n] * h[h, d, n] + D[h, d] * x[h, d]
 */
export function mamba2Step(
  state: Mamba2State,
  x: Float32Array,
  b: Float32Array,
  c: Float32Array,
  out: Float32Array,
): void {
  const { dim, nHeads, headDim, stateDim, decayA, dt, skipD } = state.config;
  if (x.length < dim) throw new Error(`mamba2Step input length ${x.length} < dim ${dim}.`);
  if (out.length < dim) throw new Error(`mamba2Step output length ${out.length} < dim ${dim}.`);
  if (b.length < stateDim) throw new Error(`mamba2Step B length ${b.length} < stateDim ${stateDim}.`);
  if (c.length < stateDim) throw new Error(`mamba2Step C length ${c.length} < stateDim ${stateDim}.`);

  const hBuf = state.h;
  for (let head = 0; head < nHeads; head++) {
    const aVal = decayA ? decayA[head] : -1.0;
    const dtVal = dt ? dt[head] : 0.25;
    const decay = Math.exp(dtVal * aVal);
    const headBase = head * headDim;
    for (let d = 0; d < headDim; d++) {
      const ch = headBase + d;
      const xVal = x[ch];
      const stateBase = ch * stateDim;
      let acc = skipD ? skipD[ch] * xVal : 0;
      for (let n = 0; n < stateDim; n++) {
        const idx = stateBase + n;
        const nextH = decay * hBuf[idx] + dtVal * b[n] * xVal;
        hBuf[idx] = nextH;
        acc += c[n] * nextH;
      }
      out[ch] = acc;
    }
  }
  state.position += 1;
}

export const mamba2: Kind = {
  frame(sizes) {
    const dim = requirePositiveInt(sizes.dim, "sizes.dim");
    const projBytes = checkedProduct(checkedProduct(3, dim, "mamba2 proj elements"), 4, "mamba2 proj bytes");
    return { arrays: [["mamba2_proj", projBytes]] };
  },
  state: (sizes, count) => {
    const layerCount = requireNonNegativeInt(count, "mamba2 layer count");
    return [checkedProduct(layerCount, mamba2StateBytes(sizes), "mamba2 state bytes")];
  },
  staged: (sizes, count) => {
    const layerCount = requireNonNegativeInt(count, "mamba2 layer count");
    return checkedProduct(layerCount, mamba2StateBytes(sizes), "mamba2 staged state bytes");
  },
  gpu: {
    names: [],
    unfit: () => null,
  },
  make({ plan, sizes, eps, room, at, S, extensions }, count): Layers {
    const layerCount = requireNonNegativeInt(count, "mamba2 layer count");
    const dim = requirePositiveInt(plan.dim, "plan.dim");
    const sizesDim = requirePositiveInt(sizes.dim, "sizes.dim");
    if (dim !== sizesDim) {
      throw new Error(`Mamba-2 plan.dim (${dim}) does not match sizes.dim (${sizesDim}).`);
    }
    const frameStride = requireAlignedOffset(S, "frame stride S");
    const xb = requireAlignedOffset(at.xb, "at.xb");
    const xb2 = requireAlignedOffset(at.xb2, "at.xb2");

    // Full Python-parity Mamba-2 SSD execution path when extension weights are provided
    const ext = extensions?.mamba2 ?? null;
    if (ext) {
      const cfg = resolveMamba2FullConfig(ext, eps);
      if (cfg.dModel !== dim) {
        throw new Error(`Mamba-2 extension dModel (${cfg.dModel}) does not match plan.dim (${dim}).`);
      }
      if (ext.layers.length < layerCount) {
        throw new Error(`Mamba-2 extension provides ${ext.layers.length} layers, expected at least ${layerCount}.`);
      }
      const states = Array.from({ length: layerCount }, () => createMamba2FullState(cfg));
      return {
        clear() {
          for (const st of states) {
            st.convState.fill(0);
            st.ssmState.fill(0);
            st.position = 0;
          }
        },
        layer: (place) => {
          const layerIndex = requireNonNegativeInt(place, "mamba2 layer index");
          if (layerIndex >= layerCount) {
            throw new Error(`Mamba-2 layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
          }
          const layerWeights = ext.layers[layerIndex];
          const layerState = states[layerIndex];
          return (tokensCount) => {
            const tokens = requireNonNegativeInt(tokensCount, "token count");
            if (tokens === 0) return;
            const convSnap = layerState.convState.slice();
            const ssmSnap = layerState.ssmState.slice();
            const posSnap = layerState.position;
            try {
              const { F } = room;
              for (let t = 0; t < tokens; t++) {
                const stepOffset = checkedProduct(t, frameStride, "token frame offset");
                const xBase = (xb + stepOffset) / 4;
                const yBase = (xb2 + stepOffset) / 4;
                mamba2FullStep(
                  F.subarray(xBase, xBase + dim),
                  layerWeights,
                  cfg,
                  layerState.convState,
                  layerState.ssmState,
                  F.subarray(yBase, yBase + dim),
                );
                layerState.position += 1;
              }
            } catch (err) {
              layerState.convState.set(convSnap);
              layerState.ssmState.set(ssmSnap);
              layerState.position = posSnap;
              throw err;
            }
          };
        },
      };
    }

    // Synthetic room-backed fallback when no extension weights are supplied
    const nHeads = requirePositiveInt(sizes.heads, "sizes.heads");
    if (dim % nHeads !== 0) {
      throw new Error(`Mamba-2 dim (${dim}) must be divisible by heads (${nHeads}).`);
    }
    const headDim = dim / nHeads;
    const stateDim = DEFAULT_MAMBA2_STATE_DIM;
    const layerFloats = mamba2StateFloats(sizes);
    const layerBytes = checkedProduct(layerFloats, 4, "mamba2 layer bytes");
    const totalBytes = checkedProduct(layerCount, layerBytes, "mamba2 total state bytes");
    const stateOffset = requireAlignedOffset(room.alloc(totalBytes), "mamba2 state offset");
    requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "mamba2 state");
    if (totalBytes > 0) {
      room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
    }

    const ones = new Float32Array(stateDim).fill(1 / Math.sqrt(stateDim));
    const decay = Math.exp(-0.25);

    return {
      clear() {
        requireMemoryRange(room.U.byteLength, stateOffset, totalBytes, "mamba2 state");
        if (totalBytes > 0) {
          room.F.fill(0, stateOffset / 4, (stateOffset + totalBytes) / 4);
        }
      },
      staging: {
        bytes: totalBytes,
        put(to: number) {
          if (totalBytes > 0) room.U.copyWithin(to, stateOffset, stateOffset + totalBytes);
        },
        take(from: number) {
          if (totalBytes > 0) room.U.copyWithin(stateOffset, from, from + totalBytes);
        },
      },
      layer: (place) => {
        const layerIndex = requireNonNegativeInt(place, "mamba2 layer index");
        if (layerIndex >= layerCount) {
          throw new Error(`Mamba-2 layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
        }
        return (tokensCount) => {
          const tokens = requireNonNegativeInt(tokensCount, "token count");
          if (tokens === 0) return;
          const baseByte = stateOffset + layerIndex * layerBytes;
          requireMemoryRange(room.U.byteLength, baseByte, layerBytes, "mamba2 layer state");
          const start = baseByte / 4;
          const end = start + layerFloats;
          const snapshot = room.F.slice(start, end);
          try {
            const { F } = room;
            for (let t = 0; t < tokens; t++) {
              const stepOffset = checkedProduct(t, frameStride, "token frame offset");
              const xBase = (xb + stepOffset) / 4;
              const yBase = (xb2 + stepOffset) / 4;
              for (let head = 0; head < nHeads; head++) {
                const headBase = head * headDim;
                for (let d = 0; d < headDim; d++) {
                  const ch = headBase + d;
                  const xVal = F[xBase + ch];
                  const stateBase = start + ch * stateDim;
                  let acc = 0;
                  for (let n = 0; n < stateDim; n++) {
                    const idx = stateBase + n;
                    const nextH = decay * F[idx] + 0.25 * ones[n] * xVal;
                    F[idx] = nextH;
                    acc += ones[n] * nextH;
                  }
                  F[yBase + ch] = acc;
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
