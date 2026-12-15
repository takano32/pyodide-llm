// forward/linear.ts (T375.3; the layer is T229's; hardened in T1723): a Qwen3.5's linear-attention layers (Gated DeltaNet), which keep
// no keys and values but a state of a fixed size. llm's linear_attention() has the rule. A kind of layer of
// forward/kinds.ts's table; a module of src/runtime/forward.ts.
//
// Their tensors: q, k and v in one matrix (wqkv), z, the output (wout); in float32 the two small matrices of the gates
// (wb, wa), the taps of the convolution, dt_bias, the decay and the norm of a value head.
// Their state: for each layer a matrix (keyDim, valueDim) a value head, in one of count + 1 places (slots: which place
// holds a layer's state now, and spare the one none holds; the delta rule reads a layer's place and writes the spare,
// which then holds it, and the place it read is the spare: T120, a phase that is run again after a software thread
// stopped then reads what it read. T285: a place a layer and one more, not two a layer; position 0 clears all), and
// the last conv tokens' q, k and v before the convolution (the oldest first, the token under way last). And the two
// weights rmsnorm takes the l2 norm of a head with: x / sqrt(sum(x * x) + 1e-6) is rmsnorm's w * x /
// sqrt(mean(x * x) + eps) with w = 1 / sqrt(n) and eps = 1e-6 / n; q is divided by sqrt(n) more.
import { KIND } from "../jobs.ts";
import type { Kind, Layers } from "./kinds.ts";
import type { Framed } from "./memory.ts";
import { REASONS } from "./reasons.ts";
import type { Sizes } from "./sizes.ts";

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

const requireFiniteNonNegative = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${label} must be a finite non-negative number, got ${String(value)}.`);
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

const checkedSum = (a: number, b: number, label: string): number => {
  const sum = a + b;
  if (!Number.isSafeInteger(sum)) {
    throw new Error(`${label} overflows safe integer bounds.`);
  }
  return sum;
};

const requireMemoryRange = (byteLength: number, offset: number, bytes: number, label: string): void => {
  const end = offset + bytes;
  if (offset < 0 || bytes < 0 || !Number.isSafeInteger(end) || end > byteLength) {
    throw new Error(`${label} range [${offset}, ${end}) exceeds room memory (${byteLength} bytes).`);
  }
};

// the numbers of the linear-attention layers and their widths (mixed, what the convolution runs over; read, what the
// output matrix reads), as what sizes the model has them: the plan's, or the form's and widths() below
const linearNumbers = (sizes: Sizes) => {
  const linear = sizes?.numbers?.linear;
  const widths = sizes?.widths?.linear;
  if (!linear || !widths) {
    throw new Error("The plan has a layer that keeps a state, and not the numbers of the layers of its kind.");
  }
  requirePositiveInt(linear.key_heads, "linear.key_heads");
  requirePositiveInt(linear.value_heads, "linear.value_heads");
  requirePositiveInt(linear.key_dim, "linear.key_dim");
  requirePositiveInt(linear.value_dim, "linear.value_dim");
  requirePositiveInt(linear.conv, "linear.conv");
  requirePositiveInt(widths.mixed, "widths.linear.mixed");
  requirePositiveInt(widths.read, "widths.linear.read");
  return { ...linear, ...widths };
};

// what count of them keep (the bytes of each): the states, the convolution's rows, and the two weights of the l2 norms
const kept = (sizes: Sizes, count: number) => {
  const layerCount = requireNonNegativeInt(count, "linear layer count");
  const { value_heads: valueHeads, key_dim: keyDim, value_dim: valueDim, conv: tapsCount, mixed } = linearNumbers(sizes);
  const stateElems = checkedProduct(checkedProduct(valueHeads, keyDim, "linear state heads*keyDim"), valueDim, "linear state elements");
  const stateBytes = checkedProduct(stateElems, 4, "linear state bytes");
  const convBytes = checkedProduct(checkedProduct(tapsCount, mixed, "linear conv elements"), 4, "linear conv bytes");
  const totalStateBytes = checkedProduct(checkedSum(layerCount, 1, "linear state slots"), stateBytes, "linear total state bytes");
  const totalConvBytes = checkedProduct(layerCount, convBytes, "linear total conv bytes");
  const unitBytes = checkedProduct(keyDim, 4, "linear norm weight bytes");
  return { stateBytes, convBytes, blocks: [totalStateBytes, totalConvBytes, unitBytes, unitBytes] };
};

// T271.2: the widest key dim and value dim the GPU's delta rule takes (a thread a value of a head, its state's column in
// the thread's own memory): shaders/steps.ts's DELTA_THREADS, a second copy here (no shader's text comes into this
// module's chunk), which tests/gpu/gpu-part-check.ts holds to it
export const DELTA_MOST = 128;

export const linear: Kind = {
  // T568.4: on the GPU (gpu/linear.ts, T271.2): its matrices of q, k and v, of z and out; the taps (taps rows of the
  // mixed q, k and v), the gates' two small matrices (a row of dim a value head), dt_bias and the decay, and the norm of a
  // value head. A key dim or a value dim wider than the delta rule takes, or value heads that are no whole multiple of
  // the key heads, stay on the CPU. The GPU alone holds their state too (T271.4)
  gpu: {
    names: ["wqkv", "wz", "wout", "conv", "wb", "wa", "dtBias", "decay", "deltaNorm"],
    matrices: ["wqkv", "wz", "wout"],
    vectors(sizes) {
      const { value_heads: valueHeads, value_dim: valueDim, conv: taps, mixed } = linearNumbers(sizes);
      const dim = requirePositiveInt(sizes.dim, "sizes.dim");
      const gateElems = checkedProduct(valueHeads, dim, "linear gate vector elements");
      return {
        conv: ["conv", checkedProduct(taps, mixed, "linear conv vector elements")],
        wb: ["wb", gateElems],
        wa: ["wa", gateElems],
        dtBias: ["dt_bias", valueHeads],
        decay: ["decay", valueHeads],
        deltaNorm: ["delta_norm", valueDim],
      };
    },
    unfit(sizes) {
      const { key_heads: keyHeads, value_heads: valueHeads, key_dim: keyDim, value_dim: valueDim } = linearNumbers(sizes);
      return keyDim > DELTA_MOST || valueDim > DELTA_MOST || valueHeads % keyHeads !== 0 ? REASONS.linear : null;
    },
    plan(sizes) {
      const { key_heads: keyHeads, value_heads: valueHeads, key_dim: keyDim, value_dim: valueDim, conv: taps, norm_gate: normGate } = linearNumbers(sizes);
      return { linear: { keyHeads, valueHeads, keyDim, valueDim, taps, ...(normGate === "sigmoid" ? { normGate } : {}) } };
    },
    // (T641.3: on the GPU alone, its three matrices a layer; what a layer keeps besides: its state, its convolution's
    // taps and (T567) the rows they read, the gates' small matrices of float32 and their vectors; its state, which the
    // GPU binds whole, T573)
    alone: {
      matrices(sizes) {
        const { mixed, read } = linearNumbers(sizes);
        const dim = requirePositiveInt(sizes.dim, "sizes.dim");
        return {
          wqkv: checkedProduct(mixed, dim, "linear wqkv elements"),
          wz: checkedProduct(read, dim, "linear wz elements"),
          wout: checkedProduct(read, dim, "linear wout elements"),
        };
      },
      held(sizes) {
        const { value_heads: valueHeads, key_dim: keyDim, value_dim: valueDim, conv: taps, mixed } = linearNumbers(sizes);
        const dim = requirePositiveInt(sizes.dim, "sizes.dim");
        const stateElems = checkedProduct(checkedProduct(valueHeads, keyDim, "linear held state heads*keyDim"), valueDim, "linear held state elements");
        const convElems = checkedProduct(2, checkedProduct(taps, mixed, "linear held conv elements"), "linear held conv*2");
        const gateElems = checkedProduct(2, checkedProduct(valueHeads, dim, "linear held gate elements"), "linear held gate*2");
        const vecElems = checkedSum(checkedProduct(2, valueHeads, "linear held vec elements"), valueDim, "linear held vec sum");
        const totalElems = checkedSum(
          checkedSum(stateElems, convElems, "linear held state+conv"),
          checkedSum(gateElems, vecElems, "linear held gate+vec"),
          "linear held total elements",
        );
        return checkedProduct(4, totalElems, "linear held bytes");
      },
      state(sizes) {
        const { value_heads: valueHeads, key_dim: keyDim, value_dim: valueDim } = linearNumbers(sizes);
        const stateElems = checkedProduct(checkedProduct(valueHeads, keyDim, "linear alone state heads*keyDim"), valueDim, "linear alone state elements");
        return checkedProduct(4, stateElems, "linear alone state bytes");
      },
    },
  },
  // every every-th layer of a Qwen3.5 attends over all the positions, the others are these (layout.py's linear_layers())
  layers: ({ linear }, count) => {
    const layerCount = requireNonNegativeInt(count, "layer count");
    if (!linear) return null;
    const every = requirePositiveInt(linear.every, "linear.every");
    return Array.from({ length: layerCount }, (_, l) => (l + 1) % every !== 0);
  },
  // (layout.py's linear_widths(): q and k of the key heads, v of the value heads)
  widths({ linear }) {
    if (!linear) return {};
    const keyHeads = requirePositiveInt(linear.key_heads, "linear.key_heads");
    const keyDim = requirePositiveInt(linear.key_dim, "linear.key_dim");
    const valueHeads = requirePositiveInt(linear.value_heads, "linear.value_heads");
    const valueDim = requirePositiveInt(linear.value_dim, "linear.value_dim");
    const keys = checkedProduct(keyHeads, keyDim, "linear keys width");
    const read = checkedProduct(valueHeads, valueDim, "linear read width");
    const mixed = checkedSum(checkedProduct(2, keys, "linear 2*keys width"), read, "linear mixed width");
    return { linear: { mixed, keys, read } };
  },
  // q, k and v before and after the convolution, z, and the delta rule's work (beta and decay of every value head,
  // then its delta); xb holds what the delta rule reads (as wide as v)
  frame(sizes) {
    const { mixed, read, value_heads: valueHeads } = linearNumbers(sizes);
    const mixedBytes = checkedProduct(mixed, 4, "linear mixed frame bytes");
    const readBytes = checkedProduct(read, 4, "linear read frame bytes");
    const workBytes = checkedProduct(
      checkedSum(checkedProduct(2, valueHeads, "linear 2*valueHeads"), read, "linear work elements"),
      4,
      "linear work frame bytes",
    );
    // (T363.5, tiled: and what the output matrix reads, the value heads in llama.cpp's order)
    return {
      arrays: [
        ["mixed", mixedBytes],
        ["conv", mixedBytes],
        ["z", readBytes],
        ["work", workBytes],
        ...(sizes.numbers.tiled ? ([["tiled", readBytes]] satisfies Framed[]) : []),
      ],
      widest: read,
    };
  },
  state: (sizes, count) => kept(sizes, count).blocks,
  // T271.2: the GPU's worker has these layers too: their states (the place that holds each layer's now)
  // and their convolution's rows go up to it and come back (make()'s staging)
  staged: (sizes, count) => {
    const layerCount = requireNonNegativeInt(count, "linear layer count");
    const { stateBytes, convBytes } = kept(sizes, layerCount);
    return checkedProduct(layerCount, checkedSum(stateBytes, convBytes, "linear staged per-layer bytes"), "linear staged total bytes");
  },
  make({ plan, sizes, eps, k, room, floats, matrix, at, S, matmuls, phase }, count): Layers {
    const layerCount = requireNonNegativeInt(count, "linear layer count");
    const {
      key_heads: keyHeads,
      value_heads: valueHeads,
      key_dim: keyDim,
      value_dim: valueDim,
      conv: tapsCount,
      mixed: mixedWidth,
      read: readWidth,
      norm_gate: normGate,
    } = linearNumbers(sizes);
    const isSigmoidGate = normGate === "sigmoid";
    const dim = requirePositiveInt(plan.dim, "plan.dim");
    const sizesDim = requirePositiveInt(sizes.dim, "sizes.dim");
    if (dim !== sizesDim) {
      throw new Error(`Linear plan.dim (${dim}) does not match sizes.dim (${sizesDim}).`);
    }
    const normEps = requireFiniteNonNegative(eps, "eps");
    const frameStride = requireAlignedOffset(S, "frame stride S");
    const xb = requireAlignedOffset(at.xb, "at.xb");
    const xb2 = requireAlignedOffset(at.xb2, "at.xb2");
    const mixed = requireAlignedOffset(at.mixed, "at.mixed");
    const conv = requireAlignedOffset(at.conv, "at.conv");
    const z = requireAlignedOffset(at.z, "at.z");
    const work = requireAlignedOffset(at.work, "at.work");
    const D = checkedProduct(dim, 4, "linear dim stride");
    // T363.5: the output matrix of a model whose blocks were kept as a GGUF has them has its columns in llama.cpp's
    // order of the value heads: every key head's first one, then every key head's second, ... (llm's
    // linear_attention()). What it reads is put in that order, in an array of its own (0: Hugging Face's order, as it is)
    const tiled = plan.tiled ? requireAlignedOffset(at.tiled, "at.tiled") : 0;
    if (plan.tiled && valueHeads % keyHeads !== 0) {
      throw new Error(`Tiled linear attention requires value_heads (${valueHeads}) to be a multiple of key_heads (${keyHeads}).`);
    }
    const per = valueHeads / keyHeads;
    const wqkv = matrix("wqkv");
    const wz = matrix("wz");
    const wout = matrix("wout");
    if (layerCount > 0) {
      if (wqkv === null) throw new Error("Linear layer requires the 'wqkv' matrix.");
      if (wz === null) throw new Error("Linear layer requires the 'wz' matrix.");
      if (wout === null) throw new Error("Linear layer requires the 'wout' matrix.");
    }
    const wb = requireAlignedOffset(floats("wb"), "wb offset");
    const wa = requireAlignedOffset(floats("wa"), "wa offset");
    const taps = requireAlignedOffset(floats("conv"), "conv taps offset");
    const dtBias = requireAlignedOffset(floats("dt_bias"), "dt_bias offset");
    const decays = requireAlignedOffset(floats("decay"), "decay offset");
    const deltaNorm = requireAlignedOffset(floats("delta_norm"), "delta_norm offset");
    const { stateBytes, convBytes, blocks } = kept(sizes, layerCount);
    const [totalStateBytes, totalConvBytes, qUnitBytes, kUnitBytes] = blocks;
    const statesAt = requireAlignedOffset(room.alloc(totalStateBytes), "statesAt");
    const convRows = requireAlignedOffset(room.alloc(totalConvBytes), "convRows");
    const qUnit = requireAlignedOffset(room.alloc(qUnitBytes), "qUnit");
    const kUnit = requireAlignedOffset(room.alloc(kUnitBytes), "kUnit");
    requireMemoryRange(room.U.byteLength, statesAt, totalStateBytes, "statesAt");
    requireMemoryRange(room.U.byteLength, convRows, totalConvBytes, "convRows");
    requireMemoryRange(room.U.byteLength, qUnit, qUnitBytes, "qUnit");
    requireMemoryRange(room.U.byteLength, kUnit, kUnitBytes, "kUnit");
    if (totalStateBytes > 0) {
      room.F.fill(0, statesAt / 4, (statesAt + totalStateBytes) / 4);
    }
    if (totalConvBytes > 0) {
      room.F.fill(0, convRows / 4, (convRows + totalConvBytes) / 4);
    }
    // (place a holds layer a's state at first, and place count is the spare)
    const slots = Uint32Array.from({ length: layerCount }, (_, a) => a);
    let spare = layerCount;
    room.F.fill(1 / keyDim, qUnit / 4, qUnit / 4 + keyDim);
    room.F.fill(1 / Math.sqrt(keyDim), kUnit / 4, kUnit / 4 + keyDim);
    const C = checkedProduct(mixedWidth, 4, "linear conv row stride");
    const KD = checkedProduct(keyDim, 4, "linear keyDim stride");
    const VD = checkedProduct(valueDim, 4, "linear valueDim stride");
    const l2 = 1e-6 / keyDim;
    // T271.2: the state as the GPU's worker holds it: every layer's matrices (from the place that holds them now:
    // slots), layer after layer, then the convolution's rows as they lie here
    const states = checkedProduct(layerCount, stateBytes, "linear staged states bytes");
    const stagingBytes = checkedSum(states, totalConvBytes, "linear staging bytes");
    const now = (a: number) => statesAt + slots[a] * stateBytes;
    return {
      staging: {
        bytes: stagingBytes,
        put(to) {
          const target = requireNonNegativeInt(to, "staging put offset");
          const { U } = room;
          requireMemoryRange(U.byteLength, statesAt, totalStateBytes, "linear state");
          requireMemoryRange(U.byteLength, convRows, totalConvBytes, "linear conv rows");
          requireMemoryRange(U.byteLength, target, stagingBytes, "staging put target");
          for (let a = 0; a < layerCount; a++) {
            U.copyWithin(target + a * stateBytes, now(a), now(a) + stateBytes);
          }
          if (totalConvBytes > 0) {
            U.copyWithin(target + states, convRows, convRows + totalConvBytes);
          }
        },
        take(from) {
          const source = requireNonNegativeInt(from, "staging take offset");
          const { U } = room;
          requireMemoryRange(U.byteLength, source, stagingBytes, "staging take source");
          requireMemoryRange(U.byteLength, statesAt, totalStateBytes, "linear state");
          requireMemoryRange(U.byteLength, convRows, totalConvBytes, "linear conv rows");
          for (let a = 0; a < layerCount; a++) {
            U.copyWithin(now(a), source + a * stateBytes, source + (a + 1) * stateBytes);
          }
          if (totalConvBytes > 0) {
            U.copyWithin(convRows, source + states, source + states + totalConvBytes);
          }
        },
      },
      clear() {
        const { F, U } = room;
        requireMemoryRange(U.byteLength, statesAt, totalStateBytes, "linear state");
        requireMemoryRange(U.byteLength, convRows, totalConvBytes, "linear conv rows");
        if (totalStateBytes > 0) {
          F.fill(0, statesAt / 4, (statesAt + totalStateBytes) / 4);
        }
        if (totalConvBytes > 0) {
          F.fill(0, convRows / 4, (convRows + totalConvBytes) / 4);
        }
        for (let a = 0; a < layerCount; a++) {
          slots[a] = a;
        }
        spare = layerCount;
      },
      // count tokens through the a-th layer, from xb (the norm of x) into xb2, as the output projection of an attending
      // layer leaves it. The matrices go out once for all the tokens, as an attending layer's; the rest is a token at a
      // time, for the state after a token is what the next one reads. The value heads of a token are one phase, shared
      // out as the heads of an attention.
      layer: (a) => {
        const layerIndex = requireNonNegativeInt(a, "linear layer index");
        if (layerIndex >= layerCount) {
          throw new Error(`Linear layer index ${layerIndex} out of bounds for ${layerCount} layers.`);
        }
        return (tokensCount) => {
          const tokens = requireNonNegativeInt(tokensCount, "token count");
          if (tokens === 0) return;
          const rows = convRows + layerIndex * convBytes;
          const newest = rows + (tapsCount - 1) * C;
          requireMemoryRange(room.U.byteLength, rows, convBytes, "linear layer conv rows");
          requireMemoryRange(room.U.byteLength, statesAt, totalStateBytes, "linear state");
          const savedSlot = slots[layerIndex];
          const savedSpare = spare;
          const rowStart = rows / 4;
          const rowEnd = (rows + convBytes) / 4;
          const savedStateOffset = statesAt + savedSlot * stateBytes;
          const savedStateStart = savedStateOffset / 4;
          const savedStateEnd = (savedStateOffset + stateBytes) / 4;
          const savedConv = room.F.slice(rowStart, rowEnd);
          const savedState = room.F.slice(savedStateStart, savedStateEnd);
          try {
            matmuls(xb, tokens, [
              [wqkv, mixed, frameStride, layerIndex],
              [wz, z, frameStride, layerIndex],
            ]);
            const { F } = room;
            for (let t = 0; t < tokens; t++) {
              const stepOffset = checkedProduct(t, frameStride, "token frame offset");
              const xt = xb + stepOffset;
              const ct = conv + stepOffset;
              const wt = work + stepOffset;
              // beta = sigmoid(wb x) and decay = exp(decay * softplus(wa x + dt_bias)), one of each a value head, before
              // what the layer reads goes where its input is. A few numbers a layer: JavaScript's own exp and log
              k.mul_mat_vec_f32(wt, xt, wb + layerIndex * valueHeads * D, dim, 0, valueHeads);
              k.mul_mat_vec_f32(wt + valueHeads * 4, xt, wa + layerIndex * valueHeads * D, dim, 0, valueHeads);
              for (let h = 0; h < valueHeads; h++) {
                const b = wt / 4 + h;
                const g = b + valueHeads;
                const head = layerIndex * valueHeads + h;
                const step = F[g] + F[dtBias / 4 + head];
                F[b] = 1 / (1 + Math.exp(-F[b]));
                F[g] = Math.exp(F[decays / 4 + head] * (step > 20 ? step : Math.log1p(Math.exp(step))));
              }
              // this token's q, k and v behind those of the conv - 1 tokens before it, and the convolution over them
              F.copyWithin(rowStart, (rows + C) / 4, rowEnd);
              F.copyWithin(newest / 4, (mixed + stepOffset) / 4, (mixed + stepOffset + C) / 4);
              k.convolve(ct, taps + layerIndex * convBytes, rows, mixedWidth, tapsCount);
              for (let h = 0; h < keyHeads; h++) {
                k.rms_norm(ct + h * KD, ct + h * KD, qUnit, keyDim, l2);
                k.rms_norm(ct + (keyHeads + h) * KD, ct + (keyHeads + h) * KD, kUnit, keyDim, l2);
              }
              const read = slots[layerIndex];
              phase([
                [
                  KIND.delta_rule,
                  xt,
                  statesAt + read * stateBytes,
                  statesAt + spare * stateBytes,
                  ct,
                  wt,
                  keyHeads,
                  keyDim,
                  valueDim,
                  valueHeads,
                  1,
                  0,
                  0,
                  0,
                ],
              ]);
              slots[layerIndex] = spare;
              spare = read;
              // the norm of every value head, and z's gate
              for (let h = 0; h < valueHeads; h++) {
                k.rms_norm(xt + h * VD, xt + h * VD, deltaNorm + layerIndex * VD, valueDim, normEps);
              }
              if (isSigmoidGate) k.gate(xt, xt, z + stepOffset, readWidth);
              else k.swiglu(xt, z + stepOffset, xt, readWidth);
              if (tiled) {
                for (let h = 0; h < valueHeads; h++) {
                  const from = (xt + ((h % keyHeads) * per + ((h / keyHeads) | 0)) * VD) / 4;
                  F.copyWithin((tiled + stepOffset + h * VD) / 4, from, from + valueDim);
                }
              }
            }
            matmuls(tiled || xb, tokens, [[wout, xb2, frameStride, layerIndex]]);
          } catch (err) {
            slots[layerIndex] = savedSlot;
            spare = savedSpare;
            if (rows + convBytes <= room.U.byteLength) {
              room.F.set(savedConv, rowStart);
            }
            if (savedStateOffset + stateBytes <= room.U.byteLength) {
              room.F.set(savedState, savedStateStart);
            }
            throw err;
          }
        };
      },
    };
  },
};
