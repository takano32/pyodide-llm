// forward/perlayer.ts (T329.2): a Gemma 4's embedding of every layer, which the engine takes as it is made (null where
// the model has no table of it: a token's path then compares null twice). Made of what the engine hands a kind of layer
// (kinds.ts's Core), and of rows: what reads a token's row of the table (createForward()'s, the comments say). Python's
// side is engine/model.py's Llama.forward() (where it says T329), and the converter folded the model's scales into the
// table, the projection and its norm (TASKS.md's T329). A module of src/runtime/forward.ts.
import type { Tensors } from "../contracts/plan.ts";
import { packingOf } from "../jobs.ts";
import type { Core } from "./kinds.ts";
import { align, halfToFloat, perLayerBytes } from "./memory.ts";

/** What reads bytes of the file: the bytes at offset (counted from the start of the checkpoint) into the memory at to,
 * at once (synchronously: a token's path waits on it) */
export type Rows = (offset: number, bytes: number, to: number) => void;

export type PerLayer = {
  /** count tokens' inputs of every layer, a frame apart in at.x (embedded, the table's row of each in ids) */
  inputs(ids: number[], count: number): void;
  /** what layer l makes of its input joins the stream of count tokens (after the FFN, before the layer's scale) */
  layer(l: number, count: number): void;
  /** T334.1: the width of a layer's input; and count tokens' rows of the table alone (ids, the table's row of each), at
   * to ([token][layer][width] floats, as inputs() adds them: the GPU's worker norms the projection and adds them) */
  width: number;
  rowsOf(ids: number[], count: number, to: number): void;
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

const checkedAdd = (a: number, b: number, label: string): number => {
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

/** The step of every layer's input, or null where the model has no table of it. rows: where the table's rows come from */
export function perLayer({ plan, eps, k, room, floats, matrix, at, S, matmuls }: Core, rows: Rows): PerLayer | null {
  if (!plan || !plan.tensors) {
    throw new Error("perLayer requires a plan with tensors.");
  }
  // (t: the table, as a plan says where a tensor is)
  const T = plan.tensors;
  const t = T.per_layer_table;
  if (!t) return null;
  if (typeof rows !== "function") {
    throw new Error("perLayer rows reader must be a function.");
  }

  const dim = requirePositiveInt(plan.dim, "plan.dim");
  const layers = requirePositiveInt(plan.n_layers, "plan.n_layers");
  if (typeof eps !== "number" || !Number.isFinite(eps) || eps < 0) {
    throw new Error(`eps must be a non-negative finite number, got ${String(eps)}.`);
  }

  // the width of a layer's input (P): the norm of the projection is that wide, one for every layer's
  if (!T.per_layer_norm) throw new Error("missing per_layer_norm");
  const width = requirePositiveInt(T.per_layer_norm.shape[0], "per_layer_norm.shape[0]");
  const values = checkedProduct(layers, width, "per-layer values");
  const W = checkedProduct(width, 4, "per-layer width bytes");
  const D = checkedProduct(dim, 4, "per-layer dim bytes");
  const I = checkedProduct(values, 4, "per-layer token bytes");

  const vocab = requirePositiveInt(t.shape[0], "per_layer_table.shape[0]");
  const tableValues = requirePositiveInt(t.shape[1], "per_layer_table.shape[1]");
  if (tableValues !== values) {
    throw new Error(`per_layer_table row width (${tableValues}) does not match layers * width (${values}).`);
  }
  const tableOffset = requireNonNegativeInt(t.offset, "per_layer_table.offset");

  if (plan.activation !== "gelu" && plan.activation !== "silu") {
    throw new Error(`This engine has no gate whose activation is ${JSON.stringify(plan.activation)}.`);
  }
  const packing = packingOf(t.kind);
  const value = packing?.value;
  // (T543: and whose scales are float32: a row's scales are read as F below, so a packing of float16 scales (ternary,
  // which ternary_x refuses of this table today) or of none is refused here rather than read as other numbers)
  if (packing && (!value || packing.scale !== 4)) {
    throw new Error(`This engine reads no row of a table stored as ${JSON.stringify(t.kind)}.`);
  }
  if (!packing && t.kind !== "f32" && t.kind !== "f16") {
    throw new Error(`This engine reads no row of a table stored as ${JSON.stringify(t.kind)}.`);
  }
  const group = packing ? requirePositiveInt(t.group, "per_layer_table.group") : t.group;
  const tableScales = packing ? requireNonNegativeInt(t.scales, "per_layer_table.scales") : 0;
  if (packing && values % group !== 0) {
    throw new Error(`per_layer_table row width (${values}) must be divisible by group (${group}).`);
  }

  const norm = requireAlignedOffset(floats("per_layer_norm"), "per_layer_norm offset");
  const post = requireAlignedOffset(floats("ple_post"), "ple_post offset");
  const projection = matrix("per_layer_projection");
  const gates = matrix("ple_gate");
  const projections = matrix("ple_proj");
  if (projection === null) throw new Error("perLayer requires the 'per_layer_projection' matrix.");
  if (gates === null) throw new Error("perLayer requires the 'ple_gate' matrix.");
  if (projections === null) throw new Error("perLayer requires the 'ple_proj' matrix.");

  const gate = k[plan.activation === "gelu" ? "geglu" : "swiglu"];
  const x = requireAlignedOffset(at.x, "at.x");
  const hb = requireAlignedOffset(at.hb, "at.hb");
  const xb2 = requireAlignedOffset(at.xb2, "at.xb2");
  const frameStride = requireAlignedOffset(S, "frame stride S");

  // (what the inputs of BATCH tokens take, and what a token's row is read into: values, then scales where it has them)
  const [inputsBytes, readBytes, valuesBytes] = perLayerBytes(layers, width, t.kind, group);
  requireNonNegativeInt(inputsBytes, "per-layer inputsBytes");
  requireNonNegativeInt(readBytes, "per-layer readBytes");
  requireNonNegativeInt(valuesBytes, "per-layer valuesBytes");
  const maxBatch = Math.floor(inputsBytes / I);

  const inputs = requireAlignedOffset(room.alloc(inputsBytes), "per-layer inputs");
  requireMemoryRange(room.U.byteLength, inputs, inputsBytes, "per-layer inputs");
  const read = requireAlignedOffset(room.alloc(readBytes), "per-layer read buffer");
  requireMemoryRange(room.U.byteLength, read, readBytes, "per-layer read buffer");
  const alignedValues = align(valuesBytes);
  const scales = read + alignedValues;
  const scalesBytes = readBytes - alignedValues;
  if (scalesBytes < 0 || (value && scales % 4 !== 0)) {
    throw new Error(`Invalid per-layer read buffer layout (readBytes=${readBytes}, valuesBytes=${valuesBytes}).`);
  }
  if (inputsBytes > 0) room.F.fill(0, inputs / 4, (inputs + inputsBytes) / 4);
  if (readBytes > 0) room.U.fill(0, read, read + readBytes);

  // a token's row of the table, added to what is at to (float32, as NumPy: each weight times its scale, then the sum)
  const addRow = (id: number, to: number) => {
    const tokenId = requireNonNegativeInt(id, "token id");
    if (tokenId >= vocab) {
      throw new Error(`Token id ${tokenId} out of bounds for per_layer_table vocab (${vocab}).`);
    }
    const target = requireAlignedOffset(to, "per-layer row target");
    requireMemoryRange(room.U.byteLength, target, I, "per-layer row target");
    requireMemoryRange(room.U.byteLength, read, readBytes, "per-layer read buffer");
    const valueOffset = checkedAdd(
      tableOffset,
      checkedProduct(tokenId, valuesBytes, "per-layer value offset"),
      "per-layer value offset",
    );
    try {
      rows(valueOffset, valuesBytes, read);
      if (value) {
        const scaleOffset = checkedAdd(
          tableScales,
          checkedProduct(tokenId, scalesBytes, "per-layer scale offset"),
          "per-layer scale offset",
        );
        rows(scaleOffset, scalesBytes, scales);
        const { U, F } = room;
        for (let i = 0; i < values; i++) {
          F[target / 4 + i] += Math.fround(value(U, read, i) * F[scales / 4 + ((i / group) | 0)]);
        }
      } else if (t.kind === "f16") {
        const { H, F } = room;
        for (let i = 0; i < values; i++) F[target / 4 + i] += halfToFloat(H[read / 2 + i]);
      } else {
        const { F } = room;
        for (let i = 0; i < values; i++) F[target / 4 + i] += F[read / 4 + i];
      }
    } finally {
      if (readBytes > 0 && read + readBytes <= room.U.byteLength) {
        room.U.fill(0, read, read + readBytes);
      }
    }
  };

  return {
    width,
    rowsOf(ids, count, to) {
      const tokens = requireNonNegativeInt(count, "token count");
      if (!Array.isArray(ids) || ids.length < tokens) {
        throw new Error(`ids length (${Array.isArray(ids) ? ids.length : "invalid"}) is smaller than count (${tokens}).`);
      }
      const target = requireAlignedOffset(to, "rowsOf target");
      const totalBytes = checkedProduct(tokens, I, "rowsOf output bytes");
      requireMemoryRange(room.U.byteLength, target, totalBytes, "rowsOf target");
      if (tokens === 0) return;
      room.F.fill(0, target / 4, (target + totalBytes) / 4);
      try {
        for (let tok = 0; tok < tokens; tok++) addRow(ids[tok], target + tok * I);
      } catch (err) {
        if (target + totalBytes <= room.U.byteLength) {
          room.F.fill(0, target / 4, (target + totalBytes) / 4);
        }
        throw err;
      }
    },
    inputs(ids, count) {
      const tokens = requireNonNegativeInt(count, "token count");
      if (tokens > maxBatch) {
        throw new Error(`Token count ${tokens} exceeds per-layer inputs batch capacity (${maxBatch}).`);
      }
      if (!Array.isArray(ids) || ids.length < tokens) {
        throw new Error(`ids length (${Array.isArray(ids) ? ids.length : "invalid"}) is smaller than count (${tokens}).`);
      }
      if (tokens === 0) return;
      const totalBytes = checkedProduct(tokens, I, "per-layer inputs bytes");
      requireMemoryRange(room.U.byteLength, inputs, totalBytes, "per-layer inputs");
      try {
        // the projection of the embedded token, normalized every width values (one norm, every layer's)
        matmuls(x, tokens, [[projection, inputs, I, 0]]);
        for (let tok = 0; tok < tokens; tok++) {
          const own = inputs + tok * I;
          for (let l = 0; l < layers; l++) k.rms_norm(own + l * W, own + l * W, norm, width, eps);
          addRow(ids[tok], own);
        }
      } catch (err) {
        if (inputs + totalBytes <= room.U.byteLength) {
          room.F.fill(0, inputs / 4, (inputs + totalBytes) / 4);
        }
        throw err;
      }
    },
    layer(l, count) {
      const layerIndex = requireNonNegativeInt(l, "layer index");
      if (layerIndex >= layers) {
        throw new Error(`Layer index ${layerIndex} out of bounds for ${layers} layers.`);
      }
      const tokens = requireNonNegativeInt(count, "token count");
      if (tokens > maxBatch) {
        throw new Error(`Token count ${tokens} exceeds per-layer inputs batch capacity (${maxBatch}).`);
      }
      if (tokens === 0) return;
      // gelu(gate · x) times the layer's input, projected back to dim, normalized, and added to the stream
      matmuls(x, tokens, [[gates, hb, frameStride, layerIndex]]);
      for (let tok = 0; tok < tokens; tok++) {
        const stepOffset = checkedProduct(tok, frameStride, "token frame offset");
        gate(hb + stepOffset, hb + stepOffset, inputs + tok * I + layerIndex * W, width);
      }
      matmuls(hb, tokens, [[projections, xb2, frameStride, layerIndex]]);
      for (let tok = 0; tok < tokens; tok++) {
        const stepOffset = checkedProduct(tok, frameStride, "token frame offset");
        k.rms_norm(xb2 + stepOffset, xb2 + stepOffset, post + layerIndex * D, dim, eps);
        k.add(x + stepOffset, xb2 + stepOffset, dim);
      }
    },
  };
}

/** T329.2.2: the stretch of the checkpoint the table of every layer's inputs takes ([start, end): its values, then its
 * scales where it has them, as llm's Tensor places them), of the tensors llm.external_tensors()
 * places; null where the model has no such table */
export function tableHole(tensors: Tensors): [number, number] | null {
  if (!tensors) return null;
  const t = tensors.per_layer_table;
  if (!t) return null;
  const vocab = requirePositiveInt(t.shape[0], "per_layer_table.shape[0]");
  const values = requirePositiveInt(t.shape[1], "per_layer_table.shape[1]");
  const start = requireNonNegativeInt(t.offset, "per_layer_table.offset");
  const packing = packingOf(t.kind);
  if (packing) {
    if (!packing.value || packing.scale !== 4) {
      throw new Error(`This engine reads no row of a table stored as ${JSON.stringify(t.kind)}.`);
    }
    const group = requirePositiveInt(t.group, "per_layer_table.group");
    if (values % group !== 0) {
      throw new Error(`per_layer_table row width (${values}) must be divisible by group (${group}).`);
    }
    const scalesStart = requireNonNegativeInt(t.scales, "per_layer_table.scales");
    const [, readBytes, valuesBytes] = perLayerBytes(1, values, t.kind, group);
    const scalesBytes = readBytes - align(valuesBytes);
    const end = checkedAdd(
      scalesStart,
      checkedProduct(vocab, scalesBytes, "per_layer_table scales bytes"),
      "per_layer_table end",
    );
    if (end < start) {
      throw new Error(`per_layer_table end (${end}) precedes start (${start}).`);
    }
    return [start, end];
  }
  if (t.kind !== "f32" && t.kind !== "f16") {
    throw new Error(`This engine reads no row of a table stored as ${JSON.stringify(t.kind)}.`);
  }
  const [, , valuesBytes] = perLayerBytes(1, values, t.kind, t.group);
  const end = checkedAdd(start, checkedProduct(vocab, valuesBytes, "per_layer_table value bytes"), "per_layer_table end");
  return [start, end];
}
