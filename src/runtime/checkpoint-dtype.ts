// src/runtime/checkpoint-dtype.ts (T872.1.1, T890.3.1): Zero-dependency pure-TS implementation of
// checkpoint_dtype() and tensor placement (mirrors src/python/engine/checkpoint.py, layout.py).
import {
  buildRows,
  CKPT_DTYPE_NAMES,
  CKPT_KINDS,
  CKPT_PACKED,
  ckptKindOf,
  prod,
  toInt,
  type Role,
  type Row,
} from "./checkpoint-layout.ts";
import type { Dtype, Form } from "./contracts/form.ts";
import type { Part, Stored, Tensor, Tensors } from "./contracts/plan.ts";
import type { Options } from "./contracts/python.ts";

function partMetrics(shape: number[], kindName: string): { size: number; suited: boolean } {
  const spec = CKPT_KINDS[kindName];
  const count = prod(shape);
  const length = shape[shape.length - 1];
  if (!spec.group) {
    return { size: count * spec.itemsize, suited: true };
  }
  const group = spec.group(length);
  const suits = length % group === 0;
  const groups = Math.floor(count / group);
  const aligned = Boolean(spec.block) || spec.scale % 4 === 0 || (groups * spec.scale) % 4 === 0;
  const values = groups * (spec.block || Math.floor((group * spec.bits) / 8));
  const scales = spec.scale * groups;
  return { size: values + scales, suited: suits && aligned };
}

function fileMetrics(rows: Row[], dtype: Dtype): { size: number; suited: boolean } {
  let size = 28;
  let allSuited = true;
  for (const row of rows) {
    const kind = ckptKindOf(row, dtype);
    if (kind === null) continue;
    if (Array.isArray(kind)) {
      const subShape = row.shape.slice(1);
      for (const one of kind) {
        const m = partMetrics(subShape, one);
        size += m.size;
        if (!m.suited) allSuited = false;
      }
    } else {
      const m = partMetrics(row.shape, kind);
      size += m.size;
      if (!m.suited) allSuited = false;
    }
  }
  return { size, suited: allSuited };
}

export function checkpointDtype(header: readonly number[], size: number, options?: Options | Record<string, unknown>): Dtype {
  const opts: Record<string, unknown> = options ? { ...options } : {};
  const [dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len] = header.map((v) => Math.trunc(v));
  const rawHeadDim = opts.head_dim == null ? 0 : toInt(opts.head_dim);
  const head_size = rawHeadDim || (n_heads && dim % n_heads === 0 ? Math.floor(dim / n_heads) : 0);
  const limit = 1 << 24;
  if (!(0 < dim && dim < limit && 0 < hidden_dim && hidden_dim < limit && 0 < n_layers && n_layers < 4096
    && 0 < n_kv_heads && n_kv_heads <= n_heads && n_heads <= dim
    && 0 < Math.abs(vocab_size) && Math.abs(vocab_size) < limit && 0 < seq_len && seq_len < limit
    && 0 < head_size && head_size < limit && n_heads % n_kv_heads === 0)) {
    throw new Error("This is not a llama2.c checkpoint: the header makes no sense.");
  }

  const rows = buildRows(header, opts);
  const sizes = new Map<number, Dtype>();
  for (const name of CKPT_DTYPE_NAMES) {
    if (CKPT_PACKED.includes(name)) continue;
    sizes.set(fileMetrics(rows, name).size, name);
  }
  for (const name of CKPT_PACKED) {
    const m = fileMetrics(rows, name);
    if (m.suited && !sizes.has(m.size)) sizes.set(m.size, name);
  }
  const found = sizes.get(size);
  if (!found) {
    throw new Error(
      `This is not a llama2.c checkpoint: its header asks for ${fileMetrics(rows, "float32").size} bytes as float32, ` +
      `${fileMetrics(rows, "float16").size} as float16 or ${fileMetrics(rows, "int8").size} as int8, and the file has ${size}.`,
    );
  }
  return found;
}

export type PlacedPart = {
  kind: string;
  offset: number;
  size: number;
  group: number;
  scales: number;
};

export type PlacedTensor = {
  name: string;
  role: Role;
  shape: number[];
  kind: string | string[] | null;
  offset: number;
  size: number;
  group: number;
  scales: number;
  layers: PlacedPart[];
};

/** T872.2.1: Compute exact checkpoint tensor offsets, sizes, groups, and scale offsets in pure TS
 * (mirrors src/python/engine/layout.py placed(tensor_rows(header, options), dtype)). */
export function placedCheckpoint(header: readonly number[], dtype: Dtype, options?: Options | Record<string, unknown>, startOffset = 28): PlacedTensor[] {
  const opts: Record<string, unknown> = options ? { ...options } : {};
  const rows = buildRows(header, opts);
  const out: PlacedTensor[] = [];
  let offset = startOffset;
  for (const row of rows) {
    const kind = ckptKindOf(row, dtype);
    if (kind === null) {
      out.push({ name: row.name, role: row.role, shape: row.shape, kind: null, offset, size: 0, group: 0, scales: 0, layers: [] });
      continue;
    }
    if (Array.isArray(kind)) {
      const subShape = row.shape.slice(1);
      const layers: PlacedPart[] = [];
      let subOffset = offset;
      for (const one of kind) {
        const spec = CKPT_KINDS[one];
        const count = prod(subShape);
        const length = subShape[subShape.length - 1];
        if (spec.group) {
          const group = spec.group(length);
          const groups = Math.floor(count / group);
          const values = groups * (spec.block || Math.floor((group * spec.bits) / 8));
          const scales = spec.scale * groups;
          layers.push({ kind: one, offset: subOffset, size: values + scales, group, scales: subOffset + values });
          subOffset += values + scales;
        } else {
          const sz = count * spec.itemsize;
          layers.push({ kind: one, offset: subOffset, size: sz, group: 0, scales: 0 });
          subOffset += sz;
        }
      }
      const totalSize = subOffset - offset;
      out.push({ name: row.name, role: row.role, shape: row.shape, kind, offset, size: totalSize, group: 0, scales: 0, layers });
      offset = subOffset;
      continue;
    }
    const spec = CKPT_KINDS[kind];
    const count = prod(row.shape);
    const length = row.shape[row.shape.length - 1];
    if (spec.group) {
      const group = spec.group(length);
      const groups = Math.floor(count / group);
      const values = groups * (spec.block || Math.floor((group * spec.bits) / 8));
      const scales = spec.scale * groups;
      out.push({ name: row.name, role: row.role, shape: row.shape, kind, offset, size: values + scales, group, scales: offset + values, layers: [] });
      offset += values + scales;
    } else {
      const sz = count * spec.itemsize;
      out.push({ name: row.name, role: row.role, shape: row.shape, kind, offset, size: sz, group: 0, scales: 0, layers: [] });
      offset += sz;
    }
  }
  return out;
}

/** T92: max outlier channels kept as float32 in classifier input (mirrors engine/checkpoint.py OUTLIER_CHANNELS). */
export const OUTLIER_CHANNELS = 8;

const SHORT_KIND: Record<string, Stored> = {
  float32: "f32", float16: "f16", int8: "int8", int6: "int6", ternary: "ternary", binary: "binary", uint8: "u8",
  Q2_K: "Q2_K", Q3_K: "Q3_K", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K",
  IQ2_XXS: "IQ2_XXS", IQ2_XS: "IQ2_XS", IQ3_XXS: "IQ3_XXS", IQ1_S: "IQ1_S", IQ3_S: "IQ3_S", IQ2_S: "IQ2_S", IQ4_XS: "IQ4_XS", IQ1_M: "IQ1_M",
};

/** T872.2.1: Pure-TS external_tensors() (mirrors src/python/engine/checkpoint.py external_tensors()). */
export function externalTensors(header: readonly number[], dtype: Dtype, form?: Partial<Form> | Record<string, unknown>): Tensors {
  const placed = placedCheckpoint(header, dtype, form);
  const out: Record<string, Tensor> = {};
  for (const p of placed) {
    if (p.kind === null || (p.role === "table" && dtype !== "float32")) continue;
    if (Array.isArray(p.kind)) {
      const layers: Part[] = p.layers.map((l) => ({ kind: SHORT_KIND[l.kind], offset: l.offset, group: l.group, scales: l.scales }));
      out[p.name] = { kind: "layers", offset: p.offset, shape: p.shape, group: 0, scales: 0, layers };
    } else {
      out[p.name] = { kind: SHORT_KIND[p.kind], offset: p.offset, shape: p.shape, group: p.group, scales: p.scales };
    }
  }
  if (!("wcls" in out) && "token_embedding_table" in out) {
    out.wcls = out.token_embedding_table;
  }
  const typed: Tensors = out;
  return typed;
}

/** T872.2.1: Pure-TS dtype_weights() (mirrors src/python/engine/checkpoint.py dtype_weights()). */
export function dtypeWeights(header: readonly number[], dtype: Dtype, form?: Partial<Form> | Record<string, unknown>): number {
  const shared = Math.trunc(header[5]) > 0;
  const placed = placedCheckpoint(header, dtype, form);
  let total = 0;
  for (const p of placed) {
    if (p.role !== "matrix" && p.role !== "classifier" && !(shared && p.role === "embedding")) continue;
    if (Array.isArray(p.kind)) {
      const subCount = prod(p.shape.slice(1));
      for (const l of p.layers) {
        if (l.kind === dtype) total += subCount;
      }
    } else if (p.kind === dtype) {
      total += prod(p.shape);
    }
  }
  return total;
}
