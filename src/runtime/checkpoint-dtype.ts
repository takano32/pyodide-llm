// src/runtime/checkpoint-dtype.ts (T872.1.1): Zero-dependency pure-TS implementation of
// checkpoint_dtype() (mirrors src/python/engine/checkpoint.py, layout.py, layouts.py, dtypes.py).
import type { Dtype, Form } from "./contracts/form.ts";
import type { Part, Stored, Tensor, Tensors } from "./contracts/plan.ts";
import type { Options } from "./contracts/python.ts";

type Role = "matrix" | "embedding" | "classifier" | "positions" | "vector" | "table" | "codes" | "rows";
type Per = "every" | "attending" | "stateful" | "narrow" | "wide" | "single" | "double" | "narrow kept" | "wide kept";

type KindSpec = {
  itemsize: number;
  bits: number;
  group?: (length: number) => number;
  block: number;
  scale: number;
};

type Row = {
  name: string;
  role: Role;
  shape: number[];
  per?: Per;
  kind?: string | string[];
};

const CKPT_CODEBOOKS_BYTES = 33808;
const CKPT_BLOCK_LEN = 256;

function group32(length: number): number {
  let size = 32;
  while (length % size !== 0) size = Math.floor(size / 2);
  return size;
}

const CKPT_DTYPE_NAMES: readonly Dtype[] = ["float32", "float16", "int8", "int6", "ternary", "binary"];
const CKPT_QUANTIZED = new Set<string>(["int8", "int6", "ternary", "binary"]);
const CKPT_PACKED: readonly Dtype[] = ["int6", "ternary", "binary"];

const CKPT_DTYPES: Record<string, KindSpec> = {
  float32: { itemsize: 4, bits: 0, block: 0, scale: 4 },
  float16: { itemsize: 2, bits: 0, block: 0, scale: 4 },
  int8: { itemsize: 0, bits: 8, group: group32, block: 0, scale: 4 },
  int6: { itemsize: 0, bits: 6, group: () => 32, block: 0, scale: 4 },
  ternary: { itemsize: 0, bits: 2, group: () => 128, block: 0, scale: 2 },
  binary: { itemsize: 0, bits: 1, group: () => 128, block: 0, scale: 2 },
};

const CKPT_BLOCK_SIZES: Record<string, number> = {
  Q2_K: 84, Q3_K: 110, Q4_K: 144, Q5_K: 176, Q6_K: 210,
  IQ2_XXS: 66, IQ2_XS: 74, IQ3_XXS: 98, IQ1_S: 50, IQ3_S: 110, IQ2_S: 82, IQ4_XS: 136, IQ1_M: 56,
};

const CKPT_KINDS: Record<string, KindSpec> = { ...CKPT_DTYPES, uint8: { itemsize: 1, bits: 0, block: 0, scale: 4 } };
for (const [name, size] of Object.entries(CKPT_BLOCK_SIZES)) {
  CKPT_KINDS[name] = { itemsize: 0, bits: 0, group: () => CKPT_BLOCK_LEN, block: size, scale: 0 };
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function toInt(value: unknown): number {
  const n = Number(value);
  if (!Number.isFinite(n)) throw new Error(`Expected integer, got ${String(value)}.`);
  return Math.trunc(n);
}

function prod(shape: readonly number[]): number {
  let out = 1;
  for (const n of shape) out *= n;
  return out;
}

type LinearForm = { every: number; key_heads: number; value_heads: number; key_dim: number; value_dim: number; conv: number };
type ConvolutionForm = { layers: string; taps: number };
type MoeForm = { experts: number; top_k: number; shared: number; expert_dim: number; shared_dim: number; norm_topk: boolean };
type WideForm = { layers: number[]; head_dim: number; kv_heads?: number; k_eq_v?: boolean };
type SharedForm = { layers: number[]; from: number[] };

function linearForm(raw: unknown, nLayers: number): LinearForm | null {
  if (raw == null) return null;
  if (!isObject(raw)) throw new Error("These are not the numbers of linear-attention layers.");
  const every = toInt(raw.every), key_heads = toInt(raw.key_heads), value_heads = toInt(raw.value_heads);
  const key_dim = toInt(raw.key_dim), value_dim = toInt(raw.value_dim), conv = toInt(raw.conv);
  if (Math.min(every, key_heads, value_heads, key_dim, value_dim, conv) < 1 || every < 2 || value_heads % key_heads !== 0) {
    throw new Error("These are not the numbers of linear-attention layers.");
  }
  if (nLayers < every) {
    throw new Error(`A model of ${nLayers} layers has no full-attention layer where every ${every}th is one.`);
  }
  return { every, key_heads, value_heads, key_dim, value_dim, conv };
}

function convolutionForm(raw: unknown, nLayers: number): ConvolutionForm | null {
  if (raw == null) return null;
  if (!isObject(raw)) throw new Error("These are not the convolution layers of a model.");
  const layers = String(raw.layers), taps = toInt(raw.taps);
  if (!layers || /[^ac]/.test(layers) || taps < 2 || layers.length !== nLayers) {
    throw new Error(`These are not the convolution layers of a model: '${layers}' with ${taps} taps.`);
  }
  return { layers, taps };
}

function moeForm(raw: unknown): MoeForm | null {
  if (raw == null) return null;
  if (!isObject(raw)) throw new Error("Invalid MoE form parameters.");
  const experts = toInt(raw.experts), top_k = toInt(raw.top_k);
  const shared = raw.shared == null ? 0 : toInt(raw.shared);
  const expert_dim = toInt(raw.expert_dim);
  const shared_dim = raw.shared_dim == null ? 0 : toInt(raw.shared_dim);
  const norm_topk = raw.norm_topk == null ? true : Boolean(raw.norm_topk);
  if (experts < 2 || top_k < 1 || top_k > experts || shared < 0 || expert_dim < 1 || shared_dim < 0) {
    throw new Error("Invalid MoE form parameters.");
  }
  if ((shared > 0) !== (shared_dim > 0)) {
    throw new Error(`MoE shared (${shared}) and shared_dim (${shared_dim}) must both be zero or both positive.`);
  }
  if (raw.router != null && raw.router !== "softmax" && raw.router !== "sigmoid") {
    throw new Error(`Invalid MoE router: '${String(raw.router)}'.`);
  }
  if (raw.routed_scaling_factor != null && !(Number(raw.routed_scaling_factor) > 0)) {
    throw new Error(`Invalid MoE routed_scaling_factor: ${String(raw.routed_scaling_factor)}.`);
  }
  return { experts, top_k, shared, expert_dim, shared_dim, norm_topk };
}

function rowKind(row: string, kind: unknown): string {
  const name = String(kind);
  if (name in CKPT_BLOCK_SIZES || name in CKPT_DTYPES) return name;
  throw new Error(`The form gives ${row} the kind ${name}: a row of a kind of its own is one of llama.cpp's blocks, int8, int6, ternary, binary, float16 or float32.`);
}

function kindsForm(raw: unknown): Record<string, string | string[]> | null {
  if (raw == null || !isObject(raw)) return null;
  const entries = Object.entries(raw);
  if (entries.length === 0) return null;
  const out: Record<string, string | string[]> = {};
  for (const [name, kind] of entries) {
    out[name] = typeof kind === "string" ? rowKind(name, kind) : Array.isArray(kind) ? kind.map((one) => rowKind(name, one)) : rowKind(name, kind);
  }
  return out;
}

function layerList(raw: unknown, nLayers: number): number[] {
  if (!Array.isArray(raw) || raw.length === 0) return [];
  const unique = [...new Set(raw.map((v) => toInt(v)))].sort((a, b) => a - b);
  if (unique[0] < 0 || unique[unique.length - 1] >= nLayers) {
    const bad = unique[0] < 0 ? unique[0] : unique[unique.length - 1];
    throw new Error(`A model of ${nLayers} layers has no layer ${bad}.`);
  }
  return unique;
}

function wideForm(raw: unknown, nLayers: number): WideForm | null {
  if (!isObject(raw) || Object.keys(raw).length === 0) return null;
  const layers = layerList(raw.layers, nLayers);
  const head_dim = toInt(raw.head_dim);
  if (head_dim < 2 || head_dim % 2 !== 0) throw new Error(`A head of ${head_dim} values is no head that RoPE can turn.`);
  if (layers.length === 0) return null;
  const said: WideForm = { layers, head_dim };
  if (raw.kv_heads != null) {
    const kv_heads = toInt(raw.kv_heads);
    if (kv_heads < 1) throw new Error(`Wide layers must have at least one key-value head, not ${kv_heads}.`);
    said.kv_heads = kv_heads;
  }
  if (raw.k_eq_v) said.k_eq_v = true;
  return said;
}

function sharedForm(raw: unknown, nLayers: number): SharedForm | null {
  if (!isObject(raw) || Object.keys(raw).length === 0) return null;
  const rawLayers = Array.isArray(raw.layers) ? raw.layers : [];
  const rawFrom = Array.isArray(raw.from) ? raw.from : [];
  const map = new Map<number, number>();
  const len = Math.min(rawLayers.length, rawFrom.length);
  for (let i = 0; i < len; i++) map.set(toInt(rawLayers[i]), toInt(rawFrom[i]));
  if (map.size !== rawLayers.length || rawLayers.length !== rawFrom.length) {
    throw new Error("The layers that read another's keys and values are each said once, with the layer each reads.");
  }
  const pairs = [...map.entries()].sort((a, b) => a[0] - b[0]);
  const layers = layerList(pairs.map(([l]) => l), nLayers);
  const layerSet = new Set(layers);
  for (const [layer, source] of pairs) {
    if (!(0 <= source && source < layer) || layerSet.has(source)) {
      throw new Error("A layer reads the keys and values of a layer before it that has its own.");
    }
  }
  return layers.length > 0 ? { layers, from: pairs.map(([, src]) => src) } : null;
}

type LayoutMeta = {
  rows: (d: Dims) => Row[];
  stateful?: "linear" | "convolution";
  rope: boolean;
  wide?: boolean;
};

type Dims = {
  dim: number;
  hidden_dim: number;
  n_layers: number;
  n_heads: number;
  n_kv_heads: number;
  vocab_size: number;
  shared: boolean;
  seq_len: number;
  arch: string;
  layout: LayoutMeta;
  head_size: number;
  q_dim: number;
  kv_dim: number;
  bias: boolean;
  qk_norm: boolean;
  linear: LinearForm | null;
  convolution: ConvolutionForm | null;
  slots: Array<[boolean, number]>;
  kinds: Record<string, string | string[]> | null;
  wide: WideForm | null;
  double: number[] | null;
  wide_head: number;
  wide_kv_heads: number;
  moe: MoeForm | null;
  per_layer: number;
  sharing: SharedForm | null;
  layers: (per: Per) => number[];
  stack: (name: string, role: Role, per: Per, ...shape: number[]) => Row;
};

function embedding(d: Dims): Row[] {
  return [{ name: "token_embedding_table", role: "embedding", shape: [d.vocab_size, d.dim] }];
}

function attention(d: Dims, qDim = d.q_dim, kvDim = d.kv_dim): Row[] {
  return [
    d.stack("wq", "matrix", "attending", qDim, d.dim),
    d.stack("wk", "matrix", "attending", kvDim, d.dim),
    d.stack("wv", "matrix", "attending", kvDim, d.dim),
    d.stack("wo", "matrix", "attending", d.dim, qDim),
  ];
}

function headNorms(d: Dims): Row[] {
  return [d.stack("q_norm", "vector", "attending", d.head_size), d.stack("k_norm", "vector", "attending", d.head_size)];
}

function gatedFfn(d: Dims): Row[] {
  if (d.moe !== null) {
    const m = d.moe;
    const rows: Row[] = [
      d.stack("rms_ffn_weight", "vector", "every", d.dim),
      d.stack("moe_router", "vector", "every", m.experts, d.dim),
      d.stack("moe_w1", "matrix", "every", m.experts, m.expert_dim, d.dim),
      d.stack("moe_w2", "matrix", "every", m.experts, d.dim, m.expert_dim),
      d.stack("moe_w3", "matrix", "every", m.experts, m.expert_dim, d.dim),
    ];
    if (m.shared > 0) {
      rows.push(
        d.stack("moe_shared_w1", "matrix", "every", m.shared_dim, d.dim),
        d.stack("moe_shared_w2", "matrix", "every", d.dim, m.shared_dim),
        d.stack("moe_shared_w3", "matrix", "every", m.shared_dim, d.dim),
      );
    }
    return rows;
  }
  return [
    d.stack("rms_ffn_weight", "vector", "every", d.dim),
    d.stack("w1", "matrix", "every", d.hidden_dim, d.dim),
    d.stack("w2", "matrix", "every", d.dim, d.hidden_dim),
    d.stack("w3", "matrix", "every", d.hidden_dim, d.dim),
  ];
}

function ropeTables(d: Dims): Row[] {
  const half = Math.floor(d.head_size / 2);
  return [
    { name: "freq_cis_real", role: "table", shape: [d.seq_len, half] },
    { name: "freq_cis_imag", role: "table", shape: [d.seq_len, half] },
  ];
}

function classifier(d: Dims): Row[] {
  return d.shared ? [] : [{ name: "wcls", role: "classifier", shape: [d.vocab_size, d.dim] }];
}

function after(rows: Row[], name: string, ...more: Row[]): Row[] {
  const at = rows.findIndex((r) => r.name === name) + 1;
  return [...rows.slice(0, at), ...more, ...rows.slice(at)];
}

function llamaRows(d: Dims): Row[] {
  const rows: Row[] = [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim), ...attention(d), ...gatedFfn(d),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
  if (d.bias) {
    rows.push(
      d.stack("bq", "vector", "attending", d.q_dim),
      d.stack("bk", "vector", "attending", d.kv_dim),
      d.stack("bv", "vector", "attending", d.kv_dim),
    );
  }
  return d.qk_norm ? [...rows, ...headNorms(d)] : rows;
}

function qwen35Rows(d: Dims): Row[] {
  const lin = d.linear;
  if (!lin) throw new Error("qwen35 requires linear form.");
  const keys = lin.key_heads * lin.key_dim;
  const read = lin.value_heads * lin.value_dim;
  const mixed = 2 * keys + read;
  const values = lin.value_heads;
  return [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim),
    ...after(attention(d), "wq", d.stack("wg", "matrix", "attending", d.q_dim, d.dim)), ...headNorms(d),
    d.stack("wqkv", "matrix", "stateful", mixed, d.dim), d.stack("wz", "matrix", "stateful", read, d.dim),
    d.stack("wb", "vector", "stateful", values, d.dim), d.stack("wa", "vector", "stateful", values, d.dim),
    d.stack("conv", "vector", "stateful", lin.conv, mixed),
    d.stack("dt_bias", "vector", "stateful", values), d.stack("decay", "vector", "stateful", values),
    d.stack("delta_norm", "vector", "stateful", lin.value_dim), d.stack("wout", "matrix", "stateful", d.dim, read),
    ...gatedFfn(d), { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
}

function lfm2Rows(d: Dims): Row[] {
  const conv = d.convolution;
  if (!conv) throw new Error("lfm2 requires convolution form.");
  return [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim), ...attention(d), ...headNorms(d),
    d.stack("win", "matrix", "stateful", 3 * d.dim, d.dim), d.stack("conv", "vector", "stateful", conv.taps, d.dim),
    d.stack("wout", "matrix", "stateful", d.dim, d.dim),
    ...gatedFfn(d), { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
}

function lfm3Rows(d: Dims): Row[] {
  const conv = d.convolution;
  if (!conv) throw new Error("lfm3 requires convolution form.");
  return [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim), ...attention(d),
    d.stack("head_gate", "matrix", "attending", d.n_heads, d.dim), ...headNorms(d),
    d.stack("win", "matrix", "stateful", 3 * d.dim, d.dim), d.stack("conv", "vector", "stateful", conv.taps, d.dim),
    d.stack("wout", "matrix", "stateful", d.dim, d.dim),
    d.stack("rms_att_post_weight", "vector", "every", d.dim),
    ...gatedFfn(d), d.stack("rms_ffn_post_weight", "vector", "every", d.dim),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
}

function gemma3Rows(d: Dims): Row[] {
  return [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim), ...attention(d), ...headNorms(d),
    d.stack("rms_att_post_weight", "vector", "every", d.dim), ...gatedFfn(d),
    d.stack("rms_ffn_post_weight", "vector", "every", d.dim),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
}

function gemma2Rows(d: Dims): Row[] {
  return [
    ...embedding(d), d.stack("rms_att_weight", "vector", "every", d.dim), ...attention(d),
    d.stack("rms_att_post_weight", "vector", "every", d.dim), ...gatedFfn(d),
    d.stack("rms_ffn_post_weight", "vector", "every", d.dim),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] }, ...ropeTables(d), ...classifier(d),
  ];
}

function gemma4Rows(d: Dims): Row[] {
  const rows: Row[] = [...embedding(d)];
  const head = d.wide_head || d.head_size;
  if (d.per_layer) {
    const width = d.n_layers * d.per_layer;
    rows.push(
      { name: "per_layer_table", role: "rows", shape: [d.vocab_size, width] },
      { name: "per_layer_projection", role: "matrix", shape: [width, d.dim] },
      { name: "per_layer_norm", role: "vector", shape: [d.per_layer] },
    );
  }
  rows.push(d.stack("rms_att_weight", "vector", "every", d.dim));
  const attGroups: Array<[Per, Per, string, number, number]> = [
    ["narrow", "narrow kept", "", d.head_size, d.n_kv_heads],
    ["wide", "wide kept", "_wide", d.wide_head, d.wide_kv_heads],
  ];
  for (const [per, kept, suffix, size, kvHeads] of attGroups) {
    if (d.layers(per).length > 0) {
      const q = d.n_heads * size, kv = kvHeads * size;
      rows.push(
        d.stack(`wq${suffix}`, "matrix", per, q, d.dim),
        d.stack(`wk${suffix}`, "matrix", kept, kv, d.dim),
        d.stack(`wv${suffix}`, "matrix", kept, kv, d.dim),
        d.stack(`wo${suffix}`, "matrix", per, d.dim, q),
        d.stack(`q_norm${suffix}`, "vector", per, size),
        d.stack(`k_norm${suffix}`, "vector", kept, size),
      );
    }
  }
  rows.push(d.stack("rms_att_post_weight", "vector", "every", d.dim), d.stack("rms_ffn_weight", "vector", "every", d.dim));
  const ffnGroups: Array<[Per, string, number]> = [["single", "", d.hidden_dim], ["double", "_double", 2 * d.hidden_dim]];
  for (const [per, suffix, hidden] of ffnGroups) {
    if (d.layers(per).length > 0) {
      rows.push(
        d.stack(`w1${suffix}`, "matrix", per, hidden, d.dim),
        d.stack(`w2${suffix}`, "matrix", per, d.dim, hidden),
        d.stack(`w3${suffix}`, "matrix", per, hidden, d.dim),
      );
    }
  }
  rows.push(d.stack("rms_ffn_post_weight", "vector", "every", d.dim));
  if (d.per_layer) {
    rows.push(
      d.stack("ple_gate", "matrix", "every", d.per_layer, d.dim),
      d.stack("ple_proj", "matrix", "every", d.dim, d.per_layer),
      d.stack("ple_post", "vector", "every", d.dim),
    );
  }
  const half = Math.floor(head / 2);
  rows.push(
    d.stack("layer_scale", "vector", "every", 1),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] },
    { name: "freq_cis_real", role: "table", shape: [d.seq_len, half] },
    { name: "freq_cis_imag", role: "table", shape: [d.seq_len, half] },
    ...classifier(d),
  );
  return rows;
}

function sparkRows(d: Dims): Row[] {
  return after(llamaRows(d), "wo", d.stack("head_gate", "matrix", "attending", d.n_heads, d.dim));
}

function stablelmRows(d: Dims): Row[] {
  let rows = after(llamaRows(d), "rms_att_weight", d.stack("ln_att_bias", "vector", "every", d.dim));
  rows = after(rows, "rms_ffn_weight", d.stack("ln_ffn_bias", "vector", "every", d.dim));
  return after(rows, "rms_final_weight", { name: "ln_final_bias", role: "vector", shape: [d.dim] });
}

function bitnetRows(d: Dims): Row[] {
  const rows = after(llamaRows(d), "wo", d.stack("rms_att_sub_weight", "vector", "attending", d.q_dim));
  return after(rows, "w3", d.stack("rms_ffn_sub_weight", "vector", "every", d.hidden_dim));
}

function gpt2Rows(d: Dims): Row[] {
  const vec = (name: string, width = d.dim): Row => d.stack(name, "vector", "every", width);
  const [q, k, v, o] = attention(d, d.dim, d.dim);
  return [
    ...embedding(d), ...(d.layout.rope ? ropeTables(d) : [{ name: "positions", role: "positions", shape: [d.seq_len, d.dim] } satisfies Row]),
    vec("rms_att_weight"), vec("ln_att_bias"), q, k, v, vec("bq"), vec("bk"), vec("bv"),
    o, vec("bo"),
    vec("rms_ffn_weight"), vec("ln_ffn_bias"),
    d.stack("w1", "matrix", "every", d.hidden_dim, d.dim), vec("b1", d.hidden_dim),
    d.stack("w2", "matrix", "every", d.dim, d.hidden_dim), vec("b2"),
    { name: "rms_final_weight", role: "vector", shape: [d.dim] },
    { name: "ln_final_bias", role: "vector", shape: [d.dim] },
    ...classifier(d),
  ];
}

const CKPT_LAYOUTS: Record<string, LayoutMeta> = {
  llama: { rows: llamaRows, rope: true },
  gpt2: { rows: gpt2Rows, rope: false },
  neox: { rows: gpt2Rows, rope: true },
  qwen35: { rows: qwen35Rows, stateful: "linear", rope: true },
  lfm2: { rows: lfm2Rows, stateful: "convolution", rope: true },
  gemma3: { rows: gemma3Rows, rope: true },
  gemma4: { rows: gemma4Rows, rope: true, wide: true },
  spark: { rows: sparkRows, rope: true },
  plamo3: { rows: gemma3Rows, rope: true },
  gemma2: { rows: gemma2Rows, rope: true },
  bitnet: { rows: bitnetRows, rope: true },
  phi3: { rows: llamaRows, rope: true },
  stablelm: { rows: stablelmRows, rope: true },
  lfm3: { rows: lfm3Rows, stateful: "convolution", rope: true },
};

function layoutOf(arch: unknown): LayoutMeta {
  if (typeof arch === "string" && arch in CKPT_LAYOUTS) return CKPT_LAYOUTS[arch];
  throw new Error(`There is no architecture called '${String(arch)}': ${Object.keys(CKPT_LAYOUTS).join(", ")}.`);
}

function buildRows(header: readonly number[], options: Record<string, unknown>): Row[] {
  const arch = options.arch == null ? "llama" : String(options.arch);
  const layout = layoutOf(arch);
  const [dim, hidden_dim, n_layers, n_heads, n_kv_heads, rawVocab, seq_len] = header.map((v) => Math.trunc(v));
  const vocab_size = Math.abs(rawVocab), shared = rawVocab > 0;
  const head_size = (options.head_dim == null ? 0 : toInt(options.head_dim)) || Math.floor(dim / n_heads);
  const q_dim = n_heads * head_size, kv_dim = n_kv_heads * head_size;

  const saidStateful: string[] = [];
  if (options.linear != null) saidStateful.push("linear");
  if (options.convolution != null) saidStateful.push("convolution");
  const expectedStateful = layout.stateful ? [layout.stateful] : [];
  if (saidStateful.join(",") !== expectedStateful.join(",")) {
    throw new Error(`This is not a llama2.c checkpoint: The architecture '${arch}' and the layers of its form go together: it has ${layout.stateful ?? "none"} that keep a state, and the form says ${saidStateful.join(", ") || "none"}.`);
  }

  let linear: LinearForm | null = null;
  let convolution: ConvolutionForm | null = null;
  try {
    if (layout.stateful === "linear") linear = linearForm(options.linear, n_layers);
    if (layout.stateful === "convolution") convolution = convolutionForm(options.convolution, n_layers);
  } catch (error) {
    throw new Error(`This is not a llama2.c checkpoint: ${error instanceof Error ? error.message : String(error)}`);
  }

  const statefulFlags: boolean[] = Array.from({ length: n_layers }, (_, l) =>
    linear ? (l + 1) % linear.every !== 0 : convolution ? convolution.layers[l] === "c" : false,
  );
  const counts: [number, number] = [0, 0];
  const slots: Array<[boolean, number]> = statefulFlags.map((flag) => {
    const idx = flag ? 1 : 0;
    const slot: [boolean, number] = [flag, counts[idx]];
    counts[idx] += 1;
    return slot;
  });

  const kinds = kindsForm(options.kinds);
  const wide = wideForm(options.wide, n_layers);
  const doubleLayers = layerList(options.double, n_layers);
  const dbl = doubleLayers.length > 0 ? doubleLayers : null;
  if ((wide || dbl) && !layout.wide) {
    throw new Error(`The architecture '${arch}' has no layers of heads or of an FFN of another width.`);
  }
  const wide_head = wide ? wide.head_dim : 0;
  const wide_kv_heads = wide?.kv_heads ?? n_kv_heads;
  if (n_heads % wide_kv_heads !== 0) {
    throw new Error(`${wide_kv_heads} wide key-value heads do not divide ${n_heads} heads.`);
  }
  const moe = moeForm(options.moe);
  const per_layer = options.per_layer == null ? 0 : toInt(options.per_layer);
  if (per_layer < 0 || (per_layer > 0 && !layout.wide)) {
    throw new Error(`The architecture '${arch}' has no embedding of every layer of ${per_layer}.`);
  }
  const sharing = sharedForm(options.kv_shared, n_layers);

  const layers = (per: Per): number[] => {
    if (per === "narrow" || per === "wide") {
      const wideSet = new Set(wide ? wide.layers : []);
      return layers("attending").filter((l) => wideSet.has(l) === (per === "wide"));
    }
    if (per === "narrow kept" || per === "wide kept") {
      const sharedSet = new Set(sharing ? sharing.layers : []);
      return layers(per === "narrow kept" ? "narrow" : "wide").filter((l) => !sharedSet.has(l));
    }
    if (per === "single" || per === "double") {
      const dblSet = new Set(dbl ?? []);
      return Array.from({ length: n_layers }, (_, l) => l).filter((l) => dblSet.has(l) === (per === "double"));
    }
    return slots.reduce<number[]>((acc, [st], l) => {
      if (per === "every" || st === (per === "stateful")) acc.push(l);
      return acc;
    }, []);
  };

  if (sharing) {
    if (!layout.wide) throw new Error(`The architecture '${arch}' has no layers that read another's keys and values.`);
    const attending = new Set(layers("attending"));
    const wideSet = new Set(wide ? wide.layers : []);
    const headOf = (l: number) => (wide && wideSet.has(l) ? wide_head : head_size);
    const kvOf = (l: number) => (wide && wideSet.has(l) ? wide_kv_heads : n_kv_heads);
    for (let i = 0; i < sharing.layers.length; i++) {
      const l = sharing.layers[i], src = sharing.from[i];
      if (!attending.has(l) || !attending.has(src) || headOf(l) !== headOf(src) || kvOf(l) !== kvOf(src)) {
        throw new Error(`Layer ${l} cannot read the keys and values of layer ${src}.`);
      }
    }
  }

  const d: Dims = {
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, shared, seq_len,
    arch, layout, head_size, q_dim, kv_dim,
    bias: Boolean(options.bias), qk_norm: Boolean(options.qk_norm),
    linear, convolution, slots, kinds, wide, double: dbl, wide_head, wide_kv_heads, moe, per_layer, sharing,
    layers,
    stack: (name, role, per, ...shape) => ({ name, role, shape: [layers(per).length, ...shape], per }),
  };

  let rows = layout.rows(d);
  if (kinds !== null) {
    const rowNames = new Set(rows.map((r) => r.name));
    const unknown = Object.keys(kinds).filter((k) => !rowNames.has(k)).sort();
    if (unknown.length > 0) throw new Error(`This model has no tensor called '${unknown[0]}' to store in a kind of its own.`);
    rows = rows.map((r) => (r.name in kinds ? { ...r, kind: kinds[r.name] } : r));
    for (const r of rows) {
      if (Array.isArray(r.kind) && (r.per === undefined || r.kind.length !== r.shape[0])) {
        throw new Error(`The tensor '${r.name}' is given ${r.kind.length} kinds, one for a layer, and it is ${r.per === undefined ? "no stack of layers" : `a stack of ${r.shape[0]}`}.`);
      }
    }
    const hasBlocks = rows.some((r) => {
      const ks = Array.isArray(r.kind) ? r.kind : r.kind ? [r.kind] : [];
      return ks.some((k) => k in CKPT_BLOCK_SIZES);
    });
    if (hasBlocks) rows = [...rows, { name: "codebooks", role: "codes", shape: [CKPT_CODEBOOKS_BYTES], kind: "uint8" }];
  }
  return rows;
}

function ckptKindOf(row: Row, dtype: Dtype): string | string[] | null {
  if (row.kind !== undefined) return row.kind;
  if (!CKPT_QUANTIZED.has(dtype)) return dtype;
  return row.role === "vector" ? "float32" : row.role === "table" ? null : dtype;
}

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
