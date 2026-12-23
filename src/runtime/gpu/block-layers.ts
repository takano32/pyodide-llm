// src/runtime/gpu/block-layers.ts (T1056): per-layer bind-group construction and
// block input/state staging helpers (split from gpu/block.ts).

import { bind, copyIn, normShape, uniform, widestHead } from "./device.ts";
import { productGroups } from "./forms.ts";
import { attendingOf } from "./kinds.ts";
import { isCpuFfnLayer } from "./hybrid-ffn.ts";
import type { Model } from "./device.ts";
import type { Added, BlockStep, Product } from "./kinds.ts";
import type { MoeGpuState } from "./moe.ts";
import type { TensorName } from "../contracts/plan.ts";
import type { Vectors } from "../contracts/gpu/protocol.ts";

// T334.1: the stream quantized for the gate, the gate, gelu(gate) times the layer's input (GEGLU of the layer's slice of
// the inputs), the gate quantized, the projection back into xb, and its norm added to the stream (RMSNORM_ADD)
export type PerLayerStep = {
  gate: Product;
  activation: GPUBindGroup;
  projection: Product;
  post: GPUBindGroup;
};

// a layer's bind groups: its kind's step (T568.2: gpu/kinds.ts's table; T545: an LFM2's convolution layers, T271.2 a
// Qwen3.5's linear-attention layers, besides the attending ones), and what every layer has around it: the norm before,
// T261.4 a Gemma 3's norms behind the step and the FFN, each added to the stream (null: none), the FFN (a bias only where
// the model has it; up where the FFN has a gate)
export type Layer = {
  step: BlockStep;
  attentionNorm: GPUBindGroup;
  attentionPost: GPUBindGroup | null;
  ffnNorm: GPUBindGroup;
  cpuFfn: boolean;
  gate: Product | null;
  gateBias: Added | undefined;
  up: Product | null;
  down: Product | null;
  downBias: Added | undefined;
  ffnPost: GPUBindGroup | null;
  // T334.1: what the layer makes of its input of a table of its own (a Gemma 4's: null where the model has none), and the
  // number it ends by multiplying the stream by (null: none)
  perLayer: PerLayerStep | null;
  moe?: MoeGpuState;
  scale: GPUBindGroup | null;
};

// every layer's bind groups but those of the cache, with the form chosen. T153: a bias (Qwen2's) added to q, k and
// v, or (Qwen3's) the norm of every head of q and of k, where the model has them. T154: LayerNorm with its bias, and a
// bias after o, w1 and w2 (GPT-2's, GPT-NeoX's)
export function buildLayerBindings(m: Model): { layers: Layer[]; perLayerProject: Product | null } {
  const { plan } = m, form = m.forms.form, V = m.weights.vectors, b = m.block;
  if (!form || !V) throw new Error("GPU block form or vectors are not initialized");
  const layers: Layer[] = [];
  // (T334.1: a Gemma 4's projection of a block's embedded rows into the inputs of every layer, the model's matrix)
  const perLayerProject = b.perLayer ? productGroups(m, form, "per_layer_projection", 0, b.x, b.perLayer.projected) : null;
  // (T334.1: those a block runs: the layers after the last that keeps keys and values of its own or a state, a Gemma 4's
  // that read another's, have none of their matrices here, or not in the stacks this binds)
  for (let l = 0; l < plan.blockLayers; l++) {
    // T545: a matrix or a vector of the layers of a kind (an LFM2's attending or convolution layers': of) is read at the
    // layer's place among them, every layer's at the layer
    const place = plan.places?.[l] ?? l;
    const index = (of: string | undefined) => (of ? place : l);
    // (a piece each, T155)
    // (T334.1: or at its place in the matrix's stack, where the caller says it)
    const product = (name: TensorName, from: GPUBuffer, to: GPUBuffer, add = false, at = plan.matrices[name]?.at?.[l] ?? index(plan.matrices[name]?.of)) =>
      productGroups(m, form, name, at, from, to, add);
    const normBound = normShape(m, plan.dim, l * plan.dim, plan.eps);
    const added = (to: GPUBuffer, name: keyof Vectors) => {
      const vec = V[name], spec = plan.vectors[name];
      return vec && spec ? { group: bind(m, b.add, [to, vec, uniform(m, new Uint32Array([spec.size, index(spec.of) * spec.size, 0, 0])), b.step]), x: Math.ceil(spec.size / 64) } : undefined;
    };
    // T154: LayerNorm reads its bias from the same place in its own buffer
    const normed = (weight: "attention" | "ffn", bias: "attentionBias" | "ffnBias", out: GPUBuffer) => {
      const bVec = V[bias];
      return bind(m, b.norm, plan.layerNorm && bVec ? [b.x, V[weight], bVec, out, normBound, b.step] : [b.x, V[weight], out, normBound, b.step]);
    };
    // T261.4: the norm of what joins the stream (from), added to it (a Gemma 3's: the output of the step's matrix out,
    // and of w2, written apart into gate and xb, which nothing reads by then)
    const post = (name: keyof Vectors, from: GPUBuffer) => (V[name] && b.normAdd ? bind(m, b.normAdd, [from, V[name], b.x, normBound, b.step]) : null);
    // (the step's matrix out: added to the stream, or written into gate for the norm behind it)
    const out = (name: TensorName, from: GPUBuffer, at?: number) => (V.attentionPost ? product(name, from, b.gate, false, at) : product(name, from, b.x, true, at));
    const kind = b.kinds[plan.kinds[l]];
    if (!kind) throw new Error(`missing block kind ${plan.kinds[l]}`);
    const perLayerPlan = plan.perLayer, plePost = b.perLayer ? post("plePost", b.xb) : null;
    layers.push({
      // T568.2: the layer's kind's step (gpu/kinds.ts)
      step: kind.layer({ l, place, product, out, added }),
      attentionNorm: normed("attention", "attentionBias", b.xb), attentionPost: post("attentionPost", b.gate),
      ffnNorm: normed("ffn", "ffnBias", b.ffnInput),
      cpuFfn: isCpuFfnLayer(plan.matrices, l, plan.shapes[l]?.double ?? false),
      gate: isCpuFfnLayer(plan.matrices, l, plan.shapes[l]?.double ?? false) ? null : product("w1", b.ffnInput, b.gate),
      gateBias: added(b.gate, "b1"),
      up: !isCpuFfnLayer(plan.matrices, l, plan.shapes[l]?.double ?? false) && m.weights.matrices.w3 && b.up ? product("w3", b.ffnInput, b.up) : null,
      down: isCpuFfnLayer(plan.matrices, l, plan.shapes[l]?.double ?? false) ? null : (V.ffnPost ? product("w2", b.gate, b.xb) : product("w2", b.gate, b.x, true)),
      downBias: added(b.x, "b2"), ffnPost: post("ffnPost", b.xb),
      // T334.1: a Gemma 4's input of the layer: gelu(gate · the stream) times its slice of the inputs, projected back into
      // xb and its norm added to the stream; and its number of the layer
      perLayer: b.perLayer && perLayerPlan && plePost ? {
        gate: product("ple_gate", b.x, b.perLayer.gate),
        activation: bind(m, b.activation, [b.perLayer.gate, { buffer: b.perLayer.inputs, offset: l * b.perLayer.stride * perLayerPlan.width * 4, size: plan.batch * perLayerPlan.width * 4 },
          uniform(m, new Uint32Array([perLayerPlan.width, 0, 0, 0])), b.step]),
        projection: product("ple_proj", b.perLayer.gate, b.xb), post: plePost,
      } : null,
      scale: b.scale && V.layerScale ? bind(m, b.scale, [b.x, V.layerScale, uniform(m, new Uint32Array([plan.dim, l, 0, 0])), b.step]) : null,
    });
  }
  return { layers, perLayerProject };
}

// T545, T271.2: the state of the layers that keep one, as a request goes on from it: none at position 0 (the CPU clears
// its own there), its own where the request says so (fresh: the CPU's is the GPU's then), else the CPU's, which it put
// after the keys and values of plan.staging and holds while it waits (the kinds' order: forward/engine.ts's
// stateToStaging)
export function stateIn(m: Model, encoder: GPUCommandEncoder, pos: number, fresh: boolean) {
  const { plan } = m, { states } = m.block;
  let at = plan.staging + 2 * attendingOf(plan).length * plan.batch * plan.kvHeads * widestHead(plan) * 2;
  for (const { buffer: target, bytes } of states) {
    if (pos === 0) encoder.clearBuffer(target);
    else if (!fresh) copyIn(m, target, at, bytes);
    at += bytes;
  }
}

// Stage a block's CPU-side token embeddings / IDs, RoPE cos/sin angles, and optional per-layer table rows.
export function stageBlockInputs(
  m: Model,
  count: number,
  pos: number,
  timing: boolean,
  tokens?: number[],
): { head: number; headLocal: number; tableRows: Float32Array<ArrayBuffer> | null } {
  const { device, plan } = m;
  const { rows, turns, turnsLocal, ids, angleHeads, perLayer } = m.block;
  const [head, headLocal] = angleHeads, half = head / 2, halfLocal = headLocal / 2;
  // the rows forward.ts embedded (dense), and the angles of their positions (the tables forward.ts has); views of just
  // those floats (T155: not a view of the whole of a 64-bit memory of some GB for every block)
  const floats = (address: number, n: number) => new Float32Array(m.memory.buffer, address, n);
  // (T210: on the GPU alone, the tokens themselves, embedded here; token 0 where it is timed)
  if (plan.direct && ids) device.queue.writeBuffer(ids, 0, Uint32Array.from({ length: count }, (_, t) => (timing ? 0 : (tokens?.[t] ?? 0))));
  else if (timing) rows.fill(0);
  else rows.set(floats(plan.rows, count * plan.dim));
  // (T154: GPT-2 turns nothing and has no tables)
  if (timing || !plan.turned) {
    turns.fill(0);
    turnsLocal?.fill(0);
  } else {
    for (let t = 0; t < count; t++) {
      turns.set(floats(plan.cos + (pos + t) * half * 4, half), t * head);
      turns.set(floats(plan.sin + (pos + t) * half * 4, half), t * head + half);
      // (T261.4: the local layers' tables, laid out as the others)
      turnsLocal?.set(floats(plan.localCos + (pos + t) * halfLocal * 4, halfLocal), t * headLocal);
      turnsLocal?.set(floats(plan.localSin + (pos + t) * halfLocal * 4, halfLocal), t * headLocal + halfLocal);
    }
  }
  // (T334.1: a Gemma 4's rows of the table of every layer's inputs, as the CPU read them for the block's tokens; zeros
  // where it is timed)
  const perLayerPlan = plan.perLayer;
  const tableRows = perLayer && perLayerPlan
    ? (timing ? new Float32Array(count * plan.layers * perLayerPlan.width) : floats(perLayerPlan.inputs, count * plan.layers * perLayerPlan.width))
    : null;
  return { head, headLocal, tableRows };
}
