// forward/kinds.ts (T375.3): the kinds of layers an engine has a step for, as one table, and what a kind is to the
// engine. A module of src/runtime/forward.ts.
//
// createForward() (engine.ts) compares no kind's name: for every kind the plan's layers have (contracts/plan.ts's
// Layer.kind, which Python's table of the architectures says: engine/layout.py) it looks the kind up here once, as the
// engine is made, has it make the layers of that kind, and keeps every layer's step in an array that a token's path
// calls. Python's side of the same table is engine/model.py's STATEFUL_LAYERS.
//
// A new kind of layer is a file of its own beside attention.ts, linear.ts and convolution.ts, and a line of
// LAYER_KINDS (AGENTS.md, 物を足す手順, "層の種類（状態を持つ層）を足す", has the steps).
import { attention } from "./attention.ts";
import { linear } from "./linear.ts";
import { convolution } from "./convolution.ts";
import { mamba2 } from "./mamba2.ts";
import { lightningAttn } from "./lightning-attn.ts";
import { crossAttention } from "./cross-attention.ts";
import type { LayerKind } from "../contracts/plan.ts";
import type { KindNumbers } from "../contracts/gpu/protocol.ts";
import type {
  AloneLayers,
  Core,
  ExtraLayerKind,
  Held,
  Kind,
  Kinds,
  Layers,
  OnGpu,
  Product,
  Room,
  Staging,
  Step,
} from "./engine-types.ts";

export type {
  AloneLayers,
  Core,
  ExtraLayerKind,
  Held,
  Kind,
  Kinds,
  Layers,
  OnGpu,
  Product,
  Room,
  Staging,
  Step,
};

// (the order is the order the kinds of a model are made in, and so of what they take of the memory)
export const LAYER_KINDS: Record<LayerKind | ExtraLayerKind, Kind> = {
  attention,
  linear,
  convolution,
  mamba2,
  lightning_attn: lightningAttn,
  cross_attention: crossAttention,
};

// T641.3: the GPU's plan's numbers of every kind of the table that has some (gpu.plan()), each null where a model has
// no layer of that kind (gpuside.ts starts from these, and the kinds the model has write theirs over them)
export const NO_KIND_NUMBERS: KindNumbers = { convolution: null, linear: null };
