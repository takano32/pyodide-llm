// gpu/kinds.ts (T568.2): the kinds of layers the model's GPU worker has a step for, as one table, and what a kind is to
// the worker. (forward/kinds.ts's LAYER_KINDS is the CPU's table of the same kinds.)
// (a module of the model's GPU worker, gpu.ts, which a bundler links it into)
//
// block.ts, tokens.ts and tokenforms.ts compare no kind's name: for every kind the plan's layers have (Started's kinds)
// they look the kind up here once, have it make what it needs of a prompt's block and of a token, and call its layers'
// steps in turn, between what every layer has (the norm before, the norm behind, the FFN). The CPU stages the state of
// the layers that keep one in the order of its own table, which this table's order is.
//
// A new kind is a file of its own beside attention.ts, linear.ts and convolution.ts, and a line of GPU_KINDS (AGENTS.md,
// "層の種類（状態を持つ層）を足す", has the steps); its shaders are the catalogue's rows (shaders/engine.ts).
import { attention } from "./attention.ts";
import { linear } from "./linear.ts";
import { convolution } from "./convolution.ts";
import type {
  Added,
  Binding,
  BlockStep,
  Checking,
  First,
  GpuKind,
  KindBlock,
  Making,
  Product,
  Quantizing,
  Running,
  State,
  Stepping,
  Steps,
} from "./device.ts";
import type { LayerKind } from "../contracts/plan.ts";
import type { Started } from "../contracts/gpu/protocol.ts";

export type {
  Added,
  Binding,
  BlockStep,
  Checking,
  First,
  GpuKind,
  KindBlock,
  Making,
  Product,
  Quantizing,
  Running,
  State,
  Stepping,
  Steps,
};

// (the order is the order the CPU's, forward/kinds.ts's: the order the state of the layers that keep one is staged in)
export const GPU_KINDS: Record<LayerKind, GpuKind> = { attention, linear, convolution };
// the kinds a model's layers are of, in the table's order
const GPU_KIND_ORDER: readonly LayerKind[] = ["attention", "linear", "convolution"];
export const kindsOf = (plan: Pick<Started, "kinds">) => GPU_KIND_ORDER.filter((kind) => plan.kinds.includes(kind));
// the layers that keep keys and values here (every one, but an LFM2's convolution layers and a Qwen3.5's linear-attention
// layers), in order: an attending layer's place among them is its index here
export const attendingOf = (plan: Pick<Started, "kinds">) => plan.kinds.flatMap((kind, l) => (GPU_KINDS[kind].cached ? [l] : []));
