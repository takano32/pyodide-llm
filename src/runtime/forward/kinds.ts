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
import type { Kernels, Packed, Ready } from "../jobs.ts";
import type { Cache } from "./cache.ts";
import type { CacheForm } from "./attention.ts";
import type { Framed, KindFrame } from "./memory.ts";
import type { Sizes } from "./sizes.ts";
import type { Stateful } from "../contracts/form.ts";
import type { Derived, Layer, LayerKind, Plan, TensorName, Widths } from "../contracts/plan.ts";
import type { KindNumbers } from "../contracts/gpu/protocol.ts";
import type { ForwardExtensions } from "./engine-types.ts";

// A matrix as createForward()'s matrix() made it: kind, how it is multiplied: packed (the name of its line of jobs.ts's
// PACKED, in groups of group) or float32; and for a layer the addresses of its values and, where it is packed, of its
// scales and its corrections (0: none). onGpu (T156): on the GPU alone, its addresses the checkpoint's offsets.
// T375.4: job and ready are the CPU's (the kind of the job that multiplies by it and what makes its input ready:
// engine.ts's matmuls()); this side reads neither. T314: unrounded, the CPU's too: the kind of the job that multiplies
// by it with its input as it is, float32, which the first position's matrices take (none: its packing has no kernel
// for that, and the first position's input is made ready as any other's)
// (T363.5: layers, of a stack whose layers are each of a kind of their own: each layer's matrix, and kind is "layers")
export type Held = { rows: number; n: number; kind: "f32" | Packed | "layers"; group?: number; onGpu?: boolean; layer(l: number): number[]; job?: number; ready?: Ready | null; unrounded?: number; layers?: Held[] };
// a matmul of one input: [the matrix (one the model has: matmuls() reads it as there), its output, the output's stride, the layer]
export type Product = [Held | null, number, number, number];
// The engine's memory after the checkpoint: alloc() takes bytes of it (and never gives them back), and F, U and H are
// the memory as it is now (getters: the views are made again when the memory grows, so they are read where they are
// used, not kept)
export type Room = { alloc(bytes: number): number; readonly F: Float32Array; readonly U: Uint8Array; readonly H: Uint16Array };
// What the engine hands a kind as it makes its layers (and the FFN, ffn.ts):
//   plan      the model's numbers and facts (Python's), eps the epsilon of its RMSNorms
//   sizes     what sizes the model (sizes.ts: the plan's, as frame() and state() were asked with)
//   k         the kernels on this memory (the calling thread's)
//   room      the memory
//   floats(), matrix()   a tensor of the model by its name: the address of its float32 values (0: the model has
//             none), a matrix as the kernels multiply by it (null: none). The same thing for the same name, whoever asks
//   at, S     where each array of token 0's frame is (the names the kinds' frame() said, and the engine's own: x, xb,
//             xb2, q, kNow, vNow, before, hb, hb2), and the bytes from a token's frame to the next token's. A kind's
//             arrays that are apart from the frame are in at too, a token's after another's by their own bytes
//   matmuls() matrices times count tokens of one input, shared out among the threads; phase() any jobs (jobs.ts)
//   cache     the keys and values of the layers that keep them (cache.ts)
export type Core = {
  plan: Plan; sizes: Sizes; eps: number; k: Kernels; room: Room;
  floats(name: TensorName | keyof Derived): number; matrix(name: TensorName): Held | null;
  at: Record<string, number>; S: number;
  matmuls(input: number, count: number, list: Product[]): void; phase(jobs: number[][]): void;
  cache: Cache;
  extensions?: ForwardExtensions;
};
// A layer's step: count tokens of a run that began at position pos0 (one, or a prompt's block), from the norm of the
// residual stream in at.xb into at.xb2, which the engine adds to the stream
export type Step = (count: number, pos0: number) => void;
// The layers of one kind in a model, which own their tensors and their state: layer() is the step of the place-th of
// them (fact: what the plan says of it). clear, where the kind keeps a state from token to token that cannot be
// written again: position 0 clears it, and the engine then takes the positions in turn only (its follow()). T545:
// staging, where the GPU's worker has these layers as well (an LFM2's convolution layers, T271.2 a Qwen3.5's linear-
// attention layers: gpu/block.ts): the bytes of that state as the GPU holds it, put() writes it there from here (at an
// address of the shared memory, which the GPU's worker takes it up from: a block there goes on from the state here),
// and take() makes the state here what comes back from it
export type Staging = { bytes: number; put(to: number): void; take(from: number): void };
export type Layers = { layer(place: number, fact: Layer): Step; clear?(): void; staging?: Staging };
// A kind. What it says of a model's sizes is asked twice, as the engine is made (of the plan) and before a model is
// loaded (footprint(), of the header and the form: memory.ts), each time with a Sizes (sizes.ts):
//   frame()   what a token's frame holds for it (memory.ts's frameArrays(); apart: arrays of a token too large for
//             its frame, BATCH of each by themselves)
//   state()   the bytes of what its count layers keep besides, a number for each thing it takes of the memory, in
//             the order make() takes them (make() takes these, and footprint() counts them)
//   cached()  its layers keep keys and values in the cache (cache.ts), which grows to the whole context. T641.6: where
//             each of them does, of what the form says (form: the options of a model; layers: the numbers of its
//             layers of this kind among the model's): the values of a position's key (as many of its value; 0: none,
//             it reads another layer's) and how many of the last positions it attends (0: all of them; a ring holds
//             them where the context is long enough, memory.ts's ringPositions()), as cache.ts's hold() is told them
//             by make() of the plan's facts. footprint() counts the cache by these
//   staged()  T545: the GPU's worker has its layers too, and their state goes up to it and comes back from it with the
//             keys and values: the bytes of that state of count layers (make()'s staging)
// What only a form can be asked, where there is no plan (Python's plan says both: its layers, its widths):
//   layers()  which of a model's count layers are of this kind (null: the form has none; a layer that no kind says
//             is its own attends)
//   widths()  its own widths, as the plan's widths has them
// And make(), its layers in a model that has count of them (T510.1: facts, what the plan says of each of them, by its
// place among them: what a kind takes of the memory as it is made may depend on it, as a window does the cache's).
// (A kind whose layers keep a state from token to token says so by clear() of what make() returns: a model with such
// layers is not on the GPU, whatever the kind, unless it hands that state over (staging: T545, a convolution layer's;
// T271.2, a linear-attention layer's: the GPU's worker has a step for them). One that keeps none there and is not
// attention's would be taken there.)
// T568.4: what the GPU's side (gpuside.ts, alone.ts) reads of a kind whose layers the GPU's worker has a step for (its
// table is gpu/kinds.ts's GPU_KINDS, which a module of this chunk does not import):
//   names     the tensors of its layers alone, whose places index those layers (a matrix's or a vector's `of`)
//   matrices  its matrices the GPU takes besides every model's (q, k, v, o and the FFN's)
//   vectors() its vectors the GPU reads, by the GPU's name: the plan's tensor and its floats a layer
//   unfit()   why the GPU does not take its layers (null: it does)
//   plan()    its numbers in the GPU's plan (Started's: KindNumbers, under the kind's own name)
//   alone     the GPU alone holds its state too, and a model of its layers may be on the GPU alone (T271.4). T641.3:
//             what alone.ts counts and checks of such a layer before a model is loaded (gpuBytes(), gpuOnlyUnfit()):
//     matrices()  the weights of each of its matrices in layer l (the FFN's are every model's, alone.ts's; T334.4: of
//                 that layer's sizes, as the form says them)
//     held()      the bytes it keeps on the GPU besides, a layer (its state, its rows, its vectors; none: 0)
//     state()     the bytes of its state, which the GPU binds whole, a layer (none: 0)
export type AloneLayers = { matrices(sizes: Sizes, form: CacheForm, l: number): Partial<Record<TensorName, number>>; held?(sizes: Sizes): number; state?(sizes: Sizes): number };
export type OnGpu = {
  names: string[]; matrices?: TensorName[]; vectors?(sizes: Sizes): Record<string, [TensorName, number]>; unfit?(sizes: Sizes): string | null;
  plan?(sizes: Sizes): Partial<KindNumbers>; alone?: AloneLayers;
};
export type Kind = {
  frame(sizes: Sizes): KindFrame & { apart?: Framed[] }; state?(sizes: Sizes, count: number): number[];
  cached?(sizes: Sizes, form: CacheForm, layers: number[]): { widths: number[]; windows: number[] }; staged?(sizes: Sizes, count: number): number;
  layers?(form: Stateful, count: number): boolean[] | null; widths?(form: Stateful): Partial<Widths>;
  make(core: Core, count: number, facts?: Layer[]): Layers;
  gpu?: OnGpu;
};
export type Kinds = Record<string, Kind>;

// (the order is the order the kinds of a model are made in, and so of what they take of the memory)
export type ExtraLayerKind = "mamba2" | "lightning_attn" | "cross_attention";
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
