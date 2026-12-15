// T759: type declarations and state/angle helpers split from layerparts.ts.
import { toHalf } from "./halves.ts";
import { floats } from "./device.ts";
import type { Dispatch, Shape, Weights } from "./device.ts";
import type { FlashVecShape } from "../../shaders/attention.ts";

export type MatrixKey = "qkv" | "o" | "gateUp" | "down";
export const matrixEntries = (matrices: Record<MatrixKey, Shape>): [MatrixKey, Shape][] => MATRIX_KEYS.map((key) => [key, matrices[key]]);
export const mapMatrices = <V>(matrices: Record<MatrixKey, Shape>, fn: (key: MatrixKey, size: Shape) => V): Record<MatrixKey, V> => ({
  qkv: fn("qkv", matrices.qkv),
  o: fn("o", matrices.o),
  gateUp: fn("gateUp", matrices.gateUp),
  down: fn("down", matrices.down),
});
export type LayerShape = { dim: number; hidden: number; heads: number; kvHeads: number; headSize: number; kvDim: number; matrices: Record<MatrixKey, Shape> };
// a kind of layer (LAYER_KINDS), and a form of it that is run: with subgroups or not, its attention (the prompt's
// tiles unless "vec"), and why it cannot run here (none)
export type LayerKind = { name: string; base: string; fused: boolean; dp4a?: boolean; normApart?: boolean; withoutDp4a?: boolean };
export type Form = LayerKind & { subgroups: boolean; none?: string; attention?: "vec"; vecSubgroups?: boolean };
// what an attention alone is run by (attentionSteps()): a form's attention, whatever else the form is
export type Attending = Pick<Form, "attention" | "vecSubgroups">;
// an attention a table or a check tries by its name: the prompt's tiles (the engine's own where they are others), or vec
export type Tried = Attending & { name: string; tiles?: boolean; engine?: boolean };
// the pipelines of a form's dispatches, by what layerCodes() calls them. A form's pipes hold those its own dispatches
// read and no others (the DP4A forms' quantize, a vec attention's vec, vecReduce and vecShape): read as there, by the
// form that put them
export type PipeKey = "small" | "flash" | "norm" | "rope" | "swiglu" | "product" | "qkv" | "add" | "glu" | "quantize" | "normQuantize" | "vec" | "vecReduce";
export type Pipes = Partial<Record<PipeKey, GPUComputePipeline>> & { vecShape?: FlashVecShape };
export type AttentionPipes = Pick<Pipes, "flash" | "vec" | "vecReduce" | "vecShape">;
export function needPipe(pipes: Pipes, key: PipeKey): GPUComputePipeline {
  const pipe = pipes[key];
  if (!pipe) throw new Error(`missing ${key} pipeline`);
  return pipe;
}
// what a binding takes: a buffer, or a range of one
export type Bindable = GPUBuffer | GPUBufferBinding;
export type Entry = [binding: number, resource: Bindable];
export type Grouping = (pipeline: GPUComputePipeline, entries: Entry[]) => GPUBindGroup;
// a vector quantized on the GPU: its values and its groups' scales
export type Quantized = { xq: GPUBuffer; xs: GPUBuffer };
// a layer's matrices on the GPU, its cache, the vectors and the uniforms a fused layer reads (fusedLayer()). xb is the
// normed stream of the forms with the norms apart; parts, positions and vecParams are a vec attention's
export type Matrices = Record<MatrixKey, { w: Bindable; s: Bindable; rows: number }>;
export type Cache = { keys: Bindable; values: Bindable };
export type LayerVectors = { h: GPUBuffer; xb?: GPUBuffer; q: GPUBuffer; att: GPUBuffer; g: GPUBuffer; norms: GPUBuffer; angles: GPUBuffer; quantized: Quantized[]; parts: GPUBuffer };
export type AttentionVectors = Pick<LayerVectors, "q" | "att" | "parts">;
export type AttentionUniforms = { step: GPUBuffer; flash: GPUBuffer; positions?: number; vecParams?: (nwg: number) => GPUBuffer };
export type LayerUniforms = AttentionUniforms & { qkv: GPUBuffer; o: GPUBuffer; gateUp: GPUBuffer; down: GPUBuffer; attentionNorm: GPUBuffer; ffnNorm: GPUBuffer; quantize: GPUBuffer[] };
// T202: a dispatch with what it is (named())
export type Step = Dispatch & { step: string; kind: string; matrix?: MatrixKey };
// the state a layer starts from (layerState()), and the check's data: that, the weights, the angles and eps
export type LayerState = { h: Float32Array<ArrayBuffer>; norms: Float32Array<ArrayBuffer>; keys: Uint16Array<ArrayBuffer>; values: Uint16Array<ArrayBuffer> };
export type LayerData = LayerState & Partial<Record<MatrixKey, Weights>> & { angles?: Float32Array; eps?: number };
// a matrix held for a layer (layerParts()'s matrixOf()), and a range of one
export type Held = { w: GPUBuffer; s: GPUBuffer; rows: number; n: number };
export type Range = { w: GPUBufferBinding; s: GPUBufferBinding; rows: number; n: number };

// ---- T150: one layer of a generated token (Llama 3.2 1B's width, at position LAYER_POS), as its fourteen separate
// steps (RMSNorm, q, k, v, RoPE and the cache, the attention, o, the residual add, RMSNorm, gate, up, SwiGLU, down, the
// residual add: the prompt's shaders and T149's matrix × vector), fused into five (shaders/fused.ts's fusedMatVec: q, k
// and v with the norm and RoPE, the attention, o with the add, gate and up with the norm and SwiGLU, down with the
// add), each with the workgroup's reduction and, where subgroups are, with subgroupAdd; and T175's forms on DP4A
// below (LAYER_KINDS). All read the same weights: a layer's four matrices (q, k and v one after the other; o; gate and up; down), the separate

const MATRIX_KEYS: MatrixKey[] = ["qkv", "o", "gateUp", "down"];
const MATRIX_NAMES = { qkv: "q, k and v", o: "o", gateUp: "gate and up", down: "down" };
// the cos of a position's headSize / 2 angles, then their sin (Llama 3's theta, unscaled: any angles would do)
function layerAngles(headSize: number, pos: number) {
  const angles = new Float32Array(headSize), half = headSize / 2;
  for (let i = 0; i < half; i++) {
    const angle = pos * THETA ** (-2 * i / headSize);
    angles[i] = Math.cos(angle);
    angles[half + i] = Math.sin(angle);
  }
  return angles;
}
// T151: RoPE's table of positions 0 to count - 1, a row of layerAngles() each (as the model's GPU worker would hold the
// CPU's, T152)
function ropeTable(headSize: number, count: number) {
  const table = new Float32Array(count * headSize);
  for (let p = 0; p < count; p++) table.set(layerAngles(headSize, p), p * headSize);
  return table;
}
// a made-up state: the residual stream, the norms' weights about 1, and the cache before pos of float16 pairs
function layerState({ dim, kvDim }: Pick<LayerShape, "dim" | "kvDim">, pos: number): LayerState {
  const h = floats(dim, 4), norms = new Float32Array(2 * dim).map(() => 0.5 + Math.random());
  const cache = () => new Uint16Array((pos + 1) * kvDim).map(() => toHalf((Math.random() - 0.5) * 4));
  return { h, norms, keys: cache(), values: cache() };
}


const THETA = 500000;
export { MATRIX_KEYS, MATRIX_NAMES, layerAngles, ropeTable, layerState };
