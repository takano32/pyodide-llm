// Shared stand-in, model plan builder, and runtime imports for gpu-worker-parts-check (T742).
import assert from "node:assert/strict";
import { runtimeUrl } from "../tree.ts";
import { standIn } from "../fakes/webgpu.ts";

// ---- the stand-in (tests/fakes/webgpu.ts): a device that writes down what it is asked (calls) and keeps the bytes of every buffer
export const posted: any[] = [];
export let closed = 0;
export const getClosed = () => closed;
(globalThis as any).self = globalThis;
globalThis.postMessage = (message: unknown) => { posted.push(message); };
globalThis.close = () => { closed += 1; };

// ---- a made-up model in a memory of its own: no two of its matrices the same size where one could stand for another
export const DIM = 32, HIDDEN = 64, HEADS = 2, KV_HEADS = 1, HEAD = 16, LAYERS = 2, BATCH = 8, CONTEXT = 64, GROUP = 32;
export const Q_DIM = HEADS * HEAD, KV_DIM = KV_HEADS * HEAD, KV_ROW = KV_DIM * 2;
export const SIZES = { wq: [Q_DIM, DIM], wk: [KV_DIM, DIM], wv: [KV_DIM, DIM], wo: [DIM, Q_DIM], w1: [HIDDEN, DIM], w3: [HIDDEN, DIM], w2: [DIM, HIDDEN] };
/** A plan as forward.js hands one, with the addresses of what it names in bytes (a memory, or a checkpoint): the
 * matrices' values and scales a layer, the vectors, the block's rows and staging, RoPE's tables. */
export function planned(more: Record<string, any> = {}, sizes: Record<string, number[]> = SIZES) {
  let at = 4096;
  const take = (bytes: number) => { const here = at; at += Math.ceil(bytes / 256) * 256; return here; };
  const matrices = Object.fromEntries(Object.entries(sizes).map(([name, [rows, n]]) =>
    [name, { rows, n, packing: "int8", layers: Array.from({ length: LAYERS }, () => [take(rows * n), take((rows * n / GROUP) * 4)]) }]));
  const vectors = { attention: { at: take(LAYERS * DIM * 4), size: DIM }, ffn: { at: take(LAYERS * DIM * 4), size: DIM } };
  const plan = { layers: LAYERS, dim: DIM, hidden: HIDDEN, heads: HEADS, kvHeads: KV_HEADS, headSize: HEAD, batch: BATCH, seqLen: CONTEXT, kvStart: 8, turned: HEAD,
    eps: 1e-5, layerNorm: false, parallel: false, activation: "silu", windows: Array(LAYERS).fill(0),
    kinds: Array(LAYERS).fill("attention"), places: Array.from({ length: LAYERS }, (_, l) => l), local: [], localCos: 0, localSin: 0, unturned: [], matrices, vectors,
    // (T334.1: every layer's heads and places, every layer in a block)
    shapes: Array.from({ length: LAYERS }, (_, l) => ({ head: HEAD, kvHeads: KV_HEADS, wide: false, stack: l, kept: l, reads: l, double: false, turned: HEAD })), blockLayers: LAYERS,
    valueNorm: false, perLayer: null,
    tokens: null, force: {},
    rows: take(BATCH * DIM * 4), staging: take(2 * LAYERS * BATCH * KV_ROW), cos: take(CONTEXT * (HEAD / 2) * 4), sin: take(CONTEXT * (HEAD / 2) * 4), ...more };
  return { plan, bytes: at };
}
export const random = (bytes: number) => Uint8Array.from({ length: bytes }, (_, i) => (i * 131 + 7 * (i >> 8) + 89) & 255);
export const same = (a: Uint8Array | Float32Array | number[], b: Uint8Array | Float32Array | number[]) => a.length === b.length && a.every((value: number, i: number) => value === b[i]);

export const device_ = await import(runtimeUrl("gpu/device.js"));
export const { openDevice, handed, held, end, STORAGE, COPY_DST, COPY_SRC } = device_;
export const { upload, uploadLayers, tablesOn, routed, unwritten } = await import(runtimeUrl("gpu/weights.js"));
export const { prepare, bindLayers, grow, roomFor, keysIn, block } = await import(runtimeUrl("gpu/block.js"));
export const { prompt } = await import(runtimeUrl("gpu/requests.js"));
export const { RMSNORM, HEAD_NORM, ADD, ROPE, SWIGLU, QUANTIZE } = await import(runtimeUrl("shaders/steps.js"));
export const { FLASH_Q_TILE } = await import(runtimeUrl("shaders/attention.js"));


export { assert, runtimeUrl, standIn };
