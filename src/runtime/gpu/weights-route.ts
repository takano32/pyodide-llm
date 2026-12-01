// T759: streaming checkpoint byte/half/bit routing helpers split from gpu/weights.ts.
import { copyIn, spreadIn, widenIn, widenedHalves } from "./device.ts";
import { CODES, spreadBits } from "./packings.ts";
import type { Bound, Model, Open } from "./device.ts";
import type { Up } from "./packings.ts";

export type Widen = { into(values: Bound, address: number, groups: number): void; done(): void };
export type Way = Up | "halves";
export type Route = [number, number, GPUBuffer, number, Way];
type Upload = { into(m: Model, widen: Widen | null, target: Bound, address: number, bytes: number): void; routed(m: Open, route: Route, from: number, to: number, offset: number, bytes: Uint8Array): void };
const UPLOADS: Record<Way, Upload> = {
  copy: { into: (m, _, target, address, bytes) => copyIn(m, target.buffer ?? target, address, bytes, target.offset ?? 0), routed: routedBytes },
  // (an int6 row is 3/4 of an int8 one, 24 bytes a group of 32; no model of int6 is on the GPU alone)
  widen: { into: (_, widen, target, address, bytes) => widen!.into(target, address, bytes / 24), routed: () => { throw new Error("int6 is not on the GPU alone"); } },
  spread: { into: (m, _, target, address, bytes) => spreadIn(m, target.buffer ?? target, address, bytes, target.offset ?? 0), routed: routedBits },
  halves: { into: (m, _, target, address, bytes) => widenIn(m, target.buffer ?? target, address, bytes / 2, target.offset ?? 0), routed: routedHalves },
};


function routed(m: Open, offset: number, bytes: Uint8Array) {
  const { routes } = m.weights, end = offset + bytes.length;
  if (!routes) return;
  let lo = 0, hi = routes.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (routes[mid][1] <= offset) lo = mid + 1;
    else hi = mid;
  }
  for (let i = lo; i < routes.length && routes[i][0] < end; i++) {
    const [start, stop, , , way] = routes[i];
    UPLOADS[way].routed(m, routes[i], Math.max(start, offset), Math.min(stop, end), offset, bytes);
  }
}
// the bytes [from, to) of the checkpoint (bytes holds those from offset on) of a route of bytes that go up as they are
function routedBytes(m: Open, [start, , target, at]: Route, from: number, to: number, offset: number, bytes: Uint8Array) {
  let a = from - offset, here = at + (from - start);
  const b = to - offset;
  for (; a < b && here % 4; a++, here++) partialByte(m, target, here, bytes[a]);
  const whole = (b - a) & ~3;
  if (whole) m.device.queue.writeBuffer(target, here, bytes, a, whole);
  for (let k = a + whole; k < b; k++) partialByte(m, target, here + (k - a), bytes[k]);
}
// T533: the bytes [from, to) of the checkpoint (bytes holds those from offset on) of a route of float16 scales: each
// half widened to the float32 at the route's offset + twice its place; a half a stretch begins or ends in the middle
// of waits for its other byte (partial, as the words of partialByte do)
function routedHalves(m: Open, [start, , target, at]: Route, from: number, to: number, offset: number, bytes: Uint8Array) {
  let p = from;
  const place = (q: number) => at + ((q - start) >> 1) * 4;
  if ((p - start) & 1 && p < to) partialHalf(m, target, place(p), 1, bytes[p++ - offset]);
  const whole = (to - p) >> 1;
  if (whole) {
    const halves = new Uint16Array(whole);
    for (let i = 0; i < whole; i++) halves[i] = bytes[p - offset + 2 * i] | (bytes[p - offset + 2 * i + 1] << 8);
    m.device.queue.writeBuffer(target, place(p), widenedHalves(halves, new Float32Array(whole)));
    p += 2 * whole;
  }
  if (p < to) partialHalf(m, target, place(p), 0, bytes[p - offset]);
}
// T634.3: the bytes [from, to) of the checkpoint (bytes holds those from offset on) of a route of binary weights: byte
// r of the route (r from its start) is two bytes of ternary's codes, at 32 (r >> 4) + (r & 15) and 16 bytes after
// (packings.ts's spreadBits). The whole groups of 16 bytes go up spread in one write; the bytes of a group a stretch begins or
// ends in the middle of go a byte at a time (partialByte: each byte of the codes is one byte's of the checkpoint)
function routedBits(m: Open, [start, , target, at]: Route, from: number, to: number, offset: number, bytes: Uint8Array) {
  const byteOf = (q: number) => {
    const r = q - start, place = at + 32 * (r >> 4) + (r & 15), v = bytes[q - offset];
    partialByte(m, target, place, CODES[v & 15]);
    partialByte(m, target, place + 16, CODES[v >> 4]);
  };
  let q = from;
  for (; q < to && (q - start) % 16; q++) byteOf(q);
  const whole = (to - q) & ~15;
  if (whole) m.device.queue.writeBuffer(target, at + 2 * (q - start), spreadBits(bytes.subarray(q - offset, q - offset + whole)));
  for (q += whole; q < to; q++) byteOf(q);
}
// byte k (0, the low one, or 1) of the half whose float32 is at the byte offset at of target, widened and written
// once both of its bytes are there
function partialHalf(m: Open, target: GPUBuffer, at: number, k: number, value: number) {
  const { partial } = m.weights;
  if (!partial) return;
  let halves = partial.get(target);
  if (!halves) { halves = new Map(); partial.set(target, halves); }
  let held = halves.get(at);
  if (!held) { held = { bytes: new Uint8Array(2), there: 0 }; halves.set(at, held); }
  held.bytes[k] = value;
  held.there |= 1 << k;
  if (held.there !== 0b11) return;
  m.device.queue.writeBuffer(target, at, widenedHalves(Uint16Array.of(held.bytes[0] | (held.bytes[1] << 8)), new Float32Array(1)));
  halves.delete(at);
  if (!halves.size) partial.delete(target);
}
// a byte of target at the byte offset at, the word it is in written once all four of its bytes are there
function partialByte(m: Open, target: GPUBuffer, at: number, value: number) {
  const { partial } = m.weights, word = at - (at % 4);
  if (!partial) return;
  let words = partial.get(target);
  if (!words) { words = new Map(); partial.set(target, words); }
  let held = words.get(word);
  if (!held) { held = { bytes: new Uint8Array(4), there: 0 }; words.set(word, held); }
  held.bytes[at % 4] = value;
  held.there |= 1 << at % 4;
  if (held.there !== 0b1111) return;
  m.device.queue.writeBuffer(target, word, held.bytes);
  words.delete(word);
  if (!words.size) partial.delete(target);
}
// whether bytes of a word still wait for the rest of it: the checkpoint's stretches did not all come
const unwritten = (m: Model) => (m.weights.partial?.size ?? 0) > 0;
// T152: how a token's layer holds its matrices (shaders/fused.ts's fusedMatVec and fusedDp4aMatVec read q, k and v as one
// matrix, gate and up as one, up's rows after gate's): a buffer of values and one of scales a layer for each (sizes),
// and each matrix's range of them (homes: its offsets in bytes), which the prompt's tiled shaders bind as a matrix of
// its own. A range must start where the device binds a buffer (minStorageBufferOffsetAlignment: a matrix of a
// multiple of 2048 weights, the values and the scales alike at 256; stories15M's k starts at 82944 weights, T150's
// (b); T232: of 8192 ternary weights, whose scales are a byte to 32 weights), and a matrix a token reads must be one piece (T155). The tables may be in pieces (T209: uploadTokens). null
// where it cannot, and why in m.weights.unjoined: the prompts go on the GPU as before, the tokens stay on the CPU

export { UPLOADS, routed, unwritten };
