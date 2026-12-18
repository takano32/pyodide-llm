// kernel/flash_attn.ts (T356): the rotation of q and k (rope) and the flash_attn of one token over the layer's cache,
// of float32 keys and values or of float16 ones (kernel/halves.ts widens them); T612: and with its scores capped.

import { hsum, fexp, vexp, largest } from "./math";
import { halves4, half, f32ToF16 } from "./halves";

export function rope(v: usize, fcr: usize, fci: usize, nh: i32, hs: i32, rot: i32): void {
  // rot: how many values of each head to turn (GPT-NeoX turns only the first ones, everyone else all of them)
  const turned = rot > 0 && rot < hs ? rot : hs;
  for (let h = 0; h < nh; h++) {
    const base = v + (<usize>(h * hs) << 2);
    for (let i = 0; i < turned; i += 2) {
      const c = load<f32>(fcr + (<usize>(i >> 1) << 2)), s = load<f32>(fci + (<usize>(i >> 1) << 2));
      const p0 = base + (<usize>i << 2);
      const v0 = load<f32>(p0), v1 = load<f32>(p0 + 4);
      store<f32>(p0, v0 * c - v1 * s);
      store<f32>(p0 + 4, v0 * s + v1 * c);
    }
  }
}

// kc / vc: this layer's cache laid out [seq][nkv * hs] (NOT the NumPy forward's [kv heads][seq][hs]);
// att: scratch of at least nh * (pos + 1) floats. Grouped-query flash_attn: nh / nkv query heads share one kv head.
// The cache is walked position by position, all heads of a row at once: a head at a time meant nh strided passes
// over a cache that does not fit the caches of the CPU (12 layers of it), which cost more than the arithmetic.
// heads h0..h1 of nh (T109: the software threads take heads as they take rows of a matmul). Every head is computed
// alone, the same whatever the range, so the numbers do not depend on how the heads are shared out.
export function flash_attn(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32): void {
  attentionOf<f32, Plain, NoSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, 0, 0);
}
// T110: the same over a cache of float16 keys and values (half the bytes to read, the longer the context the more
// that is). Each is widened to the float32 it stands for, exactly, and then everything is as above: the numbers are
// those of flash_attn() on the widened cache.
export function flash_attn_f16(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32): void {
  attentionOf<u16, Plain, NoSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, 0, 0);
}
// T612: the two of them with the scores capped before the softmax, cap * tanh(score / cap) (a Gemma 2's
// attn_logit_softcapping), cap > 0. Kernels of their own, so that the two above are the same instructions as before
// (the cap is a type here: AssemblyScript folds no branch of an argument, AGENTS.md)
export function flash_attn_capped(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32, cap: f32): void {
  attentionOf<f32, Capped, NoSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, cap, 0);
}
export function flash_attn_f16_capped(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32, cap: f32): void {
  attentionOf<u16, Capped, NoSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, cap, 0);
}
// T3007.1: learned per-head attention sinks (virtual key with logit sinks[h] and zero value vector; optional cap > 0)
export function flash_attn_sinks(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32, cap: f32, sinks: usize): void {
  attentionOf<f32, Plain, WithSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, cap, sinks);
}
export function flash_attn_f16_sinks(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32, cap: f32, sinks: usize): void {
  attentionOf<u16, Plain, WithSink>(out, q, kc, vc, att, pos, nh, nkv, hs, h0, h1, cap, sinks);
}
// (whether the scores are capped / whether per-head sinks are added, as attentionOf's type parameters)
type Plain = i32;
type Capped = f32;
type NoSink = i32;
type WithSink = f32;

// T612: cap * tanh(s / cap) on four scores, as cap * (1 - 2 / (exp(2 s / cap) + 1)) (vexp clamps its argument: a
// score far past the cap is the cap, of its sign); and on one, by fexp, the same numbers to the bit (where vexp gives
// exp(-87) and fexp 0, 2 / (that + 1) is 2 all the same)
// @ts-ignore: decorator
@inline function capped4(s: v128, cap: v128, twice: v128): v128 {
  const e = vexp(f32x4.mul(s, twice));
  return f32x4.mul(cap, f32x4.sub(f32x4.splat(1), f32x4.div(f32x4.splat(2), f32x4.add(e, f32x4.splat(1)))));
}
// @ts-ignore: decorator
@inline function capped1(s: f32, cap: f32, twice: f32): f32 {
  return cap * (<f32>1 - <f32>2 / (fexp(s * twice) + <f32>1));
}

// four keys or values from the cache as float32, and one
// @ts-ignore: decorator
@inline function kv4<T>(p: usize): v128 {
  return sizeof<T>() == 2 ? halves4(p) : v128.load(p);
}
// @ts-ignore: decorator
@inline function kv<T>(p: usize): f32 {
  return sizeof<T>() == 2 ? half(p) : load<f32>(p);
}

// T161: the sums of four accumulators, lane by lane: [sum a0, sum a1, sum a2, sum a3], each as (l0 + l2) + (l1 + l3),
// the order of sum4 below (a transpose by shuffles, then two adds: six instructions for four sums)
// @ts-ignore: decorator
@inline function sums4(a0: v128, a1: v128, a2: v128, a3: v128): v128 {
  const s01 = f32x4.add(v128.shuffle<f32>(a0, a1, 0, 4, 1, 5), v128.shuffle<f32>(a0, a1, 2, 6, 3, 7));  // a0 l0+l2, a1 l0+l2, a0 l1+l3, a1 l1+l3
  const s23 = f32x4.add(v128.shuffle<f32>(a2, a3, 0, 4, 1, 5), v128.shuffle<f32>(a2, a3, 2, 6, 3, 7));
  return f32x4.add(v128.shuffle<f32>(s01, s23, 0, 1, 4, 5), v128.shuffle<f32>(s01, s23, 2, 3, 6, 7));
}
// @ts-ignore: decorator
@inline function sum4(a: v128): f32 {
  return (f32x4.extract_lane(a, 0) + f32x4.extract_lane(a, 2)) + (f32x4.extract_lane(a, 1) + f32x4.extract_lane(a, 3));
}

function attnScores<T>(q: usize, kc: usize, att: usize, count: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32): void {
  const E: usize = sizeof<T>();
  const kvDim = nkv * hs;
  const kvMul = nh / nkv;
  const hs4 = hs & ~3;
  const count4 = count & ~3;
  const isq: f32 = <f32>1.0 / sqrt<f32>(<f32>hs);
  const stride = <usize>kvDim * E;
  let t = 0;
  for (; t < count4; t += 4) {
    const row = kc + <usize>(t * kvDim) * E;
    for (let h = h0; h < h1; h++) {
      const qh = q + (<usize>(h * hs) << 2);
      const k0 = row + <usize>((h / kvMul) * hs) * E;
      const k1 = k0 + stride, k2 = k1 + stride, k3 = k2 + stride;
      let a0 = f32x4.splat(0), a1 = f32x4.splat(0), a2 = f32x4.splat(0), a3 = f32x4.splat(0);
      let j = 0;
      for (; j < hs4; j += 4) {
        const x = v128.load(qh + (<usize>j << 2)), e = <usize>j * E;
        a0 = f32x4.add(a0, f32x4.mul(x, kv4<T>(k0 + e)));
        a1 = f32x4.add(a1, f32x4.mul(x, kv4<T>(k1 + e)));
        a2 = f32x4.add(a2, f32x4.mul(x, kv4<T>(k2 + e)));
        a3 = f32x4.add(a3, f32x4.mul(x, kv4<T>(k3 + e)));
      }
      let sc = sums4(a0, a1, a2, a3);
      for (; j < hs; j++) {
        const x = load<f32>(qh + (<usize>j << 2)), e = <usize>j * E;
        sc = f32x4.add(sc, f32x4(x * kv<T>(k0 + e), x * kv<T>(k1 + e), x * kv<T>(k2 + e), x * kv<T>(k3 + e)));
      }
      v128.store(att + (<usize>(h * count + t) << 2), f32x4.mul(sc, f32x4.splat(isq)));
    }
  }
  for (; t < count; t++) {
    const row = kc + <usize>(t * kvDim) * E;
    for (let h = h0; h < h1; h++) {
      const qh = q + (<usize>(h * hs) << 2);
      const kt = row + <usize>((h / kvMul) * hs) * E;
      let a = f32x4.splat(0);
      let j = 0;
      for (; j < hs4; j += 4) a = f32x4.add(a, f32x4.mul(v128.load(qh + (<usize>j << 2)), kv4<T>(kt + <usize>j * E)));
      let sc: f32 = sum4(a);
      for (; j < hs; j++) sc += load<f32>(qh + (<usize>j << 2)) * kv<T>(kt + <usize>j * E);
      store<f32>(att + (<usize>(h * count + t) << 2), sc * isq);
    }
  }
}

function attnSoftmax<C, S>(att: usize, count: i32, h0: i32, h1: i32, cap: f32, sinks: usize): void {
  const count4 = count & ~3;
  for (let h = h0; h < h1; h++) {
    const scores = att + (<usize>(h * count) << 2);
    if (isFloat<C>() || (isFloat<S>() && cap > <f32>0.0)) {
      const caps = f32x4.splat(cap), twice: f32 = <f32>2 / cap, twices = f32x4.splat(twice);
      let c = 0;
      for (; c < count4; c += 4) v128.store(scores + (<usize>c << 2), capped4(v128.load(scores + (<usize>c << 2)), caps, twices));
      for (; c < count; c++) store<f32>(scores + (<usize>c << 2), capped1(load<f32>(scores + (<usize>c << 2)), cap, twice));
    }
    const sink: f32 = isFloat<S>() ? load<f32>(sinks + (<usize>h << 2)) : <f32>0.0;
    const mxRaw = largest(scores, count, -f32.MAX_VALUE);
    const mx: f32 = isFloat<S>() && sink > mxRaw ? sink : mxRaw;
    const mxs = f32x4.splat(mx);
    let sums = f32x4.splat(0);
    let t = 0;
    for (; t < count4; t += 4) {
      const e = vexp(f32x4.sub(v128.load(scores + (<usize>t << 2)), mxs));
      v128.store(scores + (<usize>t << 2), e);
      sums = f32x4.add(sums, e);
    }
    let sum: f32 = hsum(sums);
    for (; t < count; t++) {
      const e = fexp(load<f32>(scores + (<usize>t << 2)) - mx);
      store<f32>(scores + (<usize>t << 2), e);
      sum += e;
    }
    if (isFloat<S>()) sum += fexp(sink - mx);
    const inv: f32 = sum > <f32>0.0 ? <f32>1.0 / sum : <f32>0.0;
    const invs = f32x4.splat(inv);
    for (t = 0; t < count4; t += 4) v128.store(scores + (<usize>t << 2), f32x4.mul(v128.load(scores + (<usize>t << 2)), invs));
    for (; t < count; t++) store<f32>(scores + (<usize>t << 2), load<f32>(scores + (<usize>t << 2)) * inv);
  }
}

function attnValues<T>(out: usize, vc: usize, att: usize, count: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32): void {
  const E: usize = sizeof<T>();
  const kvDim = nkv * hs;
  const kvMul = nh / nkv;
  const hs4 = hs & ~3;
  const count4 = count & ~3;
  const stride = <usize>kvDim * E;
  for (let j = h0 * hs; j < h1 * hs; j++) store<f32>(out + (<usize>j << 2), 0);
  let t = 0;
  for (; t < count4; t += 4) {
    const row = vc + <usize>(t * kvDim) * E;
    for (let h = h0; h < h1; h++) {
      const weights = att + (<usize>(h * count + t) << 2);
      const w0 = f32x4.splat(load<f32>(weights)), w1 = f32x4.splat(load<f32>(weights + 4));
      const w2 = f32x4.splat(load<f32>(weights + 8)), w3 = f32x4.splat(load<f32>(weights + 12));
      const oh = out + (<usize>(h * hs) << 2);
      const v0 = row + <usize>((h / kvMul) * hs) * E;
      const v1 = v0 + stride, v2 = v1 + stride, v3 = v2 + stride;
      let j = 0;
      for (; j < hs4; j += 4) {
        const o = <usize>j << 2, e = <usize>j * E;
        const pair0 = f32x4.add(f32x4.mul(w0, kv4<T>(v0 + e)), f32x4.mul(w1, kv4<T>(v1 + e)));
        const pair1 = f32x4.add(f32x4.mul(w2, kv4<T>(v2 + e)), f32x4.mul(w3, kv4<T>(v3 + e)));
        v128.store(oh + o, f32x4.add(v128.load(oh + o), f32x4.add(pair0, pair1)));
      }
      for (; j < hs; j++) {
        const o = <usize>j << 2, e = <usize>j * E;
        store<f32>(oh + o, load<f32>(oh + o) + load<f32>(weights) * kv<T>(v0 + e) + load<f32>(weights + 4) * kv<T>(v1 + e)
          + load<f32>(weights + 8) * kv<T>(v2 + e) + load<f32>(weights + 12) * kv<T>(v3 + e));
      }
    }
  }
  for (; t < count; t++) {
    const row = vc + <usize>(t * kvDim) * E;
    for (let h = h0; h < h1; h++) {
      const weight: f32 = load<f32>(att + (<usize>(h * count + t) << 2));
      const a = f32x4.splat(weight);
      const oh = out + (<usize>(h * hs) << 2);
      const vt = row + <usize>((h / kvMul) * hs) * E;
      let j = 0;
      for (; j < hs4; j += 4) {
        const o = <usize>j << 2;
        v128.store(oh + o, f32x4.add(v128.load(oh + o), f32x4.mul(a, kv4<T>(vt + <usize>j * E))));
      }
      for (; j < hs; j++) {
        const o = <usize>j << 2;
        store<f32>(oh + o, load<f32>(oh + o) + weight * kv<T>(vt + <usize>j * E));
      }
    }
  }
}

// @ts-ignore: decorator
@inline function attentionOf<T, C, S>(out: usize, q: usize, kc: usize, vc: usize, att: usize, pos: i32, nh: i32, nkv: i32, hs: i32, h0: i32, h1: i32, cap: f32, sinks: usize): void {
  const count = pos + 1;
  attnScores<T>(q, kc, att, count, nh, nkv, hs, h0, h1);
  attnSoftmax<C, S>(att, count, h0, h1, cap, sinks);
  attnValues<T>(out, vc, att, count, nh, nkv, hs, h0, h1);
}

// T909.2.1: Block-32 Q8_0 KV cache quantization, dequantization, and Flash Attention (WASM SIMD128).
// Each 32-element block occupies 34 bytes: [f16 scale (2B) | 32 x i8 quants (32B)].
const Q8_KV_BLOCK: i32 = 32;
const Q8_KV_BLOCK_BYTES: usize = 34;

export function to_q8_0_kv(dst: usize, src: usize, n: i32): void {
  const blocks = n / Q8_KV_BLOCK;
  for (let b = 0; b < blocks; b++) {
    const sOff = src + (<usize>(b * Q8_KV_BLOCK) << 2);
    let amax: f32 = 0.0;
    for (let i = 0; i < Q8_KV_BLOCK; i++) {
      const a = Mathf.abs(load<f32>(sOff + (<usize>i << 2)));
      if (a > amax) amax = a;
    }
    const f16 = f32ToF16(amax / <f32>127.0);
    const dOff = dst + <usize>b * Q8_KV_BLOCK_BYTES;
    store<u16>(dOff, f16);
    const sc = half(dOff);
    const inv: f32 = sc > <f32>0.0 ? <f32>1.0 / sc : <f32>0.0;
    const qOff = dOff + 2;
    for (let i = 0; i < Q8_KV_BLOCK; i++) {
      const scaled = load<f32>(sOff + (<usize>i << 2)) * inv;
      let q = <i32>Mathf.round(scaled);
      if (q > 127) q = 127;
      else if (q < -127) q = -127;
      store<i8>(qOff + <usize>i, <i8>q);
    }
  }
}

export function from_q8_0_kv(dst: usize, src: usize, n: i32): void {
  const blocks = n / Q8_KV_BLOCK;
  for (let b = 0; b < blocks; b++) {
    const sOff = src + <usize>b * Q8_KV_BLOCK_BYTES;
    const vSc = f32x4.splat(half(sOff));
    const qOff = sOff + 2;
    const dOff = dst + (<usize>(b * Q8_KV_BLOCK) << 2);
    for (let c = 0; c < 2; c++) {
      const q16 = v128.load(qOff + <usize>(c * 16));
      const lo16 = i16x8.extend_low_i8x16_s(q16);
      const hi16 = i16x8.extend_high_i8x16_s(q16);
      const base = dOff + (<usize>(c * 16) << 2);
      v128.store(base + 0, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(lo16)), vSc));
      v128.store(base + 16, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(lo16)), vSc));
      v128.store(base + 32, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(hi16)), vSc));
      v128.store(base + 48, f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(hi16)), vSc));
    }
  }
}

// @ts-ignore: decorator
@inline function dotQ8Block(qPtr: usize, blkPtr: usize): f32 {
  const sc = half(blkPtr);
  const qOff = blkPtr + 2;
  let acc = f32x4.splat(0.0);
  for (let c = 0; c < 2; c++) {
    const q16 = v128.load(qOff + <usize>(c * 16));
    const lo16 = i16x8.extend_low_i8x16_s(q16);
    const hi16 = i16x8.extend_high_i8x16_s(q16);
    const qp = qPtr + (<usize>(c * 16) << 2);
    acc = f32x4.add(acc, f32x4.mul(v128.load(qp + 0), f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(lo16))));
    acc = f32x4.add(acc, f32x4.mul(v128.load(qp + 16), f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(lo16))));
    acc = f32x4.add(acc, f32x4.mul(v128.load(qp + 32), f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(hi16))));
    acc = f32x4.add(acc, f32x4.mul(v128.load(qp + 48), f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(hi16))));
  }
  return hsum(acc) * sc;
}

/** Single-token multi-head / GQA Flash Attention directly reading block-32 Q8_0 KV caches (WASM SIMD128). */
export function flash_attn_q8_0(
  out: usize,
  q: usize,
  kc: usize,
  vc: usize,
  att: usize,
  pos: i32,
  nh: i32,
  nkv: i32,
  hs: i32,
  h0: i32,
  h1: i32,
): void {
  const kvMul = nh / nkv;
  const count = pos + 1;
  const blocksPerHead = hs / Q8_KV_BLOCK;
  const headBytes: usize = <usize>blocksPerHead * Q8_KV_BLOCK_BYTES;
  const rowBytes: usize = <usize>nkv * headBytes;
  const isq: f32 = <f32>1.0 / sqrt<f32>(<f32>hs);

  for (let h = h0; h < h1; h++) {
    const kvh = h / kvMul;
    const qh = q + (<usize>(h * hs) << 2);
    const ah = att + (<usize>(h * count) << 2);
    const kHeadOff = <usize>kvh * headBytes;

    // 1. Q @ K^T scores
    let maxS: f32 = -3.4028234e38;
    for (let t = 0; t < count; t++) {
      const kBase = kc + <usize>t * rowBytes + kHeadOff;
      let dot: f32 = 0.0;
      for (let b = 0; b < blocksPerHead; b++) {
        dot += dotQ8Block(qh + (<usize>(b * Q8_KV_BLOCK) << 2), kBase + <usize>b * Q8_KV_BLOCK_BYTES);
      }
      const s = dot * isq;
      store<f32>(ah + (<usize>t << 2), s);
      if (s > maxS) maxS = s;
    }

    // 2. Softmax
    let sum: f32 = 0.0;
    for (let t = 0; t < count; t++) {
      const p = fexp(load<f32>(ah + (<usize>t << 2)) - maxS);
      store<f32>(ah + (<usize>t << 2), p);
      sum += p;
    }
    const invSum: f32 = sum > <f32>0.0 ? <f32>1.0 / sum : <f32>0.0;
    for (let t = 0; t < count; t++) {
      store<f32>(ah + (<usize>t << 2), load<f32>(ah + (<usize>t << 2)) * invSum);
    }

    // 3. Weighted sum of Q8_0 V blocks
    const oh = out + (<usize>(h * hs) << 2);
    for (let i = 0; i < hs; i += 4) {
      v128.store(oh + (<usize>i << 2), f32x4.splat(0.0));
    }
    for (let t = 0; t < count; t++) {
      const w = load<f32>(ah + (<usize>t << 2));
      const vBase = vc + <usize>t * rowBytes + kHeadOff;
      for (let b = 0; b < blocksPerHead; b++) {
        const blk = vBase + <usize>b * Q8_KV_BLOCK_BYTES;
        const vWSc = f32x4.splat(w * half(blk));
        const qOff = blk + 2;
        const oOff = oh + (<usize>(b * Q8_KV_BLOCK) << 2);
        for (let c = 0; c < 2; c++) {
          const q16 = v128.load(qOff + <usize>(c * 16));
          const lo16 = i16x8.extend_low_i8x16_s(q16);
          const hi16 = i16x8.extend_high_i8x16_s(q16);
          const dst4 = oOff + (<usize>(c * 16) << 2);
          v128.store(dst4 + 0, f32x4.add(v128.load(dst4 + 0), f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(lo16)), vWSc)));
          v128.store(dst4 + 16, f32x4.add(v128.load(dst4 + 16), f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(lo16)), vWSc)));
          v128.store(dst4 + 32, f32x4.add(v128.load(dst4 + 32), f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_low_i16x8_s(hi16)), vWSc)));
          v128.store(dst4 + 48, f32x4.add(v128.load(dst4 + 48), f32x4.mul(f32x4.convert_i32x4_s(i32x4.extend_high_i16x8_s(hi16)), vWSc)));
        }
      }
    }
  }
}

// T3140.2.1: Add Press et al. (2021) ALiBi linear position bias in place to attention score rows:
//   scores[h * count + t] += slopes[h] * (t - q_pos)  for h in [h0, h1), t in [0, count).
// SIMD128 4-wide loop paired with bit-identical scalar tail.
export function alibi_bias(scores: usize, slopes: usize, q_pos: i32, count: i32, h0: i32, h1: i32): void {
  if (count <= 0 || h1 <= h0) return;
  const count4 = count & ~3;
  const ramp = f32x4(0.0, 1.0, 2.0, 3.0);
  for (let h = h0; h < h1; h++) {
    const slope = load<f32>(slopes + (<usize>h << 2));
    const vSlope = f32x4.splat(slope);
    const row = scores + (<usize>(h * count) << 2);
    let t = 0;
    for (; t < count4; t += 4) {
      const off = <usize>t << 2;
      const dist = f32x4.add(f32x4.splat(<f32>(t - q_pos)), ramp);
      v128.store(row + off, f32x4.add(v128.load(row + off), f32x4.mul(vSlope, dist)));
    }
    for (; t < count; t++) {
      const off = <usize>t << 2;
      store<f32>(row + off, load<f32>(row + off) + slope * <f32>(t - q_pos));
    }
  }
}
