// kernel/stateful.ts (T356): the layers that carry a state from token to token and not a cache of keys and values:
// Qwen3.5's (gate, convolve, delta_rule) and LFM2's (short_conv).

import { fexp, hsum, vexp } from "./math";

// ------------------------------------------------------------------------ Qwen3.5's hybrid attention (T229)
// The three things of engine/model.py's linear_attention() and of its gated full attention that no kernel of the
// other files does. Everything else of those layers is a matmul, rms_norm (the l2 norm of the heads of q and k too: src/runtime/forward/engine.ts),
// swiglu (the norm's gate) or add.

// out[j] = x[j] * sigmoid(g[j]): what a full-attention layer read, through its gate
export function gate(out: usize, x: usize, g: usize, n: i32): void {
  const one = f32x4.splat(1.0);
  let j = 0;
  for (; j + 4 <= n; j += 4) {
    const o = <usize>j << 2;
    v128.store(out + o, f32x4.div(v128.load(x + o), f32x4.add(one, vexp(f32x4.neg(v128.load(g + o))))));
  }
  for (; j < n; j++) {
    const o = <usize>j << 2;
    store<f32>(out + o, load<f32>(x + o) / (<f32>1.0 + fexp(-load<f32>(g + o))));
  }
}

// taps[0][c] * rows[0][c] + ... + taps[count - 1][c] * rows[count - 1][c] for the four channels at byte o and for the
// one, added in that order as NumPy adds them: the causal convolution of convolve() and short_conv()
// @ts-ignore: decorator
@inline function tapsOf(taps: usize, rows: usize, o: usize, stride: usize, count: i32): v128 {
  let acc = f32x4.mul(v128.load(taps + o), v128.load(rows + o));
  for (let j = 1; j < count; j++) {
    const at = <usize>j * stride + o;
    acc = f32x4.add(acc, f32x4.mul(v128.load(taps + at), v128.load(rows + at)));
  }
  return acc;
}
// @ts-ignore: decorator
@inline function tapOne(taps: usize, rows: usize, o: usize, stride: usize, count: i32): f32 {
  let acc = load<f32>(taps + o) * load<f32>(rows + o);
  for (let j = 1; j < count; j++) {
    const at = <usize>j * stride + o;
    acc += load<f32>(taps + at) * load<f32>(rows + at);
  }
  return acc;
}

// out[c] = silu(taps[0][c] * rows[0][c] + ... + taps[count - 1][c] * rows[count - 1][c]): the causal convolution of a
// Gated DeltaNet layer, each of the n channels with its own taps over the last count tokens (rows: the oldest first,
// this token's last; both (count, n) row-major), added in that order as NumPy adds them, and SiLU after it
export function convolve(out: usize, taps: usize, rows: usize, n: i32, count: i32): void {
  const one = f32x4.splat(1.0);
  const stride = <usize>n << 2;
  let c = 0;
  for (; c + 4 <= n; c += 4) {
    const o = <usize>c << 2;
    const acc = tapsOf(taps, rows, o, stride, count);
    v128.store(out + o, f32x4.div(acc, f32x4.add(one, vexp(f32x4.neg(acc)))));
  }
  for (; c < n; c++) {
    const o = <usize>c << 2;
    const acc = tapOne(taps, rows, o, stride, count);
    store<f32>(out + o, acc / (<f32>1.0 + fexp(-acc)));
  }
}

// T260, an LFM2's convolution layer: what engine/model.py's short_convolution() does between its two matmuls. b: what
// the matrix in gave, 3 n values (the gate B, the gate C, and z, one after another). rows: the layer's state, count rows
// of n values, the oldest token's first; the last is this token's and is written here, B * z. Then
// out[c] = C[c] * (taps[0][c] * rows[0][c] + ... + taps[count - 1][c] * rows[count - 1][c]), added in that order as
// NumPy adds them: the causal convolution of each channel with its own taps, and no activation (count is 2 or more)
export function short_conv(out: usize, taps: usize, rows: usize, b: usize, n: i32, count: i32): void {
  const stride = <usize>n << 2;
  const newest = rows + <usize>(count - 1) * stride, gate = b + stride, z = gate + stride;
  let c = 0;
  for (; c + 4 <= n; c += 4) {
    const o = <usize>c << 2;
    v128.store(newest + o, f32x4.mul(v128.load(b + o), v128.load(z + o)));
    const acc = tapsOf(taps, rows, o, stride, count);
    v128.store(out + o, f32x4.mul(v128.load(gate + o), acc));
  }
  for (; c < n; c++) {
    const o = <usize>c << 2;
    store<f32>(newest + o, load<f32>(b + o) * load<f32>(z + o));
    const acc = tapOne(taps, rows, o, stride, count);
    store<f32>(out + o, load<f32>(gate + o) * acc);
  }
}

// One token of the gated delta rule (engine/layers.py's delta_rule) for the value heads h0..h1 of vh: the software threads
// take heads as they take rows of a matmul, and every head is computed alone, the same whatever the range.
//   S' = S * decay, delta = (v - k S') * beta, next = S' + k (outer) delta, out = q next
// state, next: a matrix (kd, vd) a value head, row-major, the heads one after another. The new state is written at
// next and state is left as it was: a phase that is run again (T120: a software thread stopped in it) computes the
// same from the same. c: the token's q (kh heads of kd), k (the same) and v (vh heads of vd) one after another, q and
// k normalized already; value head h reads key head h / (vh / kh). work: beta of every value head, then decay of
// every value head, then room for vd floats a value head (its delta). out: vd floats a value head.
export function delta_rule(out: usize, state: usize, next: usize, c: usize, work: usize, kh: i32, kd: i32, vd: i32, vh: i32, h0: i32, h1: i32): void {
  const each = vh / kh, vd4 = vd & ~3;
  const row = <usize>vd << 2, head = <usize>kd * row;
  for (let h = h0; h < h1; h++) {
    const key = h / each;
    const q = c + ((<usize>key * <usize>kd) << 2), k = c + ((<usize>(kh + key) * <usize>kd) << 2);
    const v = c + ((<usize>(2 * kh) * <usize>kd) << 2) + <usize>h * row;
    const beta = load<f32>(work + (<usize>h << 2)), decay = load<f32>(work + (<usize>(vh + h) << 2));
    const delta = work + (<usize>(2 * vh) << 2) + <usize>h * row;
    const from = state + <usize>h * head, to = next + <usize>h * head, o = out + <usize>h * row;
    const decays = f32x4.splat(decay), betas = f32x4.splat(beta);
    // delta = (v - k S') * beta: k S' is the sum over the rows i of k[i] * S'[i]
    for (let j = 0; j < vd; j++) store<f32>(delta + (<usize>j << 2), 0);
    for (let i = 0; i < kd; i++) {
      const ki = load<f32>(k + (<usize>i << 2)), kis = f32x4.splat(ki), at = from + <usize>i * row;
      let j = 0;
      for (; j < vd4; j += 4) {
        const p = <usize>j << 2;
        v128.store(delta + p, f32x4.add(v128.load(delta + p), f32x4.mul(kis, f32x4.mul(v128.load(at + p), decays))));
      }
      for (; j < vd; j++) {
        const p = <usize>j << 2;
        store<f32>(delta + p, load<f32>(delta + p) + ki * (load<f32>(at + p) * decay));
      }
    }
    let j = 0;
    for (; j < vd4; j += 4) {
      const p = <usize>j << 2;
      v128.store(delta + p, f32x4.mul(f32x4.sub(v128.load(v + p), v128.load(delta + p)), betas));
      v128.store(o + p, f32x4.splat(0));
    }
    for (; j < vd; j++) {
      const p = <usize>j << 2;
      store<f32>(delta + p, (load<f32>(v + p) - load<f32>(delta + p)) * beta);
      store<f32>(o + p, 0);
    }
    // next = S' + k (outer) delta, and what q reads of it
    for (let i = 0; i < kd; i++) {
      const ki = load<f32>(k + (<usize>i << 2)), qi = load<f32>(q + (<usize>i << 2));
      const kis = f32x4.splat(ki), qis = f32x4.splat(qi), at = from + <usize>i * row, into = to + <usize>i * row;
      j = 0;
      for (; j < vd4; j += 4) {
        const p = <usize>j << 2;
        const s = f32x4.add(f32x4.mul(v128.load(at + p), decays), f32x4.mul(kis, v128.load(delta + p)));
        v128.store(into + p, s);
        v128.store(o + p, f32x4.add(v128.load(o + p), f32x4.mul(qis, s)));
      }
      for (; j < vd; j++) {
        const p = <usize>j << 2;
        const s = load<f32>(at + p) * decay + ki * load<f32>(delta + p);
        store<f32>(into + p, s);
        store<f32>(o + p, load<f32>(o + p) + qi * s);
      }
    }
  }
}

// T961.2.1: One token of RWKV-7 (Goose) Generalized Delta Rule Time-Mixing per head:
//   sa[i] = sum_j S[i, j] * kk[j]
//   next[i, j] = S[i, j] * w[j] - sa[i] * (kk[j] * a[j]) + v[i] * k[j]
//   out[i] = sum_j next[i, j] * r[j]
// state, next: (n_heads, head_dim, head_dim) row-major float32; r, w, k, v, kk, a, out: (n_heads, head_dim) float32.
export function rwkv7_wkv(
  out: usize,
  state: usize,
  next: usize,
  r: usize,
  w: usize,
  k: usize,
  v: usize,
  kk: usize,
  a: usize,
  n_heads: i32,
  head_dim: i32,
): void {
  const hd4 = head_dim & ~3;
  const rowBytes = <usize>head_dim << 2;
  const headBytes = <usize>head_dim * rowBytes;
  for (let h = 0; h < n_heads; h++) {
    const vecOff = <usize>h * rowBytes;
    const matOff = <usize>h * headBytes;
    const rH = r + vecOff, wH = w + vecOff, kH = k + vecOff, vH = v + vecOff;
    const kkH = kk + vecOff, aH = a + vecOff, outH = out + vecOff;
    for (let i = 0; i < head_dim; i++) {
      const rowFrom = state + matOff + <usize>i * rowBytes;
      const rowTo = next + matOff + <usize>i * rowBytes;
      // sa = sum_j S[i, j] * kk[j]
      let saVec = f32x4.splat(0.0);
      let j = 0;
      for (; j < hd4; j += 4) {
        const p = <usize>j << 2;
        saVec = f32x4.add(saVec, f32x4.mul(v128.load(rowFrom + p), v128.load(kkH + p)));
      }
      let sa: f32 = f32x4.extract_lane(saVec, 0) + f32x4.extract_lane(saVec, 1)
                  + f32x4.extract_lane(saVec, 2) + f32x4.extract_lane(saVec, 3);
      for (; j < head_dim; j++) {
        const p = <usize>j << 2;
        sa += load<f32>(rowFrom + p) * load<f32>(kkH + p);
      }

      const vi = load<f32>(vH + (<usize>i << 2));
      const saSplat = f32x4.splat(sa);
      const viSplat = f32x4.splat(vi);
      let yVec = f32x4.splat(0.0);
      j = 0;
      for (; j < hd4; j += 4) {
        const p = <usize>j << 2;
        const sPrev = v128.load(rowFrom + p);
        const wVec = v128.load(wH + p);
        const kkVec = v128.load(kkH + p);
        const aVec = v128.load(aH + p);
        const kVec = v128.load(kH + p);
        const rVec = v128.load(rH + p);
        const sNew = f32x4.add(
          f32x4.sub(f32x4.mul(sPrev, wVec), f32x4.mul(saSplat, f32x4.mul(kkVec, aVec))),
          f32x4.mul(viSplat, kVec),
        );
        v128.store(rowTo + p, sNew);
        yVec = f32x4.add(yVec, f32x4.mul(sNew, rVec));
      }
      let yi: f32 = f32x4.extract_lane(yVec, 0) + f32x4.extract_lane(yVec, 1)
                  + f32x4.extract_lane(yVec, 2) + f32x4.extract_lane(yVec, 3);
      for (; j < head_dim; j++) {
        const p = <usize>j << 2;
        const sNew = load<f32>(rowFrom + p) * load<f32>(wH + p)
                   - sa * (load<f32>(kkH + p) * load<f32>(aH + p))
                   + vi * load<f32>(kH + p);
        store<f32>(rowTo + p, sNew);
        yi += sNew * load<f32>(rH + p);
      }
      store<f32>(outH + (<usize>i << 2), yi);
    }
  }
}

// T3140.2.1: One token of Mamba-2 State Space Duality (SSD) selective scan per head:
//   dA[h] = exp(a[h] * dt[h])
//   next[h, p, n] = state[h, p, n] * dA[h] + (dt[h] * x[h, p]) * b[g, n]
//   out[h, p] = sum_n(next[h, p, n] * c[g, n]) + d_skip[h] * x[h, p]
// where g = h / (n_heads / n_groups). state and next may alias for in-place updates.
export function mamba2_scan(
  out: usize,
  state: usize,
  next: usize,
  x: usize,
  b: usize,
  c: usize,
  dt: usize,
  a: usize,
  d_skip: usize,
  n_heads: i32,
  head_dim: i32,
  state_size: i32,
  n_groups: i32,
): void {
  if (n_heads <= 0 || head_dim <= 0 || state_size <= 0 || n_groups <= 0) return;
  const headsPerGroup = n_heads / n_groups;
  const ss4 = state_size & ~3;
  const ssBytes: usize = <usize>state_size << 2;
  const hdBytes: usize = <usize>head_dim << 2;
  const headStateBytes: usize = <usize>head_dim * ssBytes;
  for (let h = 0; h < n_heads; h++) {
    const g = headsPerGroup > 0 ? h / headsPerGroup : 0;
    const hOff = <usize>h << 2;
    const dtH = load<f32>(dt + hOff);
    const dA = fexp(load<f32>(a + hOff) * dtH);
    const dSkipH = load<f32>(d_skip + hOff);
    const vDA = f32x4.splat(dA);

    const bG = b + <usize>g * ssBytes;
    const cG = c + <usize>g * ssBytes;
    const xH = x + <usize>h * hdBytes;
    const outH = out + <usize>h * hdBytes;
    const sFromH = state + <usize>h * headStateBytes;
    const sToH = next + <usize>h * headStateBytes;

    for (let p = 0; p < head_dim; p++) {
      const pOff = <usize>p << 2;
      const xp = load<f32>(xH + pOff);
      const dx = dtH * xp;
      const vDx = f32x4.splat(dx);
      const rowFrom = sFromH + <usize>p * ssBytes;
      const rowTo = sToH + <usize>p * ssBytes;

      let acc = f32x4.splat(0.0);
      let n = 0;
      for (; n < ss4; n += 4) {
        const off = <usize>n << 2;
        const sNew = f32x4.add(
          f32x4.mul(v128.load(rowFrom + off), vDA),
          f32x4.mul(vDx, v128.load(bG + off)),
        );
        v128.store(rowTo + off, sNew);
        acc = f32x4.add(acc, f32x4.mul(sNew, v128.load(cG + off)));
      }
      let yp: f32 = hsum(acc);
      for (; n < state_size; n++) {
        const off = <usize>n << 2;
        const sNew = load<f32>(rowFrom + off) * dA + dx * load<f32>(bG + off);
        store<f32>(rowTo + off, sNew);
        yp += sNew * load<f32>(cG + off);
      }
      store<f32>(outH + pOff, yp + dSkipH * xp);
    }
  }
}
