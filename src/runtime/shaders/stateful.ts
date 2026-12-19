// shaders/stateful.ts (T706): LFM2 short-conv, Qwen3.5 delta-net, and output/head gate shaders split from shaders/steps.ts.
import { STEP } from "./common.ts";
import { SIZE_STRUCT } from "./steps.ts";

// T545: an LFM2's convolution layer (convolution.ts and the CPU's short_conv kernel have the rule) for the tokens of a
// block, between its matrix in and its matrix out. The form is llama.cpp's for that layer (src/models/lfm2.cpp: B times
// z, the state before the block put in front of it, ggml_ssm_conv, then C times that; the state the last taps of what
// was put together) and of its ssm_conv shader (ggml-vulkan's ssm_conv.comp, MIT): an invocation an output, a channel
// of a token (the channel the dispatch's x, the token its y), the sum over the taps of the window that ends at its
// token. No line is copied, so no notice stands here. Changed: the state is not put in front of the block's values in
// a buffer of its own; where a window reaches back past the block, it reads the rows the layer went on from. Those rows
// are the CPU's (convolution.ts): taps rows of dim a layer, the oldest token's first, the last the newest's, the
// layer's at conv.at; mixed holds a token's B, C and z (3 dim) a token after another.
// SHORT_CONV: out = C × (taps[0] × h[t - taps + 1] + ... + taps[taps - 1] × h[t]), h = B × z, added in that order as
// the CPU adds them. CONV_STATE, after it: the rows of the layer the last taps tokens' h, the block's own and, for a
// block shorter than the taps, the rows before it (a channel a thread, oldest first: a row read is one not written yet)
const CONV_STRUCT = /* wgsl */ `struct Conv { dim: u32, taps: u32, at: u32, unused: u32 }`;
export const SHORT_CONV = /* wgsl */ `
${CONV_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> mixed: array<f32>;
@group(0) @binding(1) var<storage, read> taps: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> conv: Conv;
@group(0) @binding(5) var<uniform> step: Step;
fn moved(t: i32, c: u32) -> f32 {
  if (t < 0) { return rows[conv.at + u32(i32(conv.taps) + t) * conv.dim + c]; }
  let at = u32(t) * 3u * conv.dim + c;
  return mixed[at] * mixed[at + 2u * conv.dim];
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
  let c = id.x * 64u + i;
  if (id.y >= step.tokens || c >= conv.dim) { return; }
  let first = i32(id.y) + 1 - i32(conv.taps);
  var sum = taps[conv.at + c] * moved(first, c);
  for (var j = 1u; j < conv.taps; j++) {
    sum += taps[conv.at + j * conv.dim + c] * moved(first + i32(j), c);
  }
  out[id.y * conv.dim + c] = mixed[id.y * 3u * conv.dim + conv.dim + c] * sum;
}`;
export const CONV_STATE = /* wgsl */ `
${CONV_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> mixed: array<f32>;
@group(0) @binding(1) var<storage, read_write> rows: array<f32>;
@group(0) @binding(2) var<uniform> conv: Conv;
@group(0) @binding(3) var<uniform> step: Step;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
  let c = id.x * 64u + i;
  if (c >= conv.dim) { return; }
  for (var j = 0u; j < conv.taps; j++) {
    let t = i32(step.tokens + j) - i32(conv.taps);
    var h = 0.0;
    if (t < 0) {
      h = rows[conv.at + (j + step.tokens) * conv.dim + c];
    } else {
      let at = u32(t) * 3u * conv.dim + c;
      h = mixed[at] * mixed[at + 2u * conv.dim];
    }
    rows[conv.at + j * conv.dim + c] = h;
  }
}`;

// ---- T271.2: a Qwen3.5's linear-attention layers (Gated DeltaNet; forward/linear.ts and the CPU's kernels gate,
// convolve and delta_rule have the rule) for the tokens of a block and for a generated token, between the matrix of q,
// k and v (wqkv: mixed, as wide as 2 × keys + the values) with the one of z, and the matrix out. The order of the CPU:
// the two gates of every value head from the normed stream (beta = sigmoid(wb · x), decay = exp(decay × softplus(wa ·
// x + dt_bias))), the causal convolution of mixed with SiLU after it (the layer's rows: the last taps tokens' mixed,
// the oldest first, as the CPU keeps them), the l2 norms of the heads of q and k (HEAD_NORM, with the weights 1 / n and
// 1 / sqrt(n) and an epsilon of 1e-6 / n, as linear.ts has them), the delta rule a value head at a time over the
// layer's state, the norm of every value head (HEAD_NORM), z's gate (SWIGLU: silu(z) × what the rule read), the matrix
// out. What the convolution writes is q, k and v each apart (batch tokens' room each: q's from 0, k's from batch ×
// keys, v's from 2 × batch × keys), so that HEAD_NORM's rows of a token are its heads of q or of k alone.
// DELTA_GATES: a workgroup a value head and a token (the dispatch's x and y), its two sums by the workgroup's tree
// (RMSNORM's), the rest on its first thread: wb and wa are the layer's (gates.at: its first row, place × heads), float32
// as the CPU has them. No public implementation was taken for it (llama.cpp computes them as a graph of its ops).
const GATES_STRUCT = /* wgsl */ `struct Gates { dim: u32, heads: u32, at: u32, unused: u32 }`;
export const DELTA_GATES = /* wgsl */ `
${GATES_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wb: array<f32>;
@group(0) @binding(2) var<storage, read> wa: array<f32>;
@group(0) @binding(3) var<storage, read> dtBias: array<f32>;
@group(0) @binding(4) var<storage, read> decay: array<f32>;
@group(0) @binding(5) var<storage, read_write> work: array<f32>;
@group(0) @binding(6) var<uniform> gates: Gates;
@group(0) @binding(7) var<uniform> step: Step;
var<workgroup> partial: array<f32, 64>;
var<workgroup> partialA: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) t: u32) {
  if (id.y >= step.tokens) { return; }
  let h = id.x;
  let row = (gates.at + h) * gates.dim;
  let input = id.y * gates.dim;
  var b = 0.0;
  var a = 0.0;
  for (var i = t; i < gates.dim; i += 64u) {
    b += wb[row + i] * x[input + i];
    a += wa[row + i] * x[input + i];
  }
  partial[t] = b;
  partialA[t] = a;
  workgroupBarrier();
  for (var half = 32u; half > 0u; half >>= 1u) {
    if (t < half) {
      partial[t] += partial[t + half];
      partialA[t] += partialA[t + half];
    }
    workgroupBarrier();
  }
  if (t == 0u) {
    let s = partialA[0] + dtBias[gates.at + h];
    let softplus = select(log(1.0 + exp(s)), s, s > 20.0);
    let out = id.y * 2u * gates.heads;
    work[out + h] = 1.0 / (1.0 + exp(-partial[0]));
    work[out + gates.heads + h] = exp(decay[gates.at + h] * softplus);
  }
}`;
// DELTA_CONV: out = silu(taps[0] × m[t - taps + 1] + ... + taps[taps - 1] × m[t]), a channel of mixed a thread (the
// dispatch's x) and a token its y, added in that order as the CPU's convolve adds them; where the window reaches back
// past the block it reads the layer's rows (SHORT_CONV's form above). DELTA_CONV_STATE after it: the rows of the layer
// the last taps tokens' mixed, the block's own and, for a block shorter than the taps, the rows before it (CONV_STATE's)
const DELTA_CONV_STRUCT = /* wgsl */ `struct Conv { n: u32, taps: u32, at: u32, keys: u32, batch: u32, unused0: u32, unused1: u32, unused2: u32 }`;
export const DELTA_CONV = /* wgsl */ `
${DELTA_CONV_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> mixed: array<f32>;
@group(0) @binding(1) var<storage, read> taps: array<f32>;
@group(0) @binding(2) var<storage, read> rows: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> conv: Conv;
@group(0) @binding(5) var<uniform> step: Step;
fn moved(t: i32, c: u32) -> f32 {
  if (t < 0) { return rows[conv.at + u32(i32(conv.taps) + t) * conv.n + c]; }
  return mixed[u32(t) * conv.n + c];
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
  let c = id.x * 64u + i;
  let token = id.y;
  if (token >= step.tokens || c >= conv.n) { return; }
  let first = i32(token) + 1 - i32(conv.taps);
  var sum = taps[conv.at + c] * moved(first, c);
  for (var j = 1u; j < conv.taps; j++) {
    sum += taps[conv.at + j * conv.n + c] * moved(first + i32(j), c);
  }
  let value = sum / (1.0 + exp(-sum));
  let keys = conv.keys;
  if (c < keys) {
    out[token * keys + c] = value;
  } else if (c < 2u * keys) {
    out[(conv.batch + token) * keys + c - keys] = value;
  } else {
    out[2u * conv.batch * keys + token * (conv.n - 2u * keys) + c - 2u * keys] = value;
  }
}`;
export const DELTA_CONV_STATE = /* wgsl */ `
${DELTA_CONV_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> mixed: array<f32>;
@group(0) @binding(1) var<storage, read_write> rows: array<f32>;
@group(0) @binding(2) var<uniform> conv: Conv;
@group(0) @binding(3) var<uniform> step: Step;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) i: u32) {
  let c = id.x * 64u + i;
  if (c >= conv.n) { return; }
  for (var j = 0u; j < conv.taps; j++) {
    let t = i32(step.tokens + j) - i32(conv.taps);
    var h = 0.0;
    if (t < 0) {
      h = rows[conv.at + (j + step.tokens) * conv.n + c];
    } else {
      h = mixed[u32(t) * conv.n + c];
    }
    rows[conv.at + j * conv.n + c] = h;
  }
}`;
// DELTA_NET: the delta rule, a workgroup a value head (the dispatch's x) and a thread a column of its state (a value
// of the head's v: DELTA_THREADS of them, the value_dim of a model at the most), the column of the state in the
// thread's own memory for the tokens of the block, which it goes through in turn (a token's state is what the next one
// reads); q and k of the key head the value head reads (h / (value heads / key heads), Hugging Face's order) in the
// workgroup's memory. For each token, with beta and decay its gates: delta = (v - Σ k[i] × (S[i] × decay)) × beta, then
// S[i] = S[i] × decay + k[i] × delta and out = Σ q[i] × S[i], each sum in i's order as the CPU's delta_rule adds it.
// The state is the CPU's (forward/linear.ts: a matrix of key_dim rows of value_dim a value head, a layer's after
// another, place by place from delta.at), so that it goes up and comes back as the CPU keeps it.
// The form is llama.cpp's gated_delta_net.wgsl (a workgroup a head, a thread a column of the state in its own array,
// q and k in the workgroup's memory, the tokens a loop inside, the state written once after them). Changed: the state's
// column lies in rows of value_dim (the CPU's, where llama.cpp's is the column's own row), the decay is a factor of the
// gates (the CPU's exp, not llama.cpp's log), the decay multiplies the state inside the first sum as the CPU's does, no
// KDA and no snapshots of earlier tokens, q's scale is in its norm (linear.ts), and q, k and v are where DELTA_CONV
// writes them; a key dim and a value dim of DELTA_THREADS at the most (forward/gpuside.ts keeps a model of others on the
// CPU). From https://github.com/ggml-org/llama.cpp, ggml/src/ggml-webgpu/wgsl-shaders/gated_delta_net.wgsl, commit
// 2a667032, under the MIT License:
export const DELTA_THREADS = 128;
/*! Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
 * documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
 * persons to whom the Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
 * Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
 * WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */
export const DELTA_NET = /* wgsl */ `
struct Delta { keyHeads: u32, valueHeads: u32, keyDim: u32, valueDim: u32, batch: u32, at: u32, unused0: u32, unused1: u32 }
${STEP}
@group(0) @binding(0) var<storage, read> conv: array<f32>;
@group(0) @binding(1) var<storage, read> work: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> delta: Delta;
@group(0) @binding(5) var<uniform> step: Step;
var<workgroup> sh_q: array<f32, ${DELTA_THREADS}>;
var<workgroup> sh_k: array<f32, ${DELTA_THREADS}>;
@compute @workgroup_size(${DELTA_THREADS})
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) col: u32) {
  let h = id.x;
  let kd = delta.keyDim;
  let vd = delta.valueDim;
  let keys = delta.keyHeads * kd;
  let read = delta.valueHeads * vd;
  let key = h / (delta.valueHeads / delta.keyHeads);
  let base = delta.at + h * kd * vd + col;
  let live = col < vd;
  var s: array<f32, ${DELTA_THREADS}>;
  if (live) {
    for (var i = 0u; i < kd; i++) { s[i] = state[base + i * vd]; }
  }
  for (var t = 0u; t < step.tokens; t++) {
    if (col < kd) {
      sh_q[col] = conv[t * keys + key * kd + col];
      sh_k[col] = conv[(delta.batch + t) * keys + key * kd + col];
    }
    workgroupBarrier();
    if (live) {
      let gates = t * 2u * delta.valueHeads;
      let beta = work[gates + h];
      let decay = work[gates + delta.valueHeads + h];
      var kv = 0.0;
      for (var i = 0u; i < kd; i++) { kv += sh_k[i] * (s[i] * decay); }
      let d = (conv[2u * delta.batch * keys + t * read + h * vd + col] - kv) * beta;
      var attn = 0.0;
      for (var i = 0u; i < kd; i++) {
        s[i] = s[i] * decay + sh_k[i] * d;
        attn += sh_q[i] * s[i];
      }
      out[t * read + h * vd + col] = attn;
    }
    workgroupBarrier();
  }
  if (live) {
    for (var i = 0u; i < kd; i++) { state[base + i * vd] = s[i]; }
  }
}`;
// T271.2: a Qwen3.5's gate of the attention's output (its full-attention layers: a matrix wg of the same input as q,
// k and v), x = x / (1 + exp(-g)) value by value as the CPU's gate kernel has it, for every token (the dispatch's y):
// SWIGLU's frame above
export const OUTPUT_GATE = /* wgsl */ `
${SIZE_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<uniform> size: Size;
@group(0) @binding(3) var<uniform> step: Step;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = id.x * 64u + t;
  if (id.y >= step.tokens || i >= size.n) { return; }
  let at = id.y * size.n + i;
  x[at] = x[at] / (1.0 + exp(-g[at]));
}`;

// T344: a Spark-X2.5's gate of each head of the attention's output (head_gate: a matrix of a row a head, of the same
// input as q, k and v), x = x / (1 + exp(-g)) with g the value of x's head, as the CPU has it (forward/attention.ts
// widens a head's value over the head and calls the gate kernel): OUTPUT_GATE's frame above, the gates of a token
// size.n / size.head after another's
export const HEAD_GATE = /* wgsl */ `
struct HeadGate { n: u32, head: u32, unused0: u32, unused1: u32 }
${STEP}
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<uniform> size: HeadGate;
@group(0) @binding(3) var<uniform> step: Step;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) t: u32) {
  let i = id.x * 64u + t;
  if (id.y >= step.tokens || i >= size.n) { return; }
  let at = id.y * size.n + i;
  x[at] = x[at] / (1.0 + exp(-g[id.y * (size.n / size.head) + i / size.head]));
}`;

// T3139.2.1: Mamba-2 State Space Duality (SSD) single-token recurrent scan step.
// One thread per (head, channel) updates state[h, p, 0..state_dim-1] in place and writes y[h, p] + D[h] * x[h, p].
export const MAMBA2_STEP = /* wgsl */ `
struct Mamba2Params {
  n_heads: u32,
  head_dim: u32,
  state_dim: u32,
  n_groups: u32,
}
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
@group(0) @binding(2) var<storage, read> c_in: array<f32>;
@group(0) @binding(3) var<storage, read> dt_in: array<f32>;
@group(0) @binding(4) var<storage, read> a_log: array<f32>;
@group(0) @binding(5) var<storage, read> skip_d: array<f32>;
@group(0) @binding(6) var<storage, read_write> state: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(8) var<uniform> p: Mamba2Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  let total = p.n_heads * p.head_dim;
  if (idx >= total) { return; }
  let h = idx / p.head_dim;
  let heads_per_group = max(1u, p.n_heads / max(1u, p.n_groups));
  let g = h / heads_per_group;
  let dt_h = dt_in[h];
  let da = exp(clamp(dt_h * a_log[h], -80.0, 80.0));
  let x_val = x_in[idx];
  let dt_x = dt_h * x_val;
  let s_base = idx * p.state_dim;
  let g_base = g * p.state_dim;
  var acc = 0.0;
  for (var n = 0u; n < p.state_dim; n++) {
    let s_next = da * state[s_base + n] + dt_x * b_in[g_base + n];
    state[s_base + n] = s_next;
    acc += s_next * c_in[g_base + n];
  }
  out_buf[idx] = acc + skip_d[h] * x_val;
}`;

export function mamba2StepParams(
  nHeads: number,
  headDim: number,
  stateDim: number,
  nGroups = 1,
): Uint32Array<ArrayBuffer> {
  if (!Number.isSafeInteger(nHeads) || nHeads < 1) throw new Error(`mamba2StepParams: invalid nHeads (${String(nHeads)})`);
  if (!Number.isSafeInteger(headDim) || headDim < 1) throw new Error(`mamba2StepParams: invalid headDim (${String(headDim)})`);
  if (!Number.isSafeInteger(stateDim) || stateDim < 1) throw new Error(`mamba2StepParams: invalid stateDim (${String(stateDim)})`);
  if (!Number.isSafeInteger(nGroups) || nGroups < 1 || nHeads % nGroups !== 0) {
    throw new Error(`mamba2StepParams: nHeads (${nHeads}) must be divisible by positive nGroups (${String(nGroups)})`);
  }
  return new Uint32Array([nHeads, headDim, stateDim, nGroups]);
}

// ---------------------------------------------------------------------------
// T3160.2.2: Unified O(1) recurrent state-update descriptors & dispatch metadata
// across Mamba-2, RWKV-7, and LFM3 matching `src/python/engine/stateful_runtime.py`.
// ---------------------------------------------------------------------------

export type RecurrentFamilyKind = "mamba2" | "rwkv7" | "lfm3";

export const RECURRENT_FAMILY_KINDS: readonly RecurrentFamilyKind[] = ["mamba2", "rwkv7", "lfm3"];

export interface RecurrentBindingSpec {
  readonly binding: number;
  readonly name: string;
  readonly access: "read" | "read_write" | "uniform";
}

export interface RecurrentStateSpec {
  readonly familyKind: RecurrentFamilyKind;
  readonly shaderKey: "MAMBA2_STEP" | "WKV7_STEP" | "SHORT_CONV";
  readonly stateShaderKey: "CONV_STATE" | null;
  readonly entryPoint: "main";
  readonly workgroupSize: number;
  readonly bindingCount: number;
  readonly stateBinding: number;
  readonly paramsU32Len: number;
  readonly kvCacheBytes: 0;
  readonly stateLayout: readonly string[];
  readonly bindings: readonly RecurrentBindingSpec[];
}

export type RecurrentStepConfig =
  | {
      readonly familyKind: "mamba2";
      readonly nLayers: number;
      readonly nHeads: number;
      readonly headDim: number;
      readonly stateDim: number;
      readonly nGroups?: number;
      readonly convKernel?: number;
    }
  | {
      readonly familyKind: "rwkv7";
      readonly nLayers: number;
      readonly dim: number;
      readonly nHeads: number;
      readonly headDim: number;
    }
  | {
      readonly familyKind: "lfm3";
      readonly nLayers: number;
      readonly dim: number;
      readonly taps: number;
      readonly at?: number;
      readonly tokens?: number;
    };

export interface RecurrentDispatchPlan {
  readonly familyKind: RecurrentFamilyKind;
  readonly shaderKey: "MAMBA2_STEP" | "WKV7_STEP" | "SHORT_CONV";
  readonly stateShaderKey: "CONV_STATE" | null;
  readonly workgroups: readonly [number, number, number];
  readonly stateWorkgroups: readonly [number, number, number] | null;
  readonly params: Uint32Array<ArrayBuffer>;
  readonly stateBytesPerLayer: number;
  readonly totalStateBytes: number;
  readonly kvCacheBytes: 0;
}

function assertPositiveSafeInt(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label}: expected positive safe integer, got (${String(value)})`);
  }
}

function assertNonNegativeSafeInt(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label}: expected non-negative safe integer, got (${String(value)})`);
  }
}

export function shortConvParams(dim: number, taps: number, at = 0): Uint32Array<ArrayBuffer> {
  assertPositiveSafeInt(dim, "shortConvParams.dim");
  assertPositiveSafeInt(taps, "shortConvParams.taps");
  assertNonNegativeSafeInt(at, "shortConvParams.at");
  return new Uint32Array([dim, taps, at, 0]);
}

export function rwkv7StepParams(nHeads: number, headDim: number): Uint32Array<ArrayBuffer> {
  assertPositiveSafeInt(nHeads, "rwkv7StepParams.nHeads");
  assertPositiveSafeInt(headDim, "rwkv7StepParams.headDim");
  return new Uint32Array([nHeads, headDim, 0, 0]);
}

export const RECURRENT_STATE_SPECS: Readonly<Record<RecurrentFamilyKind, RecurrentStateSpec>> = {
  mamba2: {
    familyKind: "mamba2",
    shaderKey: "MAMBA2_STEP",
    stateShaderKey: null,
    entryPoint: "main",
    workgroupSize: 64,
    bindingCount: 9,
    stateBinding: 6,
    paramsU32Len: 4,
    kvCacheBytes: 0,
    stateLayout: ["conv_state", "ssm_state"],
    bindings: [
      { binding: 0, name: "x_in", access: "read" },
      { binding: 1, name: "b_in", access: "read" },
      { binding: 2, name: "c_in", access: "read" },
      { binding: 3, name: "dt_in", access: "read" },
      { binding: 4, name: "a_log", access: "read" },
      { binding: 5, name: "skip_d", access: "read" },
      { binding: 6, name: "state", access: "read_write" },
      { binding: 7, name: "out_buf", access: "read_write" },
      { binding: 8, name: "p", access: "uniform" },
    ],
  },
  rwkv7: {
    familyKind: "rwkv7",
    shaderKey: "WKV7_STEP",
    stateShaderKey: null,
    entryPoint: "main",
    workgroupSize: 64,
    bindingCount: 9,
    stateBinding: 0,
    paramsU32Len: 4,
    kvCacheBytes: 0,
    stateLayout: ["att_x_prev", "wkv_state", "ffn_x_prev"],
    bindings: [
      { binding: 0, name: "state", access: "read_write" },
      { binding: 1, name: "w", access: "read" },
      { binding: 2, name: "kk", access: "read" },
      { binding: 3, name: "a_vec", access: "read" },
      { binding: 4, name: "v", access: "read" },
      { binding: 5, name: "k_tilde", access: "read" },
      { binding: 6, name: "r", access: "read" },
      { binding: 7, name: "y", access: "read_write" },
      { binding: 8, name: "params", access: "uniform" },
    ],
  },
  lfm3: {
    familyKind: "lfm3",
    shaderKey: "SHORT_CONV",
    stateShaderKey: "CONV_STATE",
    entryPoint: "main",
    workgroupSize: 64,
    bindingCount: 6,
    stateBinding: 2,
    paramsU32Len: 4,
    kvCacheBytes: 0,
    stateLayout: ["conv_state"],
    bindings: [
      { binding: 0, name: "mixed", access: "read" },
      { binding: 1, name: "taps", access: "read" },
      { binding: 2, name: "rows", access: "read" },
      { binding: 3, name: "out", access: "read_write" },
      { binding: 4, name: "conv", access: "uniform" },
      { binding: 5, name: "step", access: "uniform" },
    ],
  },
};

export function getRecurrentStateSpec(familyKind: RecurrentFamilyKind): RecurrentStateSpec {
  return RECURRENT_STATE_SPECS[familyKind];
}

export function recurrentStateBytes(cfg: RecurrentStepConfig): number {
  assertPositiveSafeInt(cfg.nLayers, "recurrentStateBytes.nLayers");
  if (cfg.familyKind === "mamba2") {
    const nGroups = cfg.nGroups ?? 1;
    const convKernel = cfg.convKernel ?? 4;
    assertPositiveSafeInt(cfg.nHeads, "recurrentStateBytes.nHeads");
    assertPositiveSafeInt(cfg.headDim, "recurrentStateBytes.headDim");
    assertPositiveSafeInt(cfg.stateDim, "recurrentStateBytes.stateDim");
    assertPositiveSafeInt(nGroups, "recurrentStateBytes.nGroups");
    assertPositiveSafeInt(convKernel, "recurrentStateBytes.convKernel");
    if (cfg.nHeads % nGroups !== 0) {
      throw new Error(`recurrentStateBytes: nHeads (${cfg.nHeads}) must be divisible by nGroups (${nGroups})`);
    }
    const dInner = cfg.nHeads * cfg.headDim;
    const convDim = dInner + 2 * nGroups * cfg.stateDim;
    const convStateLen = Math.max(0, convKernel - 1);
    const perLayer = (convStateLen * convDim + dInner * cfg.stateDim) * 4;
    return cfg.nLayers * perLayer;
  }
  if (cfg.familyKind === "rwkv7") {
    assertPositiveSafeInt(cfg.dim, "recurrentStateBytes.dim");
    assertPositiveSafeInt(cfg.nHeads, "recurrentStateBytes.nHeads");
    assertPositiveSafeInt(cfg.headDim, "recurrentStateBytes.headDim");
    const perLayer = (2 * cfg.dim + cfg.nHeads * cfg.headDim * cfg.headDim) * 4;
    return cfg.nLayers * perLayer;
  }
  assertPositiveSafeInt(cfg.dim, "recurrentStateBytes.dim");
  assertPositiveSafeInt(cfg.taps, "recurrentStateBytes.taps");
  const perLayer = Math.max(0, cfg.taps - 1) * cfg.dim * 4;
  return cfg.nLayers * perLayer;
}

export function planRecurrentStep(cfg: RecurrentStepConfig): RecurrentDispatchPlan {
  const spec = RECURRENT_STATE_SPECS[cfg.familyKind];
  const totalStateBytes = recurrentStateBytes(cfg);
  const stateBytesPerLayer = totalStateBytes / cfg.nLayers;
  if (cfg.familyKind === "mamba2") {
    const nGroups = cfg.nGroups ?? 1;
    const params = mamba2StepParams(cfg.nHeads, cfg.headDim, cfg.stateDim, nGroups);
    const totalThreads = cfg.nHeads * cfg.headDim;
    return {
      familyKind: "mamba2",
      shaderKey: "MAMBA2_STEP",
      stateShaderKey: null,
      workgroups: [Math.ceil(totalThreads / spec.workgroupSize), 1, 1],
      stateWorkgroups: null,
      params,
      stateBytesPerLayer,
      totalStateBytes,
      kvCacheBytes: 0,
    };
  }
  if (cfg.familyKind === "rwkv7") {
    const params = rwkv7StepParams(cfg.nHeads, cfg.headDim);
    const totalThreads = cfg.nHeads * cfg.headDim;
    return {
      familyKind: "rwkv7",
      shaderKey: "WKV7_STEP",
      stateShaderKey: null,
      workgroups: [Math.ceil(totalThreads / spec.workgroupSize), 1, 1],
      stateWorkgroups: null,
      params,
      stateBytesPerLayer,
      totalStateBytes,
      kvCacheBytes: 0,
    };
  }
  const tokens = cfg.tokens ?? 1;
  assertPositiveSafeInt(tokens, "planRecurrentStep.tokens");
  const params = shortConvParams(cfg.dim, cfg.taps, cfg.at ?? 0);
  const xGroups = Math.ceil(cfg.dim / spec.workgroupSize);
  return {
    familyKind: "lfm3",
    shaderKey: "SHORT_CONV",
    stateShaderKey: "CONV_STATE",
    workgroups: [xGroups, tokens, 1],
    stateWorkgroups: [xGroups, 1, 1],
    params,
    stateBytesPerLayer,
    totalStateBytes,
    kvCacheBytes: 0,
  };
}
