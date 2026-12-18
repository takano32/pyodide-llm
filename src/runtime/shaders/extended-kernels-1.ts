// shaders/extended-kernels-1.ts (T3087): Standalone TypeScript wiring for the first batch of
// extended WebGPU compute kernels from src/python/engine/gpu_extended_shaders.py:
// - depthwise_causal_conv1d (LFM2/LFM3/Mamba2)
// - wkv7_step (RWKV-7 Generalized Delta Rule)
// - bitnet_ternary_dequant_dot (BitNet 2-bit packed ternary dequant-dot)
//
// Deliberately standalone (no edits to shared index/bundle files) to avoid conflicts with T3088.

export type ExtendedKernel1Name =
  | "depthwise_causal_conv1d"
  | "wkv7_step"
  | "bitnet_ternary_dequant_dot";

export type ExtendedKernelBufferType = "read-only-storage" | "storage" | "uniform";

export interface ExtendedKernelBindingSpec {
  readonly binding: number;
  readonly bufferType: ExtendedKernelBufferType;
}

export interface ExtendedKernelSpec {
  readonly name: ExtendedKernel1Name;
  readonly family: string;
  readonly entryPoint: "main";
  readonly workgroupSize: readonly [number, number, number];
  readonly layoutSignature: string;
  readonly fallbackStatus: "cpu_fallback_template";
  readonly description: string;
  readonly bindings: readonly ExtendedKernelBindingSpec[];
  readonly wgsl: () => string;
}

const EK1_MAX_U32 = 0xffff_ffff;

function ek1AssertPositiveU32(value: number, label: string): void {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1 || value > EK1_MAX_U32) {
    throw new RangeError(`extended-kernels-1: ${label} must be a positive u32 integer, got ${value}`);
  }
}

function ek1AssertNonNegativeU32(value: number, label: string): void {
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > EK1_MAX_U32) {
    throw new RangeError(`extended-kernels-1: ${label} must be a non-negative u32 integer, got ${value}`);
  }
}

// ---------------------------------------------------------------------------
// WGSL source templates (verbatim parity with engine/gpu_extended_shaders.py)
// ---------------------------------------------------------------------------

export const DEPTHWISE_CAUSAL_CONV1D = `struct Conv1dParams {
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    flags: u32, // bit 0: has_bias, bit 1: apply_silu
};

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Conv1dParams;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-clamp(v, -80.0, 80.0)));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.seq_len * params.channels;
    if (idx >= total) {
        return;
    }
    let t = idx / params.channels;
    let c = idx % params.channels;
    var acc = 0.0;
    if ((params.flags & 1u) != 0u) {
        acc = bias[c];
    }
    let w_base = c * params.kernel_size;
    for (var k: u32 = 0u; k < params.kernel_size; k = k + 1u) {
        let offset = i32(t) - i32(params.kernel_size - 1u - k);
        if (offset >= 0) {
            acc = acc + x[u32(offset) * params.channels + c] * weight[w_base + k];
        }
    }
    if ((params.flags & 2u) != 0u) {
        acc = silu(acc);
    }
    out[idx] = acc;
}`;

export const WKV7_STEP = `struct Wkv7Params {
    n_heads: u32,
    head_dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read_write> state: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> kk: array<f32>;
@group(0) @binding(3) var<storage, read> a_vec: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read> k_tilde: array<f32>;
@group(0) @binding(6) var<storage, read> r: array<f32>;
@group(0) @binding(7) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> params: Wkv7Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let total_rows = params.n_heads * params.head_dim;
    if (row >= total_rows) {
        return;
    }
    let h = row / params.head_dim;
    let i = row % params.head_dim;
    let d = params.head_dim;
    let h_base = h * d;
    let s_base = (h * d + i) * d;

    // Dot product of previous state row with normalized key kk.
    var s_dot_kk = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        s_dot_kk = s_dot_kk + state[s_base + j] * kk[h_base + j];
    }

    // Generalized Delta Rule:
    // S_t[i, j] = S_{t-1}[i, j] * w[j] - (S_{t-1} @ kk)[i] * (kk[j] * a[j]) + v[i] * k_tilde[j]
    let vi = v[h_base + i];
    var yi = 0.0;
    for (var j: u32 = 0u; j < d; j = j + 1u) {
        let idx = s_base + j;
        let updated = state[idx] * w[h_base + j]
            - s_dot_kk * (kk[h_base + j] * a_vec[h_base + j])
            + vi * k_tilde[h_base + j];
        state[idx] = updated;
        yi = yi + updated * r[h_base + j];
    }
    y[h_base + i] = yi;
}`;

export const BITNET_TERNARY_DEQUANT_DOT = `struct BitnetParams {
    num_elems: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> packed_codes: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: BitnetParams;

var<workgroup> wg_sums: array<f32, 64>;

// 2-bit ternary code mapping: 0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0.
fn decode_ternary(code: u32) -> f32 {
    if (code == 0u) {
        return -1.0;
    }
    if (code == 2u) {
        return 1.0;
    }
    return 0.0;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    if (wid.x != 0u) {
        return;
    }
    var acc = 0.0;
    let n = params.num_elems;
    for (var i: u32 = lid.x; i < n; i = i + 64u) {
        let word = packed_codes[i / 16u];
        let shift = (i % 16u) * 2u;
        let code = (word >> shift) & 3u;
        acc = acc + decode_ternary(code) * x[i];
    }
    wg_sums[lid.x] = acc;
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            wg_sums[lid.x] = wg_sums[lid.x] + wg_sums[lid.x + stride];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        out[0] = wg_sums[0] * params.scale;
    }
}`;

export function depthwiseCausalConv1dWgsl(): string {
  return DEPTHWISE_CAUSAL_CONV1D;
}

export function wkv7StepWgsl(): string {
  return WKV7_STEP;
}

export function bitnetTernaryDequantDotWgsl(): string {
  return BITNET_TERNARY_DEQUANT_DOT;
}

// ---------------------------------------------------------------------------
// Uniform buffer packers (16-byte aligned matching WGSL struct layouts)
// ---------------------------------------------------------------------------

export function depthwiseCausalConv1dParams(
  seqLen: number,
  channels: number,
  kernelSize: number,
  options: { hasBias?: boolean; applySilu?: boolean } = {},
): Uint32Array<ArrayBuffer> {
  ek1AssertPositiveU32(seqLen, "seqLen");
  ek1AssertPositiveU32(channels, "channels");
  ek1AssertPositiveU32(kernelSize, "kernelSize");
  const flags = (options.hasBias ? 1 : 0) | (options.applySilu ? 2 : 0);
  return new Uint32Array([seqLen, channels, kernelSize, flags]);
}

export function wkv7StepParams(nHeads: number, headDim: number): Uint32Array<ArrayBuffer> {
  ek1AssertPositiveU32(nHeads, "nHeads");
  ek1AssertPositiveU32(headDim, "headDim");
  return new Uint32Array([nHeads, headDim, 0, 0]);
}

export function bitnetTernaryDequantDotParams(numElems: number, scale: number): Uint8Array<ArrayBuffer> {
  ek1AssertNonNegativeU32(numElems, "numElems");
  if (typeof scale !== "number" || !Number.isFinite(scale)) {
    throw new RangeError(`extended-kernels-1: scale must be a finite number, got ${scale}`);
  }
  const buf = new ArrayBuffer(16);
  const u32 = new Uint32Array(buf);
  const f32 = new Float32Array(buf);
  u32[0] = numElems;
  f32[1] = scale;
  u32[2] = 0;
  u32[3] = 0;
  return new Uint8Array(buf);
}

// ---------------------------------------------------------------------------
// Workgroup dispatch helper
// ---------------------------------------------------------------------------

export function dispatchGroups(
  spec: ExtendedKernelSpec,
  x: number,
  y = 1,
  z = 1,
): readonly [number, number, number] {
  ek1AssertPositiveU32(x, "dispatch.x");
  ek1AssertPositiveU32(y, "dispatch.y");
  ek1AssertPositiveU32(z, "dispatch.z");
  const [wx, wy, wz] = spec.workgroupSize;
  return [Math.ceil(x / wx), Math.ceil(y / wy), Math.ceil(z / wz)];
}

// ---------------------------------------------------------------------------
// Metadata catalog
// ---------------------------------------------------------------------------

export const EXTENDED_KERNELS_1: Readonly<Record<ExtendedKernel1Name, ExtendedKernelSpec>> = {
  depthwise_causal_conv1d: {
    name: "depthwise_causal_conv1d",
    family: "lfm2/lfm3/mamba2",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:r|1:r|2:r|3:rw|4:u",
    fallbackStatus: "cpu_fallback_template",
    description: "1D depthwise causal convolution with optional bias and SiLU activation.",
    bindings: [
      { binding: 0, bufferType: "read-only-storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "read-only-storage" },
      { binding: 3, bufferType: "storage" },
      { binding: 4, bufferType: "uniform" },
    ],
    wgsl: depthwiseCausalConv1dWgsl,
  },
  wkv7_step: {
    name: "wkv7_step",
    family: "rwkv7",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:rw|1:r|2:r|3:r|4:r|5:r|6:r|7:rw|8:u",
    fallbackStatus: "cpu_fallback_template",
    description: "RWKV-7 WKV7 Generalized Delta Rule recurrence state update and output projection.",
    bindings: [
      { binding: 0, bufferType: "storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "read-only-storage" },
      { binding: 3, bufferType: "read-only-storage" },
      { binding: 4, bufferType: "read-only-storage" },
      { binding: 5, bufferType: "read-only-storage" },
      { binding: 6, bufferType: "read-only-storage" },
      { binding: 7, bufferType: "storage" },
      { binding: 8, bufferType: "uniform" },
    ],
    wgsl: wkv7StepWgsl,
  },
  bitnet_ternary_dequant_dot: {
    name: "bitnet_ternary_dequant_dot",
    family: "bitnet",
    entryPoint: "main",
    workgroupSize: [64, 1, 1],
    layoutSignature: "0:r|1:r|2:rw|3:u",
    fallbackStatus: "cpu_fallback_template",
    description: "BitNet 2-bit packed ternary (-1, 0, +1) dequantize-and-dot helper.",
    bindings: [
      { binding: 0, bufferType: "read-only-storage" },
      { binding: 1, bufferType: "read-only-storage" },
      { binding: 2, bufferType: "storage" },
      { binding: 3, bufferType: "uniform" },
    ],
    wgsl: bitnetTernaryDequantDotWgsl,
  },
};

export const EXTENDED_KERNELS_1_CATALOG: readonly ExtendedKernelSpec[] = [
  EXTENDED_KERNELS_1.depthwise_causal_conv1d,
  EXTENDED_KERNELS_1.wkv7_step,
  EXTENDED_KERNELS_1.bitnet_ternary_dequant_dot,
];

// ---------------------------------------------------------------------------
// CPU reference implementations matching WGSL and engine/gpu_extended_shaders.py
// ---------------------------------------------------------------------------

function ek1SiluF32(v: number): number {
  const vf = Math.fround(v);
  const clamped = Math.max(-80.0, Math.min(80.0, -vf));
  const sigmoid = Math.fround(1.0 / (1.0 + Math.fround(Math.exp(clamped))));
  return Math.fround(vf * sigmoid);
}

/**
 * Reference 1D depthwise causal convolution matching `depthwise_causal_conv1d` WGSL.
 *
 * - `x`: flattened `(seqLen, channels)` row-major float32 array
 * - `weight`: flattened `(channels, kernelSize)` row-major float32 array
 * - `bias`: optional `(channels,)` float32 array
 */
export function refDepthwiseCausalConv1d(
  x: Float32Array,
  weight: Float32Array,
  seqLen: number,
  channels: number,
  kernelSize: number,
  options: { bias?: Float32Array | null; applySilu?: boolean } = {},
): Float32Array {
  ek1AssertPositiveU32(seqLen, "seqLen");
  ek1AssertPositiveU32(channels, "channels");
  ek1AssertPositiveU32(kernelSize, "kernelSize");
  if (x.length !== seqLen * channels) {
    throw new RangeError(`depthwise_causal_conv1d: expected x.length=${seqLen * channels}, got ${x.length}`);
  }
  if (weight.length !== channels * kernelSize) {
    throw new RangeError(
      `depthwise_causal_conv1d: expected weight.length=${channels * kernelSize}, got ${weight.length}`,
    );
  }
  const bias = options.bias ?? null;
  if (bias !== null && bias.length !== channels) {
    throw new RangeError(`depthwise_causal_conv1d: expected bias.length=${channels}, got ${bias.length}`);
  }
  const applySilu = options.applySilu ?? false;
  const out = new Float32Array(seqLen * channels);

  for (let t = 0; t < seqLen; t++) {
    for (let c = 0; c < channels; c++) {
      let acc = bias !== null ? Math.fround(bias[c]) : 0.0;
      const wBase = c * kernelSize;
      for (let k = 0; k < kernelSize; k++) {
        const offset = t - (kernelSize - 1 - k);
        if (offset >= 0) {
          const prod = Math.fround(Math.fround(x[offset * channels + c]) * Math.fround(weight[wBase + k]));
          acc = Math.fround(acc + prod);
        }
      }
      out[t * channels + c] = applySilu ? ek1SiluF32(acc) : acc;
    }
  }
  return out;
}

export interface Wkv7StepResult {
  readonly state: Float32Array;
  readonly y: Float32Array;
}

/**
 * Reference RWKV-7 WKV7 Generalized Delta Rule recurrence step matching `wkv7_step` WGSL.
 *
 * - `state`: flattened `(nHeads, headDim, headDim)` row-major float32 array (not mutated)
 * - `w`, `kk`, `aVec`, `v`, `kTilde`, `r`: flattened `(nHeads, headDim)` float32 arrays
 */
export function refWkv7Step(
  state: Float32Array,
  w: Float32Array,
  kk: Float32Array,
  aVec: Float32Array,
  v: Float32Array,
  kTilde: Float32Array,
  r: Float32Array,
  nHeads: number,
  headDim: number,
): Wkv7StepResult {
  ek1AssertPositiveU32(nHeads, "nHeads");
  ek1AssertPositiveU32(headDim, "headDim");
  const expectedState = nHeads * headDim * headDim;
  const expectedVec = nHeads * headDim;
  if (state.length !== expectedState) {
    throw new RangeError(`wkv7_step: expected state.length=${expectedState}, got ${state.length}`);
  }
  for (const [name, arr] of [
    ["w", w],
    ["kk", kk],
    ["aVec", aVec],
    ["v", v],
    ["kTilde", kTilde],
    ["r", r],
  ] as const) {
    if (arr.length !== expectedVec) {
      throw new RangeError(`wkv7_step: expected ${name}.length=${expectedVec}, got ${arr.length}`);
    }
  }

  const nextState = new Float32Array(expectedState);
  const y = new Float32Array(expectedVec);

  for (let h = 0; h < nHeads; h++) {
    const hBase = h * headDim;
    for (let i = 0; i < headDim; i++) {
      const sBase = (hBase + i) * headDim;
      let sDotKk = 0.0;
      for (let j = 0; j < headDim; j++) {
        sDotKk = Math.fround(sDotKk + Math.fround(state[sBase + j] * kk[hBase + j]));
      }
      const vi = Math.fround(v[hBase + i]);
      let yi = 0.0;
      for (let j = 0; j < headDim; j++) {
        const idx = sBase + j;
        const decay = Math.fround(state[idx] * w[hBase + j]);
        const delta = Math.fround(sDotKk * Math.fround(kk[hBase + j] * aVec[hBase + j]));
        const write = Math.fround(vi * kTilde[hBase + j]);
        const updated = Math.fround(Math.fround(decay - delta) + write);
        nextState[idx] = updated;
        yi = Math.fround(yi + Math.fround(updated * r[hBase + j]));
      }
      y[hBase + i] = yi;
    }
  }

  return { state: nextState, y };
}

/**
 * Pack ternary weights in {-1, 0, +1} into uint32 words (16 values per word, 2 bits each):
 * 0 -> -1, 1 -> 0, 2 -> +1.
 */
export function packBitnetTernary2bit(values: ArrayLike<number>): Uint32Array {
  const n = values.length;
  const nWords = n > 0 ? Math.ceil(n / 16) : 0;
  const words = new Uint32Array(nWords);
  for (let i = 0; i < n; i++) {
    const v = values[i];
    let code: number;
    if (v === -1) {
      code = 0;
    } else if (v === 0) {
      code = 1;
    } else if (v === 1) {
      code = 2;
    } else {
      throw new RangeError(`bitnet_ternary_dequant_dot: ternary weight must be -1, 0, or +1, got ${v}`);
    }
    words[Math.floor(i / 16)] |= (code << ((i % 16) * 2)) >>> 0;
  }
  return words;
}

/**
 * Reference BitNet 2-bit packed ternary dequantize-and-dot matching `bitnet_ternary_dequant_dot` WGSL.
 */
export function refBitnetTernaryDequantDot(
  packedCodes: Uint32Array,
  x: Float32Array,
  scale: number,
  numElems: number = x.length,
): number {
  ek1AssertNonNegativeU32(numElems, "numElems");
  if (typeof scale !== "number" || !Number.isFinite(scale)) {
    throw new RangeError(`bitnet_ternary_dequant_dot: scale must be a finite number, got ${scale}`);
  }
  if (numElems > x.length) {
    throw new RangeError(`bitnet_ternary_dequant_dot: numElems (${numElems}) exceeds x.length (${x.length})`);
  }
  const capacity = packedCodes.length * 16;
  if (numElems > capacity) {
    throw new RangeError(
      `bitnet_ternary_dequant_dot: packedCodes holds ${capacity} values, fewer than numElems=${numElems}`,
    );
  }
  let total = 0.0;
  for (let i = 0; i < numElems; i++) {
    const code = (packedCodes[Math.floor(i / 16)] >>> ((i % 16) * 2)) & 0x3;
    const w = code === 0 ? -1.0 : code === 2 ? 1.0 : 0.0;
    total = Math.fround(total + Math.fround(w * x[i]));
  }
  return Math.fround(total * Math.fround(scale));
}
