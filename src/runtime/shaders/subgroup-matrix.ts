// shaders/subgroup-matrix.ts (T3139.3.2): Cooperative Matrices (`subgroup_matrix`) feature detection,
// prototype WGSL kernel generator, safe fallback matmul shader, and CPU reference.

export const SUBGROUP_MATRIX_TILE_M = 8;
export const SUBGROUP_MATRIX_TILE_N = 8;
export const SUBGROUP_MATRIX_TILE_K = 8;

const SUBGROUP_MATRIX_MAX_U32 = 0xffff_ffff;

export type SubgroupMatrixFeatureSet = {
  has(name: string): boolean;
};

export type SubgroupMatrixDeviceLike = {
  readonly features?: SubgroupMatrixFeatureSet;
};

export type SubgroupMatrixCapabilities = {
  readonly supported: boolean;
  readonly deviceFeature: boolean;
  readonly wgslFeature: boolean;
  readonly subgroups: boolean;
  readonly shaderF16: boolean;
  readonly tileM: number;
  readonly tileN: number;
  readonly tileK: number;
  readonly elementType: "f16" | "f32";
  readonly fallbackReason: string | null;
};

export type SubgroupMatrixShaderOptions = {
  readonly useCooperativeMatrix?: boolean;
  readonly useF16?: boolean;
};

function smRequirePositiveU32(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 1 || value > SUBGROUP_MATRIX_MAX_U32) {
    throw new Error(`Invalid subgroup_matrix ${label}: expected positive u32 integer, got ${String(value)}.`);
  }
  return value;
}

/** Detect whether the current WebGPU device and WGSL runtime support Cooperative Matrices (`subgroup_matrix`). */
export function detectSubgroupMatrixSupport(
  device?: SubgroupMatrixDeviceLike | null,
  wgslLanguageFeatures?: SubgroupMatrixFeatureSet | null,
): SubgroupMatrixCapabilities {
  const features = device?.features;
  const hasDeviceFeature = (name: string): boolean =>
    Boolean(features && typeof features.has === "function" && features.has(name));

  const lang = wgslLanguageFeatures ?? globalThis.navigator?.gpu?.wgslLanguageFeatures;
  const hasLangFeature = (name: string): boolean =>
    Boolean(lang && typeof lang.has === "function" && lang.has(name));

  const subgroups = hasDeviceFeature("subgroups");
  const shaderF16 = hasDeviceFeature("shader-f16");
  const deviceFeature =
    hasDeviceFeature("chromium-experimental-subgroup-matrix") || hasDeviceFeature("subgroup-matrix");
  const wgslFeature =
    hasLangFeature("chromium_experimental_subgroup_matrix") || hasLangFeature("subgroup_matrix");

  const supported = subgroups && (deviceFeature || wgslFeature);
  let fallbackReason: string | null = null;
  if (!supported) {
    if (!features || typeof features.has !== "function") {
      fallbackReason = "GPUDevice features are unavailable";
    } else if (!subgroups) {
      fallbackReason = "WebGPU subgroups feature is unavailable";
    } else {
      fallbackReason = "WebGPU subgroup_matrix extension is unavailable";
    }
  }

  return {
    supported,
    deviceFeature,
    wgslFeature,
    subgroups,
    shaderF16,
    tileM: SUBGROUP_MATRIX_TILE_M,
    tileN: SUBGROUP_MATRIX_TILE_N,
    tileK: SUBGROUP_MATRIX_TILE_K,
    elementType: shaderF16 ? "f16" : "f32",
    fallbackReason,
  };
}

/** Build 16-byte aligned uniform parameters [M, N, K, 0] for subgroup_matrix matmul shaders. */
export function subgroupMatrixMatmulParams(m: number, n: number, k: number): Uint32Array<ArrayBuffer> {
  smRequirePositiveU32(m, "m");
  smRequirePositiveU32(n, "n");
  smRequirePositiveU32(k, "k");
  return new Uint32Array([m, n, k, 0]);
}

/**
 * Generate the Cooperative Matrices (`subgroup_matrix`) 8x8x8 matmul WGSL prototype when
 * `useCooperativeMatrix` is true, or a baseline standard WGSL fallback matmul shader otherwise.
 */
export function subgroupMatrixMatmulShader(opts: SubgroupMatrixShaderOptions = {}): string {
  const useCooperativeMatrix = Boolean(opts.useCooperativeMatrix);
  const useF16 = Boolean(opts.useF16);

  if (useCooperativeMatrix) {
    const elemType = useF16 ? "f16" : "f32";
    const f16Enable = useF16 ? "enable f16;\n" : "";
    return /* wgsl */ `enable subgroups;
enable chromium_experimental_subgroup_matrix;
${f16Enable}
struct SubgroupMatrixParams {
  m: u32,
  n: u32,
  k: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> sm_a: array<${elemType}>;
@group(0) @binding(1) var<storage, read> sm_b: array<${elemType}>;
@group(0) @binding(2) var<storage, read_write> sm_c: array<f32>;
@group(0) @binding(3) var<uniform> sm_p: SubgroupMatrixParams;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u) {
  let tile_row = wid.y * 8u;
  let tile_col = wid.x * 8u;
  if (tile_row + 8u > sm_p.m || tile_col + 8u > sm_p.n || sm_p.k < 8u) {
    return;
  }
  var acc = subgroup_matrix_result<f32, 8, 8>();
  let k_tiles = sm_p.k / 8u;
  for (var kt = 0u; kt < k_tiles; kt++) {
    let k0 = kt * 8u;
    let a_mat = subgroupMatrixLoad<subgroup_matrix_left<${elemType}, 8, 8>>(
      &sm_a,
      tile_row * sm_p.k + k0,
      false,
      sm_p.k,
    );
    let b_mat = subgroupMatrixLoad<subgroup_matrix_right<${elemType}, 8, 8>>(
      &sm_b,
      k0 * sm_p.n + tile_col,
      false,
      sm_p.n,
    );
    acc = subgroupMatrixMultiplyAccumulate(a_mat, b_mat, acc);
  }
  subgroupMatrixStore(&sm_c, tile_row * sm_p.n + tile_col, acc, false, sm_p.n);
}
`;
  }

  // Baseline standard WGSL fallback (compatible with Naga/WebGPU without experimental extensions)
  return /* wgsl */ `struct SubgroupMatrixParams {
  m: u32,
  n: u32,
  k: u32,
  pad0: u32,
}

@group(0) @binding(0) var<storage, read> sm_a: array<f32>;
@group(0) @binding(1) var<storage, read> sm_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> sm_c: array<f32>;
@group(0) @binding(3) var<uniform> sm_p: SubgroupMatrixParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let col = id.x;
  let row = id.y;
  if (row >= sm_p.m || col >= sm_p.n) {
    return;
  }
  let out_idx = row * sm_p.n + col;
  if (out_idx >= arrayLength(&sm_c)) {
    return;
  }
  if (row * sm_p.k + sm_p.k > arrayLength(&sm_a) || (sm_p.k > 0u && (sm_p.k - 1u) * sm_p.n + col >= arrayLength(&sm_b))) {
    sm_c[out_idx] = 0.0;
    return;
  }
  var acc = 0.0;
  let a_base = row * sm_p.k;
  for (var i = 0u; i < sm_p.k; i++) {
    acc += sm_a[a_base + i] * sm_b[i * sm_p.n + col];
  }
  sm_c[out_idx] = acc;
}
`;
}

/** CPU reference matrix multiply C[M, N] = A[M, K] * B[K, N] matching subgroupMatrixMatmulShader. */
export function subgroupMatrixMatmulLikeCpu(
  a: Float32Array,
  b: Float32Array,
  m: number,
  n: number,
  k: number,
): Float32Array {
  smRequirePositiveU32(m, "m");
  smRequirePositiveU32(n, "n");
  smRequirePositiveU32(k, "k");
  if (a.length < m * k) {
    throw new Error(`subgroupMatrixMatmulLikeCpu: a length (${a.length}) < m * k (${m * k}).`);
  }
  if (b.length < k * n) {
    throw new Error(`subgroupMatrixMatmulLikeCpu: b length (${b.length}) < k * n (${k * n}).`);
  }
  const out = new Float32Array(m * n);
  for (let row = 0; row < m; row++) {
    const aBase = row * k;
    const cBase = row * n;
    for (let col = 0; col < n; col++) {
      let acc = 0;
      for (let i = 0; i < k; i++) {
        acc += (a[aBase + i] ?? 0) * (b[i * n + col] ?? 0);
      }
      out[cBase + col] = acc;
    }
  }
  return out;
}
