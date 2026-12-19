// @module wkv7_step
// @source src/runtime/shaders/extended-kernels-1.ts
// RWKV-7 WKV7 Generalized Delta Rule recurrence state update and output projection.

struct Wkv7Params {
    n_heads: u32,
    head_dim: u32,
    _pad0: u32,
    _pad1: u32,
}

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
}
