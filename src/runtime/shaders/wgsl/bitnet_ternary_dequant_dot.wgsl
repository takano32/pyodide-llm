// @module bitnet_ternary_dequant_dot
// @source src/runtime/shaders/extended-kernels-1.ts
// BitNet 2-bit packed ternary (-1, 0, +1) dequantize-and-dot helper.

struct BitnetParams {
    num_elems: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
}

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
}
