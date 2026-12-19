// @module depthwise_causal_conv1d
// @source src/runtime/shaders/extended-kernels-1.ts
// 1D depthwise causal convolution with optional bias and SiLU activation (LFM2/LFM3/Mamba2).

struct Conv1dParams {
    seq_len: u32,
    channels: u32,
    kernel_size: u32,
    flags: u32, // bit 0: has_bias, bit 1: apply_silu
}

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
}
