// @module sampling_primitives
// @wesl 0.1
// @exports is_nan_magnitude, any_of, scan, Best, best_of
// @source src/runtime/shaders/sample.ts, src/runtime/shaders/stages.ts
//
// Workgroup-256 sampling primitives: NaN/Inf magnitude guard, uniform workgroup flag reduction,
// Blelloch exclusive/total prefix scan, and deterministic lowest-index-wins argmax reduction.

const WG_SIZE = 256u;
const PIVOTS = 3u;
const ONE_BITS = 0x3F800000u;
const NUCLEUS_FLOOR = 16.118095;
const BELOW_ONE = 0.99999994;
const NONE = 0xFFFFFFFFu;
const FLOAT_MAGNITUDE = 0x7fffffffu;
const INFINITY_BITS = 0x7f800000u;

var<workgroup> best_value: array<f32, WG_SIZE>;
var<workgroup> best_index: array<u32, WG_SIZE>;
var<workgroup> shared_sum: array<f32, WG_SIZE>;
var<workgroup> uniform_word: u32;
var<workgroup> any_word: atomic<u32>;

fn is_nan_magnitude(largest_magnitude: u32) -> bool {
    return largest_magnitude > INFINITY_BITS;
}

fn any_of(flag: bool, t: u32) -> bool {
    if (t == 0u) {
        atomicStore(&any_word, 0u);
    }
    workgroupBarrier();
    if (flag) {
        atomicStore(&any_word, 1u);
    }
    workgroupBarrier();
    if (t == 0u) {
        uniform_word = atomicLoad(&any_word);
    }
    return workgroupUniformLoad(&uniform_word) != 0u;
}

fn scan(value: f32, t: u32) -> vec2<f32> {
    shared_sum[t] = value;
    workgroupBarrier();
    var offset = 1u;
    while (offset < WG_SIZE) {
        let idx = (t + 1u) * offset * 2u - 1u;
        if (idx < WG_SIZE) {
            shared_sum[idx] = shared_sum[idx] + shared_sum[idx - offset];
        }
        workgroupBarrier();
        offset <<= 1u;
    }
    let all = shared_sum[WG_SIZE - 1u];
    workgroupBarrier();
    if (t == 0u) {
        shared_sum[WG_SIZE - 1u] = 0.0;
    }
    workgroupBarrier();
    offset = WG_SIZE >> 1u;
    while (offset > 0u) {
        let idx = (t + 1u) * offset * 2u - 1u;
        if (idx < WG_SIZE) {
            let x = shared_sum[idx - offset];
            shared_sum[idx - offset] = shared_sum[idx];
            shared_sum[idx] = shared_sum[idx] + x;
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    let before = shared_sum[t];
    workgroupBarrier();
    return vec2<f32>(before, all);
}

struct Best { value: f32, at: u32 }

fn best_of(value: f32, at: u32, t: u32) -> Best {
    best_value[t] = value;
    best_index[t] = at;
    workgroupBarrier();
    var offset = WG_SIZE / 2u;
    while (offset > 0u) {
        if (t < offset) {
            let b = best_value[t + offset];
            let bi = best_index[t + offset];
            if (b > best_value[t] || (b == best_value[t] && bi < best_index[t])) {
                best_value[t] = b;
                best_index[t] = bi;
            }
        }
        workgroupBarrier();
        offset >>= 1u;
    }
    let best = Best(best_value[0], best_index[0]);
    workgroupBarrier();
    return best;
}
