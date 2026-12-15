// shaders/attention.ts (T351): the attention: llama.cpp's flash attention by tiles for the tokens of a prompt
// (T147) and its flash_attn_vec for one generated token (T224), each under its notice below, and the made-up numbers and
// the JavaScript the checks hold a token's attention to.
// A part of src/runtime/shaders.ts, which is the window: everything outside src/runtime/shaders/ imports that file and no part.
// The statements are those of the one file shaders.js was, as they were. A part takes its neighbours' names by static imports (T367.3:
// a bundler links them).
import { STEP } from "./common.ts";
import { floatOfHalf } from "./halves.ts";

// (T368.5) the shapes the makers below are given, each what its shape function returns: a number is written into the
// text, half and subgroups choose its lines. none: why a device cannot run it (and then nothing is made of it)
export type FlashShape = { headSize: number; half: boolean; subgroups: boolean; wgSize: number; kvTile: number; minSubgroup: number; sinks?: boolean; none?: string };
export type FlashVecShape = { headSize: number; subgroups: boolean; wgSize: number; kvTile: number; dSplit: number; splits: number; reduceSize: number; sinks?: boolean; none?: string };
// the sizes of a subgroup a device says (the adapter's info), where it has subgroups
type Subgroups = { subgroupMin?: number; subgroupMax?: number };
// the made-up numbers of a token's attention (tokenAttentionData's) and the sizes they are of
// (T261.4.2: window, the last positions a layer attends: 0 or none, every one)
type AttentionSizes = { heads: number; kvHeads: number; size: number; positions: number; window?: number; softcap?: number };
type AttentionData = { q: ArrayLike<number>; keys: ArrayLike<number>; values: ArrayLike<number>; sinks?: ArrayLike<number> };
// (T642.12) a prompt's: tokens at pos to pos + tokens - 1, each attending the positions up to its own
type PromptAttentionSizes = { heads: number; kvHeads: number; size: number; tokens: number; pos: number; window?: number; softcap?: number };

// T147: the attention of a prompt's tokens, llama.cpp's flash attention with tiles (flash_attn_tile.wgsl), where
// T135's (one workgroup a head and token) wrote every score to memory and read it three times, and read the same keys
// and values again for every head of q that shares them. A workgroup takes Q_TILE (4) tokens of one head: their q
// (scaled) in its memory, then KV_TILE positions of the head's keys at a time in its memory as f16 (or f32 where there
// is no shader-f16), one row of q a subgroup, a position a lane; the softmax online (the largest so far and the sum
// rescaled as a tile brings a larger one: subgroupMax and subgroupAdd), and the values of the tile the same way into
// each lane's vec4s of the output. Changed from the source, and why: the causal mask is the positions' order (a
// position past the row's own is not seen; llama.cpp adds a mask tensor of -inf), so the tiles stop at the last
// token's position; the keys and values are this project's cache (float16 pairs in u32, [positions][kvHeads ×
// headSize], a head's row from its offset), read four at a time as llama.cpp's vec4 loader (flash_attn_staging.tmpl);
// q and the output are float32 [tokens][heads × headSize]; no ALiBi, soft-cap or sinks. Where there are no subgroups
// (or no subgroup_id), LANES threads of the workgroup stand for a row's subgroup and add up in the workgroup's memory
// (this project's: llama.cpp's tile path needs subgroups). The shape is llama.cpp's choice
// (ggml-webgpu-shader-lib.hpp): Q_TILE 4, KV_TILE at most 64 and what the workgroup's memory holds, WG_SIZE the larger
// of 128 and 4 subgroups; MIN_SUBGROUP_SIZE sizes the registers.
// T261.4: a layer that attends a window (a Gemma 3's local ones: the last params.window positions, its own among them;
// 0, every position) has the positions before a row's window masked as the ones after it are, and the tiles begin
// where the window of the workgroup's first token does (llama.cpp gives such a layer a mask of -inf there, the
// sliding window's KQ mask, and runs every tile: here the tiles before a window are not read). The GPU's own keys and
// values keep every position, so a window is a range of them (the CPU's ring, T510.1, is the CPU's).
export const FLASH_Q_TILE = 4;
export const flashShape = ({ headSize, half, subgroups, sinks, memory, threads, subgroupMin = 4, subgroupMax = 128 }: Pick<FlashShape, "headSize" | "half" | "subgroups" | "sinks"> & { memory: number; threads: number } & Subgroups): FlashShape => {
  const bytes = half ? 2 : 4;
  const wgSize = subgroups ? Math.min(threads, Math.max(128, FLASH_Q_TILE * subgroupMax)) : 128;
  // llama.cpp's ggml_webgpu_flash_attn_wg_mem_bytes, for this shader's arrays: q, then per position its keys or values
  // and a weight of each row
  const base = FLASH_Q_TILE * headSize * 4 + (subgroups ? 0 : wgSize * 4), perPosition = headSize * bytes + FLASH_Q_TILE * bytes;
  const kvTile = Math.min(64, Math.floor((memory - base) / perPosition));
  return { headSize, half, subgroups, wgSize, kvTile, minSubgroup: subgroups ? subgroupMin : wgSize / FLASH_Q_TILE, ...(sinks ? { sinks: true } : {}),
    none: subgroups && wgSize < FLASH_Q_TILE * subgroupMax ? `subgroups of ${subgroupMax} are more than ${threads} threads / 4`
      : kvTile < 1 ? `a head of ${headSize} is more than the workgroup's memory (${memory} bytes)` : undefined };
};

// Adapted from llama.cpp, ggml/src/ggml-webgpu/wgsl-shaders/flash_attn_tile.wgsl, flash_attn_decls.tmpl and
// flash_attn_staging.tmpl (https://github.com/ggml-org/llama.cpp, commit 2145525a, 2026-09-26), under the MIT License:
//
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
// (T379.2) the keys' and values' pair of u32 as its four float16 (the cache holds them so: pack2x16float), written
// once for flashTile and flashVec
const HALVES = /* wgsl */ `fn halves(pair: vec2<u32>) -> vec4<f32> {
  return vec4<f32>(unpack2x16float(pair.x), unpack2x16float(pair.y));
}`;
// T642.6: the tiles' Params (the struct below: heads, kvHeads, the scale of a score, the window the layer attends, 0:
// every position), made here beside the struct and nowhere else
export function flashParams(heads: number, kvHeads: number, headSize: number, window = 0, softcap = 0, sinkOffset = 0) {
  const bytes = new ArrayBuffer(32);
  new Uint32Array(bytes).set([heads, kvHeads, 0, window, 0, sinkOffset, 0, 0]);
  new Float32Array(bytes, 8, 1)[0] = 1 / Math.sqrt(headSize);
  new Float32Array(bytes, 16, 1)[0] = softcap;
  return new Uint8Array(bytes);
}
export const flashTile = ({ headSize, half, subgroups, wgSize, kvTile, minSubgroup, sinks }: Omit<FlashShape, "none">): string => /* wgsl */ `${half ? "enable f16;\n" : ""}${subgroups ? "enable subgroups;\n" : ""}
struct Params { heads: u32, kvHeads: u32, scale: f32, window: u32, softcap: f32, sinkOffset: u32, unused2: u32, unused3: u32 }
${STEP}
@group(0) @binding(0) var<storage, read> Q: array<f32>;             // [tokens][heads × HEAD_DIM]
@group(0) @binding(1) var<storage, read> K: array<vec2<u32>>;       // [positions][kvHeads × HEAD_DIM]: 4 f16 a vec2<u32>
@group(0) @binding(2) var<storage, read> V: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;  // [tokens][heads × HEAD_DIM]
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<uniform> step: Step;${sinks ? "\n@group(0) @binding(6) var<storage, read> sinks: array<f32>;" : ""}

alias shmem_t = ${half ? "f16" : "f32"};
const HEAD_DIM_QK: u32 = ${headSize}u;
const HEAD_DIM_V: u32 = ${headSize}u;
const Q_TILE: u32 = ${FLASH_Q_TILE}u;
const KV_TILE: u32 = ${kvTile}u;
const WG_SIZE: u32 = ${wgSize}u;
const MIN_SUBGROUP_SIZE: u32 = ${minSubgroup}u;
// Just a very small float value.
const FLOAT_MIN: f32 = -1.0e9;

const Q_CHUNKS: u32 = HEAD_DIM_QK / 4u;
const V_CHUNKS: u32 = HEAD_DIM_V / 4u;
const SCORE_REGS_PER_LANE: u32 = (KV_TILE + MIN_SUBGROUP_SIZE - 1u) / MIN_SUBGROUP_SIZE;
const OUT_REGS_PER_LANE: u32 = (V_CHUNKS + MIN_SUBGROUP_SIZE - 1u) / MIN_SUBGROUP_SIZE;

const kv_shmem_size = KV_TILE * max(HEAD_DIM_QK, HEAD_DIM_V);
var<workgroup> kv_shmem: array<shmem_t, kv_shmem_size>;
var<workgroup> q_shmem: array<f32, Q_TILE * HEAD_DIM_QK>;
var<workgroup> p_shmem: array<shmem_t, Q_TILE * KV_TILE>;

${HALVES}
fn load_k_tile_block(local_x: u32, kv_count: u32, kv_tile: u32, k_head_offset: u32) {
    let stride_k1 = params.kvHeads * HEAD_DIM_QK;
    for (var vec_idx_local = local_x; vec_idx_local < kv_count * Q_CHUNKS; vec_idx_local += WG_SIZE) {
        let kv_local = vec_idx_local / Q_CHUNKS;
        let chunk = vec_idx_local % Q_CHUNKS;
        let global_k_row = kv_tile + kv_local;
        let k_vec_index = (k_head_offset + global_k_row * stride_k1 + chunk * 4u) >> 2u;
        let k4 = halves(K[k_vec_index]);
        let kv_off = kv_local * HEAD_DIM_QK + chunk * 4u;
        kv_shmem[kv_off + 0u] = shmem_t(k4.x);
        kv_shmem[kv_off + 1u] = shmem_t(k4.y);
        kv_shmem[kv_off + 2u] = shmem_t(k4.z);
        kv_shmem[kv_off + 3u] = shmem_t(k4.w);
    }
}
fn load_v_tile_block(local_x: u32, kv_count: u32, kv_tile: u32, v_head_offset: u32) {
    let stride_v1 = params.kvHeads * HEAD_DIM_V;
    for (var vec_idx_local = local_x; vec_idx_local < kv_count * V_CHUNKS; vec_idx_local += WG_SIZE) {
        let kv_local = vec_idx_local / V_CHUNKS;
        let chunk = vec_idx_local % V_CHUNKS;
        let global_v_row = kv_tile + kv_local;
        let v_vec_index = (v_head_offset + global_v_row * stride_v1 + chunk * 4u) >> 2u;
        let v4 = halves(V[v_vec_index]);
        let kv_off = kv_local * HEAD_DIM_V + chunk * 4u;
        kv_shmem[kv_off + 0u] = shmem_t(v4.x);
        kv_shmem[kv_off + 1u] = shmem_t(v4.y);
        kv_shmem[kv_off + 2u] = shmem_t(v4.z);
        kv_shmem[kv_off + 3u] = shmem_t(v4.w);
    }
}
${subgroups ? `fn row_max(value: f32) -> f32 { return subgroupMax(value); }
fn row_sum(value: f32) -> f32 { return subgroupAdd(value); }` : `// a row's LANES threads stand for its subgroup: their largest and their sum through the workgroup's memory
const LANES: u32 = WG_SIZE / Q_TILE;
var<workgroup> lanes: array<f32, WG_SIZE>;
var<private> lane_x: u32;
fn row_max(value: f32) -> f32 {
  lanes[lane_x] = value;
  workgroupBarrier();
  for (var half = LANES / 2u; half > 0u; half >>= 1u) {
    if (lane_x % LANES < half) { lanes[lane_x] = max(lanes[lane_x], lanes[lane_x + half]); }
    workgroupBarrier();
  }
  let result = lanes[lane_x - lane_x % LANES];
  workgroupBarrier();
  return result;
}
fn row_sum(value: f32) -> f32 {
  lanes[lane_x] = value;
  workgroupBarrier();
  for (var half = LANES / 2u; half > 0u; half >>= 1u) {
    if (lane_x % LANES < half) { lanes[lane_x] += lanes[lane_x + half]; }
    workgroupBarrier();
  }
  let result = lanes[lane_x - lane_x % LANES];
  workgroupBarrier();
  return result;
}`}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>${subgroups ? `,
        @builtin(subgroup_id) subgroup_id: u32,
        @builtin(subgroup_size) subgroup_size: u32,
        @builtin(num_subgroups) num_subgroups: u32,
        @builtin(subgroup_invocation_id) sg_inv_id: u32) {
    if (subgroup_size == 0u || num_subgroups < Q_TILE) {
        return;
    }` : `) {
    lane_x = local_id.x;
    let subgroup_id = local_id.x / LANES;
    let subgroup_size = LANES;
    let sg_inv_id = local_id.x % LANES;`}

    let wg_per_head = (step.tokens + Q_TILE - 1u) / Q_TILE;
    let head_idx = wg_id.x / wg_per_head;
    let k_head_idx = head_idx / (params.heads / params.kvHeads);
    let k_head_offset = k_head_idx * HEAD_DIM_QK;
    let v_head_offset = k_head_idx * HEAD_DIM_V;
    let stride_q1 = params.heads * HEAD_DIM_QK;

    let wg_in_head = wg_id.x % wg_per_head;
    let q_row_start = wg_in_head * Q_TILE;
    let global_q_row = q_row_start + subgroup_id;
    let row_active = subgroup_id < Q_TILE && global_q_row < step.tokens;
    // causal: the tile's positions up to its last token's, each row's up to its own
    let seq_len_kv = step.pos + min(q_row_start + Q_TILE, step.tokens);
    let row_position = step.pos + global_q_row;
    let first_position = step.pos + q_row_start;
    let kv_first = select(0u, first_position + 1u - min(params.window, first_position + 1u), params.window > 0u);

    for (var elem_idx = local_id.x; elem_idx < Q_TILE * HEAD_DIM_QK; elem_idx += WG_SIZE) {
        let q_tile_row = elem_idx / HEAD_DIM_QK;
        let q_col = elem_idx % HEAD_DIM_QK;
        let head_q_row = q_row_start + q_tile_row;
        let global_q_row_offset = head_q_row * stride_q1 + head_idx * HEAD_DIM_QK;
        q_shmem[elem_idx] = select(
            0.0,
            Q[global_q_row_offset + q_col] * params.scale,
            head_q_row < step.tokens);
    }

    workgroupBarrier();

    var row_max_now = FLOAT_MIN;
    var exp_sum = 0.0;
    var out_regs: array<vec4<f32>, OUT_REGS_PER_LANE>;
    for (var reg_idx = 0u; reg_idx < OUT_REGS_PER_LANE; reg_idx += 1u) {
        out_regs[reg_idx] = vec4<f32>(0.0);
    }

    let q_base = subgroup_id * HEAD_DIM_QK;
    let subgroup_p_offset = subgroup_id * KV_TILE;

    for (var kv_tile = kv_first; kv_tile < seq_len_kv; kv_tile += KV_TILE) {
        let kv_count = min(KV_TILE, seq_len_kv - kv_tile);
        let score_slots = min(SCORE_REGS_PER_LANE, (kv_count + subgroup_size - 1u) / subgroup_size);
        let out_slots = min(OUT_REGS_PER_LANE, (V_CHUNKS + subgroup_size - 1u) / subgroup_size);
        var local_scores: array<f32, SCORE_REGS_PER_LANE>;
        for (var slot = 0u; slot < SCORE_REGS_PER_LANE; slot += 1u) {
            local_scores[slot] = FLOAT_MIN;
        }

        load_k_tile_block(local_id.x, kv_count, kv_tile, k_head_offset);

        workgroupBarrier();

        var local_max = FLOAT_MIN;
        if (row_active) {
            for (var slot = 0u; slot < score_slots; slot += 1u) {
                let kv_local = sg_inv_id + slot * subgroup_size;
                if (kv_local >= kv_count) {
                    continue;
                }

                let global_k_row = kv_tile + kv_local;
                var dot_val = 0.0;
                for (var chunk = 0u; chunk < Q_CHUNKS; chunk += 1u) {
                    let q_off = q_base + chunk * 4u;
                    let qv = vec4<f32>(
                        q_shmem[q_off + 0u],
                        q_shmem[q_off + 1u],
                        q_shmem[q_off + 2u],
                        q_shmem[q_off + 3u]);
                    let kv_off = kv_local * HEAD_DIM_QK + chunk * 4u;
                    let kv = vec4<shmem_t>(
                        kv_shmem[kv_off + 0u],
                        kv_shmem[kv_off + 1u],
                        kv_shmem[kv_off + 2u],
                        kv_shmem[kv_off + 3u]);
                    dot_val += dot(qv, vec4<f32>(kv));
                }
                // the causal mask: no position after the row's own
                if (global_k_row > row_position || (params.window > 0u && global_k_row + params.window <= row_position)) {
                    dot_val = FLOAT_MIN;
                } else if (params.softcap > 0.0) {
                    dot_val = tanh(dot_val / params.softcap) * params.softcap;
                }
                local_scores[slot] = dot_val;
                local_max = max(local_max, dot_val);
            }
        }

        let tile_max = row_max(local_max);
        let new_max = max(row_max_now, tile_max);
        let cur_exp = exp(row_max_now - new_max);
        exp_sum *= cur_exp;
        for (var reg_idx = 0u; reg_idx < OUT_REGS_PER_LANE; reg_idx += 1u) {
            out_regs[reg_idx] *= cur_exp;
        }

        var local_sum = 0.0;
        for (var slot = 0u; slot < score_slots; slot += 1u) {
            let kv_local = sg_inv_id + slot * subgroup_size;
            if (row_active && kv_local < kv_count) {
                let p = exp(local_scores[slot] - new_max);
                p_shmem[subgroup_p_offset + kv_local] = shmem_t(p);
                local_sum += p;
            }
        }

        workgroupBarrier();

        load_v_tile_block(local_id.x, kv_count, kv_tile, v_head_offset);

        workgroupBarrier();

        let tile_sum = row_sum(local_sum);
        exp_sum += tile_sum;
        row_max_now = new_max;

        if (row_active) {
            for (var reg_idx = 0u; reg_idx < out_slots; reg_idx += 1u) {
                let chunk = sg_inv_id + reg_idx * subgroup_size;
                if (chunk >= V_CHUNKS) {
                    continue;
                }

                var acc = out_regs[reg_idx];
                for (var kv_local = 0u; kv_local < kv_count; kv_local += 1u) {
                    let p = f32(p_shmem[subgroup_p_offset + kv_local]);
                    let kv_off = kv_local * HEAD_DIM_V + chunk * 4u;
                    let v4 = vec4<shmem_t>(
                        kv_shmem[kv_off + 0u],
                        kv_shmem[kv_off + 1u],
                        kv_shmem[kv_off + 2u],
                        kv_shmem[kv_off + 3u]);
                    acc += p * vec4<f32>(v4);
                }
                out_regs[reg_idx] = acc;
            }
        }

        workgroupBarrier();
    }

    if (row_active) {${sinks ? `
        let sink = sinks[params.sinkOffset + head_idx];
        let final_max = max(row_max_now, sink);
        let sink_scale = exp(row_max_now - final_max);
        let total_exp_sum = exp_sum * sink_scale + exp(sink - final_max);
        let inv_exp_sum = select(0.0, sink_scale / total_exp_sum, total_exp_sum != 0.0);` : `
        let inv_exp_sum = select(0.0, 1.0 / exp_sum, exp_sum != 0.0);`}
        let row_base = global_q_row * stride_q1 + head_idx * HEAD_DIM_V;
        let out_slots = min(OUT_REGS_PER_LANE, (V_CHUNKS + subgroup_size - 1u) / subgroup_size);
        for (var reg_idx = 0u; reg_idx < out_slots; reg_idx += 1u) {
            let chunk = sg_inv_id + reg_idx * subgroup_size;
            if (chunk >= V_CHUNKS) {
                continue;
            }
            let dst_vec_index = (row_base + chunk * 4u) >> 2u;
            dst[dst_vec_index] = out_regs[reg_idx] * inv_exp_sum;
        }
    }
}`;


export const TOKEN_ATTENTION_PAST = 8, TOKEN_ATTENTION_STEEP = 40, TOKEN_ATTENTION_PEAK = 33;
export function tokenAttentionData({ heads, kvHeads, size, positions, steep = [] }: AttentionSizes & { steep?: number[] }) {
  const q = new Float32Array(heads * size).map((_, i) => (Math.random() * 2 - 1) * (steep.includes(Math.floor(i / size)) ? TOKEN_ATTENTION_STEEP : 1));
  const rows = (positions + TOKEN_ATTENTION_PAST) * kvHeads * size;
  const keys = new Uint16Array(rows).map(randomHalfBits);
  for (const h of steep.filter(() => positions > TOKEN_ATTENTION_PEAK)) {
    const kv = Math.floor(h / (heads / kvHeads)) * size, at = TOKEN_ATTENTION_PEAK * kvHeads * size + kv;
    for (let d = 0; d < size; d++) keys[at + d] = q[h * size + d] < 0 ? 0xc400 : 0x4400;  // ±4 in float16
  }
  return { q, keys, values: new Uint16Array(rows).map(randomHalfBits) };
}
// the bits of a float16 between 2^-3 and 4 in size, of either sign (the keys and values of the checks of an attention)
function randomHalfBits() {
  return (Math.random() < 0.5 ? 0x8000 : 0) | ((12 + ((Math.random() * 5) | 0)) << 10) | ((Math.random() * 1024) | 0);
}
/** T224: how far got (a token's attention output, heads × size, from the GPU) is from the attention of data
 * (tokenAttentionData's, heads of q on kvHeads, each head of q to kvHeads' own, the token reading positions) in float64:
 * the largest difference of a head's output over the largest |value| of its head. NaN where got holds one. T261.4.2: of
 * a layer that attends a window, of the last window positions alone. */
export function tokenAttentionOff(got: ArrayLike<number>, { q, keys, values, sinks }: AttentionData, { heads, kvHeads, size, positions, window = 0, softcap = 0 }: AttentionSizes) {
  const kvDim = kvHeads * size, scale = 1 / Math.sqrt(size), first = window ? Math.max(0, positions - window) : 0;
  let worst = 0;
  for (let h = 0; h < heads; h++) {
    const kv = Math.floor(h / (heads / kvHeads)) * size, row = h * size, weights = new Float64Array(positions).fill(-Infinity);
    for (let p = first; p < positions; p++) {
      let score = 0;
      for (let d = 0; d < size; d++) score += q[row + d] * floatOfHalf(keys[p * kvDim + kv + d]) * scale;
      weights[p] = softcap > 0 ? Math.tanh(score / softcap) * softcap : score;
    }
    const sink = sinks ? sinks[h] : -Infinity;
    const most = Math.max(weights.reduce((a, b) => Math.max(a, b), -Infinity), sink);
    let sum = sinks ? Math.exp(sink - most) : 0, largest = 0;
    for (let p = first; p < positions; p++) sum += (weights[p] = Math.exp(weights[p] - most));
    for (let p = first; p < positions; p++) for (let d = 0; d < size; d++) largest = Math.max(largest, Math.abs(floatOfHalf(values[p * kvDim + kv + d])));
    for (let d = 0; d < size; d++) {
      let want = 0;
      for (let p = first; p < positions; p++) want += weights[p] * floatOfHalf(values[p * kvDim + kv + d]);
      // (Math.max keeps a NaN, as the comment above says: `if (!(off <= worst)) worst = off` let the next value take its
      // place, and a NaN in one head, or in the first values of the last, passed: T224's review)
      worst = Math.max(worst, Math.abs(got[row + d] - want / sum) / largest);
    }
  }
  return worst;
}
/** T642.12: the made-up numbers of a check of a prompt's attention (gpu/forms.ts's checkAttention()), beside a token's:
 * q of tokens × heads × size (±1), and the keys and values of the positions up to the last token's
 * ([position][kvHeads × size], float16 of random bits between 2^-3 and 4 in size). */
export function promptAttentionData({ heads, kvHeads, size, tokens, pos }: PromptAttentionSizes) {
  const q = new Float32Array(tokens * heads * size).map(() => Math.random() * 2 - 1);
  const rows = (pos + tokens) * kvHeads * size;
  const keys = new Uint16Array(rows).map(randomHalfBits), values = new Uint16Array(rows).map(randomHalfBits);
  return { q, keys, values };
}
/** T642.12: how far got (a prompt's attention output, tokens × heads × size, from the GPU) is from the attention of
 * data (promptAttentionData's, heads of q on kvHeads, token t at pos + t reading the positions up to its own: the last
 * window of them where window is not 0) in float64: the largest difference of a head's output over the largest |value|
 * of its head over all the positions (those of the last token). NaN where got holds one (Math.max keeps it). */
export function promptAttentionOff(got: ArrayLike<number>, { q, keys, values, sinks }: AttentionData, { heads, kvHeads, size, tokens, pos, window = 0, softcap = 0 }: PromptAttentionSizes) {
  const kvDim = kvHeads * size, qDim = heads * size, scale = 1 / Math.sqrt(size), positions = pos + tokens;
  const k = Float32Array.from(keys, floatOfHalf), v = Float32Array.from(values, floatOfHalf);
  let worst = 0;
  for (let t = 0; t < tokens; t++) {
    for (let h = 0; h < heads; h++) {
      const kv = Math.floor(h / (heads / kvHeads)) * size, row = t * qDim + h * size, seen = pos + t + 1, from = window ? Math.max(0, seen - window) : 0;
      const scores = new Float64Array(seen).fill(-Infinity);
      for (let p = from; p < seen; p++) {
        let score = 0;
        for (let d = 0; d < size; d++) score += q[row + d] * scale * k[p * kvDim + kv + d];
        scores[p] = softcap > 0 ? Math.tanh(score / softcap) * softcap : score;
      }
      const sink = sinks ? sinks[h] : -Infinity;
      const most = Math.max(...scores, sink);
      let sum = sinks ? Math.exp(sink - most) : 0, largest = 0;
      for (let p = 0; p < seen; p++) sum += (scores[p] = Math.exp(scores[p] - most));  // (exp(-Infinity): 0, outside a window)
      for (let p = 0; p < positions; p++) for (let d = 0; d < size; d++) largest = Math.max(largest, Math.abs(v[p * kvDim + kv + d]));
      for (let d = 0; d < size; d++) {
        let want = 0;
        for (let p = 0; p < seen; p++) want += scores[p] * v[p * kvDim + kv + d];
        worst = Math.max(worst, Math.abs(got[row + d] - want / sum) / largest);
      }
    }
  }
  return worst;
}
export { HALVES };
