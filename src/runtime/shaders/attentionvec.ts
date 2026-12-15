// shaders/attentionvec.ts (T706): decode token flash_attn_vec shaders split from shaders/attention.ts.
import { STEP } from "./common.ts";

export type FlashShape = { headSize: number; half: boolean; subgroups: boolean; wgSize: number; kvTile: number; minSubgroup: number; sinks?: boolean; none?: string };
export type FlashVecShape = { headSize: number; subgroups: boolean; wgSize: number; kvTile: number; dSplit: number; splits: number; reduceSize: number; sinks?: boolean; none?: string };
type Subgroups = { subgroupMin?: number; subgroupMax?: number };

import { HALVES } from "./attention.ts";

// T224: the attention of one generated token, llama.cpp's decode form (flash_attn_vec_split.wgsl and
// flash_attn_vec_reduce.wgsl, chosen by ggml-webgpu.cpp's ggml_webgpu_flash_attn_vec where a query has fewer than 20
// rows): where the prompt's tiles (flashTile) leave three of their four rows of q empty for one token and run a
// workgroup a head, this runs nwg workgroups a head, each over every nwg-th KV_TILE of the positions (one subgroup:
// D_SPLIT lanes a position for q·k, the softmax online by subgroupMax and subgroupAdd, the values the same way into
// the workgroup's output), each writing its output unscaled with its sum and its largest score; a second dispatch
// (the reduce) then takes the largest of the heads' largest, rescales each part by exp(its largest − that) and
// divides by the sum of the rescaled sums. nwg doubles while 2 × nwg × KV_TILE positions fall short of the positions
// read, up to the least subgroup (llama.cpp's ggml_webgpu_flash_attn_vec_nwg; its reduce holds a part a lane): at
// position 127 two parts a head, at 1023 and 4095 as many as the least subgroup (16 on the owner's Mali). With one part
// the first dispatch writes the output itself and there is no reduce.
// Changed from the source, and why: the one row of q is the token's (no mask: it reads the positions up to its own,
// step.pos + 1), no ALiBi, soft-cap, sinks or blocks; the keys and values are this project's cache (float16 pairs in
// u32, [positions][kvHeads × headSize]) read straight from it four at a time (llama.cpp's K_DIRECT and V_DIRECT for
// f16 read vec4<f16> from the cache so); q and the output float32 [heads × headSize], the parts float32 in their own
// buffer (llama.cpp's scratch past dst); the parts' place (nwg and where the sums and largests start) a uniform of the
// run's nwg (llama.cpp's tmp_stats_base is the host's too); the values' loop over the output's vec4s runs from a
// uniform base (col_base + tx_pv: every lane goes round it as often, D_SPLIT dividing headSize / 4) and its reduction
// of the four sums is one subgroupShuffleDown of the vec4 (llama.cpp shuffles the four floats one by one), as the
// reduce's subgroupAdd; an index into the workgroup's scores is kept within them where the source reads past them.
// The shape is llama.cpp's choice (ggml-webgpu-shader-lib.hpp's get_flash_attn_vec_pipeline): KV_TILE 32
// (GGML_WEBGPU_FLASH_ATTN_VEC_MAX_KV_TILE), a workgroup of the largest subgroup, D_SPLIT the least of the least
// subgroup, 4 and the lowest bit of headSize / 4; the reduce's workgroup the larger of the largest subgroup and nwg of
// them (at most the device's threads), where llama.cpp makes a reduce pipeline for the nwg of the call and this makes
// one for the most nwg a head can have (splits: the least subgroup), which every nwg runs: for two parts a head on a
// Mali (16..16) a workgroup of 256 threads where llama.cpp's is 32 (T224's review: the same sums, more subgroups to
// share the output's vec4s).
// Where there are no subgroups (or no subgroup_id), FLASH_VEC_LANES threads stand for one subgroup, its shuffles, largest
// and sum through the workgroup's memory (a butterfly: each pair of lanes adds the same two values, so every lane holds
// the same sum), and nwg goes up to FLASH_VEC_LANES (this project's, as flashTile's LANES: llama.cpp's vec path needs
// subgroups).
export const FLASH_VEC_KV_TILE = 32, FLASH_VEC_LANES = 32;
export const flashVecShape = ({ headSize, subgroups, sinks, threads, subgroupMin = 4, subgroupMax = 128 }: Pick<FlashVecShape, "headSize" | "subgroups" | "sinks"> & { threads: number } & Subgroups): FlashVecShape => {
  const least = subgroups ? subgroupMin : FLASH_VEC_LANES, wgSize = subgroups ? subgroupMax : FLASH_VEC_LANES;
  const lowest = headSize & -headSize, dSplit = Math.min(least, 4, Math.max(lowest / 4, 1));
  return { headSize, subgroups, wgSize, kvTile: FLASH_VEC_KV_TILE, dSplit, splits: least,
    reduceSize: subgroups ? Math.max(subgroupMax, Math.min(least * subgroupMax, threads)) : FLASH_VEC_LANES, ...(sinks ? { sinks: true } : {}),
    none: headSize % 4 ? `a head of ${headSize} is not of four values` : wgSize > threads ? `subgroups of ${wgSize} are more than ${threads} threads` : undefined };
};
// Adapted from llama.cpp, ggml/src/ggml-webgpu/ggml-webgpu.cpp (ggml_webgpu_flash_attn_vec_nwg), commit 95887577, under
// the MIT License (the notice is the one above flashVec): the workgroups a head for positions
export function flashVecSplits({ splits, kvTile }: Pick<FlashVecShape, "splits" | "kvTile">, positions: number) {
  let nwg = 1;
  while (2 * nwg * kvTile < positions && nwg < splits) nwg <<= 1;
  return Math.min(nwg, splits);
}
// the bytes of the parts a dispatch of heads writes (nwg of the most a head, headSize values and two numbers each)
export const flashVecPartsBytes = ({ splits, headSize }: Pick<FlashVecShape, "splits" | "headSize">, heads: number) => heads * splits * (headSize + 2) * 4;
// the Params both dispatches read: heads, kvHeads, the scale of a score, nwg, where the sums and largests start; T261.4.2:
// the window the layer attends (0: every position)
export function flashVecParams({ headSize }: Pick<FlashVecShape, "headSize">, heads: number, kvHeads: number, nwg: number, window = 0, softcap = 0, sinkOffset = 0) {
  const bytes = new ArrayBuffer(32);
  new Uint32Array(bytes).set([heads, kvHeads, 0, nwg, heads * nwg * headSize, window, 0, sinkOffset]);
  new Float32Array(bytes, 8, 1)[0] = 1 / Math.sqrt(headSize);
  new Float32Array(bytes, 24, 1)[0] = softcap;
  return new Uint8Array(bytes);
}
// the WGSL head and helpers both take: a subgroup's shuffles, largest and sum, the subgroup's or (none) the workgroup's
// lanes' through its memory
const flashVecLanes = (subgroups: boolean, wgSize: number) => (subgroups ? /* wgsl */ `
fn shuffle_down(value: f32, delta: u32) -> f32 { return subgroupShuffleDown(value, delta); }
fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32> { return subgroupShuffleDown(value, delta); }
fn shuffle(value: f32, source: u32) -> f32 { return subgroupShuffle(value, source); }
fn lanes_max(value: f32) -> f32 { return subgroupMax(value); }
fn lanes_add(value: f32) -> f32 { return subgroupAdd(value); }
fn lanes_add4(value: vec4<f32>) -> vec4<f32> { return subgroupAdd(value); }` : /* wgsl */ `
const LANES: u32 = ${wgSize}u;
var<workgroup> lanes: array<vec4<f32>, LANES>;
var<private> lane: u32;
fn exchange(value: vec4<f32>, source: u32) -> vec4<f32> {
  lanes[lane] = value;
  workgroupBarrier();
  let got = lanes[min(source, LANES - 1u)];
  workgroupBarrier();
  return got;
}
fn shuffle_down(value: f32, delta: u32) -> f32 { return exchange(vec4<f32>(value), lane + delta).x; }
fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32> { return exchange(value, lane + delta); }
fn shuffle(value: f32, source: u32) -> f32 { return exchange(vec4<f32>(value), source).x; }
fn lanes_max(value: f32) -> f32 {
  var v = value;
  for (var delta = LANES / 2u; delta > 0u; delta >>= 1u) { v = max(v, exchange(vec4<f32>(v), lane ^ delta).x); }
  return v;
}
fn lanes_add4(value: vec4<f32>) -> vec4<f32> {
  var v = value;
  for (var delta = LANES / 2u; delta > 0u; delta >>= 1u) { v += exchange(v, lane ^ delta); }
  return v;
}
fn lanes_add(value: f32) -> f32 { return lanes_add4(vec4<f32>(value)).x; }`);
const FLASH_VEC_PARAMS = /* wgsl */ `struct Params { heads: u32, kvHeads: u32, scale: f32, nwg: u32, stats: u32, window: u32, softcap: f32, sinkOffset: u32 }`;
const flashVecHead = (subgroups: boolean) => (subgroups ? "diagnostic(off, subgroup_uniformity);\nenable subgroups;\nrequires subgroup_id;\n" : "");

// Adapted from llama.cpp, ggml/src/ggml-webgpu/wgsl-shaders/flash_attn_vec_split.wgsl and flash_attn_vec_reduce.wgsl
// (and, for flashVecShape's and flashVecSplits' numbers, ggml-webgpu.cpp and ggml-webgpu-shader-lib.hpp; commit
// 95887577, committed 2026-09-26 20:05 UTC, https://github.com/ggml-org/llama.cpp), under the MIT License:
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
//
// The first dispatch: heads × nwg workgroups (the head wg_id.x / nwg, its part wg_id.x % nwg). T261.4.2: a layer that
// attends a window (Params.window, a Gemma 3's local layers; 0: every position) reads its last window positions: the
// parts' tiles begin at the first of them (kv_first), as flashTile's begin at its workgroup's (llama.cpp gives such a
// layer the sliding window's mask of -inf and reads every tile)
export const flashVec = ({ headSize, subgroups, wgSize, kvTile, dSplit, sinks }: Pick<FlashVecShape, "headSize" | "subgroups" | "wgSize" | "kvTile" | "dSplit" | "sinks">): string => {
  // only the first subgroup works where the workgroup holds more than one (llama.cpp's); the lanes are one subgroup
  const first = subgroups ? "if (subgroup_id == 0u) {" : "{";
  return /* wgsl */ `${flashVecHead(subgroups)}
${FLASH_VEC_PARAMS}
${STEP}
@group(0) @binding(0) var<storage, read> Q: array<f32>;             // [heads × HEAD_DIM]: the token's q
@group(0) @binding(1) var<storage, read> K: array<vec2<u32>>;       // [positions][kvHeads × HEAD_DIM]: 4 f16 a vec2<u32>
@group(0) @binding(2) var<storage, read> V: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> tmp: array<f32>;     // the parts: [heads][nwg][HEAD_DIM], then from
                                                                    // params.stats [heads][nwg][the sum, the largest]
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;  // nwg 1: the output, [heads × HEAD_DIM]
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<uniform> step: Step;${sinks ? "\n@group(0) @binding(7) var<storage, read> sinks: array<f32>;" : ""}

const HEAD_DIM_QK: u32 = ${headSize}u;
const HEAD_DIM_V: u32 = ${headSize}u;
const KV_TILE: u32 = ${kvTile}u;
const WG_SIZE: u32 = ${wgSize}u;
const D_SPLIT: u32 = ${dSplit}u;
const FLOAT_MIN: f32 = -1.0e9;
const Q_CHUNKS: u32 = HEAD_DIM_QK / 4u;
const V_CHUNKS: u32 = HEAD_DIM_V / 4u;

var<workgroup> q_shmem: array<f32, HEAD_DIM_QK>;
var<workgroup> o_shmem: array<f32, HEAD_DIM_V>;
var<workgroup> inter_shmem: array<f32, KV_TILE>;
${flashVecLanes(subgroups, wgSize)}

${HALVES}
fn calc_softmax_term(kv_idx: u32) -> f32 {
    if (kv_idx >= KV_TILE) {
        return FLOAT_MIN;
    }
    var score = inter_shmem[kv_idx] * params.scale;
    if (params.softcap > 0.0) {
        score = tanh(score / params.softcap) * params.softcap;
    }
    return score;
}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>${subgroups ? `,
        @builtin(subgroup_id) subgroup_id: u32,
        @builtin(subgroup_size) subgroup_size: u32,
        @builtin(subgroup_invocation_id) sg_inv_id: u32) {` : `) {
    lane = local_id.x;
    let subgroup_size = WG_SIZE;
    let sg_inv_id = local_id.x;`}
    var row_max = FLOAT_MIN;
    var exp_sum = 0.0;

    for (var i = local_id.x; i < HEAD_DIM_V; i += WG_SIZE) {
        o_shmem[i] = 0.0;
    }

    let iwg = wg_id.x % params.nwg;
    let head_idx = wg_id.x / params.nwg;
    let k_head_idx = head_idx / (params.heads / params.kvHeads);
    let stride_k1 = params.kvHeads * HEAD_DIM_QK;
    let k_head_offset = k_head_idx * HEAD_DIM_QK;
    let v_head_offset = k_head_idx * HEAD_DIM_V;
    // the token's positions: up to its own
    let seq_len_kv = step.pos + 1u;
    let kv_first = select(0u, seq_len_kv - min(params.window, seq_len_kv), params.window > 0u);

    // load the single Q row into shared memory
    for (var elem_idx = local_id.x; elem_idx < HEAD_DIM_QK; elem_idx += WG_SIZE) {
        q_shmem[elem_idx] = Q[head_idx * HEAD_DIM_QK + elem_idx];
    }

    for (var kv_tile = kv_first + iwg * KV_TILE; kv_tile < seq_len_kv; kv_tile += KV_TILE * params.nwg) {
        for (var elem_idx = local_id.x; elem_idx < KV_TILE; elem_idx += WG_SIZE) {
            inter_shmem[elem_idx] = 0.0;
        }

        workgroupBarrier();

        // accumulate q block * k block into registers across the entire KV tile
        let num_of_threads: u32 = D_SPLIT;
        let tx = sg_inv_id % num_of_threads;
        let ty = sg_inv_id / num_of_threads;
        ${first}
            for (var kv_base: u32 = 0u; kv_base < KV_TILE; kv_base += subgroup_size / D_SPLIT) {
                let kv_idx = kv_base + ty;
                var partial_sum: f32 = 0.0;
                let kv_valid = kv_idx < KV_TILE && (kv_tile + kv_idx) < seq_len_kv;
                if (kv_valid) {
                    for (var i = tx; i < Q_CHUNKS; i += num_of_threads) {
                        let q_off = i * 4u;
                        let qv = vec4<f32>(
                            q_shmem[q_off + 0u],
                            q_shmem[q_off + 1u],
                            q_shmem[q_off + 2u],
                            q_shmem[q_off + 3u]);
                        let idx = k_head_offset + (kv_tile + kv_idx) * stride_k1 + (i * 4u);
                        let kv = halves(K[idx >> 2u]);
                        partial_sum += dot(qv, kv);
                    }
                }
                var sum = partial_sum;
                // Reduce over tx threads (NL) for this ty stripe.
                var tx_delta = num_of_threads >> 1u;
                loop {
                    if (tx_delta == 0u) {
                        break;
                    }
                    let sh = shuffle_down(sum, tx_delta);
                    if (tx < tx_delta) {
                        sum += sh;
                    }
                    tx_delta >>= 1u;
                }

                let sum_bcast = shuffle(sum, num_of_threads * ty);
                if (tx == 0u && kv_valid) {
                    inter_shmem[kv_idx] = sum_bcast;
                }
            }
        }

        workgroupBarrier();

        // online softmax
        ${first}
            let prev_max = row_max;
            var final_max = prev_max;
            // pass 1: compute final max across the full KV tile in chunks
            for (var kv_offset = 0u; kv_offset < KV_TILE; kv_offset += subgroup_size) {
                let kv_idx = kv_offset + sg_inv_id;
                let kv_valid = kv_tile + kv_idx < seq_len_kv && kv_idx < KV_TILE;
                let softmax_term = select(FLOAT_MIN, calc_softmax_term(kv_idx), kv_valid);
                final_max = lanes_max(max(final_max, softmax_term));
            }

            var total_exp_term: f32 = 0.0;
            // pass 2: compute exp sum and write P using final_max
            for (var kv_offset = 0u; kv_offset < KV_TILE; kv_offset += subgroup_size) {
                let kv_idx = kv_offset + sg_inv_id;
                let softmax_term = calc_softmax_term(kv_idx);
                let cur_p = select(0.0,
                                   exp(softmax_term - final_max),
                                   kv_tile + kv_idx < seq_len_kv && kv_idx < KV_TILE);
                total_exp_term += lanes_add(cur_p);
                if (kv_idx < KV_TILE) {
                    inter_shmem[kv_idx] = cur_p;
                }
            }

            let cur_exp = exp(prev_max - final_max);

            row_max = final_max;
            exp_sum = exp_sum * cur_exp + total_exp_term;

            for (var elem_idx = sg_inv_id; elem_idx < HEAD_DIM_V; elem_idx += subgroup_size) {
                o_shmem[elem_idx] = o_shmem[elem_idx] * cur_exp;
            }
        }

        workgroupBarrier();

        // we have P (KV_TILE) in inter_shmem and V (KV_TILE x head_dim_v) in the cache
        // we want to compute O += P * V across the full KV tile
        let ne_threads : u32 = subgroup_size / D_SPLIT;
        let nl_threads = max(1u, subgroup_size / ne_threads);
        let tx_pv = sg_inv_id % nl_threads;
        let ty_pv = sg_inv_id / nl_threads;
        ${first}
            for (var col_base = 0u; col_base < V_CHUNKS; col_base += nl_threads) {
                let vec_col = col_base + tx_pv;
                var lo = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                for (var cc = 0u; cc * ne_threads < KV_TILE; cc += 1u) {
                    let kv_idx = cc * ne_threads + ty_pv;
                    if (kv_idx >= KV_TILE) {
                        continue;
                    }
                    let v_row = kv_tile + kv_idx;
                    if (v_row >= seq_len_kv) {
                        continue;
                    }

                    let p = inter_shmem[kv_idx];
                    let v_idx = v_head_offset + v_row * stride_k1 + vec_col * 4u;
                    lo += p * halves(V[v_idx >> 2u]);
                }

                // Reduce over ty threads (NE) for this tx thread.
                var ty_delta = ne_threads >> 1u;
                loop {
                    if (ty_delta == 0u) {
                        break;
                    }
                    let sh = shuffle_down4(lo, ty_delta * nl_threads);
                    if (ty_pv < ty_delta) {
                        lo += sh;
                    }
                    ty_delta >>= 1u;
                }

                if (ty_pv == 0u) {
                    let elem_base = vec_col * 4u;
                    o_shmem[elem_base + 0u] = o_shmem[elem_base + 0u] + lo.x;
                    o_shmem[elem_base + 1u] = o_shmem[elem_base + 1u] + lo.y;
                    o_shmem[elem_base + 2u] = o_shmem[elem_base + 2u] + lo.z;
                    o_shmem[elem_base + 3u] = o_shmem[elem_base + 3u] + lo.w;
                }
            }
        }

        workgroupBarrier();
    }

    ${first}
        if (params.nwg == 1u) {${sinks ? `
            let sink = sinks[params.sinkOffset + head_idx];
            let final_max = max(row_max, sink);
            let sink_scale = exp(row_max - final_max);
            let total_exp_sum = exp_sum * sink_scale + exp(sink - final_max);
            let scale = select(0.0, sink_scale / total_exp_sum, total_exp_sum != 0.0);` : `
            let scale = select(0.0, 1.0 / exp_sum, exp_sum != 0.0);`}
            let row_base: u32 = head_idx * HEAD_DIM_V;
            for (var elem_base = sg_inv_id * 4u; elem_base < HEAD_DIM_V; elem_base += subgroup_size * 4u) {
                let v = vec4<f32>(
                    o_shmem[elem_base + 0u] * scale,
                    o_shmem[elem_base + 1u] * scale,
                    o_shmem[elem_base + 2u] * scale,
                    o_shmem[elem_base + 3u] * scale
                );
                dst[(row_base + elem_base) >> 2u] = v;
            }
        } else {
            let rid = head_idx;
            let tmp_row_data_base = rid * (HEAD_DIM_V * params.nwg) + iwg * HEAD_DIM_V;
            let tmp_row_stats_base = params.stats + rid * (2u * params.nwg) + 2u * iwg;
            for (var elem_base = sg_inv_id * 4u; elem_base < HEAD_DIM_V; elem_base += subgroup_size * 4u) {
                let tbase = tmp_row_data_base + elem_base;
                tmp[tbase + 0u] = o_shmem[elem_base + 0u];
                tmp[tbase + 1u] = o_shmem[elem_base + 1u];
                tmp[tbase + 2u] = o_shmem[elem_base + 2u];
                tmp[tbase + 3u] = o_shmem[elem_base + 3u];
            }
            if (sg_inv_id == 0u) {
                tmp[tmp_row_stats_base + 0u] = exp_sum;
                tmp[tmp_row_stats_base + 1u] = row_max;
            }
        }
    }
}`;
};
// The second dispatch (where nwg is more than 1): a workgroup a head, a lane a part (the reduce's subgroup, or the
// lanes)
export const flashVecReduce = ({ headSize, subgroups, reduceSize, sinks }: Pick<FlashVecShape, "headSize" | "subgroups" | "reduceSize" | "sinks">): string => /* wgsl */ `${flashVecHead(subgroups)}
${FLASH_VEC_PARAMS}
@group(0) @binding(0) var<storage, read> tmp: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;${sinks ? "\n@group(0) @binding(3) var<storage, read> sinks: array<f32>;" : ""}

const HEAD_DIM_V: u32 = ${headSize}u;
const WG_SIZE: u32 = ${reduceSize}u;
const FLOAT_MIN: f32 = -1.0e9;
${flashVecLanes(subgroups, reduceSize)}

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>${subgroups ? `,
        @builtin(subgroup_id) subgroup_id: u32,
        @builtin(num_subgroups) num_subgroups: u32,
        @builtin(subgroup_size) subgroup_size: u32,
        @builtin(subgroup_invocation_id) sg_inv_id: u32) {` : `) {
    lane = local_id.x;
    let subgroup_id = 0u;
    let num_subgroups = 1u;
    let subgroup_size = WG_SIZE;
    let sg_inv_id = local_id.x;`}
    let rid = wg_id.x;
    let row_base = rid * HEAD_DIM_V;

    let thread = sg_inv_id;
    if (params.nwg > subgroup_size) {
        return;
    }

    let stats_base = params.stats + rid * (2u * params.nwg);
    let active_thread = thread < params.nwg;
    let part = min(thread, params.nwg - 1u);
    let si = select(0.0, tmp[stats_base + 2u * part + 0u], active_thread);
    let mi = select(FLOAT_MIN, tmp[stats_base + 2u * part + 1u], active_thread);
    let m = lanes_max(mi);
    let ms = select(0.0, exp(mi - m), active_thread);
    let s = lanes_add(si * ms);${sinks ? `
    let sink = sinks[params.sinkOffset + rid];
    let m_all = max(m, sink);
    let part_scale = exp(m - m_all);
    let s_all = s * part_scale + exp(sink - m_all);
    let inv_s = select(0.0, part_scale / s_all, s_all != 0.0);` : `
    let inv_s = select(0.0, 1.0 / s, s != 0.0);`}

    let row_tmp_base = rid * (HEAD_DIM_V * params.nwg);
    for (var elem_base = subgroup_id * 4u; elem_base < HEAD_DIM_V; elem_base += num_subgroups * 4u) {
        var weighted = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (active_thread) {
            let src = row_tmp_base + thread * HEAD_DIM_V + elem_base;
            weighted = vec4<f32>(tmp[src + 0u], tmp[src + 1u], tmp[src + 2u], tmp[src + 3u]) * ms;
        }

        let sum = lanes_add4(weighted);

        if (thread == 0u) {
            dst[(row_base + elem_base) >> 2u] = sum * inv_s;
        }
    }
}`;
/** T224: the made-up numbers of a check of a token's attention (the engine's, gpu.js, and /benchmark/'s): q of heads
 * × size (±1; the heads in steep TOKEN_ATTENTION_STEEP times that, whose scores then spread over hundreds: a largest of
 * a softmax or of the reduce that is not the largest of all makes exp() go past float32 there, where a largest taken
 * wrong cancels out of any softmax whose scores are within 88 of each other), and the keys and values of positions
 * and TOKEN_ATTENTION_PAST more ([position][kvHeads × size], float16 of random bits between 2^-3 and 4 in size: those
 * past the token's must not be read). A steep head's key at TOKEN_ATTENTION_PEAK (in the second KV_TILE: flash_attn_vec's
 * second part where there are two or more) is 4 in the sign of its q, so that its score is hundreds above every other:
 * random keys alone leave every part's largest within 88 of the largest of all (the CI's mutations, T224: the reduce
 * taking part 0's largest passed), and a part's largest must be that far from another's to be seen. */
