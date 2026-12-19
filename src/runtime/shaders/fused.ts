// shaders/fused.ts (T351): a layer of a generated token in five dispatches (T150): llama.cpp's matrix × vector with
// the norm on its read and RoPE, the residual add or SwiGLU on its write, the same on ONNX Runtime's DP4A (T175, with
// NORM_QUANTIZE) and on ternary weights (T232).
// A part of src/runtime/shaders.ts, which is the window: everything outside src/runtime/shaders/ imports that file and no part.
// The statements are those of the one file shaders.js was, as they were. A part takes its neighbours' names by static imports (T367.3:
// a bundler links them).
//
// The notice of what NORM_QUANTIZE (with steps.ts's SCALE_WORD, which its text holds) takes its test of a float's bits from (isnan() of TensorFlow.js,
// tfjs-backend-webgpu/src/webgpu_program.ts: `(floatToUint & 0x7fffffffu) > 0x7f800000u`; said above sample.ts's
// SAMPLER_COMMON, with what was changed, where this notice stands too; copied here, as this file holds lines of that form: the bits of a value without the sign, the largest of them, and scale_word's test of it).
/*! Copyright 2022 Google LLC. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
 * an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations under the License.
 */
import { GROUP, STEP } from "./common.ts";
import { GET_BYTE_I32 } from "./prompttiles.ts";
import { GELU_ERF_FN } from "./steps.ts";

// (T368.5) what a fused matrix reads (the stream through the norm, or as it is) and what becomes of its rows: the
// names a maker's text branches on. (T379.1) Each a list of values, which the catalogue walks (engine.ts), and the
// type is made of the list: a name more is written here once
// (T642.10: the outputs are the keys of FUSED_WRITES, below, in its order)
const FUSED_INPUTS = ["norm", "plain"] as const;
export type FusedInput = (typeof FUSED_INPUTS)[number];
export type FusedOutput = keyof typeof FUSED_WRITES;
// the rows a workgroup has, of the two forms a token's matrix takes: the model's worker dispatches by them, and so does
// /benchmark/, which runs these two texts (T624.2) and matvec.ts's MMVQ form of the first. (T391.4: here, so that
// this part reads nothing of matvec.ts)
export const MUL_MAT_VEC_ROWS = 4;  // llama.cpp's WEBGPU_MUL_MAT_VEC_LEGACY_Q_OUTPUTS_PER_WG
export const ORT_DP4A_MATVEC_ROWS = 4;  // ORT's tile_size_n for DP4AMatMulNBitsSmallMProgram

// ---- T150: a layer of a generated token in five dispatches where the separate steps take fourteen (RMSNorm; q, k and
// v; RoPE and the cache; the attention; o; the residual add; RMSNorm; gate and up; SwiGLU; down; the residual add):
//   1. q, k and v as one matrix (their rows one after the other in one buffer), the norm on its read of the input, and
//      RoPE and the cache on its write: q turned into q, k turned and v as they are into the cache at step.pos
//   2. the attention (flashTile, as the prompt's)
//   3. o, its product added to the residual stream on its write
//   4. gate and up in one workgroup (gate's rows, then up's in the same buffer), the norm on the read, SwiGLU on the
//      write
//   5. down, added to the residual stream on its write
// For /benchmark/'s GPU section first (T150), and for the model's GPU worker when it generates on the GPU (T152).
// The matrix × vector is llama.cpp's mul_mat_vec in its widened form (T149's mulMatVec), and each fold takes its form
// from a public implementation:
//   - gate and up in one kernel with the GLU on the write: llama.cpp's CUDA mul_mat_vec_q with its fusion (mmvq.cu:
//     vgate beside vx, tmp_gate beside tmp, reduced alike, and result *= silu(gate) where a row is written; commit
//     2145525a). Here the two matrices are one buffer, up's rows `second` rows after gate's.
//   - the residual added on the write: the same kernel's x_bias (result += x_biases[j], an ADD after the MUL_MAT fused
//     into it), and MLC LLM's fused matmul and add (FuseDequantizeMatmulEwise, Apache-2.0)
//   - q, k and v (and gate and up) as one matrix: MLC LLM's Llama (qkv_proj and gate_up_proj, Apache-2.0)
//   - RoPE and the cache on the write: llama.cpp's CUDA fuses rope and set_rows (ggml-cuda.cu, rope_set_rows_ops) into
//     one kernel after the matrix; here into the matrix's own write, since a workgroup's 4 rows hold whole pairs (the
//     neighbours RoPE turns together, and the pairs of float16 the cache holds a u32). The turning is ROPE's (steps.ts).
//   - RMSNorm on the read: the norm's scale 1 / sqrt(mean(x²) + eps) is one number for the whole row, so it comes out of
//     the sum: W·(g ⊙ x·s) = s × W·(g ⊙ x). Every workgroup reads all of x once anyway, and adds up x² beside the rows'
//     sums in the same reduction (FlashNorm, Graef et al. 2024, arXiv 2407.09577: the scale deferred past the matrix).
//     No public WGSL does this (llama.cpp's WebGPU fuses the norm with its weight only, rms_norm_mul.wgsl): the lines
//     are this project's, written as llama.cpp's rms_norm_mul computes it (eps inside the sqrt with the mean, as the
//     engine's rmsnorm and steps.ts's RMSNORM). Checked (T150, Fable): the deferred scale rounds once at the end where the
//     separate form rounds every x·s, so both are within a few float32 ulp of float64 (4e-7 of the largest row at
//     worst, with channels at 1000× the rest too: the sum of x² adds the small terms among themselves before the tree
//     meets a large one). What it costs a workgroup: reading g (4·dim bytes from the cache, beside x) and 2·dim more
//     ALU next to the rows' 4·dim·1.125 bytes from DRAM; what it saves a layer: two dispatches and a vector written and
//     read. Which is cheaper is the device's (the layer table's fused row against the separate one).
//     A norm of a head (Qwen3's q and k, T153) cannot go on the write: a head's rows span headSize / 4 workgroups and
//     WGSL has no sum across them; the read side stays as it is, the write side gets a small dispatch after the matrix.
// Changed from mul_mat_vec besides: the sums are SUMS (the rows', gate's rows' too, and x²'s), reduced as llama.cpp
// reduces its rows' (the workgroup's tree, or subgroupAdd), into totals that the write (the epilogue) reads; where a
// row is written differs by the output. The weights' layout, the scales and Params' first four are T149's.
//
// Adapted from llama.cpp, ggml/src/ggml-webgpu/wgsl-shaders/mul_mat_vec.wgsl and mul_mat_vec_acc.tmpl (MUL_ACC_Q8_0),
// and ggml/src/ggml-cuda/mmvq.cu (the fusion of gate, bias and GLU) (https://github.com/ggml-org/llama.cpp, commit
// 2145525a, 2026-09-26), under the MIT License:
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
// input: "norm" (x is the residual stream, normed on the read with norm_weight from params.normAt) or "plain".
// output: "rope" (rows of q, then kvRows of k, then of v: q into q, k and v into the cache at step.pos), "add" (added
// to dst: the residual stream), "swiglu" (silu(gate) × up into dst, up's rows params.second after gate's) or "write"
// (into dst: the classifier's logits, T151). T261.4.2: "geglu", as "swiglu" with GELU's line where SiLU's is (a Gemma
// 3's gate: steps.ts's GEGLU, the tanh approximation as the CPU's geglu kernel has it, as glu.wgsl's GEGLU writes it).
// Bindings: 0 the weights, 1 their scales, 2 x, 3 params; 4 norm_weight (norm); 5 dst (add, swiglu, write), or 5 q,
// 6 the keys, 7 the values, 8 the angles and 9 the step (rope). T151 (T150's review, (c)): the position is the Step's
// (a uniform of its own, which a run of tokens on the GPU copies from the sampler's state after each token), and the
// angles are the whole table of RoPE on the GPU, a row a position: the cos of its headSize / 2 angles, then their sin
// (the rows of the CPU's table: the model's own, Llama 3's scaling too).
const FUSED_PARAMS = /* wgsl */ `struct Params { rows: u32, words: u32, perRow: u32, second: u32, eps: f32, normAt: u32, qRows: u32, kvRows: u32,
                headSize: u32, turned: u32, unused0: u32, unused1: u32 }`;
// T642.6: FUSED_PARAMS's bytes, made here beside the struct and nowhere else (words and perRow from the width n)
export function fusedParams({ rows, n, second = 0, eps = 0, normAt = 0, qRows = 0, kvRows = 0, headSize = 0, turned = 0 }:
  { rows: number; n: number; second?: number; eps?: number; normAt?: number; qRows?: number; kvRows?: number; headSize?: number; turned?: number }) {
  const bytes = new ArrayBuffer(48);
  new Uint32Array(bytes).set([rows, n / 4, n / GROUP, second, 0, normAt, qRows, kvRows, headSize, turned, 0, 0]);
  new Float32Array(bytes, 16, 1)[0] = eps;
  return new Uint8Array(bytes);
}
// where the write of an output goes (bindings 5 on): T150's, and T175's DP4A form's alike. T226: the write of a pair
// is a function (write_pair), which TOKEN_ROPE below calls too: the same lines where the matrix's write cannot turn
// the pair yet (a bias or a head's norm comes between)
// T379.2: the Step struct is declared where the step is bound (the "rope" output), and in no other text
const ROPE_OUTPUTS = `${STEP}
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> keys: array<u32>;
@group(0) @binding(7) var<storage, read_write> values: array<u32>;
@group(0) @binding(8) var<storage, read> angles: array<f32>;
@group(0) @binding(9) var<uniform> step: Step;

// a pair of neighbouring rows (row even, v0 and v1 their values): q's turned into q; k's turned and v's as they are
// into the cache at pos
fn write_pair(row: u32, v0: f32, v1: f32) {
    let size = params.headSize;
    let half = size / 2u;
    let at = step.pos * size;  // the position's row of the table: its cos, then its sin
    if (row < params.qRows) {
        let in_head = row % size;
        if (in_head < params.turned) {
            let c = angles[at + in_head / 2u];
            let s = angles[at + half + in_head / 2u];
            q[row] = v0 * c - v1 * s;
            q[row + 1u] = v0 * s + v1 * c;
        } else {
            q[row] = v0;
            q[row + 1u] = v1;
        }
    } else if (row < params.qRows + params.kvRows) {
        let j = row - params.qRows;
        var key = vec2<f32>(v0, v1);
        let in_head = j % size;
        if (in_head < params.turned) {
            let c = angles[at + in_head / 2u];
            let s = angles[at + half + in_head / 2u];
            key = vec2<f32>(key.x * c - key.y * s, key.x * s + key.y * c);
        }
        keys[step.pos * params.kvRows / 2u + j / 2u] = pack2x16float(key);
    } else {
        let j = row - params.qRows - params.kvRows;
        values[step.pos * params.kvRows / 2u + j / 2u] = pack2x16float(vec2<f32>(v0, v1));
    }
}`;
const DST_OUTPUT = "@group(0) @binding(5) var<storage, read_write> dst: array<f32>;";
// The write (the epilogue), T150's and T175's DP4A form's alike: a workgroup's OUTPUTS_PER_WG rows from row_base on,
// their sums in totals (up's rows' after them, for SwiGLU), each times scale (the norm's, or 1), by thread thread_id
const ROPE_WRITE = `    // a pair of neighbouring rows a thread
    if (thread_id < OUTPUTS_PER_WG / 2u) {
        let row = row_base + 2u * thread_id;
        if (row < params.rows) {
            write_pair(row, totals[2u * thread_id] * scale, totals[2u * thread_id + 1u] * scale);
        }
    }`;
// a row a thread, its value written by the output's line
const rowWrite = (line: string) => `    if (thread_id < OUTPUTS_PER_WG) {
        let row = row_base + thread_id;
        if (row < params.rows) {
            let value = totals[thread_id] * scale;${line}
        }
    }`;
// (T642.10) Each output of a fused matrix: its bindings (5 on), the write of its rows (the epilogue), and how many
// matrices it reads (gate's and up's for a GLU). The catalogue walks the keys in this order (engine.ts): an output
// more is a row here, the last
const FUSED_WRITES = {
  rope: { bindings: ROPE_OUTPUTS, write: ROPE_WRITE, matrices: 1 },
  add: { bindings: DST_OUTPUT, write: rowWrite(`
            dst[row] = dst[row] + value;`), matrices: 1 },
  swiglu: { bindings: DST_OUTPUT, write: rowWrite(`
            // llama.cpp's result *= silu(gate_value), as the GLU writes it (glu.wgsl's OP_SWIGLU)
            let gate = value;
            let up = totals[OUTPUTS_PER_WG + thread_id] * scale;
            dst[row] = gate / (1.0 + exp(-gate)) * up;`), matrices: 2 },
  write: { bindings: DST_OUTPUT, write: rowWrite(`
            dst[row] = value;`), matrices: 1 },
  // (T261.4.2: "geglu", a Gemma 3's gate, the last: the rows before it are where they were)
  geglu: { bindings: DST_OUTPUT, write: rowWrite(`
            let gate = value;
            let up = totals[OUTPUTS_PER_WG + thread_id] * scale;
            dst[row] = 0.5 * gate * (1.0 + tanh(clamp(0.7978845608028654 * (gate + 0.044715 * gate * gate * gate), -9.010913, 9.010913))) * up;`), matrices: 2 },
  // (T344: "geglu_erf", a Spark-X2.5's gate, the exact GELU by llama.cpp's erf, steps.ts's GELU_ERF_FN beside the
  // bindings; the last: the rows before it are where they were)
  geglu_erf: { bindings: `${DST_OUTPUT}
${GELU_ERF_FN}`, write: rowWrite(`
            let up = totals[OUTPUTS_PER_WG + thread_id] * scale;
            dst[row] = gelu_erf(value) * up;`), matrices: 2 },
};
const FUSED_OUTPUTS: readonly FusedOutput[] = ["rope", "add", "swiglu", "write", "geglu", "geglu_erf"];
// T226: RoPE and the cache of a generated token whose q, k and v cannot be turned on their matrix's write: Qwen2's
// biases (ADD) and Qwen3's norms of the heads (HEAD_NORM) come between, as on the CPU and in a prompt's block (T153:
// the biases, the norms of the heads, RoPE). The matrix then writes q, k and v as they are into one buffer (output
// "write": the rows of q, then k's, then v's), those dispatches change them in place, and this one does with every
// pair what the matrix's write would have done (write_pair above: ROPE's turning, the keys and values as pairs of
// float16 into the cache at step.pos). One workgroup, a thread a pair. Bindings: 2 the rows, 3 the matrix's Params
// (rows, qRows, kvRows, headSize, turned), 5 to 9 as the fused "rope"
export const TOKEN_ROPE = /* wgsl */ `
${FUSED_PARAMS}
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
${ROPE_OUTPUTS}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) t: u32) {
    for (var row = 2u * t; row < params.rows; row += 128u) {
        write_pair(row, src1[row], src1[row + 1u]);
    }
}`;
// (T391.4) mul_mat_vec's main() as far as the rows its workgroup has: the builtins (those of subgroups where the
// text sums by them), the thread's number (thread_id), and the workgroup's first row (row_base), after leaving where
// the dispatch's workgroups go past the rows. The text of this part's fusedMatVec and of matvec.ts's mulMatVec (the
// MMVQ form alone since T624.2), which go on from row_base each its own way; "@compute @workgroup_size(WG_SIZE)"
// stands before it in both (a maker of WGSL is known by that line in its own source: tests/lib/shader-makers.ts). params
// is either one's uniform (rows)
const mulMatVecMain = (subgroups: boolean): string => /* wgsl */ `fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>${subgroups ? `,
    @builtin(subgroup_id) subgroup_id: u32,
    @builtin(subgroup_invocation_id) subgroup_invocation_id: u32,
    @builtin(num_subgroups) num_subgroups: u32,
    @builtin(subgroup_size) subgroup_size: u32` : ""}
) {
    let thread_id = local_id.x;

    let wg_linear = wg_id.y * num_wg.x + wg_id.x;
    let output_groups = (params.rows + OUTPUTS_PER_WG - 1u) / OUTPUTS_PER_WG;
    if (wg_linear >= output_groups) {
        return;
    }

    let row_base = wg_linear * OUTPUTS_PER_WG;`;
export const fusedMatVec =({ input, output, subgroups }: { input: FusedInput; output: FusedOutput; subgroups: boolean }): string => {
  const norm = input === "norm", { matrices } = FUSED_WRITES[output], glu = matrices === 2;
  const sums = MUL_MAT_VEC_ROWS * matrices + (norm ? 1 : 0);
  return /* wgsl */ `${subgroups ? "enable subgroups;\nrequires subgroup_id;\n" : ""}
${FUSED_PARAMS}
@group(0) @binding(0) var<storage, read> src0: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
${norm ? "@group(0) @binding(4) var<storage, read> norm_weight: array<f32>;" : ""}
${FUSED_WRITES[output].bindings}

const WG_SIZE = 256u;
const OUTPUTS_PER_WG = ${MUL_MAT_VEC_ROWS}u;
const BLOCK_SIZE = 32u;
const THREADS_PER_BLOCK = 4u;
const ELEMS_PER_THREAD = BLOCK_SIZE / THREADS_PER_BLOCK;
const SUMS = ${sums}u;${norm ? `
const SQUARES = OUTPUTS_PER_WG * ${matrices}u;  // where the sum of x² is: after the rows' sums (up's rows' too)` : ""}

${GET_BYTE_I32}

// a row's sum at the thread's part of a block: llama.cpp's inner loop, for one row of either matrix
fn block_dot(weight_row: u32, block: u32, thread_within_block: u32, x_block: array<f32, ELEMS_PER_THREAD>) -> f32 {
    let d = scales[weight_row * params.perRow + block];
    let block_word_base = weight_row * params.words + block * (BLOCK_SIZE / 4u);
    var q_packed: array<u32, ELEMS_PER_THREAD / 4u>;
    for (var packed_idx = 0u; packed_idx < ELEMS_PER_THREAD / 4u; packed_idx++) {
        q_packed[packed_idx] = src0[block_word_base + thread_within_block * 2u + packed_idx];
    }
    var row_sum = 0.0;
    for (var packed_idx = 0u; packed_idx < ELEMS_PER_THREAD / 4u; packed_idx++) {
        for (var byte_idx = 0u; byte_idx < 4u; byte_idx++) {
            let q_val = f32(get_byte_i32(q_packed[packed_idx], byte_idx)) * d;
            row_sum += q_val * x_block[packed_idx * 4u + byte_idx];
        }
    }
    return row_sum;
}

// the sums as the reduction takes them: the rows' (acc), then up's rows' (acc_up, beside acc as mmvq.cu's tmp_gate beside tmp), then x²
fn accumulate_vec_dot(thread_id: u32, row_base: u32) -> array<f32, SUMS> {
    var acc: array<f32, OUTPUTS_PER_WG>;${glu ? `
    var acc_up: array<f32, OUTPUTS_PER_WG>;` : ""}${norm ? `
    var squares = 0.0;` : ""}

    let num_blocks = params.perRow;
    let thread_within_block = thread_id % THREADS_PER_BLOCK;
    for (var block = thread_id / THREADS_PER_BLOCK; block < num_blocks; block += WG_SIZE / THREADS_PER_BLOCK) {
        let x_base = block * BLOCK_SIZE + thread_within_block * ELEMS_PER_THREAD;
        var x_block: array<f32, ELEMS_PER_THREAD>;
        for (var i = 0u; i < ELEMS_PER_THREAD; i++) {
            x_block[i] = src1[x_base + i];${norm ? `
            // the workgroup reads each value of x once: x² for the norm's scale, and the norm's weight now
            squares += x_block[i] * x_block[i];
            x_block[i] *= norm_weight[params.normAt + x_base + i];` : ""}
        }
        for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
            let output_row = row_base + row;
            if (output_row < params.rows) {
                acc[row] += block_dot(output_row, block, thread_within_block, x_block);${glu ? `
                // up's row, params.second rows after gate's (mmvq.cu's vgate beside vx)
                acc_up[row] += block_dot(output_row + params.second, block, thread_within_block, x_block);` : ""}
            }
        }
    }

    var sums: array<f32, SUMS>;
    for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
        sums[row] = acc[row];${glu ? `
        sums[OUTPUTS_PER_WG + row] = acc_up[row];` : ""}
    }${norm ? `
    sums[SQUARES] = squares;` : ""}
    return sums;
}

// Flattened as [sum][thread] to keep each sum's reduction contiguous in memory.
var<workgroup> partial_sums: array<f32, SUMS * WG_SIZE>;
// what the reduction leaves: each sum of the workgroup, for the write
var<workgroup> totals: array<f32, SUMS>;

fn partial_index(sum: u32, thread: u32) -> u32 {
    return sum * WG_SIZE + thread;
}

@compute @workgroup_size(WG_SIZE)
${mulMatVecMain(subgroups)}

    let acc = accumulate_vec_dot(thread_id, row_base);
${subgroups ? `
    for (var sum = 0u; sum < SUMS; sum++) {
        let subgroup_total = subgroupAdd(acc[sum]);
        if (subgroup_invocation_id == 0u) {
            partial_sums[partial_index(sum, subgroup_id)] = subgroup_total;
        }
    }

    workgroupBarrier();

    for (var sum = subgroup_id; sum < SUMS; sum += num_subgroups) {
        var sum_acc = 0.0f;
        for (var k = subgroup_invocation_id; k < num_subgroups; k += subgroup_size) {
            sum_acc += partial_sums[partial_index(sum, k)];
        }
        let sum_total = subgroupAdd(sum_acc);
        if (subgroup_invocation_id == 0) {
            totals[sum] = sum_total;
        }
    }` : `
    for (var sum = 0u; sum < SUMS; sum++) {
        partial_sums[partial_index(sum, thread_id)] = acc[sum];
    }

    workgroupBarrier();

    var stride = WG_SIZE / 2u;

    while (stride > 0) {
        if (thread_id < stride) {
            for (var sum = 0u; sum < SUMS; sum++) {
                partial_sums[partial_index(sum, thread_id)] += partial_sums[partial_index(sum, thread_id + stride)];
            }
        }

        workgroupBarrier();
        stride = stride / 2;
    }

    if (thread_id < SUMS) {
        totals[thread_id] = partial_sums[partial_index(thread_id, 0)];
    }`}

    workgroupBarrier();

    // the write: the norm's scale on every sum (s × W·(g ⊙ x)), then what the output does with a row
    let scale = ${norm ? "1.0 / sqrt(totals[SQUARES] / f32(params.perRow * BLOCK_SIZE) + params.eps)" : "1.0"};
${FUSED_WRITES[output].write}
}`;
};

export { FUSED_INPUTS, FUSED_OUTPUTS, mulMatVecMain, FUSED_PARAMS, FUSED_WRITES };

// Shared WGSL DP4A matvec entry header, tile-load prelude, and workgroup reduction (T3162.2.2).
export const DP4A_MAIN_HEAD = /* wgsl */ `@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    let workgroup_idx = wg_id.y * num_wg.x + wg_id.x;
    let num_N_tile = (params.rows + tile_size - 1u) / tile_size;
    if (workgroup_idx >= num_N_tile) {
        return;
    }`;

export const DP4A_TILE_LOAD = /* wgsl */ `    for (var kidx_v:u32 = 0; kidx_v < K32; kidx_v += tile_size_k_vec)
    {
        // Load Phase: Populate shared memory for the workgroup.
        if (local_idx < double_tile_size_k_vec)
        {
        loadSHMA(kidx_v * 2, local_idx);
        }
        workgroupBarrier();
        var own_a: vec4<u32> = tile_A[local_col * 2];
        var own_a1: vec4<u32> = tile_A[local_col * 2 + 1];
        var own_scale_a = scale_A[local_col];`;

export const dp4aReduceTotals = (limitExpr: string, scaleComment: string): string => /* wgsl */ `    if (local_idx < ${limitExpr}) {
      // Do reduce sum to get final output.
      var output_value = f32(0);
      for (var b = 0u; b < tile_size_k_vec; b++) {
        output_value += inter_results[local_idx][b];
      }
      totals[local_idx] = output_value;
    }

    workgroupBarrier();

    let thread_id = local_idx;
    let row_base = b_global_base;
    let scale = 1.0;${scaleComment}`;
