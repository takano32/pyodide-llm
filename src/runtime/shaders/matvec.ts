// shaders/matvec.ts (T351, T3160.3.1): T149's matrix times one vector in the forms of public implementations that the engine has
// no text of: llama.cpp's mul_mat_vec in its MMVQ form (the int8 dot) and ONNX Runtime's MatMulNBits, each under its
// notice below, plus T270/T313 ternary benchmark forms.
import { wgslFn } from "./common.ts";
import { DP4A_MAIN_HEAD, DP4A_TILE_LOAD, MUL_MAT_VEC_ROWS, ORT_DP4A_MATVEC_ROWS, mulMatVecMain, FUSED_PARAMS, FUSED_WRITES, dp4aReduceTotals } from "./fused.ts";
import { WGSL_MODULES } from "./wgsl-bundle.ts";

export const ORT_MATVEC_ROWS = 8; // ORT's tile_size for MatMulNBitsProgram
const MATVEC_SHAPE = /* wgsl */ `struct Shape { rows: u32, words: u32, perRow: u32, first: u32 }`;

// Adapted from llama.cpp, ggml/src/ggml-webgpu/wgsl-shaders/mul_mat_vec.wgsl, mul_mat_vec_acc.tmpl (MUL_ACC_Q8_0),
// mul_mat_vec_q_acc.tmpl (MMVQ, LEGACY_QUANTS, MUL_ACC_Q8_0), under the MIT License:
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
const MUL_MAT_VEC_Q_ACC = /* wgsl */ `
fn accumulate_vec_q_dot(thread_id: u32, row_base: u32) -> array<f32, OUTPUTS_PER_WG> {
    var acc: array<f32, OUTPUTS_PER_WG>;

    let num_blocks = params.perRow;

    for (var block = thread_id / THREADS_PER_BLOCK; block < num_blocks; block += WG_SIZE / THREADS_PER_BLOCK) {
        let inner_id = thread_id % THREADS_PER_BLOCK;
        for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
            let output_row = row_base + row;
            if (output_row < params.rows) {
                let block_word_base = output_row * params.words + block * (BLOCK_SIZE / 4u);
                let a_repacked = vec2<u32>(src0[block_word_base + inner_id * 2u], src0[block_word_base + inner_id * 2u + 1u]);
                let da = scales[output_row * params.perRow + block];
                let b_repacked = vec2<u32>(src1[block * (BLOCK_SIZE / 4u) + inner_id * 2u], src1[block * (BLOCK_SIZE / 4u) + inner_id * 2u + 1u]);
                let b_ds = src1_scales[block];

                let row_sum = dot4I8Packed(a_repacked[0], b_repacked[0]) + dot4I8Packed(a_repacked[1], b_repacked[1]);

                acc[row] += f32(row_sum) * (da * b_ds);
            }
        }
    }

    return acc;
}`;

const MUL_MAT_VEC_REDUCE_SUBGROUPS = /* wgsl */ `
    for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
        let subgroup_total = subgroupAdd(acc[row]);
        if (subgroup_invocation_id == 0u) {
            partial_sums[partial_index(row, subgroup_id)] = subgroup_total;
        }
    }

    workgroupBarrier();

    for (var row = subgroup_id; (row < OUTPUTS_PER_WG) && (row_base + row < params.rows); row += num_subgroups) {
        var row_acc = 0.0f;
        for (var k = subgroup_invocation_id; k < num_subgroups; k += subgroup_size) {
            row_acc += partial_sums[partial_index(row, k)];
        }
        let row_total = subgroupAdd(row_acc);
        if (subgroup_invocation_id == 0) {
            dst[dst_idx_base + row] = row_total;
        }
    }`;

const MUL_MAT_VEC_REDUCE_WORKGROUP = /* wgsl */ `
    for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
        partial_sums[partial_index(row, thread_id)] = acc[row];
    }

    workgroupBarrier();

    var stride = WG_SIZE / 2u;

    while (stride > 0) {
        if (thread_id < stride) {
            for (var row = 0u; row < OUTPUTS_PER_WG; row++) {
                partial_sums[partial_index(row, thread_id)] += partial_sums[partial_index(row, thread_id + stride)];
            }
        }

        workgroupBarrier();
        stride = stride / 2;
    }

    if (thread_id < OUTPUTS_PER_WG) {
        let output_row = row_base + thread_id;
        if (output_row < params.rows) {
            dst[dst_idx_base + thread_id] = partial_sums[partial_index(thread_id, 0)];
        }
    }`;

export const mulMatVec = ({ subgroups }: { subgroups: boolean }): string => /* wgsl */ `${subgroups ? "enable subgroups;\nrequires subgroup_id;\n" : ""}requires packed_4x8_integer_dot_product;\n
${MATVEC_SHAPE}
@group(0) @binding(0) var<storage, read> src0: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read> src1: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<uniform> params: Shape;
@group(0) @binding(5) var<storage, read> src1_scales: array<f32>;

const WG_SIZE = 256u;
const OUTPUTS_PER_WG = ${MUL_MAT_VEC_ROWS}u;
const BLOCK_SIZE = 32u;
const THREADS_PER_BLOCK = 4u;
const ELEMS_PER_THREAD = BLOCK_SIZE / THREADS_PER_BLOCK;
${MUL_MAT_VEC_Q_ACC}

// Flattened as [row][thread] to keep each row's reduction contiguous in memory.
var<workgroup> partial_sums: array<f32, OUTPUTS_PER_WG * WG_SIZE>;

fn partial_index(row: u32, thread: u32) -> u32 {
    return row * WG_SIZE + thread;
}

@compute @workgroup_size(WG_SIZE)
${mulMatVecMain(subgroups)}
    let dst_idx_base = params.first + row_base;

    let acc = accumulate_vec_q_dot(thread_id, row_base);
${subgroups ? MUL_MAT_VEC_REDUCE_SUBGROUPS : MUL_MAT_VEC_REDUCE_WORKGROUP}
}`;

// Adapted from ONNX Runtime, onnxruntime/contrib_ops/webgpu/quantization/matmul_nbits.wgsl.template (MIT License):
/*! Copyright (c) Microsoft Corporation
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
export const ortMatVec: string = WGSL_MODULES.ort_matvec;

// T270 / T313: Ternary DP4A benchmark forms ("sums" and "table"), sharing bundled helpers from matvec_ternary_helpers.wgsl.
const DOT32_WGSL = wgslFn(WGSL_MODULES.matvec_ternary_helpers, "dot32");
const SUMS_CODES = wgslFn(WGSL_MODULES.matvec_ternary_helpers, "ternary_codes");
const TABLE_CODES =
  "\nvar<workgroup> code_table: array<u32, 256>;" +
  wgslFn(WGSL_MODULES.matvec_ternary_helpers, "table_word", "table_codes");

type TernaryBenchForm = "sums" | "table";
const ternaryBenchMatVec = (form: TernaryBenchForm): string => {
  const isSums = form === "sums";
  const unpackFn = isSums ? "ternary_codes" : "table_codes";
  const dotSubtract = isSums ? " - own_sum" : "";
  const loadTileA = isSums
    ? `    let own = a[k_offset];
    tile_A[col] = own;
    let ones = 0x01010101u;
    sum_A[col] = dot4I8Packed(own[0], ones) + dot4I8Packed(own[1], ones) + dot4I8Packed(own[2], ones) + dot4I8Packed(own[3], ones);`
    : "    tile_A[col] = a[k_offset];";
  const tableInit = isSums
    ? ""
    : `    code_table[local_idx] = table_word(local_idx);
    code_table[local_idx + workgroup_size_x] = table_word(local_idx + workgroup_size_x);
`;
  return /* wgsl */ `requires packed_4x8_integer_dot_product;
${FUSED_PARAMS}
@group(0) @binding(0) var<storage, read> b: array<u32>;
@group(0) @binding(1) var<storage, read> scales_b: array<f32>;
@group(0) @binding(2) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read> scales_a: array<f32>;
${FUSED_WRITES.write.bindings}
${isSums ? SUMS_CODES : TABLE_CODES}
${DOT32_WGSL}

const workgroup_size_x = 128u;
const tile_size = ${ORT_DP4A_MATVEC_ROWS}u;
const tile_size_k_vec = 32u;
const sub_tile_count = workgroup_size_x / tile_size_k_vec;
const OUTPUTS_PER_WG = tile_size;

const double_tile_size_k_vec = 2 * tile_size_k_vec;

var<workgroup> inter_results: array<array<f32, tile_size_k_vec>, tile_size>;
var<workgroup> tile_A : array<vec4<u32>, double_tile_size_k_vec>;${isSums ? "\nvar<workgroup> sum_A : array<i32, double_tile_size_k_vec>;" : ""}
const scale_a_size_in_tile_a = double_tile_size_k_vec / 2;
var<workgroup> scale_A : array<f32, scale_a_size_in_tile_a>;
var<workgroup> totals: array<f32, tile_size>;

fn loadSHMA(kidx_v: u32, col: u32)
{
    let K16 = params.words / 4u;
    let k_offset = kidx_v + col;
    if (k_offset >= K16) {
    return;
    }

${loadTileA}
    if (col < scale_a_size_in_tile_a && kidx_v / 2u + col < params.perRow)
    {
    scale_A[col] = scales_a[kidx_v / 2u + col];
    }
}

${DP4A_MAIN_HEAD}
    let K32 = params.perRow;
    let K128 = params.perRow / 4u;
    let b_global_base = workgroup_idx * tile_size;
    let local_col = local_idx % tile_size_k_vec;
    let local_row = local_idx / tile_size_k_vec;
${tableInit}${DP4A_TILE_LOAD}${isSums ? "\n        let own_sum = sum_A[local_col * 2] + sum_A[local_col * 2 + 1];" : ""}
        let k_offset = kidx_v + local_col;
        for (var row_offset = 0u; row_offset < tile_size; row_offset += sub_tile_count) {
            let b_global = b_global_base + row_offset + local_row;
            if (b_global < params.rows && k_offset < K32)
            {
                let b_offset = b_global * K32 + k_offset;
                let own_scale_b = scales_b[b_global * K128 + k_offset / 4u];
                let codes_dot = dot32(own_a, ${unpackFn}(b[b_offset * 2]), own_a1, ${unpackFn}(b[b_offset * 2 + 1]));
                inter_results[row_offset + local_row][local_col] += f32(codes_dot${dotSubtract}) * (own_scale_a * own_scale_b);
            }
        }
        workgroupBarrier();
    }

${dp4aReduceTotals("tile_size", "")}
${FUSED_WRITES.write.write}
}`;
};

export const TERNARY_SUMS_MATVEC = ternaryBenchMatVec("sums");
export const TERNARY_TABLE_MATVEC = ternaryBenchMatVec("table");
