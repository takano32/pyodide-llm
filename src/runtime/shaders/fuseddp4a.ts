// shaders/fuseddp4a.ts (T740): DP4A fused matvec shaders split from shaders/fused.ts.
import { BLOCK_PACKINGS, GROUP, STEP } from "./common.ts";
import { sdp8ai } from "./prompt.ts";
import { TERNARY_PACKED } from "./prompttiles.ts";
import { BLOCK_COMMON, SUPERBLOCKS } from "./superblocks.ts";
import { SCALE_WORD, PACKED_WORD, ROW_RMS, NORM_STRUCT } from "./steps.ts";
import type { BlockPacking, Packing } from "./common.ts";
import { FUSED_PARAMS, FUSED_WRITES, ORT_DP4A_MATVEC_ROWS } from "./fused.ts";
import type { FusedOutput } from "./fused.ts";

// ---- T175: T150's layer on ONNX Runtime's DP4A for small M (T149's ortDp4aMatVec), the form that read Llama 3.2 1B's
// w1 at 96.8% of the buffer's reads on the owner's Android where llama.cpp's mul_mat_vec (T150's) read a layer at
// 18.5%. ORT runs it after a dispatch of its own that quantizes the vector (dp4a_matmul_nbits.cc:
// DP4AMatMulQuantizeProgram, then DP4AMatMulNBitsSmallMProgram), and adds the bias on the write. So here: the vector
// quantized first (QUANTIZE, T146's, as the CPU's quantize_x makes it), then the matrix, and on its write what
// T150's fusedMatVec does (FUSED_WRITES' write: RoPE and the cache, the residual's add, SwiGLU, or the logits). Four
// quantizations a layer, one where a new vector comes in: the normed stream before q, k and v (one for the three),
// the attention's output before o, the normed stream before gate and up (one for both), silu(gate) × up before down;
// the classifier's normed stream a fifth, once a token. The norm cannot go on the matrix's read as in T150: the
// matrix reads the quantized vector, and a group's scale is of the values after the norm, so the norm goes with the
// quantizer (NORM_QUANTIZE), one dispatch where RMSNORM and QUANTIZE are two.
//
// RMSNorm with its output quantized as QUANTIZE quantizes it: one workgroup of 64 a token, the sum of x² as RMSNORM
// adds it, then a group of 32 a thread at a time, its values weight × (s × x) as RMSNORM writes them, the largest
// |value| / 127 its scale and each value rounded (half to even) and clamped to ±127, four to a u32 (QUANTIZE's). The
// form is vLLM's rms_norm_per_block_quant (csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu
// with layernorm_utils.cuh, https://github.com/vllm-project/vllm, commit 24c9772d, Apache-2.0): the row's rms in one
// block, then each group's scale from its normed values, then the values normed and quantized (compute_rms,
// compute_dynamic_per_token_scales, norm_and_quant). No lines are taken from it: these are RMSNORM's and QUANTIZE's
// in one workgroup (vLLM's block reduction, fp8 and residual paths are not here). T241: the group's largest by the
// bits and its scale's word as QUANTIZE's (scale_word, above steps.ts's QUANTIZE: a NaN where a value of the group is no finite
// number; here a value is weight × (s × x), so a NaN of x, of the sum of x² or of the weight, and an infinity of x,
// whose s is 0 and 0 × inf a NaN).
export const NORM_QUANTIZE = /* wgsl */ `
${NORM_STRUCT}
${STEP}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> xs: array<u32>;       // a scale's bits (scale_word, T241)
@group(0) @binding(4) var<uniform> norm: Norm;
@group(0) @binding(5) var<uniform> step: Step;
var<workgroup> partial: array<f32, 64>;
${PACKED_WORD}
${SCALE_WORD}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) t: u32) {
  let token = id.x;
  if (token >= step.tokens) { return; }
  let row = token * norm.size;
${ROW_RMS}
  for (var g = t; g < norm.size / ${GROUP}u; g += 64u) {
    let at = g * ${GROUP}u;
    var magnitude = 0u;
    for (var i = 0u; i < ${GROUP}u; i++) {
      magnitude = max(magnitude, bitcast<u32>(weight[norm.at + at + i] * (s * x[row + at + i])) & FLOAT_MAGNITUDE);
    }
    let scale = bitcast<f32>(magnitude) / 127.0;
    let safe_scale = select(1.0, scale, scale > 0.0);
    for (var k = 0u; k < ${GROUP / 4}u; k++) {
      let i = at + 4u * k;
      let v = vec4<f32>(weight[norm.at + i] * (s * x[row + i]), weight[norm.at + i + 1u] * (s * x[row + i + 1u]),
                        weight[norm.at + i + 2u] * (s * x[row + i + 2u]), weight[norm.at + i + 3u] * (s * x[row + i + 3u]));
      let scaled = select(vec4<f32>(0.0), v / safe_scale, scale > 0.0);
      xq[(row + i) / 4u] = packed(clamp(vec4<i32>(round(scaled)), vec4<i32>(-127), vec4<i32>(127)));
    }
    xs[token * (norm.size / ${GROUP}u) + g] = scale_word(magnitude, scale);
  }
}`;

// The matrix: ORT's DP4A for small M as ortDp4aMatVec has it (128 threads for 4 rows, 32 of them along the width,
// each a group of 32 as two vec4<u32> against the quantized vector in the workgroup's memory, the partial sums of a
// row reduced in inter_results), on T150's Params and bindings (the scales of the vector at 4, where T150's norm
// weight is), and T150's write on its rows. Changed from ortDp4aMatVec besides: for SwiGLU a thread multiplies up's row
// (params.second rows after gate's) beside gate's with the same registers of the vector, into rows of inter_results of
// its own (llama.cpp's CUDA mul_mat_vec_q fuses gate so, T150: vgate beside vx); the reduced sums go to totals, and
// the write reads them there (ORT writes a row where it reduces it, and RoPE needs a pair).
//
// Adapted from ONNX Runtime, onnxruntime/contrib_ops/webgpu/quantization/dp4a_matmul_small_m.wgsl.template (n_bits
// 8) with the parameters dp4a_matmul_nbits.cc gives it (https://github.com/microsoft/onnxruntime, commit 3756d4dc,
// 2026-09-26), under the MIT License:
//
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
//
//
// ---- T232: fusedDp4aMatVec's text for ternary weights, DP4A_WEIGHTS' ternary (see prompt.ts's TERNARY_PACKED, above dp4a: the layout, the unpacking and why).
// The same Params, bindings, dispatch and write; the weights at binding 0 are the codes, 16 to a u32, and a row's scales
// one a group of 128 weights (params.perRow / 4, where perRow counts the vector's groups of 32). A thread's group of 32
// is two words of codes, at the index its two vec4<u32> of int8 have in an int8 matrix (a row is n / 16 words either
// way), unpacked to those two vec4<u32>; the scale is its group of 128's, the same for four threads of a row. Every
// other line is the int8 text's: one maker, fusedDp4aMatVec, makes both from DP4A_WEIGHTS' rows below (the device's
// key holds the texts it makes, never its source), and tests/gpu/gpu-choice-check.ts holds which lines differ.
//
// Adapted from ONNX Runtime, onnxruntime/contrib_ops/webgpu/quantization/dp4a_matmul_small_m.wgsl.template (n_bits
// 8: the loop fusedDp4aMatVec is. For 2-bit weights ORT has the same template's n_bits == 2 path, whose reads are this
// one's: the two u32 of 16 codes a thread's 32 weights are (a vec2<u32> at b_global * K32 + k_offset, K32 counting 32
// weights; the tiles' loadSHMB reads a u32 at b_global * K16 + kidx_v + col), the scale of block_idx = k_offset * 32 /
// block_size, k_offset / 4 for blocks of 128; where this unpacks by ALU, TERNARY_PACKED, ORT's table lookup is the
// other form, noted there) with the parameters dp4a_matmul_nbits.cc gives it (https://github.com/microsoft/onnxruntime,
// commit 3756d4dc, 2026-09-26), under the MIT License:
//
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
//
// (ternary_packed: the notice of Prism ML's fork of llama.cpp is above prompt.ts's TERNARY_PACKED.)
//
// (T379.1) What the text has for each packing of the weights: its lines that read them, and nothing else. One maker
// makes every packing's text from this table, so a packing more is a row here (and its rows in engine.ts's catalogue).
//   bindings   bindings 0 and 1: the weights as the shader reads their words, and the scales of their groups
//   unpacking  the functions the reads call: SDP8AI and what turns a word of the weights into packed int8 (T642.10)
//   rowScales  after K32: how many scales a row has, where that is not the vector's groups of 32
//   reads      what a thread reads of a row's group and adds to the row's sum (of up's row too where the output has
//              two matrices: swiglu, geglu). Of int8 and ternary weights scaledReads (T642.10, below)
//   own        (T547.2.4, llama.cpp's blocks: the others' "") what a thread makes of its vector's group once (the sums
//              of its halves, which a block's mins take); their reads a row's group read from its block (superblocks.ts's
//              BLOCK_COMMON's BLK, the tiles' own reading). T547.3.3: a row a type of superblocks.ts's
//              SUPERBLOCKS, its reading of a block its own (blockRows)
// (T547.3.3: a type's row: its blocks' bytes the step from a block to the next)
// (T642.10) the reads of int8 and ternary weights: a row's word and its group's scale, by SDP8AI, from:
//   scaleAt  the index of the scale of a thread's group of 32 (k_offset: of int8 weights the index of its scale in
//            a row as it is, which ORT's text names block_idx; of ternary ones two words of codes, a quarter of a
//            scale's group) in a row (b_global, or up's row)
//   wordAt   a vec4<u32> of 16 packed int8, of the word at an index of b
const scaledReads = (scaleAt: (row: string) => string, wordAt: (at: string) => string) => (two: boolean) => `
                let b_offset = b_global * K32 + k_offset;
                let own_scale_b = scales_b[${scaleAt("b_global")}];
                let own_b = ${wordAt("b_offset * 2")};
                let own_b1 = ${wordAt("b_offset * 2 + 1")};
                inter_results[row_offset + local_row][local_col] += SDP8AI(own_a, own_b, own_a1, own_b1, own_scale_a * own_scale_b);${two ? `
                // up's row, params.second rows after gate's (mmvq.cu's vgate beside vx), with the same own_a
                let up_global = b_global + params.second;
                let up_offset = up_global * K32 + k_offset;
                let up_scale_b = scales_b[${scaleAt("up_global")}];
                inter_results[tile_size + row_offset + local_row][local_col] += SDP8AI(own_a, ${wordAt("up_offset * 2")}, own_a1, ${wordAt("up_offset * 2 + 1")}, own_scale_a * up_scale_b);` : ""}`;
const blockRow = (packing: BlockPacking) => {
  const { bytes, helpers, code } = SUPERBLOCKS[packing];
  return {
    bindings: `@group(0) @binding(0) var<storage, read> b: array<u32>;              // the weights' blocks, ${bytes} bytes each`,
    unpacking: BLOCK_COMMON + helpers + code,
    rowScales: "",
    own: `
        let own_sums = vec2<f32>(f32(blk_sum(own_a)), f32(blk_sum(own_a1)));`,
    reads: (two: boolean) => `
                // (the row's group of 32: k_offset along the row, of its K32 / 8 blocks)
                let g = k_offset % 8u;
                let block = (b_global * (K32 / 8u) + k_offset / 8u) * ${bytes}u;
                inter_results[row_offset + local_row][local_col] += BLK(own_a, blk_values(block, g, 0u), own_a1, blk_values(block, g, 1u), blk_scales(block, g), own_sums) * own_scale_a;${two ? `
                // up's row, params.second rows after gate's, with the same own_a
                let up_block = ((b_global + params.second) * (K32 / 8u) + k_offset / 8u) * ${bytes}u;
                inter_results[tile_size + row_offset + local_row][local_col] += BLK(own_a, blk_values(up_block, g, 0u), own_a1, blk_values(up_block, g, 1u), blk_scales(up_block, g), own_sums) * own_scale_a;` : ""}`,
  };
};
const blockRows = () => Object.fromEntries(BLOCK_PACKINGS.map((packing) => [packing, blockRow(packing)] as const)) as Record<BlockPacking, ReturnType<typeof blockRow>>;
const DP4A_WEIGHTS = {
  int8: {
    bindings: `@group(0) @binding(0) var<storage, read> b: array<vec4<u32>>;        // the weights, 16 int8 to a vec4<u32>
@group(0) @binding(1) var<storage, read> scales_b: array<f32>;`,
    unpacking: sdp8ai,
    rowScales: "",
    own: "",
    reads: scaledReads((row) => `${row} * params.perRow + k_offset`, (at) => `b[${at}]`),
  },
  ternary: {
    bindings: `@group(0) @binding(0) var<storage, read> b: array<u32>;              // the weights' codes, 16 of two bits to a u32
@group(0) @binding(1) var<storage, read> scales_b: array<f32>;       // a scale a group of 128 weights`,
    unpacking: sdp8ai + TERNARY_PACKED,
    rowScales: `
    // the scales of a row of the weights: one a group of 128
    let K128 = params.perRow / 4u;`,
    own: "",
    reads: scaledReads((row) => `${row} * K128 + k_offset / 4u`, (at) => `ternary_packed(b[${at}])`),
  },
  ...blockRows(),
} satisfies Record<Packing, object>;
// (a row for every packing, and no other: common.ts's Packing)
export type FusedWeights = keyof typeof DP4A_WEIGHTS;
// (T391.4) ORT's loadSHMA of the DP4A form for small M, as this project has it (ORT's scale_A holds a scale for each
// 128 of the vector, 8 a step: here one for each group of 32, 32 a step, loaded with a bound of its own, the tile's
// bound being in 16s): a thread's vec4<u32> of the quantized vector into the workgroup's tile_A, and the scale of its
// group into scale_A. (T624.2: a maker of matvec.ts's ortDp4aMatVec's text too until /benchmark/ ran the engine's;
// a text again, of fusedDp4aMatVec alone)
const DP4A_LOAD_VECTOR = /* wgsl */ `fn loadSHMA(kidx_v: u32, col: u32)
{
    let K16 = params.words / 4u;
    let k_offset = kidx_v + col;
    if (k_offset >= K16) {
    return;
    }

    tile_A[col] = a[k_offset];
    if (col < scale_a_size_in_tile_a && kidx_v / 2u + col < params.perRow)
    {
    // kidx_v - covers 16 values of k in input_a
    scale_A[col] = scales_a[kidx_v / 2u + col];
    }
}`;
//
// output: as fusedMatVec's ("rope", "add", "swiglu" or "write"); weights: their packing, a row of DP4A_WEIGHTS.
// Bindings: 0 the weights, 1 their scales, 2 the quantized vector (xq), 3 params, 4 its scales (xs); 5 on as
// fusedMatVec's.
export const fusedDp4aMatVec = ({ output, weights }: { output: FusedOutput; weights: FusedWeights }): string => {
  const packing = DP4A_WEIGHTS[weights], { matrices } = FUSED_WRITES[output];
  return /* wgsl */ `requires packed_4x8_integer_dot_product;
${FUSED_PARAMS}
${packing.bindings}
@group(0) @binding(2) var<storage, read> a: array<vec4<u32>>;        // the quantized vector (xq)
@group(0) @binding(3) var<uniform> params: Params;
@group(0) @binding(4) var<storage, read> scales_a: array<f32>;       // its scales (xs), one a group of 32
${FUSED_WRITES[output].bindings}
${packing.unpacking}

const workgroup_size_x = 128u;
const tile_size = ${ORT_DP4A_MATVEC_ROWS}u;
const tile_size_k_vec = 32u;
const sub_tile_count = workgroup_size_x / tile_size_k_vec;
const MATRICES = ${matrices}u;
// the writes' name (FUSED_WRITES) for the rows of a workgroup
const OUTPUTS_PER_WG = tile_size;

const double_tile_size_k_vec = 2 * tile_size_k_vec;

var<workgroup> inter_results: array<array<f32, tile_size_k_vec>, tile_size * MATRICES>;
var<workgroup> tile_A : array<vec4<u32>, double_tile_size_k_vec>;
const scale_a_size_in_tile_a = double_tile_size_k_vec / 2;
var<workgroup> scale_A : array<f32, scale_a_size_in_tile_a>;
// what the reduction leaves: each row's sum (up's rows' after gate's), for the write
var<workgroup> totals: array<f32, tile_size * MATRICES>;

${DP4A_LOAD_VECTOR}

@compute @workgroup_size(workgroup_size_x)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) local_idx: u32) {
    let workgroup_idx = wg_id.y * num_wg.x + wg_id.x;
    let num_N_tile = (params.rows + tile_size - 1u) / tile_size;
    if (workgroup_idx >= num_N_tile) {
        return;
    }
    let K32 = params.perRow;${packing.rowScales}
    let b_global_base = workgroup_idx * tile_size;
    // Handle each workgroup threads as a block of [sub_tile_count][tile_size_k_vec]
    let local_col = local_idx % tile_size_k_vec;
    let local_row = local_idx / tile_size_k_vec;

    for (var kidx_v:u32 = 0; kidx_v < K32; kidx_v += tile_size_k_vec)
    {
        // Load Phase: Populate shared memory for the workgroup.
        if (local_idx < double_tile_size_k_vec)
        {
        loadSHMA(kidx_v * 2, local_idx);
        }
        workgroupBarrier();
        var own_a: vec4<u32> = tile_A[local_col * 2];
        var own_a1: vec4<u32> = tile_A[local_col * 2 + 1];
        var own_scale_a = scale_A[local_col];${packing.own}
        let k_offset = kidx_v + local_col;
        // k_offset - covers 32 values of k in input_b
        // calculate intermediate results into inter_results.
        for (var row_offset = 0u; row_offset < tile_size; row_offset += sub_tile_count) {
            let b_global = b_global_base + row_offset + local_row;
            if (b_global < params.rows && k_offset < K32)
            {${packing.reads(matrices === 2)}
            }
        }
        workgroupBarrier();
    }

    if (local_idx < tile_size * MATRICES) {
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
    let scale = 1.0;  // the norm is the quantizer's (NORM_QUANTIZE)
${FUSED_WRITES[output].write}
}`;
};

// (T270: FUSED_PARAMS and FUSED_WRITES to matvec.ts too, whose ternary text without its codes made signed, /benchmark/'s
// alone, is bound and written as fusedDp4aMatVec's "write")
