// The forward pass of src/runtime/forward.js (the page's) against the NumPy forward of llm.py, on the models of
// this directory (make models kernels) or converted ones. Since T93 there is no other forward to hold it to.
//   float32: the kernels add in another order than NumPy, so the last bits differ; the most likely token must be the
//            same at every position, and no logit may differ by more than 1e-3 (measured 2026-09-25: 1.7e-5 to 3.7e-5;
//            T660: a made-up model's, more where 4 times NumPy's own jitter is: JITTERS below).
//   int8: forward.js quantizes the activations too (7 bits with relaxed SIMD; T314: but the first position's), NumPy
//         does not, so the numbers differ by design. Measured 2026-09-25 on NumPy's greedy text: at 128 positions the most likely token the
//         same at 93.8 to 100% and the perplexity -0.23 to +2.00% apart; at 64 positions llm-jp-3 150M was 87.5% and
//         +3.42% (fewer positions, more spread). The line: 85% or more and within 5%, at 128 positions (the
//         default). A real fault (a wrong order, a wrong scale) lands far outside: the agreement near nothing and
//         the perplexity a multiple.
// T108: the same text read by forward.js one token at a time and in blocks (forward_many), from a KV cache that
// starts small so that it grows within the blocks: the last logits must be the same to the bit.
// T130: forward.js's KV cache starts at 16 positions against NumPy, so that it grows in place (16 -> 32 -> 64 -> 128)
// within the positions compared: a block moved to the wrong place, or written over before it moved, is read back.
// Then the speeds, both in turn. Runs in the deployment.
// T229: a model whose name begins with "made-up" (tests/make/make_qwen35.py's Qwen3.5, the only models of its architecture
// small enough to run here) has random weights, which have no most likely token to agree on once the activations are
// quantized (a made-up Qwen3 of the same widths agreed at 84 to 87 of 96 positions, the made-up Qwen3.5 at 69 to 75,
// measured 2026-10-01). Its int8 line is the logits' own distance from NumPy's, relative (the root of the sum of the
// squared differences over that of NumPy's squares): 0.5 or less (measured 0.12 to 0.25 with relaxed SIMD). That
// line sees the faults of the int8 path's own plumbing, a matrix read at another layer's place (0.83 to 0.89 where
// forward.js was broken so on purpose, 2026-10-01) or a state that is not moved on (1.2); the smaller ones (the
// attention's gate left out: 0.14) are for the float32 model, whose line is every model's and exact.
//
//   node tests/forward-check.ts [model id | <out> of tests/perplexity_prepare.py ...] [--rounds 3] [--positions 128]
//        [--without relaxed,int8,sampler] [--plain [--half-keys]] [--wide] [--varied]
//
// --varied (T510): the text both read is every token in turn instead of NumPy's greedy one, which a made-up model's
// soon makes one token over and over (every position's value then the same, so that a layer's window one position
// wider or narrower shows in no logit).
//
// The memory is shared, as the page's where it is cross-origin isolated; --plain: not shared, as the page's where it
// is not, or where the page asked for a shared one and the browser refused it (the keys and values then float32
// where that fits a 32-bit memory, T110, T130). --wide: a 64-bit memory and its kernels (T101), as the page
// has for a model past 4 GiB.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { pyodideWithEngine } from "./engine.ts";
import { forwardUrl } from "./bundle.ts";
import { built, runtime, runtimeUrl } from "./tree.ts";
const { automaticDtype, footprint, keysInHalf, needsWide } = await import(forwardUrl());  // (the sources', or with ENGINE_FROM=dist a build's: tests/bundle.ts)
import { MODELS } from "../src/models.ts";

const root = new URL("../", import.meta.url).pathname;
const args = process.argv.slice(2);
const option = (name, value) => (args.includes(name) ? Number(args[args.indexOf(name) + 1]) : value);
const rounds = option("--rounds", 3), positions = option("--positions", 128);
const ids = args.filter((a, i) => !a.startsWith("--") && !(args[i - 1] ?? "").startsWith("--"));
const without = args.includes("--without") ? args[args.indexOf("--without") + 1].split(",") : [];
const modelOf = (id) => MODELS.find((m) => m.id === id) ?? { name: path.basename(id), checkpoint: path.resolve(`${id}.bin`),
  tokenizer: path.resolve(`${id}.tokenizer.bin`), options: JSON.parse(fs.readFileSync(`${id}.json`, "utf8")),
  madeUp: path.basename(id).startsWith("made-up"), line: madeUpLine(path.basename(id)) };
// T229: the relative distance of a made-up int8 model's logits from NumPy's. T233's review: a made-up ternary model in a
// rotated basis (tests/make/make_ternary.py) is 0.06 from NumPy's (0.058 to 0.066 on CI's x86-64 and arm64, whichever memory),
// and forward.js alone reading one sign of a width wrong moves it to 0.18 to
// 0.46 at a width of 256 or 384 (0.65 to 0.81 at 128, which the line of 0.5 sees): its line is 0.12, 1.9 times the right
// value and 0.67 of the weakest fault.
const MADE_UP_LINE = 0.5;
// T660: a made-up model's float32 line is 1e-3, or this many times NumPy's own jitter where that is more (the largest
// logit difference of NumPy from a NumPy whose RMS norms are nudged by an ulp, over the same positions). A made-up
// Gemma 4's heads are scored with a scale of 1 (q and k normalized, weights around 1), its softmax near one-hot, and
// an ulp grows with the positions: the shared one read every token in turn (--varied) was 1.43e-3 from NumPy at 256
// positions and NumPy's jitter 1.68e-3 (8: 4.8e-5 and 7.9e-5; 64: 8.3e-4 and 8.1e-4), with the norms of q and k
// halved 1.9e-5. Its shared layers reading another layer's keys and values were 7.7 from NumPy at 8 positions.
const JITTERS = 4;
// T660's review: the jitter's line stops here, so a made-up model whose own jitter grows past it fails rather than
// letting any error through (the shared Gemma 4 read every token at 400 positions is 7.9e-3).
const JITTER_CEILING = 3e-2;
function madeUpLine(name) {
  return name.startsWith("made-up-ternary-rotated") ? 0.12 : MADE_UP_LINE;
}
const file = (f) => (path.isAbsolute(f) ? f : root + f);

// T98: six_sums (the corrections of int6 weights for mul_mat_vec_q6) against the sums of the int8 values the layout of
// llm.pack6 holds, taken apart byte by byte here. T197: a correction is the int32 −64 × the sum (before it
// the float32 scale × the sum)
{
  const memory = new WebAssembly.Memory({ initial: 4 });
  const k = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm"))), { env: { memory } }).exports;
  const U = new Uint8Array(memory.buffer), N = new Int32Array(memory.buffer);
  const groups = 2000, w = 4096, out = w + groups * 24;
  for (let i = 0; i < groups * 24; i++) U[w + i] = (Math.imul(i, 2654435761) >>> 7) & 255;
  k.six_sums(out, w, groups);
  for (let g = 0; g < groups; g++) {
    let sum = 0;
    for (let j = 0; j < 32; j++) {
      const at = w + g * 24, low = j < 16 ? U[at + j] & 15 : U[at + j - 16] >> 4;
      const top = (U[at + 16 + (j % 8)] >> (2 * ((j / 8) | 0))) & 3;
      sum += (((low | (top << 4)) << 2) << 24) >> 24;
    }
    if (-64 * sum !== N[out / 4 + g]) throw new Error(`six_sums differs at group ${g}: ${N[out / 4 + g]} against ${-64 * sum}`);
  }
  // T123: int8_sums, the same for int8 weights, 32 bytes a group, against the sums taken here; groups at the ends of
  // int8 (all -128: 262144, all 127: -260096)
  const I = new Int8Array(memory.buffer);
  I.fill(-128, w, w + 32);
  I.fill(127, w + 32, w + 64);
  k.int8_sums(out, w, groups * 24 / 32);
  for (let g = 0; g < groups * 24 / 32; g++) {
    let sum = 0;
    for (let j = 0; j < 32; j++) sum += I[w + g * 32 + j];
    if (-64 * sum !== N[out / 4 + g]) throw new Error(`int8_sums differs at group ${g}: ${N[out / 4 + g]} against ${-64 * sum}`);
  }
}

// T165: mul_mat_vec_q8 and mul_mat_vec_q6 (the path without relaxed SIMD) to the bit against their sums taken here: each group's
// 32 products are exact integers in four int32 lanes (lane k holds products 2k, 2k + 1, 2k + 8, 2k + 9 of each half of
// 16), scaled and added lane by lane in float32, the four lanes added last. The weights take every int8 (-128 too) and
// the activations every value quantize_x gives (-127..127), with groups at the ends: 127 × 127 and -128 × -127 on
// every lane (sums of two products that int16 still holds). T196: at 1 to 8, 11 and 41 groups, as T167's check of
// mul_mat_vec_q8 below: mul_mat_vec_q8 takes four groups a turn and the rest one by one, and at 41 alone one group comes after
// the fours (a kernel that scaled the groups after the fours with the scale of the four before them passed there)
{
  const memory = new WebAssembly.Memory({ initial: 8 });
  const k = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm"))), { env: { memory } }).exports;
  const I = new Int8Array(memory.buffer), U = new Uint8Array(memory.buffer), F = new Float32Array(memory.buffer);
  const rows = 24, n = 32 * 41, ng = n / 32;  // the most groups tried: 41
  const w = 4096, w6 = w + rows * n, ws = w6 + rows * ng * 24, x = ws + rows * ng * 4, xs = x + n, out = xs + ng * 4;
  let seed = 7;
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8;
  const pool = Int8Array.from({ length: rows * n }, () => (next() & 255) - 128);  // weight j of row i: pool[i * n + j]
  for (let j = 0; j < n; j++) I[x + j] = (next() % 255) - 127;
  for (let j = 0; j < 32; j++) { I[x + j] = 127; I[x + 32 + j] = -127; }
  for (let i = 0; i < rows * ng; i++) F[ws / 4 + i] = Math.fround(1e-3 * (1 + (next() % 1000)));
  for (let g = 0; g < ng; g++) F[xs / 4 + g] = Math.fround(1e-2 * (1 + (next() % 1000)));
  for (let i = 0; i < rows * ng * 24; i++) U[w6 + i] = next() & 255;
  const six = (i, j, groups = ng) => {  // the int8 value of int6 weight j of row i of groups groups (six_sums above)
    const at = w6 + (i * groups + (j >> 5)) * 24, m = j & 31;
    const low = m < 16 ? U[at + m] & 15 : U[at + m - 16] >> 4, top = (U[at + 16 + (m % 8)] >> (2 * ((m / 8) | 0))) & 3;
    return (((low | (top << 4)) << 2) << 24) >> 24;
  };
  // rows of groups groups: the weights (row stride groups × 32) and the scales (groups a row) packed for that count
  const reference = (weight, groups) => Array.from({ length: rows }, (_, i) => {
    const lanes = [0, 0, 0, 0];
    for (let g = 0; g < groups; g++) {
      const s = Math.fround(F[ws / 4 + i * groups + g] * F[xs / 4 + g]);
      for (let lane = 0; lane < 4; lane++) {
        let sum = 0;
        for (const j of [2 * lane, 2 * lane + 1, 2 * lane + 8, 2 * lane + 9, 2 * lane + 16, 2 * lane + 17, 2 * lane + 24, 2 * lane + 25]) {
          sum += weight(i, g * 32 + j) * I[x + g * 32 + j];
        }
        lanes[lane] = Math.fround(lanes[lane] + Math.fround(sum * s));
      }
    }
    return Math.fround(Math.fround(Math.fround(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
  });
  for (const groups of [1, 2, 3, 4, 5, 6, 7, 8, 11, ng]) {
    const m = groups * 32;
    for (let i = 0; i < rows; i++) for (let j = 0; j < m; j++) I[w + i * m + j] = pool[i * n + j];
    // the ends: 127 × 127 in row 0's first group, -128 × -127 in row 1's second (-128 × 127 in its first, of one group)
    for (let j = 0; j < 32; j++) { I[w + j] = 127; I[w + m + (groups > 1 ? 32 : 0) + j] = -128; }
    for (const [name, weights, weight] of [["mul_mat_vec_q8", w, (i, j) => I[w + i * m + j]], ["mul_mat_vec_q6", w6, (i, j) => six(i, j, groups)]]) {
      F.fill(-7, out / 4, out / 4 + rows);
      k[name](out, x, xs, weights, ws, m, 0, rows);
      const expected = reference(weight, groups);
      for (let i = 0; i < rows; i++) {
        if (F[out / 4 + i] !== expected[i]) throw new Error(`${name} differs at row ${i} of ${groups} groups: ${F[out / 4 + i]} against ${expected[i]}`);
      }
    }
  }
  // T166: mul_mat_vec_q6 (relaxed SIMD) to the bit against mul_mat_vec_q8 on the int8 values six() takes apart here (the two
  // add their products in the same order), the activations 0..127 as quantize_x(bias = 64) gives them, and the
  // corrections from six_sums and int8_sums. T167: and mul_mat_vec_q8 to the bit against its sums taken here: each
  // group's 32 products as one exact integer, times the group's scale (weight scale times activation scale) rounded
  // once, added into lane g % 4 for the groups in fours and the lanes added in order, the groups past the last four
  // added one at a time (T197: the bias of 64 taken out of each group's integer before it is scaled). At 1 to 7 groups (no four at all, and one four with 0 to 3
  // after it) and at 41: T167's review, at 41 alone one group comes after the fours, and a kernel that scaled every
  // group after the fours with the first one's scale passed
  const relaxed = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm"))), { env: { memory } }).exports;
  const w8 = out + rows * 4, wc6 = w8 + rows * n, wc8 = wc6 + rows * ng * 4, out8 = wc8 + rows * ng * 4;
  for (let j = 0; j < n; j++) I[x + j] = next() % 128;
  const round = Math.fround;
  // T159's tokens: a frame each (activations, then their scales), and the outputs of the tile and of one at a time
  const frame = 2048, frameScales = 1536, outFrame = 256;
  const frames = 1 << 18, tiles = frames + 9 * frame, singles = tiles + 9 * outFrame;
  if (out8 + rows * 4 > frames || singles + 9 * outFrame > memory.buffer.byteLength) throw new Error("forward-check's memory does not hold T159's frames");
  for (const groups of [1, 2, 3, 4, 5, 6, 7, 8, 11, ng]) {
    const m = groups * 32, fours = groups & ~3;
    for (let i = 0; i < rows; i++) for (let j = 0; j < m; j++) I[w8 + i * m + j] = six(i, j, groups);
    k.six_sums(wc6, w6, rows * groups);
    k.int8_sums(wc8, w8, rows * groups);
    relaxed.mul_mat_vec_q6(out, x, xs, w6, ws, wc6, m, 0, rows);
    relaxed.mul_mat_vec_q8(out8, x, xs, w8, ws, wc8, m, 0, rows);
    for (let i = 0; i < rows; i++) {
      if (F[out / 4 + i] !== F[out8 / 4 + i]) throw new Error(`mul_mat_vec_q6 differs at row ${i} of ${groups} groups: ${F[out / 4 + i]} against mul_mat_vec_q8's ${F[out8 / 4 + i]}`);
      const part = (g) => {  // T197: the group's exact dot(w, q - 64), scaled once
        let dot = 0;
        for (let j = 0; j < 32; j++) dot += I[w8 + i * m + g * 32 + j] * (I[x + g * 32 + j] - 64);
        return round(dot * round(F[ws / 4 + i * groups + g] * F[xs / 4 + g]));
      };
      const lanes = [0, 0, 0, 0];
      for (let g = 0; g < fours; g++) lanes[g & 3] = round(lanes[g & 3] + part(g));
      let sum = round(round(round(lanes[0] + lanes[1]) + lanes[2]) + lanes[3]);
      for (let g = fours; g < groups; g++) sum = round(sum + part(g));
      const expected = sum;
      if (F[out8 / 4 + i] !== expected) throw new Error(`mul_mat_vec_q8 differs at row ${i} of ${groups} groups: ${F[out8 / 4 + i]} against ${expected}`);
    }
    // T159: mul_mat_q8 (a prompt's count tokens, four rows by four tokens) to the bit against mul_mat_vec_q8 token by
    // token, at every count of tokens 1 to 9 (no four, one four and 1 to 3 after it, two fours) and row ranges that
    // start and end off the fours (none, one tile, tiles with 1 to 3 rows after them), with every group count above;
    // the rows and tokens outside are left as they were
    for (let t = 0; t < 9; t++) {
      for (let j = 0; j < m; j++) I[frames + t * frame + j] = next() % 128;
      for (let g = 0; g < groups; g++) F[(frames + t * frame + frameScales) / 4 + g] = Math.fround(1e-2 * (1 + (next() % 1000)));
    }
    for (const count of [1, 2, 3, 4, 5, 6, 7, 8, 9]) {
      for (const [r0, r1] of [[0, rows], [1, rows - 1], [2, 5], [3, 10], [4, 8], [5, 6], [7, 7]]) {
        F.fill(-7, tiles / 4, (tiles + 9 * outFrame) / 4);
        relaxed.mul_mat_q8(tiles, frames, frames + frameScales, w8, ws, wc8, m, r0, r1, count, outFrame, frame);
        F.fill(-7, singles / 4, (singles + 9 * outFrame) / 4);
        for (let t = 0; t < count; t++) {
          relaxed.mul_mat_vec_q8(singles + t * outFrame, frames + t * frame, frames + t * frame + frameScales, w8, ws, wc8, m, r0, r1);
        }
        for (let t = 0; t < 9; t++) {
          for (let i = 0; i < rows; i++) {
            const got = F[(tiles + t * outFrame) / 4 + i], want = F[(singles + t * outFrame) / 4 + i];
            if (!Object.is(got, want)) {
              throw new Error(`mul_mat_q8 differs from mul_mat_vec_q8 at row ${i}, token ${t} of ${count}, rows ${r0}..${r1}, ${groups} groups: ${got} against ${want}`);
            }
          }
        }
      }
    }
  }
}

// T197's review: the ends of the relaxed path's integers, which the check above (weights of int6, from -128 to 124)
// does not reach: rows of -128 and 127 against activations of 127 and 1 (quantize_x's ends with its bias of 64), in
// mul_mat_vec_q8 and in the tile, with int8_sums' corrections. The scales are powers of 2, so every group's dot(w, q - 64)
// times them and their sum over the 5 groups are exact in float32 (at most 5 × 32 × 128 × 63 < 2^24): the kernels
// must give the float64 sums exactly, whatever the order of their adds.
{
  const memory = new WebAssembly.Memory({ initial: 1 });
  const env = { env: { memory } };
  const k = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_plain.wasm"))), env).exports;
  const relaxed = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(built("simdkernel_relaxed_plain.wasm"))), env).exports;
  const I = new Int8Array(memory.buffer), F = new Float32Array(memory.buffer);
  const rows = 8, groups = 5, n = groups * 32, frame = 1024, frameScales = 512, outFrame = 64;
  const w = 1024, ws = w + rows * n, wc = ws + rows * groups * 4, frames = 4096, tiles = frames + 4 * frame, singles = tiles + 4 * outFrame;
  let seed = 11;
  const next = () => (seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) >>> 8;
  const weight = [(j) => -128, (j) => 127, (j) => (j & 1 ? 127 : -128), (j) => (j & 31) < 16 ? -128 : 127];
  for (let i = 0; i < rows; i++) for (let j = 0; j < n; j++) I[w + i * n + j] = i < 4 ? weight[i](j) : (next() & 255) - 128;
  const activation = [(j) => 127, (j) => 1, (j) => (j & 1 ? 1 : 127), (j) => 1 + (next() % 127)];
  for (let t = 0; t < 4; t++) {
    for (let j = 0; j < n; j++) I[frames + t * frame + j] = activation[t](j);
    for (let g = 0; g < groups; g++) F[(frames + t * frame + frameScales) / 4 + g] = 2 ** -(2 + t);
  }
  F.fill(2 ** -7, ws / 4, ws / 4 + rows * groups);
  k.int8_sums(wc, w, rows * groups);
  relaxed.mul_mat_q8(tiles, frames, frames + frameScales, w, ws, wc, n, 0, rows, 4, outFrame, frame);
  for (let t = 0; t < 4; t++) relaxed.mul_mat_vec_q8(singles + t * outFrame, frames + t * frame, frames + t * frame + frameScales, w, ws, wc, n, 0, rows);
  for (let t = 0; t < 4; t++) {
    for (let i = 0; i < rows; i++) {
      let want = 0;
      for (let j = 0; j < n; j++) want += I[w + i * n + j] * (I[frames + t * frame + j] - 64) * 2 ** -7 * 2 ** -(2 + t);
      for (const [name, at] of [["mul_mat_vec_q8", singles], ["mul_mat_q8", tiles]]) {
        const got = F[(at + t * outFrame) / 4 + i];
        if (got !== want) throw new Error(`${name} at the ends of int8: row ${i}, token ${t}: ${got} against ${want}`);
      }
    }
  }
}

// T101: jobs.js says which arguments of each kernel are addresses (BigInt on a 64-bit memory): the same as the
// usize parameters of the kernels' source, every exported one
{
  const { ADDRESSES } = await import(runtimeUrl("jobs.ts"));
  // (T356: kernel.ts is the window over kernel/*.ts. The kernels are the functions those files export, and the window
  // must name every one of them and nothing else, from the file it is in: what the window leaves out is in no module.)
  // (T363.4: and blocks.ts and blocks_relaxed.ts are the windows over blocks/*.ts, two modules of their own.)
  const source = {}, argumentsOf = {};
  // (T644.6: and kernel_relaxed.ts is the window over relaxed/*.ts.)
  for (const [folder, windows, more] of [["kernel", ["kernel.ts"], []], ["relaxed", ["kernel_relaxed.ts"], []], ["blocks", ["blocks.ts", "blocks_relaxed.ts"], []]]) {
    const parts = fs.readdirSync(`${root}kernels/${folder}`).filter((file) => file.endsWith(".ts")).sort(), written = [];
    for (const file of [...parts.map((part) => `kernels/${folder}/${part}`), ...more]) {
      for (const [, name, parameters] of fs.readFileSync(root + file, "utf8").matchAll(/^export function (\w+)\(([^)]*)\)/gm)) {
        if (name in source) throw new Error(`the kernel ${name} is written twice (${file})`);
        source[name] = parameters.split(",").map((p, i) => [i, p.split(":")[1].trim()]).filter(([, type]) => type === "usize").map(([i]) => i);
        argumentsOf[name] = parameters.split(",").map((p) => p.split(":")[0].trim());
        // (all numbers to jobs.ts's Arguments: a kernel of another type of argument, a 64-bit integer, needs a BigInt)
        const other = parameters.split(",").map((p) => p.split(":")[1]?.trim()).find((type) => !["usize", "i32", "f32", "f64"].includes(type));
        if (other !== undefined) throw new Error(`the kernel ${name} takes an argument of type ${other}, which jobs.ts's Arguments says is a number`);
        if (file.startsWith(`kernels/${folder}/`)) written.push(`${name} of ${file.slice(folder.length + 9, -3)}`);
      }
    }
    const named = windows.flatMap((file) => [...fs.readFileSync(`${root}kernels/${file}`, "utf8").matchAll(new RegExp(`^export \\{([^}]*)\\} from "\\./${folder}/(\\w+)";$`, "gm"))])
      .flatMap(([, names, part]) => names.split(",").map((name) => `${name.trim()} of ${part}`));
    if (JSON.stringify(named.slice().sort()) !== JSON.stringify(written.sort())) {
      const only = (a, b) => a.filter((name) => !b.includes(name)).join(", ") || "nothing";
      throw new Error(`kernels/${windows.join(" and ")} do not name the kernels of kernels/${folder}/: only the window has ${only(named, written)}; only the files have ${only(written, named)}`);
    }
  }
  if (JSON.stringify(Object.keys(source).sort().map((n) => [n, source[n]])) !== JSON.stringify(Object.keys(ADDRESSES).sort().map((n) => [n, ADDRESSES[n]]))) {
    throw new Error("jobs.js's ADDRESSES is not the kernels' usize parameters");
  }
  // T477: and jobs.ts's type of each kernel's arguments (Arguments, a type alone: a second copy of the source's) names
  // them as the source does, every kernel and no other, one by one
  const jobs = fs.readFileSync(runtime("jobs.ts"), "utf8"), block = jobs.match(/^type Arguments = \{\n([^]*?)\n\};$/m);
  if (!block) throw new Error("jobs.ts has no type Arguments of the kernels' arguments");
  const typed = Object.fromEntries(block[1].split("\n").map((line) => line.match(/^  (\w+): \[(.*)\];$/)).map((match, i) => {
    if (!match) throw new Error(`jobs.ts's Arguments, line ${i + 1}, is not "  name: [argument: number, ...];"`);
    return [match[1], match[2].split(", ").map((argument) => argument.replace(/: number$/, ""))];
  }));
  for (const name of new Set([...Object.keys(argumentsOf), ...Object.keys(typed)])) {
    if (JSON.stringify(typed[name]) !== JSON.stringify(argumentsOf[name])) {
      throw new Error(`jobs.ts's Arguments says ${name} takes ${typed[name] ? `(${typed[name].join(", ")})` : "nothing (it has no line)"}; the kernels' source says ${argumentsOf[name] ? `(${argumentsOf[name].join(", ")})` : "there is no such kernel"}`);
    }
  }
}

const shared = !args.includes("--plain"), varied = args.includes("--varied");
const { pyodide: py, kernels } = await pyodideWithEngine({ shared, wide: args.includes("--wide") });
// (T130: the cache starts at 16 positions, so that it grows in place within every comparison below)
py.runPython("import time, gc, math, numpy as np, llm, engine.model\nfrom llm import Llama\nengine.model.KV_START = 16");
let failed = false;
// T133: the bits of a model converted with none asked for. Llama-3.2-3B's int8 (3614847004 bytes, its header from
// config.json) does not fit a 32-bit memory with its forward pass (T115: 4.41 GiB shared): int8 on a 64-bit memory
// where the browser has one, six bits where not; a model that fits stays int8 either way
{
  const header = [3072, 8192, 28, 24, 8, 128256, 4096], int8 = 3614847004;
  const after = footprint(header, int8, { dtype: "int8", halfKV: true, shared: true });
  assert.equal(automaticDtype(int8, after, true), "int8", "a 64-bit memory: int8");
  assert.equal(automaticDtype(int8, after, false), "int6", "no 64-bit memory: six bits");
  const small = [1536, 8960, 28, 12, 2, 151936, 4096], qwen = 1736865820;  // Qwen2.5 1.5B
  assert.equal(automaticDtype(qwen, footprint(small, qwen, { dtype: "int8", halfKV: true, shared: true }), false), "int8");
}
// T144: heads of another size than dim / heads, which none of the models below has. Qwen3 0.6B's int8 (670744604
// bytes, its header from config.json) with the options the converter gives it: forward.js put 755.3 MiB after it on
// a shared memory and 1427.3 MiB on a plain one (measured in the review of T124). Without head_dim footprint() counts
// its keys and values 45% short (419.1 and 755.1 MiB) and a memory chosen by that runs out near the end of the context.
// T160: a grouped-query model (16 heads, 8 of keys and values) keeps float32 keys and values on a shared memory too:
// the 1427.3 MiB of the plain one either way (the two differ in nothing else footprint() counts).
// T130: the cache grows in place, and holds the 2048 positions of its last step once where it held them twice:
// 1427.3 MiB less 2048 × 28 layers × 2 × 1024 × 4 bytes (448 MiB)
{
  const header = [1024, 3072, 28, 16, 8, 151936, 4096], int8 = 670744604, MiB = 1 << 20;
  const options = { dtype: "int8", bias: false, arch: "llama", qk_norm: true, head_dim: 128, halfKV: true };
  for (const shared of [true, false]) {
    const bound = footprint(header, int8, { ...options, shared }) / MiB, placed = 1427.3 - 448;
    assert.ok(bound >= placed && bound < placed + 4, `Qwen3 0.6B: ${bound.toFixed(1)} MiB counted, ${placed} placed`);
  }
}
// T160: keys and values in float16 on a shared memory for a model with a key of every head; for a grouped-query one
// float32, but where that does not fit a 32-bit memory (Llama 3.2 3B on a 64-bit memory either way, 4.20 GiB in
// float16: the owner, 2026-09-27). T130: on a memory that is not shared (not cross-origin isolated, or a shared one
// refused) float32 for every model, but where that does not fit a 32-bit memory: Llama 3.2 3B's int8 without relaxed
// SIMD (Safari's, T130: 3.82 GiB, 4.26 in float32), sarashina2.2 3B in six bits (Chrome's ?bits=6: 3.73 and 4.36).
// Not Llama 3.2 3B with relaxed SIMD, past 4 GiB either way: float32 on a plain memory (the owner, 2026-09-28), but where
// float32 would not fit a 64-bit memory's 16 GiB (Pythia 12B of ?hf=: 15.2 GiB with float16, 16.6 with float32; the review).
// Qwen2.5 3B is float32 now on either (3.89 GiB: 3.82 in float16 and 4.03 in float32 before the cache grew in place,
// T130), and llm-jp-3.1 1.8B (a key for every head) float16 on a shared memory and float32 on a plain one (2.91 and
// 3.66 GiB). The sizes: llama2_convert.checkpoint_size(). Each: shared, not shared
{
  const cases = [["llm-jp-3 150M", [512, 2048, 12, 8, 8, 99584, 4096], 160e6, {}, true, false],
    ["Qwen2.5 0.5B", [896, 4864, 24, 14, 2, 151936, 4096], 555992604, { bias: true }, false, false],
    ["Qwen2.5 3B", [2048, 11008, 36, 16, 2, 151936, 4096], 3472375836, { bias: true }, false, false],
    ["Llama 3.2 3B", [3072, 8192, 28, 24, 8, 128256, 4096], 3614847004, {}, true, false],
    ["llm-jp-3.1 1.8B", [2048, 7168, 24, 16, 16, -99584, 4096], 2101354524, {}, true, false],
    ["Llama 3.2 3B, no relaxed SIMD", [3072, 8192, 28, 24, 8, 128256, 4096], 3614847004, { relaxed: false }, true, true],
    ["sarashina2.2 3B, six bits", [2560, 8960, 32, 16, 8, -102400, 4096], 2936678428, { dtype: "int6" }, true, true],
    ["Pythia 12B (?hf=)", [5120, 20480, 36, 40, 40, -50688, 2048], 13333749788, { arch: "neox" }, true, true]];
  for (const [name, header, size, form, onShared, onPlain] of cases) {
    const options = { dtype: "int8", ...form };
    assert.equal(keysInHalf(header, size, { ...options, shared: true }), false, `${name}: float16 keys and values where they may not be`);
    for (const [shared, half] of [[true, onShared], [false, onPlain]]) {
      const where = `${name}${shared ? "" : ", not shared"}`;
      assert.equal(keysInHalf(header, size, { ...options, halfKV: true, shared }), half, `${where}: float16 keys and values ${!half}`);
      const [f16, f32] = [true, false].map((halfKV) => footprint(header, size, { ...options, halfKV, shared }));
      assert.equal(f16 < f32, half, `${where}: footprint() counts ${half ? "float32" : "float16"} keys and values`);
    }
    // the worker chose a 32-bit or a 64-bit memory for the shared one: the plain one it got instead fits the same (T130)
    const [onShared32, onPlain32] = [true, false].map((shared) => !needsWide(size, footprint(header, size, { ...options, halfKV: true, shared })));
    assert.ok(onPlain32 || !onShared32, `${name}: past a 32-bit memory where a shared one refused is not`);
  }
}
// T160: what forward.js allocates against footprint() (as for the models below), on made-up int8 models of 4096
// positions whose keys and values outweigh the rest: grouped-query (16 heads, 8 of keys and values: float32 on a
// shared memory too) and not (8 and 8: float16 there). None of the models below has grouped-query attention. A
// footprint() that counts the other type is 25 MiB off, past the line's 6 MiB and 5%.
// T130, --plain --half-keys: a shared memory asked for and refused, for a model whose float32 keys and values would
// not fit a 32-bit memory. The worker hands the engine float16 then (keysInHalf on the plain memory;
// tests/worker/worker-sink-check.ts sees it do so). No model here is that large, so every engine is handed float16: what
// it puts after the checkpoint must be footprint()'s float16 count, and the models below must keep NumPy's line.
py.globals.set("WITHOUT", py.toPy(without));
// what footprint() counts for an engine made here: on this memory, and with --half-keys float16 kept wherever it may
// be (footprint() counts that as on a shared memory)
const halfKeys = args.includes("--half-keys");
if (halfKeys && shared) throw new Error("--half-keys is for a plain memory: add --plain");
py.globals.set("HALF_KEYS", halfKeys || undefined);
const memoryOptions = (options) => {
  const quantized = ["int8", "int6", "ternary", "binary"].includes(options.dtype), int8 = !without.includes("int8");
  return { ...options, int8, relaxed: Boolean(kernels.relaxed) && !without.includes("relaxed"),
    halfKV: quantized && int8 && !without.includes("kv16"), shared: shared || halfKeys };
};
py.FS.writeFile("made_up.py", fs.readFileSync(new URL("./make/made_up.py", import.meta.url)));
py.FS.writeFile("made_up_blocks.py", fs.readFileSync(new URL("./make/made_up_blocks.py", import.meta.url)));
py.runPython(`
import struct, numpy as np, llama2_convert
import made_up as made_up_models

def to_the_end(llama):
    """forward() at every position where the KV cache doubles, then at the last one, so that the cache has grown step
    by step as a generation grows it, to the whole context. T229: a model that keeps a state from token to token takes
    its positions in turn: the whole context, in blocks."""
    if any(stateful for stateful, _ in llama.slots):  # (T260: an LFM2 with its convolution layers the same)
        for at in range(0, llama.seq_len, 16):
            llama.forward_many([llama.bos] * min(16, llama.seq_len - at), at)
        return
    capacity = engine.model.KV_START
    while capacity < llama.seq_len:
        llama.forward(llama.bos, capacity, need_logits=False)
        capacity *= 2
    llama.forward(llama.bos, llama.seq_len - 1, need_logits=False)

def made_up(dim, heads, kv_heads, hidden=512, layers=4, vocab=320, seq_len=4096):
    """an int8 checkpoint as quantize.py writes one (tests/make/made_up.py's quantized(), T357.2), and its bytes after the
    checkpoint at the end of the context"""
    header = (dim, hidden, layers, heads, kv_heads, vocab, seq_len)
    data, tokenizer = made_up_models.quantized(*header)
    llama = kernel_llama(data, tokenizer, half_keys=HALF_KEYS, dtype="int8", disable=WITHOUT)
    to_the_end(llama)
    used = int(llama._external[0].memoryBytes())
    llama.release(); del llama; gc.collect()
    return used, len(data), list(header)
`);
// (not the grouped-query one with --half-keys: footprint() counts float16 for it only where float32 would not fit)
for (const [name, dim, heads, kvHeads] of [["made-up, grouped-query", 512, 16, 8], ["made-up, a key for every head", 256, 8, 8]]
  .filter(([, , heads, kvHeads]) => !halfKeys || kvHeads >= heads)) {
  const [used, size, header] = py.runPython(`made_up(${dim}, ${heads}, ${kvHeads})`).toJs();
  const after = used - (shared ? 8192 : 64) - size;
  const bound = footprint(header, size, memoryOptions({ dtype: "int8" }));
  const close = after <= bound && bound - after <= 0.05 * bound + 6 * 2 ** 20;
  console.log(`${name}: ${(after / 2 ** 20).toFixed(1)} MiB after the checkpoint at the end of the context, footprint ` +
    `${(bound / 2 ** 20).toFixed(1)} MiB, keys and values in ${keysInHalf(header, size, memoryOptions({ dtype: "int8" })) ? "float16" : "float32"}` +
    `${close ? "" : " — FAILED"}`);
  failed ||= !close;
}
// T454: and a float32 file whose options say a RoPE scaling (stories260K's, a linear one), whose tables the engine
// makes of the options over the file's: forward.js is to read the plan's tables, not the file's rows
const scaledRope = (entry) => ({ ...entry, name: `${entry.name}, a linear RoPE scaling said by its options`,
  options: { ...entry.options, rope_scaling: { rope_type: "linear", factor: 4 } } });
for (const entry of ids.length ? ids.map(modelOf) : [...["stories260K", "stories15M", "tiny-lm", "llm-jp-3-150m"].map(modelOf), scaledRope(modelOf("stories260K"))]) {
  py.FS.writeFile("model.bin", fs.readFileSync(file(entry.checkpoint)));
  py.FS.writeFile("tokenizer.bin", fs.readFileSync(file(entry.tokenizer)));
  py.globals.set("OPTIONS", py.toPy({ ...entry.options, disable: without, ...(halfKeys ? { half_keys: true } : {}) }));
  // T115: what the forward pass allocates after the checkpoint, at most, against footprint(), which decides a 32-bit
  // or a 64-bit memory and whether a kept one has room: forward() at every position where the KV cache doubles, then
  // at the last one, so that it has grown step by step as a generation grows it, to the whole context
  // (first, before the NumPy engine widens the weights in Pyodide's memory, which never shrinks)
  const [used, header] = py.runPython(`
import struct
data, vocabulary = open("model.bin", "rb").read(), open("tokenizer.bin", "rb").read()
llama = kernel_llama(data, vocabulary, **OPTIONS)
if getattr(llama, "_external", None):
    to_the_end(llama)
used = int(llama._external[0].memoryBytes()) if getattr(llama, "_external", None) else 0
llama.release(); del llama; gc.collect()
(used, list(struct.unpack_from("<7i", data, 0)))
`).toJs();
  if (used) {
    const size = fs.statSync(file(entry.checkpoint)).size;
    const after = used - (shared ? 8192 : 64) - size;
    const bound = footprint(header, size, memoryOptions(entry.options));
    // above what was used, and by little: a few percent, the megabyte for alignment, and the outlier columns it
    // counts for every quantized model (4 MiB for a vocabulary of 128256; few models have them)
    const close = after <= bound && bound - after <= 0.05 * bound + 6 * 2 ** 20;
    console.log(`${entry.name}: ${(after / 2 ** 20).toFixed(1)} MiB after the checkpoint at the end of the context, ` +
      `footprint ${(bound / 2 ** 20).toFixed(1)} MiB${close ? "" : " — FAILED"}`);
    failed ||= !close;
  }
  const verdict = py.runPython(`
page = kernel_llama(data, vocabulary, **OPTIONS)
numpy = Llama(data, vocabulary, **{k: v for k, v in OPTIONS.items() if k not in ("disable", "half_keys")})
int8 = any(name in page.backend for name in ("int8", "int6", "ternary", "binary"))  # they all quantize the activations (T98, T231, T634)
# T660: NumPy's own jitter, of a made-up model in float: a second NumPy whose every RMS norm's output is nudged by one
# float32 ulp (2^-24 of it, a random sign), as the kernels' other order of adding moves the last bit
jittered = Llama(data, vocabulary, **{k: v for k, v in OPTIONS.items() if k not in ("disable", "half_keys")}) if ${entry.madeUp ? "True" : "False"} and not int8 else None
plain_norm, nudges = engine.model.rms_norm, np.random.default_rng(0)
def nudged_norm(v, w, eps):
    y = plain_norm(v, w, eps)
    return (y * (1 + np.float32(2.0 ** -24) * (2 * nudges.integers(0, 2, y.shape) - 1).astype(np.float32))).astype(np.float32)
sequence, agree, largest, nll, apart, size, jitter = [page.bos], 0, 0.0, [0.0, 0.0], 0.0, 0.0, 0.0
for pos in range(${positions}):
    a, b = page.forward(sequence[pos], pos).astype(np.float64), numpy.forward(sequence[pos], pos).astype(np.float64)
    largest = max(largest, float(np.abs(a - b).max()))
    if jittered is not None:
        engine.model.rms_norm = nudged_norm
        try:
            jitter = max(jitter, float(np.abs(jittered.forward(sequence[pos], pos).astype(np.float64) - b).max()))
        finally:
            engine.model.rms_norm = plain_norm
    apart, size = apart + float(((a - b) ** 2).sum()), size + float((b ** 2).sum())
    agree += int(a.argmax() == b.argmax())
    # NumPy's greedy text, which both read; T510, --varied: every token in turn (a made-up model's greedy text soon
    # repeats one token, whose value is then every position's, and no layer's window shows in anything)
    following = (pos * 37 + 11) % numpy.vocab_size if ${varied ? "True" : "False"} else int(b.argmax())
    for i, logits in enumerate((a, b)):
        shifted = logits - logits.max()
        nll[i] -= shifted[following] - math.log(np.exp(shifted).sum())
    sequence.append(following)
agreement, change, relative = agree / ${positions}, math.exp((nll[0] - nll[1]) / ${positions}) - 1, math.sqrt(apart / size)
del jittered
float_line = min(max(1e-3, ${JITTERS} * jitter), ${JITTER_CEILING})
ok = (agree == ${positions} and largest <= float_line) if not int8 else relative <= ${entry.line ?? MADE_UP_LINE} if ${entry.madeUp ? "True" : "False"} else (agreement >= 0.85 and abs(change) <= 0.05)
kv_start, engine.model.KV_START = engine.model.KV_START, 8
one, many = kernel_llama(data, vocabulary, **OPTIONS), kernel_llama(data, vocabulary, **OPTIONS)
quiet = kernel_llama(data, vocabulary, **OPTIONS)
engine.model.KV_START = kv_start
fed = sequence[:${positions}]
# T673: one with logits at every position, which runs every layer; quiet one token at a time without them, and many in
# blocks, which stop at the last layer that keeps keys and values of its own (a Gemma 4's shared layers left out): the
# last logits of the three the same to the bit
for pos, token in enumerate(fed[:-1]):
    one.forward(token, pos)
    quiet.forward(token, pos, need_logits=False)
blocks = many.forward_many is not None
if blocks:
    for at in range(0, len(fed) - 1, 37):  # blocks that do not line up with forward.js's own BATCH
        many.forward_many(fed[at:min(at + 37, len(fed) - 1)], at)
else:
    for pos, token in enumerate(fed[:-1]):
        many.forward(token, pos, need_logits=False)
# T229's review: a model that keeps a state from token to token (a Qwen3.5) refuses a position out of turn in forward.js, and
# the refusal changes nothing (the unit tests have NumPy's own); and a second run from position 0 begins with no state: it
# makes the logits the first run made (the unit tests cannot see forward.js's clearing, nor can the comparison above, which
# runs each engine once)
kept = any(stateful for stateful, _ in one.slots)  # (T260: or an LFM2)
refused = True
if kept:
    try:
        many.forward(fed[0], 3)
        refused = False
    except Exception as error:
        refused = f"position {len(fed) - 1} comes next" in str(error)
first = np.array(one.forward(fed[-1], len(fed) - 1)) if kept else None
last = first if kept else np.array(one.forward(fed[-1], len(fed) - 1))
same = np.array_equal(last, many.forward(fed[-1], len(fed) - 1))
alone = np.array_equal(last, quiet.forward(fed[-1], len(fed) - 1))
quiet.release(); del quiet
if kept:
    for pos, token in enumerate(fed[:-1]):
        one.forward(token, pos, need_logits=False)
    again = np.array_equal(first, one.forward(fed[-1], len(fed) - 1))
else:
    again = True
ok = ok and same and alone and refused and again
one.release(); many.release(); del one, many
def run(llama, positions):
    token, began = llama.bos, time.perf_counter()
    for pos in range(positions):
        token = int(np.argmax(llama.forward(token, pos)))
    return time.perf_counter() - began
(ok, f"{page.backend}: " + (f"most likely token the same at {agreement * 100:.1f}%, perplexity {change * 100:+.2f}% against NumPy"
     + (f", the logits {relative:.3f} of NumPy's apart (the line of a made-up model: ${entry.line ?? MADE_UP_LINE})" if ${entry.madeUp ? "True" : "False"} else "")
     if int8 else f"most likely token the same at {agreement * 100:.1f}%, largest logit difference {largest:.2e} against NumPy"
     + (f" (NumPy's own jitter {jitter:.2e}, the line {float_line:.2e})" if ${entry.madeUp ? "True" : "False"} else ""))
     + (f"; the prompt in blocks {'the same to the bit' if same else 'DIFFERENT'}" if blocks else "; no blocks (NumPy)")
     + f", one token at a time without logits {'the same to the bit' if alone else 'DIFFERENT'}"
     + (f"; a position out of turn {'refused, and nothing changed' if refused else 'NOT REFUSED (or changed something)'}, a second run from 0 {'the first one again' if again else 'DIFFERS from the first (a state left behind)'}" if kept else ""))
`).toJs();
  const [ok, line] = verdict;
  const times = { numpy: [], page: [] };
  for (let r = 0; r < rounds; r++) for (const which of ["numpy", "page"]) times[which].push(positions / py.runPython(`run(${which}, ${positions})`));
  const median = (xs) => [...xs].sort((p, q) => p - q)[xs.length >> 1];
  console.log(`${entry.name}: ${line}${ok ? "" : " — FAILED"}; NumPy ${median(times.numpy).toFixed(1)} against forward.js ${median(times.page).toFixed(1)} tok/s`);
  failed ||= !ok;
  py.runPython("page.release(); del page, numpy; gc.collect()");

}
process.exit(failed ? 1 : 0);
