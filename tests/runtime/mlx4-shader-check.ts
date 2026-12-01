// tests/runtime/mlx4-shader-check.ts (T325): verifies MLX 4-bit affine group-64 WGSL generation and JS reference math.
import assert from "node:assert/strict";
import { MLX4_GROUP, matvecMlx4, matvecMlx4LikeCpu } from "../../src/runtime/shaders/mlx4.ts";

const wgsl = matvecMlx4(MLX4_GROUP);
assert.ok(wgsl.includes("@compute @workgroup_size(64)"));
assert.ok(wgsl.includes("0xFu"));

const rows = 4, cols = 64;
const w = new Uint32Array(rows * (cols / 8));
const scales = new Float32Array(rows);
const biases = new Float32Array(rows);
const x = new Float32Array(cols);
for (let c = 0; c < cols; c++) x[c] = (c - 32) * 0.05;

const expected = new Float32Array(rows);
for (let r = 0; r < rows; r++) {
  scales[r] = 0.25 * (r + 1);
  biases[r] = -0.5 + 0.1 * r;
  let acc = 0;
  for (let wi = 0; wi < cols / 8; wi++) {
    let word = 0;
    for (let k = 0; k < 8; k++) {
      const q = (r + wi * 3 + k) & 0xf;
      word |= (q << (k * 4));
      acc += (q * scales[r] + biases[r]) * x[wi * 8 + k];
    }
    w[r * (cols / 8) + wi] = word >>> 0;
  }
  expected[r] = acc;
}

const got = matvecMlx4LikeCpu(w, scales, biases, x, rows, cols);
for (let r = 0; r < rows; r++) {
  assert.ok(Math.abs(got[r] - expected[r]) < 1e-4, `row ${r}: got ${got[r]}, expected ${expected[r]}`);
}
console.log("mlx4-shader-check: ok (WGSL + affine group-64 reference verified)");
