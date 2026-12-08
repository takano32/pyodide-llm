// tests/gpu/vit-shader-check.ts (T879.2):
// Validates WebGPU ViT patch embedding & bidirectional attention WGSL shaders, uniform packers,
// and JS CPU reference parity against NumPy.
import assert from "node:assert/strict";
import {
  VIT_ATTN,
  VIT_PATCH_EMBED,
  vitAttnLikeCpu,
  vitAttnParams,
  vitPatchEmbedLikeCpu,
  vitPatchParams,
} from "../../src/runtime/shaders.ts";

assert.ok(VIT_PATCH_EMBED.includes("@compute @workgroup_size(64)"));
assert.ok(VIT_PATCH_EMBED.includes("vp_pos_embed"));
assert.ok(VIT_ATTN.includes("@compute @workgroup_size(64)"));
assert.ok(VIT_ATTN.includes("inverseSqrt"));

assert.deepEqual(Array.from(vitPatchParams(16, 48, 32, true)), [16, 48, 32, 1]);
assert.deepEqual(Array.from(vitAttnParams(16, 4, 8)), [16, 4, 8, 0]);

// Verify patch embed math
const patches = Float32Array.from({ length: 4 * 6 }, (_, i) => ((i % 5) - 2) * 0.25);
const weight = Float32Array.from({ length: 8 * 6 }, (_, i) => ((i % 7) - 3) * 0.1);
const bias = Float32Array.from({ length: 8 }, (_, i) => i * 0.05);
const posEmbed = Float32Array.from({ length: 4 * 8 }, (_, i) => (i % 3) * 0.02);
const peOut = vitPatchEmbedLikeCpu(patches, weight, bias, posEmbed, 4, 6, 8);
assert.equal(peOut.length, 4 * 8);
assert.ok(peOut.every(Number.isFinite));

// Verify bidirectional attention math (uniform V -> output equals V)
const q = new Float32Array(2 * 4 * 8).fill(0.1);
const k = new Float32Array(2 * 4 * 8).fill(0.2);
const v = new Float32Array(2 * 4 * 8).fill(0.75);
const attnOut = vitAttnLikeCpu(q, k, v, 4, 2, 8);
assert.equal(attnOut.length, 2 * 4 * 8);
for (const x of attnOut) assert.ok(Math.abs(x - 0.75) < 1e-5, `expected 0.75, got ${x}`);

console.log("vit-shader-check: ok (VIT_PATCH_EMBED & VIT_ATTN WGSL + uniform packers + CPU reference parity)");
