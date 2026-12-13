// tests/contracts/f16-clamp-audit-check.ts (T1054):
// Cross-shader audit ensuring all RMSNorm reductions remain strictly f32 (never enable f16)
// and that f16 KV/tile shaders preserve NaN/Inf propagation (no clamp(-65504, 65504) that masks non-finite values).

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { flashTile } from "../../src/runtime/shaders/attention.ts";
import { regTile } from "../../src/runtime/shaders/prompttiles.ts";
import { RMSNORM, HEAD_NORM, RMSNORM_ADD, ROPE } from "../../src/runtime/shaders/steps.ts";
import { NORM_QUANTIZE } from "../../src/runtime/shaders/fuseddp4a.ts";

const root = process.cwd();

function readText(rel: string): string {
  return fs.readFileSync(path.join(root, rel), "utf8");
}

// 1. KV-cache packing paths preserve NaN/Inf propagation for finite_f16 checks on Dawn/Vulkan.
const packFiles = [
  "src/runtime/shaders/wgsl/rope.wgsl",
  "src/runtime/shaders/fused.ts",
];
let packCallsChecked = 0;
for (const rel of packFiles) {
  const src = readText(rel);
  const matches = [...src.matchAll(/pack2x16float\(([^\n;]+)/g)];
  assert.ok(matches.length > 0, `${rel}: expected at least one pack2x16float call`);
  for (const m of matches) {
    packCallsChecked += 1;
    assert.ok(
      !m[1].includes("clamp("),
      `${rel}: pack2x16float(${m[1]}) must not clamp NaN/Inf into finite f16`,
    );
  }
}

// 2. Flash-attention f16 tile shader enables f16 and preserves NaN/Inf in K/V halves.
const flashF16 = flashTile({
  headSize: 64,
  half: true,
  subgroups: false,
  wgSize: 64,
  kvTile: 32,
  minSubgroup: 16,
});
assert.ok(flashF16.includes("enable f16;"), "flashTile(half=true) must enable f16");
assert.ok(flashF16.includes("halves(K[k_vec_index])"), "flashTile(half=true) must load K halves directly");
assert.ok(flashF16.includes("halves(V[v_vec_index])"), "flashTile(half=true) must load V halves directly");

// 3. Prompt matmul register-tile f16 shader enables f16 and preserves NaN/Inf in weights and activations.
const regF16 = regTile(true);
assert.ok(regF16.includes("enable f16;"), "regTile(true) must enable f16");
assert.ok(regF16.includes("shmem_t(f32(get_byte_i32(q_packed, k)) * d)"), "regTile(true) must convert weights directly");

// 4. All RMSNorm shaders must accumulate squares strictly in f32 (never enable f16) to avoid x^2 > 65504 overflow.
const rmsShaders: [string, string][] = [
  ["RMSNORM", RMSNORM],
  ["HEAD_NORM", HEAD_NORM],
  ["RMSNORM_ADD", RMSNORM_ADD],
  ["NORM_QUANTIZE", NORM_QUANTIZE],
  ["rmsnorm.wgsl", readText("src/runtime/shaders/wgsl/rmsnorm.wgsl")],
  ["ergo_residual.wgsl", readText("src/runtime/shaders/wgsl/ergo_residual.wgsl")],
];
for (const [name, code] of rmsShaders) {
  assert.ok(!code.includes("enable f16"), `${name} must stay in f32 (x^2 overflows f16 at |x| > 256)`);
  assert.ok(
    code.includes("array<f32, 64>") || code.includes("var<workgroup> er_ss: array<f32, 64>"),
    `${name} must use f32 workgroup reduction buffer`,
  );
}

// 5. ROPE shader preserves NaN/Inf through pack_kv_pair.
assert.ok(ROPE.includes("pack2x16float(vec2<f32>(v0, v1))"));

console.log(
  `f16-clamp-audit-check: ok (${packCallsChecked} pack2x16float calls, flashTile/regTile f16 NaN propagation, ${rmsShaders.length} f32 RMSNorm shaders verified)`,
);
