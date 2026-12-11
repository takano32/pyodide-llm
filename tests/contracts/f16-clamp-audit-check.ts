// tests/contracts/f16-clamp-audit-check.ts (T1054):
// Cross-shader audit ensuring all WebGPU f32 -> f16 narrowing paths clamp to [-65504.0, 65504.0]
// across Direct3D, Metal, and Vulkan backends, and that all RMSNorm reductions remain strictly f32.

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

// 1. Every runtime shader calling pack2x16float(...) must clamp inputs to [-65504.0, 65504.0]
// (excluding bench.ts which intentionally probes NaN/Inf/overflow behavior on hardware).
const shaderFiles = [
  "src/runtime/shaders/wgsl/rope.wgsl",
  "src/runtime/shaders/steps.ts",
  "src/runtime/shaders/fused.ts",
];

let packCallsChecked = 0;
for (const rel of shaderFiles) {
  const src = readText(rel);
  const matches = [...src.matchAll(/pack2x16float\(([^\n;]+)/g)];
  assert.ok(matches.length > 0, `${rel}: expected at least one pack2x16float call`);
  for (const m of matches) {
    packCallsChecked += 1;
    assert.ok(
      m[1].includes("clamp(") && m[1].includes("65504.0"),
      `${rel}: unclamped pack2x16float(${m[1]}) risks f16 Inf/NaN overflow (> 65504) on D3D/Metal/Vulkan`,
    );
  }
}

// 2. Flash-attention f16 tile shader must clamp unpacked K/V vectors before shmem_t (f16) store.
const flashF16 = flashTile({
  headSize: 64,
  half: true,
  subgroups: false,
  wgSize: 64,
  kvTile: 32,
  minSubgroup: 16,
});
assert.ok(flashF16.includes("enable f16;"), "flashTile(half=true) must enable f16");
assert.ok(
  flashF16.includes("clamp(halves(K[k_vec_index]), vec4<f32>(-65504.0), vec4<f32>(65504.0))"),
  "flashTile(half=true) must clamp K tile before f16 shmem_t narrowing",
);
assert.ok(
  flashF16.includes("clamp(halves(V[v_vec_index]), vec4<f32>(-65504.0), vec4<f32>(65504.0))"),
  "flashTile(half=true) must clamp V tile before f16 shmem_t narrowing",
);

// 3. Prompt matmul register-tile f16 shader must clamp both dequantized weights and activations before f16 store.
const regF16 = regTile(true);
assert.ok(regF16.includes("enable f16;"), "regTile(true) must enable f16");
assert.ok(
  regF16.includes("clamp(f32(get_byte_i32(q_packed, k)) * d, -65504.0, 65504.0)"),
  "regTile(true) must clamp dequantized weights to [-65504, 65504] before f16 shmem_t",
);
assert.ok(
  regF16.includes("clamp(src1_raw, vec4<f32>(-65504.0), vec4<f32>(65504.0))"),
  "regTile(true) must clamp activations to [-65504, 65504] before f16 shmem_t",
);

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

// 5. ROPE shader itself carries clamped pack2x16float.
assert.ok(ROPE.includes("pack2x16float(clamp(key, vec2<f32>(-65504.0), vec2<f32>(65504.0)))"));

console.log(
  `f16-clamp-audit-check: ok (${packCallsChecked} pack2x16float calls, flashTile/regTile f16 clamps, ${rmsShaders.length} f32 RMSNorm shaders verified)`,
);
