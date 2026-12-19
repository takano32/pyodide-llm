// tests/unit/wgsl-moe.test.ts (T1864): Static WGSL contract, bounds-guard, and naga/Dawn compatibility tests for moe.wgsl.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { MOE_ROUTER_TOPK, moeRouterParams } from "../../src/runtime/shaders/moe.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WGSL_PATH = path.join(ROOT, "src/runtime/shaders/wgsl/moe.wgsl");
const SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripLineComments(src: string): string {
  return src.replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(src: string): void {
  const code = stripLineComments(src);
  let braces = 0;
  let parens = 0;
  let brackets = 0;
  for (const ch of code) {
    if (ch === "{") braces += 1;
    else if (ch === "}") braces -= 1;
    else if (ch === "(") parens += 1;
    else if (ch === ")") parens -= 1;
    else if (ch === "[") brackets += 1;
    else if (ch === "]") brackets -= 1;
    expect(braces).toBeGreaterThanOrEqual(0);
    expect(parens).toBeGreaterThanOrEqual(0);
    expect(brackets).toBeGreaterThanOrEqual(0);
  }
  expect(braces).toBe(0);
  expect(parens).toBe(0);
  expect(brackets).toBe(0);
}

describe("wgsl/moe.wgsl", () => {
  it("matches bundled WGSL_MODULES.moe and MOE_ROUTER_TOPK export", () => {
    expect(WGSL_MODULES.moe.trim()).toBe(minifyWgsl(SOURCE));
    expect(MOE_ROUTER_TOPK).toBe(WGSL_MODULES.moe);
    expect(SOURCE).toContain("// @module moe");
    assertBalancedDelimiters(SOURCE);
  });

  it("declares 32-byte 16-byte-aligned uniform struct matching moeRouterParams and contiguous bindings 0..4", () => {
    const code = stripLineComments(SOURCE);
    expect(code).toContain("struct MoeRouterParams");
    const structMatch = code.match(/struct\s+MoeRouterParams\s*\{([^}]+)\}/);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch?.[1] ?? "")
      .split(",")
      .map((f) => f.trim())
      .filter(Boolean);
    expect(fields).toEqual([
      "dim: u32",
      "experts: u32",
      "top_k: u32",
      "norm_topk: u32",
      "layer_offset: u32",
      "x_stride: u32",
      "tokens: u32",
      "has_bias: u32",
    ]);
    // 8 * 4 = 32 bytes (16-byte aligned) matching moeRouterParams
    const packed = moeRouterParams(64, 8, 2, true, 0, 64, 1);
    expect(packed.byteLength).toBe(32);

    expect(code).toContain("@group(0) @binding(0) var<storage, read> moe_x: array<f32>;");
    expect(code).toContain("@group(0) @binding(1) var<storage, read> moe_router: array<f32>;");
    expect(code).toContain("@group(0) @binding(2) var<storage, read_write> moe_topk_idx: array<u32>;");
    expect(code).toContain("@group(0) @binding(3) var<storage, read_write> moe_topk_weight: array<f32>;");
    expect(code).toContain("@group(0) @binding(4) var<uniform> moe_rp: MoeRouterParams;");
    expect(code).toContain("@group(0) @binding(5) var<storage, read> moe_router_bias: array<f32>;");
  });

  it("respects WebGPU default workgroup size and shared memory limits", () => {
    const code = stripLineComments(SOURCE);
    expect(code).toContain("@compute @workgroup_size(64)");
    expect(code).toContain("fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u)");
    expect(code).toContain("var<workgroup> moe_logits_smem: array<f32, 256>;");
    expect(code).toContain("var<workgroup> moe_probs_smem: array<f32, 256>;");
    expect(code).toContain("var<workgroup> moe_used_smem: array<u32, 256>;");

    // 3 * 256 * 4 = 3072 bytes <= 16384 WebGPU default maxComputeWorkgroupStorageSize
    const sharedBytes = 3 * 256 * 4;
    expect(sharedBytes).toBeLessThanOrEqual(16384);
  });

  it("enforces naga/Dawn uniformity, expert/token/top-k bounds guards, and numerical stability", () => {
    const code = stripLineComments(SOURCE);

    // Workgroup-uniform early return (uses workgroup_id + uniform buffer only) before workgroupBarrier
    expect(code).toContain("let n_exp = min(moe_rp.experts, 256u);");
    expect(code).toContain("if (token >= moe_rp.tokens || n_exp == 0u) { return; }");
    const barriers = code.match(/workgroupBarrier\(\)/g) ?? [];
    expect(barriers).toHaveLength(1);
    expect(code.indexOf("if (token >= moe_rp.tokens || n_exp == 0u) { return; }")).toBeLessThan(
      code.indexOf("workgroupBarrier()"),
    );

    // Numerically stable softmax (max subtraction + zero-sum select guard)
    expect(code).toContain("max_v = max(max_v, moe_logits_smem[e]);");
    expect(code).toContain("let p = exp(moe_logits_smem[e] - max_v);");
    expect(code).toContain("let inv_sum = select(0.0, 1.0 / sum_v, sum_v > 0.0);");

    // Safe Top-K clamping, deterministic lowest-index tie-break (> not >=), and safe renormalization
    expect(code).toContain("let safe_topk = min(moe_rp.top_k, n_exp);");
    expect(code).toContain("if (!found || p > best_p)");
    expect(code).toContain("if (moe_rp.norm_topk != 0u && w_sum > 0.0)");

    // No unsupported GLSL/C keywords or f64
    expect(code).not.toMatch(/\b(float|double|f64|#define)\b/);
  });
});
