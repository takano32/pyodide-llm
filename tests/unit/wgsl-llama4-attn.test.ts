// tests/unit/wgsl-llama4-attn.test.ts (T1862):
// WebGPU (naga/Dawn) compatibility, bounds-guard, and numerical-stability contract tests
// for src/runtime/shaders/wgsl/llama4_attn.wgsl.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = "src/runtime/shaders/wgsl/llama4_attn.wgsl";
const RAW_WGSL = readFileSync(WGSL_PATH, "utf-8");

function stripLineComments(src: string): string {
  return src.replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(code: string): void {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of code) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch in pairs) {
      expect(stack.pop()).toBe(pairs[ch]);
    }
  }
  expect(stack).toEqual([]);
}

describe("llama4_attn.wgsl (T1862 naga/Dawn compatibility & contracts)", () => {
  it("matches bundled WGSL_MODULES.llama4_attn and has balanced syntax", () => {
    expect(minifyWgsl(RAW_WGSL)).toBe(WGSL_MODULES.llama4_attn.trim());
    expect(RAW_WGSL).toContain("// @module llama4_attn");
    const code = stripLineComments(RAW_WGSL);
    assertBalancedDelimiters(code);
    // Pure f32 compute shader must not rely on optional f16 extension or JS-only tokens
    expect(code).not.toMatch(/\benable\s+f16\b/);
    expect(code).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  it("declares a 16-byte aligned uniform struct and contiguous @group(0) bindings", () => {
    const code = stripLineComments(RAW_WGSL);
    const structMatch = code.match(/struct\s+Llama4AttnParams\s*\{([^}]+)\}/);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch?.[1] ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    // 8 scalar 32-bit fields = 32 bytes (16-byte aligned for WebGPU uniform buffers)
    expect(fields.length).toBe(8);
    expect((fields.length * 4) % 16).toBe(0);

    expect(code).toContain("@group(0) @binding(0) var<uniform> params: Llama4AttnParams;");
    expect(code).toContain("@group(0) @binding(1) var<storage, read> q_buf: array<f32>;");
    expect(code).toContain("@group(0) @binding(2) var<storage, read> k_cache: array<f32>;");
    expect(code).toContain("@group(0) @binding(3) var<storage, read> v_cache: array<f32>;");
    expect(code).toContain("@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;");
  });

  it("satisfies WebGPU compute entry-point, workgroup size, and uniformity invariants", () => {
    const code = stripLineComments(RAW_WGSL);
    const wgMatch = code.match(/@compute\s+@workgroup_size\(\s*(\d+)\s*\)/);
    expect(wgMatch).not.toBeNull();
    const wgSize = Number(wgMatch?.[1] ?? "0");
    expect(wgSize).toBeGreaterThanOrEqual(1);
    expect(wgSize).toBeLessThanOrEqual(256);
    expect(code).toContain("fn main(@builtin(global_invocation_id) gid: vec3<u32>)");
    // No workgroupBarrier() after non-uniform early returns (strict naga/Dawn uniformity rule)
    expect(code).not.toContain("workgroupBarrier");
  });

  it("enforces bounds and division-by-zero guards for GQA, KV cache, NoPE, and chunked attention", () => {
    const code = stripLineComments(RAW_WGSL);
    expect(code).toContain("if (h >= params.n_heads || params.head_dim == 0u)");
    expect(code).toContain("max(params.n_kv_heads, 1u)");
    expect(code).toContain("max(params.n_heads / safe_kv_heads, 1u)");
    expect(code).toContain("min(h / group, safe_kv_heads - 1u)");
    expect(code).toContain("arrayLength(&q_buf)");
    expect(code).toContain("arrayLength(&out_buf)");
    expect(code).toContain("arrayLength(&k_cache)");
    expect(code).toContain("arrayLength(&v_cache)");
    expect(code).toContain("if (max_kv_slots == 0u)");
    expect(code).toContain("min(params.pos, max_kv_slots - 1u)");
    expect(code).toContain("max(params.floor_scale, 1.0)");
    expect(code).toContain("max(params.chunk_size, 1u)");
  });

  it("enforces online-softmax numerical stability and zero-sum normalization guards", () => {
    const code = stripLineComments(RAW_WGSL);
    expect(code).toContain("var max_score: f32 = -3.402823466e+38;");
    expect(code).toContain("select(exp(max_score - score), 0.0, max_score < -1.0e+30)");
    expect(code).toContain("exp(score - max_score)");
    expect(code).toContain("select(0.0, 1.0 / sum_exp, sum_exp > 0.0)");
  });
});
