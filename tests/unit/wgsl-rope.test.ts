import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { ROPE } from "../../src/runtime/shaders/steps.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";

const WGSL_PATH = path.resolve(
  new URL("../../src/runtime/shaders/wgsl/rope.wgsl", import.meta.url).pathname,
);
const WGSL_SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function hasBalancedDelimiters(src: string, open: string, close: string): boolean {
  let depth = 0;
  for (const ch of src) {
    if (ch === open) depth += 1;
    else if (ch === close) depth -= 1;
    if (depth < 0) return false;
  }
  return depth === 0;
}

describe("WGSL audit: src/runtime/shaders/wgsl/rope.wgsl (T1869)", () => {
  it("matches WGSL_MODULES.rope verbatim and has valid WESL metadata and balanced delimiters", () => {
    expect(WGSL_SOURCE.trim()).toBe(WGSL_MODULES.rope.trim());
    expect(WGSL_SOURCE).toContain("// @module rope");
    expect(WGSL_SOURCE).toContain("// @wesl 0.1");
    expect(WGSL_SOURCE).toContain("// @exports rope_pair, pack_kv_pair");
    expect(hasBalancedDelimiters(WGSL_SOURCE, "{", "}")).toBe(true);
    expect(hasBalancedDelimiters(WGSL_SOURCE, "(", ")")).toBe(true);
    expect(hasBalancedDelimiters(WGSL_SOURCE, "[", "]")).toBe(true);
    expect(WGSL_SOURCE).not.toContain("${");
    expect(WGSL_SOURCE).not.toContain("undefined");
    expect(WGSL_SOURCE).not.toContain("NaN");
  });

  it("defines naga/Dawn-compatible rope_pair with exact f32 orthogonal rotation and no f16 extension", () => {
    expect(WGSL_SOURCE).toContain("fn rope_pair(v0: f32, v1: f32, c: f32, s: f32) -> vec2<f32>");
    expect(WGSL_SOURCE).toContain("return vec2<f32>(v0 * c - v1 * s, v0 * s + v1 * c);");
    // Pure f32 + pack2x16float requires no optional `enable f16;` extension.
    expect(WGSL_SOURCE).not.toMatch(/\benable\s+f16\b/);
    // Helper module should not declare standalone entry points or global bindings.
    expect(WGSL_SOURCE).not.toContain("@compute");
    expect(WGSL_SOURCE).not.toContain("@binding(");
  });

  it("clamps float16 KV values to [-65504.0, 65504.0] before pack2x16float in pack_kv_pair", () => {
    expect(WGSL_SOURCE).toContain("fn pack_kv_pair(v0: f32, v1: f32) -> u32");
    expect(WGSL_SOURCE).toContain(
      "return pack2x16float(clamp(vec2<f32>(v0, v1), vec2<f32>(-65504.0), vec2<f32>(65504.0)));",
    );
  });

  it("composes cleanly into the ROPE compute shader with 16-byte uniform struct, bindings 0..7, and bounds guards", () => {
    expect(ROPE).toContain("fn rope_pair(v0: f32, v1: f32, c: f32, s: f32) -> vec2<f32>");
    expect(ROPE).toContain("fn pack_kv_pair(v0: f32, v1: f32) -> u32");
    expect(hasBalancedDelimiters(ROPE, "{", "}")).toBe(true);
    expect(hasBalancedDelimiters(ROPE, "(", ")")).toBe(true);
    expect(hasBalancedDelimiters(ROPE, "[", "]")).toBe(true);
    expect(ROPE).not.toContain("${");
    expect(ROPE).not.toContain("undefined");
    expect(ROPE).not.toContain("NaN");

    // 4 x u32 = 16 bytes (WebGPU uniform alignment).
    const structMatch = /struct\s+Rope\s*\{([\s\S]*?)\}/.exec(ROPE);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch ? structMatch[1] : "")
      .split(",")
      .map((f) => f.trim())
      .filter((f) => f.length > 0);
    expect(fields).toEqual(["heads: u32", "kvHeads: u32", "headSize: u32", "turned: u32"]);

    // Contiguous @group(0) bindings 0..7.
    for (let b = 0; b <= 7; b += 1) {
      expect(ROPE).toContain(`@group(0) @binding(${b})`);
    }

    // Compute entry point, token/head/KV bounds guards, and no non-uniform workgroupBarrier after early return.
    expect(ROPE).toContain("@compute @workgroup_size(64)");
    expect(ROPE).toContain("if (token >= step.tokens) { return; }");
    expect(ROPE).toContain("for (var p = t; p < rope.heads * pairs; p += 64u)");
    expect(ROPE).toContain("for (var j = t; j < kvDim / 2u; j += 64u)");
    expect(ROPE).toContain("if (inHead < rope.turned)");
    expect(ROPE).not.toContain("workgroupBarrier()");
  });
});
