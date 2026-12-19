import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(
  new URL("../../src/runtime/shaders/wgsl/ergo_residual.wgsl", import.meta.url).pathname,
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

function barrierBraceDepths(src: string): number[] {
  const depths: number[] = [];
  let depth = 0;
  for (const rawLine of src.split(/\r?\n/)) {
    const code = rawLine.replace(/\/\/.*$/, "");
    if (code.includes("workgroupBarrier()")) {
      depths.push(depth);
    }
    for (const ch of code) {
      if (ch === "{") depth += 1;
      else if (ch === "}") depth -= 1;
    }
  }
  return depths;
}

describe("WGSL audit: src/runtime/shaders/wgsl/ergo_residual.wgsl (T1859)", () => {
  it("matches WGSL_MODULES.ergo_residual verbatim and has balanced syntax with no template leaks", () => {
    expect(minifyWgsl(WGSL_SOURCE)).toBe(WGSL_MODULES.ergo_residual.trim());
    expect(WGSL_SOURCE).toContain("// @module ergo_residual");
    expect(hasBalancedDelimiters(WGSL_SOURCE, "{", "}")).toBe(true);
    expect(hasBalancedDelimiters(WGSL_SOURCE, "(", ")")).toBe(true);
    expect(hasBalancedDelimiters(WGSL_SOURCE, "[", "]")).toBe(true);
    expect(WGSL_SOURCE).not.toContain("${");
    expect(WGSL_SOURCE).not.toContain("undefined");
    expect(WGSL_SOURCE).not.toContain("NaN");
  });

  it("declares a 16-byte aligned ErgoResidualParams uniform struct and contiguous bindings 0..4", () => {
    const structMatch = /struct\s+ErgoResidualParams\s*\{([\s\S]*?)\}/.exec(WGSL_SOURCE);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch ? structMatch[1] : "")
      .split(",")
      .map((f) => f.trim())
      .filter((f) => f.length > 0);
    // 4 scalar 32-bit fields = 16 bytes (WebGPU uniform 16-byte alignment).
    expect(fields).toEqual(["dim: u32", "use_sigmoid: u32", "eps: f32", "pad0: u32"]);

    expect(WGSL_SOURCE).toContain("@group(0) @binding(0) var<storage, read_write> er_residual: array<f32>;");
    expect(WGSL_SOURCE).toContain("@group(0) @binding(1) var<storage, read> er_sublayer: array<f32>;");
    expect(WGSL_SOURCE).toContain("@group(0) @binding(2) var<storage, read> er_norm_out: array<f32>;");
    expect(WGSL_SOURCE).toContain("@group(0) @binding(3) var<storage, read> er_gate: array<f32>;");
    expect(WGSL_SOURCE).toContain("@group(0) @binding(4) var<uniform> er_p: ErgoResidualParams;");
  });

  it("satisfies naga/Dawn compute entry point and uniform workgroupBarrier control-flow rules", () => {
    expect(WGSL_SOURCE).toContain("var<workgroup> er_ss: array<f32, 64>;");
    expect(WGSL_SOURCE).toContain("@compute @workgroup_size(64)");
    expect(WGSL_SOURCE).toContain("fn main(@builtin(local_invocation_id) lid: vec3u)");

    // Both workgroupBarrier() calls must execute at top-level function body depth (depth === 1).
    const depths = barrierBraceDepths(WGSL_SOURCE);
    expect(depths).toEqual([1, 1]);

    // No early return anywhere in main() that could make workgroupBarrier() non-uniform.
    const mainBodyStart = WGSL_SOURCE.indexOf("fn main(");
    expect(mainBodyStart).toBeGreaterThan(-1);
    const mainBody = WGSL_SOURCE.slice(mainBodyStart);
    expect(mainBody).not.toMatch(/\breturn\b/);
  });

  it("enforces bounds guards and f32 numerical stability for dim==0, eps<=0, and sigmoid clamping", () => {
    // Both reduction and writeback loops guard i < er_p.dim with stride 64u.
    const loopMatches = WGSL_SOURCE.match(/for\s*\(\s*var\s+i\s*=\s*tid;\s*i\s*<\s*er_p\.dim;\s*i\s*\+=\s*64u\s*\)/g);
    expect(loopMatches).toHaveLength(2);

    // Zero-dimension and non-positive epsilon guards before inverseSqrt.
    expect(WGSL_SOURCE).toContain("max(er_p.dim, 1u)");
    expect(WGSL_SOURCE).toContain("max(er_p.eps, 1e-12)");
    expect(WGSL_SOURCE).toContain("inverseSqrt(total / f32(safe_dim) + safe_eps)");

    // Sigmoid exponent is clamped to [-60.0, 60.0] to prevent f32 exp() overflow.
    expect(WGSL_SOURCE).toContain("exp(-clamp(g_raw, -60.0, 60.0))");
    expect(WGSL_SOURCE).toContain("select(g_raw, 1.0 / (1.0 + exp(-clamp(g_raw, -60.0, 60.0))), er_p.use_sigmoid != 0u)");
  });
});
