// tests/unit/wgsl-subgroup-fallback.test.ts (T1872):
// WebGPU (naga/Dawn) compatibility, workgroupBarrier uniformity, bounds-guard, and reduction
// contract tests for src/runtime/shaders/wgsl/subgroup_fallback.wgsl.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = "src/runtime/shaders/wgsl/subgroup_fallback.wgsl";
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

describe("subgroup_fallback.wgsl (T1872 naga/Dawn compatibility & contracts)", () => {
  it("matches bundled WGSL_MODULES.subgroup_fallback and has balanced syntax without subgroup extensions", () => {
    expect(minifyWgsl(RAW_WGSL)).toBe(WGSL_MODULES.subgroup_fallback);
    expect(RAW_WGSL).toContain("// @module subgroup_fallback");
    const code = stripLineComments(RAW_WGSL);
    assertBalancedDelimiters(code);

    // Pure fallback WGSL must never require optional hardware extensions
    expect(code).not.toMatch(/\benable\s+subgroups\b/);
    expect(code).not.toMatch(/\benable\s+f16\b/);
    expect(code).not.toMatch(/\bsubgroupAdd\b|\bsubgroupMax\b|\bsubgroupShuffle\b/);
    expect(code).not.toMatch(/\bNaN\b|\bInfinity\b|\bundefined\b/);
  });

  it("declares all @exports helpers and a power-of-two workgroup lane table within WebGPU limits", () => {
    const code = stripLineComments(RAW_WGSL);
    const lanesMatch = code.match(/const\s+LANES:\s*u32\s*=\s*(\d+)u;/);
    expect(lanesMatch).not.toBeNull();
    const lanes = Number(lanesMatch?.[1] ?? "0");
    expect(lanes).toBe(32);
    expect((lanes & (lanes - 1)) === 0).toBe(true);
    // 32 * sizeof(vec4<f32>) = 512 bytes <= 16384-byte minimum WebGPU workgroup storage
    expect(lanes * 16).toBeLessThanOrEqual(16_384);

    expect(code).toContain("var<workgroup> lanes: array<vec4<f32>, LANES>;");
    expect(code).toContain("var<private> lane: u32;");

    const expectedFns = [
      "fn exchange(value: vec4<f32>, source: u32) -> vec4<f32>",
      "fn shuffle_down(value: f32, delta: u32) -> f32",
      "fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32>",
      "fn shuffle(value: f32, source: u32) -> f32",
      "fn lanes_max(value: f32) -> f32",
      "fn lanes_add4(value: vec4<f32>) -> vec4<f32>",
      "fn lanes_add(value: f32) -> f32",
    ];
    for (const sig of expectedFns) {
      expect(code).toContain(sig);
    }
  });

  it("enforces double workgroupBarrier() and clamped source index in exchange()", () => {
    const code = stripLineComments(RAW_WGSL);
    const exchangeMatch = code.match(/fn\s+exchange\([^)]*\)\s*->\s*vec4<f32>\s*\{([\s\S]*?)\}/);
    expect(exchangeMatch).not.toBeNull();
    const body = exchangeMatch?.[1] ?? "";

    // Must write, barrier (RAW), clamped read, barrier (WAR) with zero branching
    const barriers = body.match(/workgroupBarrier\(\)/g) ?? [];
    expect(barriers.length).toBe(2);
    expect(body).toContain("lanes[lane] = value;");
    expect(body).toContain("lanes[min(source, LANES - 1u)]");
    expect(body).not.toMatch(/\bif\s*\(/);
  });

  it("uses uniform-control-flow butterfly XOR loops for lanes_max and lanes_add4", () => {
    const code = stripLineComments(RAW_WGSL);
    const loops = code.match(/for\s*\(\s*var\s+delta\s*=\s*LANES\s*\/\s*2u;\s*delta\s*>\s*0u;\s*delta\s*>>=\s*1u\s*\)/g) ?? [];
    expect(loops.length).toBe(2);
    expect(code).toContain("lane ^ delta");
    // No conditional branching inside the module that could violate naga/Dawn barrier uniformity
    expect(code).not.toMatch(/\bif\s*\(/);
  });
});
