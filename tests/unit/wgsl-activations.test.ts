import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { wgslConst, wgslFn } from "../../src/runtime/shaders/common.ts";
import { GEGLU, GEGLU_ERF, GELU, SWIGLU } from "../../src/runtime/shaders/steps.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WGSL_PATH = path.join(ROOT, "src/runtime/shaders/wgsl/activations.wgsl");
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

describe("wgsl/activations.wgsl", () => {
  it("matches the bundled WGSL_MODULES.activations source", () => {
    expect(WGSL_MODULES.activations.trim()).toBe(minifyWgsl(SOURCE));
  });

  it("declares module metadata, balanced delimiters, and pure helper functions without bindings", () => {
    expect(SOURCE).toContain("// @module activations");
    expect(SOURCE).toContain("// @wesl 0.1");
    expect(SOURCE).toContain("// @exports silu, gelu_tanh, gelu_erf, softcap");
    assertBalancedDelimiters(SOURCE);

    const code = stripLineComments(SOURCE);
    expect(code).not.toContain("@compute");
    expect(code).not.toContain("@group");
    expect(code).not.toContain("@binding");
    expect(code).not.toContain("workgroupBarrier");
    // No GLSL/C types or unsupported f64
    expect(code).not.toMatch(/\b(float|double|f64|#define)\b/);
  });

  it("exports all documented WGSL functions and typed f32 constants extractable via wgslFn/wgslConst", () => {
    for (const fnName of ["silu", "gelu_tanh", "gelu_erf", "softcap"]) {
      const extracted = wgslFn(WGSL_MODULES.activations, fnName);
      expect(extracted).toContain(`fn ${fnName}(`);
      assertBalancedDelimiters(extracted);
    }

    const constNames = ["p_erf", "a1_erf", "a2_erf", "a3_erf", "a4_erf", "a5_erf", "SQRT_2_INV"];
    const extractedConsts = wgslConst(WGSL_MODULES.activations, ...constNames);
    for (const name of constNames) {
      expect(extractedConsts).toMatch(new RegExp(`const\\s+${name}:\\s*f32\\s*=`));
    }
  });

  it("satisfies naga/Dawn compatibility and numerical stability invariants", () => {
    const code = stripLineComments(SOURCE);

    // tanh overflow guard in both gelu_tanh and softcap
    const tanhClamps = code.match(/tanh\(clamp\(.+?,\s*-9\.010913,\s*9\.010913\)\)/g) ?? [];
    expect(tanhClamps).toHaveLength(2);

    // softcap IEEE-754 NaN/Inf guard with explicit unsigned literal suffix (required by naga)
    expect(code).toContain("(bitcast<u32>(logit) & 0x7f800000u) == 0x7f800000u");

    // gelu_erf uses non-negative x = abs(...) so denominator (1 + p_erf * x) >= 1 and exp(-x*x) <= 1
    expect(code).toContain("let x = abs(a_div_sqr2);");
    expect(code).toContain("let t = 1.0 / (1.0 + p_erf * x);");
    expect(code).toContain("exp(-x * x)");
  });

  it("composes into valid compute shaders with bounds checks in steps.ts", () => {
    const composed: Array<[string, string, string]> = [
      ["SWIGLU", SWIGLU, "fn silu("],
      ["GELU", GELU, "fn gelu_tanh("],
      ["GEGLU", GEGLU, "fn gelu_tanh("],
      ["GEGLU_ERF", GEGLU_ERF, "fn gelu_erf("],
    ];
    for (const [_name, shader, helperSig] of composed) {
      const code = stripLineComments(shader);
      assertBalancedDelimiters(shader);
      expect(code).toContain(helperSig);
      expect(code).toContain("@compute @workgroup_size(64)");
      expect(code).toContain("if (id.y >= step.tokens || i >= size.n) { return; }");
      expect(code).not.toContain("workgroupBarrier");
    }
  });

  it("matches numerical stability properties for extreme and special inputs", () => {
    const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));
    const silu = (v: number) => Math.fround(v / (1.0 + Math.exp(-v)));
    const geluTanh = (v: number) =>
      Math.fround(0.5 * v * (1.0 + Math.tanh(clamp(0.7978845608028654 * (v + 0.044715 * v * v * v), -9.010913, 9.010913))));
    const geluErf = (a: number) => {
      const aDivSqr2 = a * 0.7071067811865476;
      const signX = Math.sign(aDivSqr2);
      const x = Math.abs(aDivSqr2);
      const t = 1.0 / (1.0 + 0.3275911 * x);
      const y =
        1.0 -
        (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
          t *
          Math.exp(-x * x));
      return Math.fround(0.5 * a * (1.0 + signX * y));
    };
    const softcap = (logit: number, cap: number) => {
      if (!Number.isFinite(logit)) return logit;
      return Math.fround(cap * Math.tanh(clamp(logit / cap, -9.010913, 9.010913)));
    };

    for (const v of [-100, -10, -1, 0, 1, 10, 100]) {
      expect(Number.isFinite(silu(v))).toBe(true);
      expect(Number.isFinite(geluTanh(v))).toBe(true);
      expect(Number.isFinite(geluErf(v))).toBe(true);
      expect(Math.abs(softcap(v, 30))).toBeLessThanOrEqual(30);
    }

    expect(silu(0)).toBe(0);
    expect(geluTanh(0)).toBe(0);
    expect(geluErf(0)).toBe(0);
    expect(Math.abs(geluErf(1) - geluTanh(1))).toBeLessThan(1e-3);
    expect(Number.isNaN(softcap(Number.NaN, 30))).toBe(true);
    expect(softcap(Number.POSITIVE_INFINITY, 30)).toBe(Number.POSITIVE_INFINITY);
    expect(softcap(Number.NEGATIVE_INFINITY, 30)).toBe(Number.NEGATIVE_INFINITY);
  });
});
