// tests/unit/wgsl-rmsnorm.test.ts (T1868): Static WGSL contract, uniformity, bounds-guard, and numerical stability tests for rmsnorm.wgsl
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = resolve(process.cwd(), "src/runtime/shaders/wgsl/rmsnorm.wgsl");
const SOURCE = readFileSync(WGSL_PATH, "utf8");

function stripLineComments(src: string): string {
  return src.replace(/\/\/[^\n]*/g, "");
}

function checkBalancedDelimiters(src: string): { ok: boolean; reason?: string } {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  const stripped = stripLineComments(src);
  for (let i = 0; i < stripped.length; i++) {
    const ch = stripped[i];
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch === ")" || ch === "}" || ch === "]") {
      const top = stack.pop();
      if (top !== pairs[ch]) {
        return { ok: false, reason: `Mismatched delimiter '${ch}' at offset ${i} (expected match for '${top ?? "none"}')` };
      }
    }
  }
  if (stack.length > 0) {
    return { ok: false, reason: `Unclosed delimiters remaining: ${stack.join("")}` };
  }
  return { ok: true };
}

describe("rmsnorm.wgsl module integrity, exports, and syntax", () => {
  it("declares @module rmsnorm, @wesl 0.1, expected @exports, stays synced with wgsl-bundle.ts, and has balanced delimiters", () => {
    expect(SOURCE.startsWith("// @module rmsnorm")).toBe(true);
    expect(SOURCE).toContain("// @wesl 0.1");
    expect(SOURCE).toContain("// @exports partial, wg_reduce_sum_64, rms_inv_scale");
    expect(WGSL_MODULES.rmsnorm.trim()).toBe(minifyWgsl(SOURCE));
    expect(checkBalancedDelimiters(SOURCE)).toEqual({ ok: true });
    // Baseline WebGPU compatibility: no optional extensions (f16, subgroups)
    expect(SOURCE).not.toMatch(/^\s*enable\s+/m);
  });

  it("is a pure library module without @compute entry points or @group/@binding collisions", () => {
    expect(SOURCE).not.toContain("@compute");
    expect(SOURCE).not.toContain("@workgroup_size");
    expect(SOURCE).not.toMatch(/@group\(\d+\)/);
    expect(SOURCE).not.toMatch(/@binding\(\d+\)/);
  });
});

describe("rmsnorm.wgsl workgroup memory, barrier uniformity, and bounds guards", () => {
  it("declares workgroup shared buffer partial: array<f32, 64> within WebGPU baseline limits", () => {
    const smemMatches = [...SOURCE.matchAll(/var<workgroup>\s+([a-z_0-9]+)\s*:\s*array<(f32|u32),\s*(\d+)>\s*;/g)];
    expect(smemMatches.length).toBe(1);
    const first = smemMatches[0];
    expect(first?.[1]).toBe("partial");
    expect(first?.[2]).toBe("f32");
    const len = Number(first?.[3] ?? "0");
    expect(len).toBe(64);
    expect(len * 4).toBeLessThanOrEqual(16_384);
  });

  it("places workgroupBarrier() in uniform control flow outside the tid-guarded branch in wg_reduce_sum_64", () => {
    expect(SOURCE).toContain("fn wg_reduce_sum_64(t: u32) -> f32");
    expect(SOURCE).toContain("for (var half = 32u; half > 0u; half >>= 1u)");
    expect(SOURCE).toContain("if (t < half)");
    expect(SOURCE).toContain("partial[t] += partial[t + half];");
    expect(SOURCE).toContain("return partial[0];");

    const barriers = [...SOURCE.matchAll(/workgroupBarrier\(\)/g)];
    expect(barriers.length).toBe(1);

    const fnStart = SOURCE.indexOf("fn wg_reduce_sum_64(");
    const barrierIdx = SOURCE.indexOf("workgroupBarrier()");
    const ifIdx = SOURCE.indexOf("if (t < half)");
    expect(fnStart).toBeGreaterThan(0);
    expect(ifIdx).toBeGreaterThan(fnStart);
    expect(barrierIdx).toBeGreaterThan(ifIdx);

    // Brace depth at workgroupBarrier() inside wg_reduce_sum_64 must be 2:
    // depth 1 = function body, depth 2 = uniform for-loop body (strictly outside `if (t < half)` which would be depth 3)
    const beforeBarrier = stripLineComments(SOURCE.slice(fnStart, barrierIdx));
    let depth = 0;
    for (const ch of beforeBarrier) {
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
    }
    expect(depth).toBe(2);
  });

  it("reduces all 64 lanes in-bounds without OOB shared-memory reads or writes", () => {
    const partial = new Float32Array(64);
    let expectedSum = 0;
    for (let i = 0; i < 64; i++) {
      partial[i] = i + 1;
      expectedSum += i + 1;
    }

    for (let half = 32; half > 0; half >>= 1) {
      for (let t = 0; t < 64; t++) {
        if (t < half) {
          expect(t + half).toBeLessThan(64);
          partial[t] = (partial[t] ?? 0) + (partial[t + half] ?? 0);
        }
      }
    }
    expect(partial[0]).toBe(expectedSum);
  });
});

describe("rmsnorm.wgsl epsilon guard and numerical stability", () => {
  it("defines rms_inv_scale with explicit f32(size) cast and additive eps guard before sqrt", () => {
    expect(SOURCE).toContain("fn rms_inv_scale(sum_squares: f32, size: u32, eps: f32) -> f32");
    expect(SOURCE).toContain("return 1.0 / sqrt(sum_squares / f32(size) + eps);");
  });

  it("stays finite when sum_squares is zero with positive eps and matches exact RMS inverse scale", () => {
    const rmsInvScale = (sumSquares: number, size: number, eps: number): number =>
      1.0 / Math.sqrt(sumSquares / size + eps);

    const zeroInputScale = rmsInvScale(0.0, 64, 1e-6);
    expect(Number.isFinite(zeroInputScale)).toBe(true);
    expect(zeroInputScale).toBeCloseTo(1000.0, 6);

    const unitScale = rmsInvScale(64.0, 64, 1e-6);
    expect(Number.isFinite(unitScale)).toBe(true);
    expect(unitScale).toBeCloseTo(1.0 / Math.sqrt(1.0 + 1e-6), 7);
  });
});
