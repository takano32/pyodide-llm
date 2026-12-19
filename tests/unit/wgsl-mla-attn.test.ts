// tests/unit/wgsl-mla-attn.test.ts (T1863):
// naga/Dawn WGSL compatibility, bounds guard, uniform layout, and online-softmax numerical contract tests for mla_attn.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/mla_attn.wgsl");
const wgsl = fs.readFileSync(WGSL_PATH, "utf8");

function stripLineComments(source: string): string {
  return source
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

function checkBalancedDelimiters(source: string): boolean {
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of source) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch in pairs) {
      if (stack.pop() !== pairs[ch]) return false;
    }
  }
  return stack.length === 0;
}

describe("wgsl/mla_attn.wgsl contracts (T1863)", () => {
  it("matches wgsl-bundle.ts verbatim and has balanced delimiters", () => {
    expect(wgsl.startsWith("// @module mla_attn")).toBe(true);
    expect(minifyWgsl(wgsl)).toBe(WGSL_MODULES.mla_attn.trim());
    expect(checkBalancedDelimiters(stripLineComments(wgsl))).toBe(true);
  });

  it("declares a 32-byte (16-byte aligned) MlaAttnParams uniform struct and sequential group(0) bindings", () => {
    const structMatch = /struct\s+MlaAttnParams\s*\{([\s\S]*?)\}/.exec(wgsl);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch?.[1] ?? "")
      .split(",")
      .map((f) => f.trim())
      .filter((f) => f.length > 0);
    expect(fields).toEqual([
      "n_heads: u32",
      "kv_lora_rank: u32",
      "qk_rope_head_dim: u32",
      "qk_head_dim: u32",
      "pos: u32",
      "slot_dim: u32",
      "pad0: u32",
      "pad1: u32",
    ]);
    // 8 * 4 = 32 bytes (multiple of 16 bytes for WebGPU uniform buffer alignment)
    expect((fields.length * 4) % 16).toBe(0);

    const bindingLines = Array.from(wgsl.matchAll(/@group\((\d+)\)\s+@binding\((\d+)\)\s+var<([^>]+)>\s+(\w+)/g)).map(
      (m) => ({
        group: Number(m[1]),
        binding: Number(m[2]),
        space: m[3],
        name: m[4],
      }),
    );
    expect(bindingLines).toEqual([
      { group: 0, binding: 0, space: "storage, read", name: "mla_q_abs" },
      { group: 0, binding: 1, space: "storage, read", name: "mla_q_rope" },
      { group: 0, binding: 2, space: "storage, read", name: "mla_kv_cache" },
      { group: 0, binding: 3, space: "storage, read_write", name: "mla_latent_out" },
      { group: 0, binding: 4, space: "uniform", name: "mla_p" },
    ]);
  });

  it("satisfies naga/Dawn portable compute entry point, workgroup size, and uniform-control-flow invariants", () => {
    const code = stripLineComments(wgsl);
    const wgMatch = /@compute\s+@workgroup_size\((\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\)/.exec(code);
    expect(wgMatch).not.toBeNull();
    const x = Number(wgMatch?.[1] ?? 0);
    const y = Number(wgMatch?.[2] ?? 1);
    const z = Number(wgMatch?.[3] ?? 1);
    expect(x).toBe(64);
    expect(x * y * z).toBeLessThanOrEqual(256);

    expect(code).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
    // Baseline shader must not require optional WebGPU extensions
    expect(code).not.toMatch(/\benable\s+(f16|subgroups)\b/);
    // Early return is safe because no workgroup/storage barrier is executed
    expect(code).not.toContain("workgroupBarrier");
    expect(code).not.toContain("storageBarrier");
    // No GLSL/HLSL leftovers
    expect(code).not.toMatch(/\b(gl_GlobalInvocationID|shared\s+|float\s+)\b/);
  });

  it("enforces thread bounds guards and numerically stable online-softmax guards", () => {
    const code = stripLineComments(wgsl);
    expect(code).toContain("if (h >= mla_p.n_heads || c >= mla_p.kv_lora_rank) { return; }");
    expect(code).toContain("inverseSqrt(f32(mla_p.qk_head_dim))");

    // Initial max_score literal must fit within finite f32 (-FLT_MAX = -3.402823466e38)
    const maxInit = /var\s+max_score\s*=\s*(-?[0-9.]+e[+-]?\d+)\s*;/.exec(code);
    expect(maxInit).not.toBeNull();
    const initVal = Number(maxInit?.[1]);
    expect(Number.isFinite(Math.fround(initVal))).toBe(true);
    expect(initVal).toBeLessThan(-1.0e37);

    // Rescale guard prevents exp(-3.4e38 - score) underflow/NaN on step t=0
    expect(code).toContain("select(0.0, exp(max_score - score), max_score > -1.0e37)");
    // Division-by-zero guard on final normalization
    expect(code).toContain("select(0.0, 1.0 / sum_exp, sum_exp > 0.0)");
  });

  it("online-softmax recurrence matches FP64 reference at pos=0 and under large logit magnitudes", () => {
    const runWgslRecurrenceF32 = (scores: number[], values: number[]): number => {
      let maxScore = Math.fround(-3.4028234e38);
      let sumExp = Math.fround(0.0);
      let acc = Math.fround(0.0);
      for (let t = 0; t < scores.length; t++) {
        const score = Math.fround(scores[t]);
        const cVal = Math.fround(values[t]);
        if (score > maxScore) {
          const rescale = maxScore > Math.fround(-1.0e37) ? Math.fround(Math.exp(Math.fround(maxScore - score))) : 0;
          sumExp = Math.fround(Math.fround(sumExp * rescale) + 1.0);
          acc = Math.fround(Math.fround(acc * rescale) + cVal);
          maxScore = score;
        } else {
          const w = Math.fround(Math.exp(Math.fround(score - maxScore)));
          sumExp = Math.fround(sumExp + w);
          acc = Math.fround(acc + Math.fround(w * cVal));
        }
      }
      const invSum = sumExp > 0 ? Math.fround(1.0 / sumExp) : 0;
      return Math.fround(acc * invSum);
    };

    const runRefFp64 = (scores: number[], values: number[]): number => {
      const m = Math.max(...scores);
      const weights = scores.map((s) => Math.exp(s - m));
      const sum = weights.reduce((a, b) => a + b, 0);
      return weights.reduce((a, w, i) => a + w * values[i], 0) / sum;
    };

    // Single position (pos = 0): exact pass-through of value even at extreme negative score
    expect(runWgslRecurrenceF32([-80], [3.25])).toBeCloseTo(3.25, 6);

    // Multi-position with large positive and negative logits (would overflow naive exp(score))
    const scores = [-60, 120, 118.5, -10, 121.25, 119.0];
    const values = [1.5, -2.25, 4.0, 9.0, 0.75, -1.0];
    const got = runWgslRecurrenceF32(scores, values);
    const ref = runRefFp64(scores, values);
    expect(Number.isFinite(got)).toBe(true);
    expect(Math.abs(got - ref)).toBeLessThan(1e-5);
  });
});
