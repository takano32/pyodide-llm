// tests/unit/wgsl-vit-attn.test.ts (T1873):
// naga/Dawn WGSL compatibility, bounds guard, uniform layout, and online-softmax numerical contract tests for vit_attn.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/vit_attn.wgsl");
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

describe("wgsl/vit_attn.wgsl contracts (T1873)", () => {
  it("matches wgsl-bundle.ts verbatim and has balanced delimiters", () => {
    expect(wgsl.startsWith("// @module vit_attn")).toBe(true);
    expect(minifyWgsl(wgsl)).toBe(WGSL_MODULES.vit_attn.trim());
    expect(checkBalancedDelimiters(stripLineComments(wgsl))).toBe(true);
  });

  it("declares a 16-byte aligned VitAttnParams uniform struct and sequential group(0) bindings", () => {
    const structMatch = /struct\s+VitAttnParams\s*\{([\s\S]*?)\}/.exec(wgsl);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch?.[1] ?? "")
      .split(",")
      .map((f) => f.trim())
      .filter((f) => f.length > 0);
    expect(fields).toEqual(["num_patches: u32", "n_heads: u32", "head_dim: u32", "pad0: u32"]);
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
      { group: 0, binding: 0, space: "storage, read", name: "va_q" },
      { group: 0, binding: 1, space: "storage, read", name: "va_k" },
      { group: 0, binding: 2, space: "storage, read", name: "va_v" },
      { group: 0, binding: 3, space: "storage, read_write", name: "va_out" },
      { group: 0, binding: 4, space: "uniform", name: "va_p" },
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
    expect(code).not.toMatch(/\benable\s+(f16|subgroups)\b/);
    expect(code).not.toContain("workgroupBarrier");
    expect(code).not.toContain("storageBarrier");
    expect(code).not.toMatch(/\b(gl_GlobalInvocationID|shared\s+|float\s+)\b/);
  });

  it("enforces thread, zero-head-dim, and storage arrayLength bounds guards plus safe softmax normalization", () => {
    const code = stripLineComments(wgsl);
    expect(code).toContain(
      "if (d >= va_p.head_dim || q_idx >= va_p.num_patches || h >= va_p.n_heads || va_p.head_dim == 0u) { return; }",
    );
    for (const buf of ["va_q", "va_k", "va_v", "va_out"] as const) {
      expect(code).toContain(`total_elems > arrayLength(&${buf})`);
    }
    expect(code).toContain("inverseSqrt(f32(va_p.head_dim))");

    const maxInit = /var\s+m_max\s*=\s*(-?[0-9.]+e[+-]?\d+)\s*;/.exec(code);
    expect(maxInit).not.toBeNull();
    const initVal = Number(maxInit?.[1]);
    expect(Number.isFinite(Math.fround(initVal))).toBe(true);
    expect(initVal).toBeLessThan(-1.0e37);

    expect(code).toContain("select(0.0, acc / l_sum, l_sum > 0.0)");
  });

  it("online-softmax f32 recurrence matches FP64 reference across extreme logits and single-patch inputs", () => {
    const runWgslOnlineF32 = (scores: number[], values: number[]): number => {
      let mMax = Math.fround(-3.402823466e38);
      let lSum = Math.fround(0.0);
      let acc = Math.fround(0.0);
      for (let j = 0; j < scores.length; j++) {
        const score = Math.fround(scores[j]);
        const nextMax = Math.fround(Math.max(mMax, score));
        const corr = Math.fround(Math.exp(Math.fround(mMax - nextMax)));
        const w = Math.fround(Math.exp(Math.fround(score - nextMax)));
        acc = Math.fround(Math.fround(acc * corr) + Math.fround(w * Math.fround(values[j])));
        lSum = Math.fround(Math.fround(lSum * corr) + w);
        mMax = nextMax;
      }
      return lSum > 0 ? Math.fround(acc / lSum) : 0;
    };

    const runRefFp64 = (scores: number[], values: number[]): number => {
      const m = Math.max(...scores);
      const weights = scores.map((s) => Math.exp(s - m));
      const sum = weights.reduce((a, b) => a + b, 0);
      return weights.reduce((a, w, i) => a + w * values[i], 0) / sum;
    };

    // Single patch at positive and negative extreme scores
    expect(runWgslOnlineF32([95], [-2.5])).toBeCloseTo(-2.5, 6);
    expect(runWgslOnlineF32([-95], [4.75])).toBeCloseTo(4.75, 6);

    // Multi-patch bidirectional sequence with large logits
    const scores = [-50, 110, 108.5, 111.25, -20, 109.75];
    const values = [2.0, -1.5, 3.25, 0.5, 7.0, -0.75];
    const got = runWgslOnlineF32(scores, values);
    const ref = runRefFp64(scores, values);
    expect(Number.isFinite(got)).toBe(true);
    expect(Math.abs(got - ref)).toBeLessThan(1e-5);
  });
});
