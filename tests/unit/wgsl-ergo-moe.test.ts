// tests/unit/wgsl-ergo-moe.test.ts (T1858): Static WGSL contract, bounds-guard, and naga/Dawn compatibility tests for ergo_moe.wgsl
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = resolve(process.cwd(), "src/runtime/shaders/wgsl/ergo_moe.wgsl");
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

describe("ergo_moe.wgsl module integrity and syntax", () => {
  it("declares @module ergo_moe, stays synced with wgsl-bundle.ts, and has balanced delimiters", () => {
    expect(SOURCE.startsWith("// @module ergo_moe")).toBe(true);
    expect(WGSL_MODULES.ergo_moe.trim()).toBe(minifyWgsl(SOURCE));
    expect(checkBalancedDelimiters(SOURCE)).toEqual({ ok: true });
    // Should not require optional WebGPU extensions (f16, subgroups)
    expect(SOURCE).not.toMatch(/^\s*enable\s+/m);
  });
});

describe("ergo_moe.wgsl bindings, uniform layout, and WebGPU limits", () => {
  it("defines 16-byte aligned ErgoMoeRouterParams uniform struct (12 x 4B = 48B)", () => {
    const structMatch = SOURCE.match(/struct\s+ErgoMoeRouterParams\s*\{([\s\S]*?)\}/);
    expect(structMatch).not.toBeNull();
    const body = structMatch ? (structMatch[1] ?? "") : "";
    const fields = body
      .split(",")
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
    expect(fields.length).toBe(12);
    expect((fields.length * 4) % 16).toBe(0);
    for (const field of fields) {
      expect(field).toMatch(/^[a-z_0-9]+\s*:\s*(u32|f32)$/);
    }
  });

  it("declares 6 unique @group(0) bindings within WebGPU storage buffer limits", () => {
    const bindingRegex = /@group\((\d+)\)\s+@binding\((\d+)\)\s+var<(storage,\s*read|storage,\s*read_write|uniform)>\s+([a-z_0-9]+)\s*:/g;
    const found: Array<{ group: number; binding: number; space: string; name: string }> = [];
    for (const match of SOURCE.matchAll(bindingRegex)) {
      found.push({
        group: Number(match[1]),
        binding: Number(match[2]),
        space: match[3] ?? "",
        name: match[4] ?? "",
      });
    }

    expect(found).toEqual([
      { group: 0, binding: 0, space: "storage, read", name: "em_x" },
      { group: 0, binding: 1, space: "storage, read", name: "em_router" },
      { group: 0, binding: 2, space: "storage, read", name: "em_bias" },
      { group: 0, binding: 3, space: "storage, read_write", name: "em_topk_idx" },
      { group: 0, binding: 4, space: "storage, read_write", name: "em_topk_weight" },
      { group: 0, binding: 5, space: "uniform", name: "em_p" },
    ]);

    const storageCount = found.filter((b) => b.space.startsWith("storage")).length;
    expect(storageCount).toBeLessThanOrEqual(8);
  });

  it("keeps workgroup shared memory and workgroup_size within WebGPU baseline limits", () => {
    const wgSizeMatch = SOURCE.match(/@compute\s+@workgroup_size\((\d+)\)/);
    expect(wgSizeMatch).not.toBeNull();
    const wgSize = Number(wgSizeMatch ? (wgSizeMatch[1] ?? "0") : "0");
    expect(wgSize).toBe(64);
    expect(wgSize).toBeGreaterThanOrEqual(1);
    expect(wgSize).toBeLessThanOrEqual(256);

    const smemMatches = [...SOURCE.matchAll(/var<workgroup>\s+([a-z_0-9]+)\s*:\s*array<(f32|u32),\s*(\d+)>\s*;/g)];
    expect(smemMatches.length).toBe(3);
    let totalBytes = 0;
    for (const m of smemMatches) {
      const count = Number(m[3] ?? "0");
      expect(count).toBe(256);
      totalBytes += count * 4;
    }
    expect(totalBytes).toBe(3072);
    expect(totalBytes).toBeLessThanOrEqual(16_384);
  });
});

describe("ergo_moe.wgsl naga/Dawn uniformity, bounds guards, and numerical stability", () => {
  it("keeps workgroupBarrier() in uniform control flow for Dawn/Tint and naga", () => {
    expect(SOURCE).toContain("fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u)");
    // Early return uses only workgroup-uniform values (wg.x and uniform em_p.*)
    expect(SOURCE).toContain("let token = wg.x;");
    expect(SOURCE).toContain("let n_exp = min(em_p.experts, 256u);");
    expect(SOURCE).toContain("if (token >= em_p.tokens || n_exp == 0u) { return; }");

    // Exactly one workgroupBarrier(), placed at top-level function body (depth 1) before the tid == 0u branch
    const barriers = [...SOURCE.matchAll(/workgroupBarrier\(\)/g)];
    expect(barriers.length).toBe(1);
    const barrierIdx = SOURCE.indexOf("workgroupBarrier()");
    const tidBranchIdx = SOURCE.indexOf("if (tid == 0u)");
    expect(barrierIdx).toBeGreaterThan(0);
    expect(tidBranchIdx).toBeGreaterThan(barrierIdx);

    // Brace depth at workgroupBarrier() inside main() must be 1 (not inside any loop or tid-dependent branch)
    const mainStart = SOURCE.indexOf("fn main(");
    const beforeBarrier = stripLineComments(SOURCE.slice(mainStart, barrierIdx));
    let depth = 0;
    for (const ch of beforeBarrier) {
      if (ch === "{") depth++;
      else if (ch === "}") depth--;
    }
    expect(depth).toBe(1);
  });

  it("enforces expert routing bounds guards, selection-only bias, and deterministic tie-breaking", () => {
    // Clamps expert count to shared memory capacity and top_k to n_exp
    expect(SOURCE).toContain("let n_exp = min(em_p.experts, 256u);");
    expect(SOURCE).toContain("let safe_topk = min(em_p.top_k, n_exp);");
    // Selection-only bias with layer offset: em_probs_smem stores raw sigmoid prob; em_sel_smem adds optional bias
    expect(SOURCE).toContain("let bias_base = r_base / em_p.dim;");
    expect(SOURCE).toContain("em_probs_smem[e] = prob;");
    expect(SOURCE).toContain("b = em_bias[bias_base + e];");
    expect(SOURCE).toContain("em_sel_smem[e] = prob + b;");
    // Deterministic lowest-index tie-breaking via strict '>' and em_used_smem tracking
    expect(SOURCE).toContain("if (em_used_smem[e] != 0u) { continue; }");
    expect(SOURCE).toContain("if (!found || s > best_s)");
    expect(SOURCE).toContain("em_used_smem[best_e] = 1u;");
  });

  it("guards sigmoid exp() overflow and zero-sum normalization", () => {
    expect(SOURCE).toContain("let clamped = clamp(acc, -60.0, 60.0);");
    expect(SOURCE).toContain("let prob = 1.0 / (1.0 + exp(-clamped));");
    expect(SOURCE).toContain("let norm_scale = select(1.0, 1.0 / w_sum, em_p.norm_topk != 0u && w_sum > 0.0);");
    expect(SOURCE).toContain("let total_scale = norm_scale * em_p.scaling_factor;");
  });
});
