// tests/unit/wgsl-vit-patch-embed.test.ts (T1874): Static WGSL contract, bounds-guard, and naga/Dawn compatibility tests for vit_patch_embed.wgsl.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { VIT_PATCH_EMBED, vitPatchEmbedLikeCpu, vitPatchParams } from "../../src/runtime/shaders/vit.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WGSL_PATH = path.join(ROOT, "src/runtime/shaders/wgsl/vit_patch_embed.wgsl");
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

describe("wgsl/vit_patch_embed.wgsl", () => {
  it("matches bundled WGSL_MODULES.vit_patch_embed and VIT_PATCH_EMBED export", () => {
    expect(WGSL_MODULES.vit_patch_embed.trim()).toBe(minifyWgsl(SOURCE));
    expect(VIT_PATCH_EMBED).toBe(WGSL_MODULES.vit_patch_embed);
    expect(SOURCE).toContain("// @module vit_patch_embed");
    assertBalancedDelimiters(SOURCE);
  });

  it("declares 16-byte uniform struct matching vitPatchParams and contiguous bindings 0..5", () => {
    const code = stripLineComments(SOURCE);
    const structMatch = code.match(/struct\s+VitPatchParams\s*\{([^}]+)\}/);
    expect(structMatch).not.toBeNull();
    const fields = (structMatch?.[1] ?? "")
      .split(",")
      .map((f) => f.trim())
      .filter(Boolean);
    expect(fields).toEqual([
      "num_patches: u32",
      "patch_dim: u32",
      "embed_dim: u32",
      "has_pos_embed: u32",
    ]);

    const packed = vitPatchParams(16, 48, 32, true);
    expect(packed.byteLength).toBe(16);
    expect([...packed]).toEqual([16, 48, 32, 1]);

    expect(code).toContain("@group(0) @binding(0) var<storage, read> vp_patches: array<f32>;");
    expect(code).toContain("@group(0) @binding(1) var<storage, read> vp_weight: array<f32>;");
    expect(code).toContain("@group(0) @binding(2) var<storage, read> vp_bias: array<f32>;");
    expect(code).toContain("@group(0) @binding(3) var<storage, read> vp_pos_embed: array<f32>;");
    expect(code).toContain("@group(0) @binding(4) var<storage, read_write> vp_out: array<f32>;");
    expect(code).toContain("@group(0) @binding(5) var<uniform> vp_p: VitPatchParams;");
  });

  it("enforces dispatch and arrayLength storage bounds guards with naga/Dawn-safe control flow", () => {
    const code = stripLineComments(SOURCE);
    expect(code).toContain("@compute @workgroup_size(64)");
    expect(code).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");

    // Dispatch dimension guard
    expect(code).toContain("if (d >= vp_p.embed_dim || n >= vp_p.num_patches) { return; }");
    // Storage buffer length guards for out, bias, patches, weight, and pos_embed
    expect(code).toContain("if (out_idx >= arrayLength(&vp_out) || d >= arrayLength(&vp_bias)) { return; }");
    expect(code).toContain(
      "if (p_base + vp_p.patch_dim > arrayLength(&vp_patches) || w_base + vp_p.patch_dim > arrayLength(&vp_weight))",
    );
    expect(code).toContain("vp_out[out_idx] = 0.0;");
    expect(code).toContain("if (vp_p.has_pos_embed != 0u && out_idx < arrayLength(&vp_pos_embed))");

    // Early returns are safe for naga/Dawn because no workgroupBarrier or workgroup memory is used
    expect(code).not.toContain("workgroupBarrier");
    expect(code).not.toContain("var<workgroup>");
    expect(code).not.toMatch(/\b(float|double|f64|#define)\b/);
  });

  it("matches vitPatchEmbedLikeCpu numerical reference with and without positional embeddings", () => {
    const patches = new Float32Array([1, 2, 3, 4]); // 2 patches x patch_dim 2
    const weight = new Float32Array([0.5, -1, 2, 0.25, -0.5, 1.5]); // embed_dim 3 x patch_dim 2
    const bias = new Float32Array([0.1, -0.2, 0.3]);
    const pos = new Float32Array([1, 2, 3, 4, 5, 6]);

    const withoutPos = vitPatchEmbedLikeCpu(patches, weight, bias, null, 2, 2, 3);
    expect(withoutPos.length).toBe(6);
    expect(withoutPos[0]).toBeCloseTo(1 * 0.5 + 2 * -1 + 0.1, 5);
    expect(withoutPos[5]).toBeCloseTo(3 * -0.5 + 4 * 1.5 + 0.3, 5);

    const withPos = vitPatchEmbedLikeCpu(patches, weight, bias, pos, 2, 2, 3);
    for (let i = 0; i < 6; i++) {
      expect(withPos[i]).toBeCloseTo((withoutPos[i] ?? 0) + (pos[i] ?? 0), 5);
    }
  });
});
