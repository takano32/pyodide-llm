import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  loadExtensionChunk,
  loadMoeShaders,
  loadMxfp4Shaders,
  loadSparseShaders,
  loadStatefulShaders,
  loadVisionShaders,
  selectRequiredShaderFamilies,
} from "../../src/runtime/gpu/lazy-extensions.ts";

describe("T1025: model-family lazy GPU shader splitting", () => {
  it("selects only core shaders for standard dense Llama/Qwen models", () => {
    expect(selectRequiredShaderFamilies({})).toEqual(["core"]);
    expect(selectRequiredShaderFamilies({ hasVision: true })).toEqual(["core", "vision"]);
    expect(selectRequiredShaderFamilies({ hasMoe: true, hasMla: true })).toEqual(["core", "moe", "sparse"]);
    expect(selectRequiredShaderFamilies({ hasStateful: true, hasMxfp4: true })).toEqual(["core", "stateful", "mxfp4"]);
  });

  it("loads family-specific WGSL shader modules lazily and falls back to CPU on failure", async () => {
    const [vit, moe, sparse, stateful, mxfp4] = await Promise.all([
      loadVisionShaders(),
      loadMoeShaders(),
      loadSparseShaders(),
      loadStatefulShaders(),
      loadMxfp4Shaders(),
    ]);
    expect(vit.ok).toBe(true);
    expect(moe.ok).toBe(true);
    expect(sparse.ok).toBe(true);
    expect(stateful.ok).toBe(true);
    expect(mxfp4.ok).toBe(true);

    const failed = await loadExtensionChunk("moe", async () => {
      throw new Error("network offline");
    });
    expect(failed.ok).toBe(false);
    if (!failed.ok) {
      expect(failed.fallback).toBe("cpu");
      expect(failed.userMessage).toContain("CPU fallback");
    }
  });

  it("keeps gpu and shaders chunks out of initial dist/index.html modulepreload", () => {
    const html = readFileSync("dist/index.html", "utf8");
    const preloads = [...html.matchAll(/<link\s+rel="modulepreload"[^>]*href="([^"]+)"/g)].map((m) => m[1]);
    for (const href of preloads) {
      expect(href).not.toMatch(/\/(?:gpu|shaders|wgsl-bundle|vision)\./);
    }
  });
});
