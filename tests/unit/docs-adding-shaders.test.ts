// tests/unit/docs-adding-shaders.test.ts (T1900):
// Doc-contract tests verifying docs/notes/adding/shaders.md documents naga validation,
// GPUPipelineLayout sharing, and storage-pointer prohibition rules.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const DOC_PATH = "docs/notes/adding/shaders.md";
const DOC_TEXT = readFileSync(DOC_PATH, "utf-8");

describe("docs/notes/adding/shaders.md (T1900 shader authoring rules)", () => {
  it("documents naga and Dawn WGSL validation commands", () => {
    expect(DOC_TEXT).toContain("scripts/validate_wgsl.py");
    expect(DOC_TEXT).toContain("--strict-naga");
    expect(DOC_TEXT).toContain("naga");
    expect(DOC_TEXT).toContain("getCompilationInfo()");
  });

  it("documents GPUPipelineLayout sharing to avoid redundant bind-group-layout churn", () => {
    expect(DOC_TEXT).toContain("GPUPipelineLayout");
    expect(DOC_TEXT).toContain("createPipelineLayout");
    expect(DOC_TEXT).toContain("GPUBindGroupLayout");
    expect(DOC_TEXT).toContain('layout: "auto"');
  });

  it("documents the storage-pointer (ptr<storage, ...>) prohibition and index-passing alternative", () => {
    expect(DOC_TEXT).toContain("ptr<storage, ...>");
    expect(DOC_TEXT).toMatch(/禁止/);
    expect(DOC_TEXT).toContain("u32");
    expect(DOC_TEXT).toContain("var<storage, read>");
  });
});
