// T1871: Audit & contract unit tests for src/runtime/shaders/wgsl/subgroup.wgsl
// covering naga/Dawn WGSL compatibility, subgroup helper signatures, fallback parity, and reserved-keyword safety.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/subgroup.wgsl");
const WGSL_SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

function assertBalancedDelimiters(source: string): void {
  const clean = stripComments(source);
  const stack: string[] = [];
  const pairs: Record<string, string> = { ")": "(", "}": "{", "]": "[" };
  for (const ch of clean) {
    if (ch === "(" || ch === "{" || ch === "[") {
      stack.push(ch);
    } else if (ch === ")" || ch === "}" || ch === "]") {
      const top = stack.pop();
      expect(top, `mismatched closing delimiter '${ch}'`).toBe(pairs[ch]);
    }
  }
  expect(stack, "unclosed delimiters remaining").toEqual([]);
}

const WGSL_RESERVED_WORDS = new Set([
  "NULL",
  "Self",
  "abstract",
  "active",
  "alignas",
  "alignof",
  "as",
  "asm",
  "asm_fragment",
  "async",
  "attribute",
  "auto",
  "await",
  "become",
  "cast",
  "catch",
  "class",
  "co_await",
  "co_return",
  "co_yield",
  "coherent",
  "column_major",
  "common",
  "compile",
  "compile_fragment",
  "concept",
  "const_cast",
  "consteval",
  "constexpr",
  "constinit",
  "crate",
  "debugger",
  "decltype",
  "delete",
  "demote",
  "demote_to_helper",
  "do",
  "dynamic_cast",
  "enum",
  "explicit",
  "export",
  "extends",
  "extern",
  "external",
  "fallthrough",
  "filter",
  "final",
  "finally",
  "friend",
  "from",
  "fxgroup",
  "get",
  "goto",
  "groupshared",
  "highp",
  "impl",
  "implements",
  "import",
  "inline",
  "instanceof",
  "interface",
  "layout",
  "lowp",
  "macro",
  "macro_rules",
  "match",
  "mediump",
  "meta",
  "mod",
  "module",
  "move",
  "mut",
  "mutable",
  "namespace",
  "new",
  "nil",
  "noexcept",
  "noinline",
  "nointerpolation",
  "non_coherent",
  "noncoherent",
  "noperspective",
  "null",
  "nullptr",
  "of",
  "operator",
  "package",
  "packoffset",
  "partition",
  "pass",
  "patch",
  "pixelfragment",
  "precise",
  "precision",
  "premerge",
  "priv",
  "protected",
  "pub",
  "public",
  "readonly",
  "ref",
  "regardless",
  "register",
  "reinterpret_cast",
  "require",
  "resource",
  "restrict",
  "self",
  "set",
  "shared",
  "sizeof",
  "smooth",
  "snorm",
  "static",
  "static_assert",
  "static_cast",
  "std",
  "subroutine",
  "super",
  "target",
  "template",
  "this",
  "thread_local",
  "throw",
  "trait",
  "try",
  "type",
  "typedef",
  "typeid",
  "typename",
  "typeof",
  "union",
  "unless",
  "unorm",
  "unsafe",
  "unsized",
  "use",
  "using",
  "varying",
  "virtual",
  "volatile",
  "wgsl",
  "where",
  "with",
  "writeonly",
  "yield",
]);

describe("subgroup.wgsl source & bundle parity (T1871)", () => {
  it("matches WGSL_MODULES.subgroup, has balanced delimiters, and no unexpanded templates", () => {
    expect(minifyWgsl(WGSL_SOURCE)).toBe(WGSL_MODULES.subgroup.trim());
    expect(WGSL_SOURCE).toContain("// @module subgroup");
    expect(WGSL_SOURCE).toContain("// @wesl 0.1");
    expect(WGSL_SOURCE).not.toMatch(/\$\{|\{\{/);
    assertBalancedDelimiters(WGSL_SOURCE);
  });

  it("exports exactly the functions declared in @exports metadata", () => {
    const exportsLine = WGSL_SOURCE.match(/\/\/\s*@exports\s+(.+)/);
    expect(exportsLine).not.toBeNull();
    const declaredExports = (exportsLine?.[1] ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    const clean = stripComments(WGSL_SOURCE);
    const fnNames = Array.from(clean.matchAll(/\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g), (m) => m[1]);
    expect(fnNames).toEqual(declaredExports);
    expect(fnNames).toEqual(["shuffle_down", "shuffle_down4", "shuffle", "lanes_max", "lanes_add", "lanes_add4"]);
  });
});

describe("subgroup.wgsl naga/Dawn compatibility & helper contracts (T1871)", () => {
  it("declares `enable subgroups;` before all function definitions and does not require f16", () => {
    const clean = stripComments(WGSL_SOURCE);
    const enableIdx = clean.indexOf("enable subgroups;");
    const firstFnIdx = clean.indexOf("fn ");
    expect(enableIdx).toBeGreaterThanOrEqual(0);
    expect(firstFnIdx).toBeGreaterThan(enableIdx);
    expect(clean).not.toMatch(/\benable\s+f16\b/);
  });

  it("maps each helper to the matching WGSL subgroup built-in with exact f32/vec4<f32>/u32 types", () => {
    const clean = stripComments(WGSL_SOURCE);
    expect(clean).toMatch(
      /fn\s+shuffle_down\(value:\s*f32,\s*delta:\s*u32\)\s*->\s*f32\s*\{\s*return\s+subgroupShuffleDown\(value,\s*delta\);\s*\}/,
    );
    expect(clean).toMatch(
      /fn\s+shuffle_down4\(value:\s*vec4<f32>,\s*delta:\s*u32\)\s*->\s*vec4<f32>\s*\{\s*return\s+subgroupShuffleDown\(value,\s*delta\);\s*\}/,
    );
    expect(clean).toMatch(
      /fn\s+shuffle\(value:\s*f32,\s*source:\s*u32\)\s*->\s*f32\s*\{\s*return\s+subgroupShuffle\(value,\s*source\);\s*\}/,
    );
    expect(clean).toMatch(/fn\s+lanes_max\(value:\s*f32\)\s*->\s*f32\s*\{\s*return\s+subgroupMax\(value\);\s*\}/);
    expect(clean).toMatch(/fn\s+lanes_add\(value:\s*f32\)\s*->\s*f32\s*\{\s*return\s+subgroupAdd\(value\);\s*\}/);
    expect(clean).toMatch(
      /fn\s+lanes_add4\(value:\s*vec4<f32>\)\s*->\s*vec4<f32>\s*\{\s*return\s+subgroupAdd\(value\);\s*\}/,
    );
  });

  it("maintains exact function signature parity with subgroup_fallback.wgsl", () => {
    const fallbackClean = stripComments(WGSL_MODULES.subgroup_fallback);
    const expectedSignatures = [
      "fn shuffle_down(value: f32, delta: u32) -> f32",
      "fn shuffle_down4(value: vec4<f32>, delta: u32) -> vec4<f32>",
      "fn shuffle(value: f32, source: u32) -> f32",
      "fn lanes_max(value: f32) -> f32",
      "fn lanes_add(value: f32) -> f32",
      "fn lanes_add4(value: vec4<f32>) -> vec4<f32>",
    ];
    for (const sig of expectedSignatures) {
      expect(WGSL_SOURCE).toContain(sig);
      expect(fallbackClean).toContain(sig);
    }
  });

  it("contains no WGSL reserved-keyword conflicts, no entry points/bindings, and no non-WGSL types", () => {
    const clean = stripComments(WGSL_SOURCE);

    // Verify all declared function and parameter identifiers avoid WGSL reserved words.
    for (const match of clean.matchAll(/\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)/g)) {
      const fnName = match[1];
      expect(WGSL_RESERVED_WORDS.has(fnName), `function name '${fnName}' is reserved`).toBe(false);
      const params = match[2]
        .split(",")
        .map((p) => p.trim())
        .filter(Boolean);
      for (const param of params) {
        const paramName = param.split(":")[0].trim();
        expect(WGSL_RESERVED_WORDS.has(paramName), `parameter '${paramName}' is reserved`).toBe(false);
      }
    }

    // Pure library module invariants: no entry points, bindings, workgroup memory, or C/GLSL keywords.
    expect(clean).not.toContain("@compute");
    expect(clean).not.toContain("@group(");
    expect(clean).not.toContain("@binding(");
    expect(clean).not.toContain("var<workgroup>");
    expect(clean).not.toContain("workgroupBarrier(");
    expect(clean).not.toMatch(/\b(?:float|uint|double|half|shared)\b/);
  });
});
