// tests/unit/wgsl-common.test.ts (T1855): Audit & contract tests for src/runtime/shaders/wgsl/common.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { STEP, wgslFn, wgslStruct } from "../../src/runtime/shaders/common.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/common.wgsl");
const SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripLineComments(wgsl: string): string {
  return wgsl.replace(/\/\/[^\n]*/g, "");
}

function parseStructFields(structBlock: string): Array<{ name: string; type: string }> {
  const bodyMatch = /\{([\s\S]*)\}/.exec(structBlock);
  if (!bodyMatch) return [];
  return bodyMatch[1]
    .split(",")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0)
    .map((entry) => {
      const m = /^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>]+)$/.exec(entry);
      if (!m) throw new Error(`Unparseable WGSL struct field: ${entry}`);
      return { name: m[1], type: m[2] };
    });
}

describe("T1855: src/runtime/shaders/wgsl/common.wgsl Dawn/naga compatibility and contract audit", () => {
  it("matches the bundled WGSL_MODULES.common source and common.ts STEP export", () => {
    expect(WGSL_MODULES.common.trim()).toBe(minifyWgsl(SOURCE));
    expect(STEP).toBe(wgslStruct(minifyWgsl(SOURCE), "Step"));
  });

  it("declares valid WESL metadata and exports Step, Norm, Size, and halves", () => {
    expect(SOURCE).toMatch(/^\/\/ @module common$/m);
    expect(SOURCE).toMatch(/^\/\/ @wesl 0\.1$/m);
    const exportsMatch = /^\/\/ @exports\s+(.+)$/m.exec(SOURCE);
    expect(exportsMatch).not.toBeNull();
    const exported = (exportsMatch ? exportsMatch[1] : "").split(",").map((s) => s.trim());
    expect(exported).toEqual(["Step", "Norm", "Size", "halves"]);

    for (const structName of ["Step", "Norm", "Size"]) {
      const sliced = wgslStruct(SOURCE, structName);
      expect(sliced.startsWith(`struct ${structName} {`)).toBe(true);
      expect(sliced.endsWith("}")).toBe(true);
    }
    const halvesFn = wgslFn(SOURCE, "halves").trim();
    expect(halvesFn.startsWith("fn halves(")).toBe(true);
    expect(halvesFn.endsWith("}")).toBe(true);

    // Unknown symbols return empty strings cleanly
    expect(wgslStruct(SOURCE, "NonExistentStruct")).toBe("");
    expect(wgslFn(SOURCE, "nonExistentFn")).toBe("");
  });

  it("has balanced braces, parentheses, and angle brackets with valid WGSL syntax", () => {
    const code = stripLineComments(SOURCE);
    let braces = 0;
    let parens = 0;
    let angles = 0;
    for (let i = 0; i < code.length; i++) {
      const ch = code[i];
      const prev = i > 0 ? code[i - 1] : "";
      if (ch === "{") braces++;
      else if (ch === "}") braces--;
      else if (ch === "(") parens++;
      else if (ch === ")") parens--;
      else if (ch === "<") angles++;
      else if (ch === ">" && prev !== "-") angles--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
      expect(angles).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);
    expect(angles).toBe(0);

    // Must not use non-WGSL C/GLSL keywords or require optional f16 extension
    expect(code).not.toMatch(/\b(float|uint|double|bool|f16)\b/);
    // Must not have invalid trailing semicolons after struct declarations
    expect(code).not.toMatch(/struct\s+\w+\s*\{[^}]*\}\s*;/);
  });

  it("enforces 16-byte WebGPU uniform buffer alignment and host-shareable scalar types for Step, Norm, and Size", () => {
    const scalarBytes: Record<string, number> = { u32: 4, i32: 4, f32: 4 };
    const expected: Record<string, Array<{ name: string; type: string }>> = {
      Step: [
        { name: "tokens", type: "u32" },
        { name: "pos", type: "u32" },
        { name: "unused0", type: "u32" },
        { name: "unused1", type: "u32" },
      ],
      Norm: [
        { name: "size", type: "u32" },
        { name: "at", type: "u32" },
        { name: "eps", type: "f32" },
        { name: "unused", type: "u32" },
      ],
      Size: [
        { name: "n", type: "u32" },
        { name: "unused0", type: "u32" },
        { name: "unused1", type: "u32" },
        { name: "unused2", type: "u32" },
      ],
    };

    for (const [name, wantFields] of Object.entries(expected)) {
      const fields = parseStructFields(wgslStruct(SOURCE, name));
      expect(fields).toEqual(wantFields);
      const totalBytes = fields.reduce((acc, f) => {
        const size = scalarBytes[f.type];
        expect(size).toBe(4);
        return acc + size;
      }, 0);
      expect(totalBytes).toBe(16);
      expect(totalBytes % 16).toBe(0);
    }
  });

  it("implements halves() using core WGSL unpack2x16float without division or extension dependencies", () => {
    const fnBody = stripLineComments(wgslFn(SOURCE, "halves")).trim();
    expect(fnBody).toContain("fn halves(pair: vec2<u32>) -> vec4<f32>");
    expect(fnBody).toContain("unpack2x16float(pair.x)");
    expect(fnBody).toContain("unpack2x16float(pair.y)");
    expect(fnBody).toContain("return vec4<f32>(");
    // No division operator or unsafe indexing in helper
    expect(fnBody).not.toContain("/");
    expect(fnBody).not.toContain("[");
  });
});
