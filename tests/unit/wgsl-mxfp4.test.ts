// tests/unit/wgsl-mxfp4.test.ts (T1865): Audit & contract tests for src/runtime/shaders/wgsl/mxfp4.wgsl.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { MXFP4_LUT, MXFP4_MATVEC, e8m0ToFloat32 } from "../../src/runtime/shaders/mxfp4.ts";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_PATH = path.resolve(process.cwd(), "src/runtime/shaders/wgsl/mxfp4.wgsl");
const SOURCE = fs.readFileSync(WGSL_PATH, "utf8");

function stripLineComments(wgsl: string): string {
  return wgsl.replace(/\/\/[^\n]*/g, "");
}

function parseStructFields(wgsl: string, structName: string): Array<{ name: string; type: string }> {
  const re = new RegExp(`struct\\s+${structName}\\s*\\{([\\s\\S]*?)\\}`);
  const match = re.exec(wgsl);
  if (!match) throw new Error(`Missing struct ${structName}`);
  return match[1]
    .split(",")
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0)
    .map((entry) => {
      const m = /^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_<>]+)$/.exec(entry);
      if (!m) throw new Error(`Unparseable struct field: ${entry}`);
      return { name: m[1], type: m[2] };
    });
}

describe("T1865: src/runtime/shaders/wgsl/mxfp4.wgsl Dawn/naga compatibility and contract audit", () => {
  it("matches bundled WGSL_MODULES.mxfp4 and MXFP4_MATVEC export", () => {
    expect(SOURCE).toMatch(/^\/\/ @module mxfp4$/m);
    expect(WGSL_MODULES.mxfp4.trim()).toBe(minifyWgsl(SOURCE));
    expect(MXFP4_MATVEC).toBe(WGSL_MODULES.mxfp4);
  });

  it("has balanced delimiters, valid WGSL syntax, and zero optional extension dependencies", () => {
    const code = stripLineComments(SOURCE);
    let braces = 0;
    let parens = 0;
    let brackets = 0;
    for (const ch of code) {
      if (ch === "{") braces++;
      else if (ch === "}") braces--;
      else if (ch === "(") parens++;
      else if (ch === ")") parens--;
      else if (ch === "[") brackets++;
      else if (ch === "]") brackets--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
      expect(brackets).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);
    expect(brackets).toBe(0);

    // Core WGSL only: no f16/subgroups extensions, no C/GLSL types, no workgroupBarrier after early return
    expect(code).not.toMatch(/\benable\s+(f16|subgroups)\b/);
    expect(code).not.toMatch(/\b(float|uint|double|bool)\b/);
    expect(code).not.toContain("workgroupBarrier");
    expect(code).not.toMatch(/struct\s+\w+\s*\{[^}]*\}\s*;/);
  });

  it("declares 16-byte Mxfp4Params uniform, contiguous group(0) bindings 0..4, and valid @workgroup_size", () => {
    const code = stripLineComments(SOURCE);
    const fields = parseStructFields(code, "Mxfp4Params");
    expect(fields).toEqual([
      { name: "rows", type: "u32" },
      { name: "cols", type: "u32" },
      { name: "tokens", type: "u32" },
      { name: "add_residual", type: "u32" },
    ]);
    expect(fields.length * 4).toBe(16);

    const bindingRe = /@group\((\d+)\)\s*@binding\((\d+)\)\s*var<([^>]+)>\s+(\w+)\s*:\s*([^;]+);/g;
    const bindings: Array<{ group: number; binding: number; space: string; name: string; type: string }> = [];
    for (const m of code.matchAll(bindingRe)) {
      bindings.push({
        group: Number(m[1]),
        binding: Number(m[2]),
        space: m[3].trim(),
        name: m[4],
        type: m[5].trim(),
      });
    }
    expect(bindings).toEqual([
      { group: 0, binding: 0, space: "storage, read", name: "mx_blocks", type: "array<u32>" },
      { group: 0, binding: 1, space: "storage, read", name: "mx_scales", type: "array<u32>" },
      { group: 0, binding: 2, space: "storage, read", name: "mx_x", type: "array<f32>" },
      { group: 0, binding: 3, space: "storage, read_write", name: "mx_y", type: "array<f32>" },
      { group: 0, binding: 4, space: "uniform", name: "mx_p", type: "Mxfp4Params" },
    ]);

    const wgMatch = /@compute\s+@workgroup_size\((\d+)(?:,\s*(\d+))?(?:,\s*(\d+))?\)/.exec(code);
    expect(wgMatch).not.toBeNull();
    const wx = Number(wgMatch ? wgMatch[1] : 0);
    const wy = Number(wgMatch?.[2] ?? 1);
    const wz = Number(wgMatch?.[3] ?? 1);
    expect(wx * wy * wz).toBe(64);
    expect(wx * wy * wz).toBeLessThanOrEqual(256);
    expect(code).toContain("fn main(@builtin(global_invocation_id) id: vec3u)");
  });

  it("guards row bounds before any storage buffer access and handles residual accumulation safely", () => {
    const code = stripLineComments(SOURCE);
    const mainStart = code.indexOf("fn main(");
    expect(mainStart).toBeGreaterThan(-1);
    const mainBody = code.slice(mainStart);

    const guardIdx = mainBody.indexOf("if (row >= mx_p.rows) { return; }");
    expect(guardIdx).toBeGreaterThan(-1);
    for (const bufName of ["mx_blocks[", "mx_scales[", "mx_x[", "mx_y["]) {
      const accessIdx = mainBody.indexOf(bufName);
      expect(accessIdx).toBeGreaterThan(guardIdx);
    }

    // Division only by non-zero constant 32u
    const divisions = Array.from(mainBody.matchAll(/\/\s*([A-Za-z0-9_]+)/g), (m) => m[1]);
    expect(divisions).toEqual(["32u"]);

    // Residual branch updates mx_y[row] cleanly
    expect(mainBody).toContain("if (mx_p.add_residual != 0u)");
    expect(mainBody).toContain("mx_y[row] = mx_y[row] + acc;");
    expect(mainBody).toContain("mx_y[row] = acc;");
  });

  it("preserves OCP MXFP4 E2M1 16-entry LUT and E8M0 shared exponent decoding invariants", () => {
    const code = stripLineComments(SOURCE);
    const lutMatch = /const\s+MXFP4_LUT\s*=\s*array<f32,\s*16>\(([^)]+)\)/.exec(code);
    expect(lutMatch).not.toBeNull();
    const parsedLut = (lutMatch ? lutMatch[1] : "")
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0)
      .map(Number);
    expect(parsedLut).toHaveLength(16);
    for (let i = 0; i < 16; i++) {
      expect(Object.is(parsedLut[i], MXFP4_LUT[i])).toBe(true);
    }

    // E8M0 helper guards NaN sentinel (255u -> 0.0), subnormal (0u -> 2^-127), and normal powers of two
    expect(code).toContain("fn e8m0_scale(e: u32) -> f32");
    expect(code).toContain("if (e == 255u) { return 0.0; }");
    expect(code).toContain("if (e == 0u) { return bitcast<f32>(0x00400000u); }");
    expect(code).toContain("return bitcast<f32>(e << 23u);");

    // Cross-check JS E8M0 helper boundary values
    expect(e8m0ToFloat32(255)).toBe(0);
    expect(e8m0ToFloat32(0)).toBe(2 ** -127);
    expect(e8m0ToFloat32(127)).toBe(1.0);
    expect(e8m0ToFloat32(254)).toBe(2 ** 127);
  });
});
