// tests/unit/runtime-shaders-wgsl-bundle.test.ts (T1875): Contract & freshness tests for src/runtime/shaders/wgsl-bundle.ts.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { WGSL_MODULES } from "../../src/runtime/shaders/wgsl-bundle.ts";
import { minifyWgsl } from "./wgsl-minify-helper.ts";

const WGSL_DIR = path.resolve(process.cwd(), "src/runtime/shaders/wgsl");

function stripLineComments(wgsl: string): string {
  return wgsl.replace(/\/\/[^\n]*/g, "");
}

function listDiskWgslKeys(): string[] {
  return fs
    .readdirSync(WGSL_DIR)
    .filter((file) => file.endsWith(".wgsl"))
    .map((file) => file.slice(0, -".wgsl".length))
    .sort();
}

describe("T1875: src/runtime/shaders/wgsl-bundle.ts 1-to-1 parity and WGSL integrity", () => {
  it("matches every .wgsl file in src/runtime/shaders/wgsl/ 1-to-1 with sorted keys and no stray entries", () => {
    const diskKeys = listDiskWgslKeys();
    const bundleKeys = Object.keys(WGSL_MODULES);
    expect(diskKeys.length).toBeGreaterThanOrEqual(25);
    expect(bundleKeys).toEqual(diskKeys);
  });

  it("matches exact normalized contents of every .wgsl source file on disk", () => {
    for (const [key, bundled] of Object.entries(WGSL_MODULES)) {
      const filePath = path.join(WGSL_DIR, `${key}.wgsl`);
      expect(fs.existsSync(filePath), `missing disk file for ${key}`).toBe(true);
      const diskMinified = minifyWgsl(fs.readFileSync(filePath, "utf8"));
      const bundleNormalized = bundled.replace(/\r\n/g, "\n").trimEnd();
      expect(bundleNormalized, `content mismatch for ${key}`).toBe(diskMinified);
    }
  });

  it("contains only non-empty WGSL modules with matching @module headers and no stray template tokens", () => {
    for (const [key, wgsl] of Object.entries(WGSL_MODULES)) {
      expect(typeof wgsl, `${key} type`).toBe("string");
      expect(wgsl.trim().length, `${key} non-empty`).toBeGreaterThan(50);
      const diskRaw = fs.readFileSync(path.join(WGSL_DIR, `${key}.wgsl`), "utf8");
      expect(diskRaw, `${key} @module header`).toMatch(new RegExp(`^// @module ${key}$`, "m"));
      expect(wgsl, `${key} no unresolved template`).not.toContain("${");
      const code = stripLineComments(wgsl);
      expect(code, `${key} no NaN interpolation`).not.toMatch(/\bNaN\b/);
      expect(code, `${key} no undefined interpolation`).not.toMatch(/\bundefined\b/);
    }
  });

  it("maintains balanced delimiters, valid WGSL syntax, and <=256 workgroup sizes across all bundled modules", () => {
    for (const [key, wgsl] of Object.entries(WGSL_MODULES)) {
      const code = stripLineComments(wgsl);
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
        if (braces < 0 || parens < 0 || brackets < 0) break;
      }
      expect(braces, `${key} unbalanced braces`).toBe(0);
      expect(parens, `${key} unbalanced parens`).toBe(0);
      expect(brackets, `${key} unbalanced brackets`).toBe(0);

      expect(code, `${key} C/GLSL keywords`).not.toMatch(/\b(float|uint|double)\b/);
      expect(code, `${key} trailing struct semicolon`).not.toMatch(/struct\s+\w+\s*\{[^}]*\}\s*;/);

      for (const m of code.matchAll(/@workgroup_size\(\s*(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?\s*\)/g)) {
        const total = Number(m[1]) * Number(m[2] ?? 1) * Number(m[3] ?? 1);
        expect(total, `${key} workgroup size > 0`).toBeGreaterThan(0);
        expect(total, `${key} workgroup size <= 256`).toBeLessThanOrEqual(256);
      }
    }
  });
});
