import { readdirSync, readFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { parseValue, SampledSettingsSchema } from "../../src/runtime/schemas.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SRC_ROOT = resolve(REPO_ROOT, "src");

function collectTsFiles(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      collectTsFiles(full, out);
    } else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) {
      out.push(full);
    }
  }
  return out;
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, (block) => block.replace(/[^\n]/g, " ")).replace(/\/\/[^\n]*/g, "");
}

const SRC_FILES = collectTsFiles(SRC_ROOT);

describe("Static floating-point NaN & finiteness audit across src/ (T2197)", () => {
  it("scans all TypeScript/TSX sources under src/ with zero === NaN / !== NaN comparisons", () => {
    expect(SRC_FILES.length).toBeGreaterThan(200);

    const violations: string[] = [];
    const badNaNCompare = /[!=]==?\s*(?:Number\.)?NaN\b|\b(?:Number\.)?NaN\s*[!=]==?/;

    for (const file of SRC_FILES) {
      const cleaned = stripComments(readFileSync(file, "utf8"));
      const lines = cleaned.split("\n");
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i] ?? "";
        if (badNaNCompare.test(line)) {
          violations.push(`${relative(REPO_ROOT, file)}:${i + 1}: ${line.trim()}`);
        }
      }
    }

    expect(violations).toEqual([]);
  });

  it("forbids coercing global isNaN() / isFinite() in favor of Number.isNaN() / Number.isFinite()", () => {
    const violations: string[] = [];
    const bareGlobalGuard = /(^|[^.\w])(?:isNaN|isFinite)\s*\(/;

    for (const file of SRC_FILES) {
      const cleaned = stripComments(readFileSync(file, "utf8"));
      const lines = cleaned.split("\n");
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i] ?? "";
        if (bareGlobalGuard.test(line)) {
          violations.push(`${relative(REPO_ROOT, file)}:${i + 1}: ${line.trim()}`);
        }
      }
    }

    expect(violations).toEqual([]);
  });

  it("verifies active Number.isFinite / Number.isNaN guards on numeric, schema, sampling, and benchmark paths", () => {
    let finiteGuardCount = 0;
    for (const file of SRC_FILES) {
      const cleaned = stripComments(readFileSync(file, "utf8"));
      const matches = cleaned.match(/\bNumber\.(?:isFinite|isNaN)\s*\(/g);
      if (matches) finiteGuardCount += matches.length;
    }
    expect(finiteGuardCount).toBeGreaterThanOrEqual(100);

    const requiredGuardedPaths = [
      "src/runtime/schemas.ts",
      "src/runtime/benchmark/gpu/nan.ts",
      "src/runtime/benchmark/sections.ts",
      "src/runtime/forward/sizes.ts",
      "src/runtime/shaders/common.ts",
    ] as const;

    for (const rel of requiredGuardedPaths) {
      const content = stripComments(readFileSync(resolve(REPO_ROOT, rel), "utf8"));
      expect(/\bNumber\.(?:isFinite|isNaN)\s*\(/.test(content), `${rel} should guard with Number.isFinite/isNaN`).toBe(
        true,
      );
    }
  });

  it("rejects NaN, +Infinity, and -Infinity in SampledSettingsSchema numeric parsers", () => {
    const nonFiniteValues = [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY];
    for (const bad of nonFiniteValues) {
      expect(parseValue(SampledSettingsSchema.entries.temperature, bad)).toBeUndefined();
      expect(parseValue(SampledSettingsSchema.entries.topp, bad)).toBeUndefined();
      expect(parseValue(SampledSettingsSchema.entries.repetition_penalty, bad)).toBeUndefined();
      expect(parseValue(SampledSettingsSchema.entries.steps, bad)).toBeUndefined();
    }
  });
});
