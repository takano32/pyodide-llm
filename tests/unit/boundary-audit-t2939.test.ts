import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const TARGETS = [
  "src/runtime/gpu/device.ts",
  "src/runtime/gpu/block.ts",
  "src/runtime/gpu/weights.ts",
  "src/runtime/gpu/vision.ts",
] as const;

describe("T2939: Python/TS boundary audit for src/runtime/gpu/{device,block,weights,vision}.ts", () => {
  it("keeps WebGPU modules free of DOM, page imports, and outbound network calls, with explicit cleanup", () => {
    for (const rel of TARGETS) {
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/from\s+["'][^"']*\/page\//);
      expect(code).not.toMatch(/\b(document|window|localStorage|fetch\s*\()\b/);
    }
    expect(readFileSync("src/runtime/gpu/device.ts", "utf-8")).toMatch(/\.destroy\s*\(/);
    expect(readFileSync("src/runtime/gpu/vision.ts", "utf-8")).toMatch(/\.destroy\s*\(/);
    expect(readFileSync("src/runtime/gpu/block.ts", "utf-8")).toContain("popErrorScope");
    const deviceSrc = readFileSync("src/runtime/gpu/device.ts", "utf-8");
    expect(deviceSrc).toContain("device.lost");
  });

  it("verifies all targets are classified in python-ts-boundary.md with synced counts and zero any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of TARGETS) {
      const src = readFileSync(rel, "utf-8");
      const lines = src.split("\n").length - (src.endsWith("\n") ? 1 : 0);
      expect(doc).toContain(`| \`${rel}\` | ${lines} |`);
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
