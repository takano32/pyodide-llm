import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

const TARGETS = [
  "src/runtime/worker/runtime.ts",
  "src/runtime/worker/weights.ts",
  "src/runtime/worker/convert.ts",
  "src/runtime/worker/pool.ts",
] as const;

describe("T2940: Python/TS boundary audit for src/runtime/worker/{runtime,weights,convert,pool}.ts", () => {
  it("keeps worker modules free of DOM and src/page/ reverse dependencies", () => {
    for (const rel of TARGETS) {
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/from\s+["'][^"']*\/page\//);
      expect(code).not.toMatch(/\b(document|window|localStorage)\b/);
    }
    expect(readFileSync("src/runtime/worker/pool.ts", "utf-8")).toContain("WebAssembly.Memory");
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
