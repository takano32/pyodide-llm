import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

describe("T2942: Python/TS boundary audit for src/runtime/benchmark/{sections,nextgen}.ts & gpu/", () => {
  it("keeps runtime/benchmark modules classified and free of DOM/page imports and any/ts-ignore", () => {
    const gpuBenchFiles = readdirSync("src/runtime/benchmark/gpu")
      .filter((f) => f.endsWith(".ts"))
      .map((f) => join("src/runtime/benchmark/gpu", f));
    expect(gpuBenchFiles.length).toBeGreaterThan(0);

    const targets = [
      "src/runtime/benchmark/sections.ts",
      "src/runtime/benchmark/nextgen.ts",
      ...gpuBenchFiles,
    ];
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");

    for (const rel of targets) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/from\s+["'][^"']*\/page\//);
      expect(code).not.toMatch(/\b(?:document\.|window\.|localStorage\.|fetch\s*\()/);
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });

  it("verifies sections.ts and nextgen.ts line counts are synced with python-ts-boundary.md", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of ["src/runtime/benchmark/sections.ts", "src/runtime/benchmark/nextgen.ts"]) {
      const src = readFileSync(rel, "utf-8");
      const lines = src.split("\n").length - (src.endsWith("\n") ? 1 : 0);
      expect(doc).toContain(`| \`${rel}\` | ${lines} |`);
    }
  });
});
