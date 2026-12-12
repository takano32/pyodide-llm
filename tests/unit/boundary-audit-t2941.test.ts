import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

describe("T2941: Python/TS boundary audit for src/runtime/kept/opfs.ts & src/runtime/contracts/", () => {
  it("keeps src/runtime/contracts/ pure and free of DOM/network/page dependencies", () => {
    const contractFiles = readdirSync("src/runtime/contracts")
      .filter((f) => f.endsWith(".ts"))
      .map((f) => join("src/runtime/contracts", f));
    expect(contractFiles.length).toBeGreaterThan(0);

    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of contractFiles) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/from\s+["'][^"']*\/page\//);
      expect(code).not.toMatch(/\b(?:document\.|window\.|localStorage\.|fetch\s*\()/);
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });

  it("verifies src/runtime/kept/opfs.ts is classified with synced count and zero any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    const rel = "src/runtime/kept/opfs.ts";
    const src = readFileSync(rel, "utf-8");
    const lines = src.split("\n").length - (src.endsWith("\n") ? 1 : 0);
    expect(doc).toContain(`| \`${rel}\` | ${lines} |`);
    const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
    expect(code).not.toMatch(/from\s+["'][^"']*\/page\//);
    expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
  });
});
