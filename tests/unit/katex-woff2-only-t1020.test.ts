import { readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";

describe("T1020: KaTeX bundle emits only .woff2 fonts", () => {
  it("excludes legacy .woff and .ttf KaTeX font files from dist/_astro", () => {
    const files = readdirSync("dist/_astro");
    const woff2 = files.filter((f) => f.startsWith("KaTeX_") && f.endsWith(".woff2"));
    const legacy = files.filter((f) => f.startsWith("KaTeX_") && (f.endsWith(".woff") || f.endsWith(".ttf")));
    expect(woff2.length).toBeGreaterThanOrEqual(20);
    expect(legacy).toEqual([]);
  });
});
