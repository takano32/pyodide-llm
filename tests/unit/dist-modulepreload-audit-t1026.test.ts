import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { auditInitialPreloads, FORBIDDEN_INITIAL } from "../checks/dist-check.ts";

describe("T1026: Vite 8 modulepreload lazy-chunk audit in dist-check", () => {
  it("passes cleanly on the built dist/index.html", () => {
    const html = readFileSync("dist/index.html", "utf8");
    expect(FORBIDDEN_INITIAL).toContain("shiki-");
    expect(FORBIDDEN_INITIAL).toContain("ModelPicker");
    expect(FORBIDDEN_INITIAL).toContain("HistoryDrawer");
    expect(FORBIDDEN_INITIAL).toContain("panels.");
    expect(auditInitialPreloads(html)).toEqual([]);
  });

  it("immediately catches accidental modulepreload or stylesheet leakage of lazy chunks", () => {
    const badHtml = [
      '<link rel="modulepreload" href="/pyodide-llm/_astro/shiki-core.abc12345.js">',
      '<link rel="stylesheet" href="/pyodide-llm/_astro/ModelPicker.abc12345.css">',
      '<link rel="modulepreload" href="/pyodide-llm/_astro/HistoryDrawer.abc12345.js">',
      '<link rel="stylesheet" href="/pyodide-llm/_astro/panels.abc12345.css">',
    ].join("\n");
    const issues = auditInitialPreloads(badHtml);
    expect(issues.length).toBe(4);
    expect(issues.some((m) => m.includes("shiki-core"))).toBe(true);
    expect(issues.some((m) => m.includes("ModelPicker"))).toBe(true);
    expect(issues.some((m) => m.includes("HistoryDrawer"))).toBe(true);
    expect(issues.some((m) => m.includes("panels."))).toBe(true);
  });
});
