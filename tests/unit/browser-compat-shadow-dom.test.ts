// tests/unit/browser-compat-shadow-dom.test.ts (T2791):
// Cross-browser compatibility tests for Shadow DOM CSS variable inheritance & font application.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser Shadow DOM CSS variables & font inheritance (T2791)", () => {
  it("defines :host CSS custom properties, dark theme overrides, and CJK font stack", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/embed-element.ts"), "utf8");
    expect(src).toContain(":host {");
    expect(src).toContain('font-family: system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;');
    expect(src).toContain("color-scheme: light dark;");
    for (const v of ["--pl-bg", "--pl-panel", "--pl-text", "--pl-muted", "--pl-line", "--pl-accent", "--pl-err"]) {
      expect(src, `missing Shadow DOM CSS variable ${v}`).toContain(`${v}:`);
      expect(src, `unused Shadow DOM CSS variable ${v}`).toContain(`var(${v})`);
    }
    expect(src).toContain(':host([theme="dark"])');
    expect(src).toContain("@media (prefers-color-scheme: dark)");
  });

  it("propagates host font to shadow form controls and falls back from adoptedStyleSheets to <style nonce>", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/embed-element.ts"), "utf8");
    expect(src).toMatch(/\.input\s*\{[^}]*font:\s*inherit;/);
    expect(src).toMatch(/\.btn\s*\{[^}]*font:\s*inherit;/);
    expect(src).toContain("Array.isArray(root.adoptedStyleSheets)");
    expect(src).toContain('document.createElement("style")');
    expect(src).toContain('style.setAttribute("nonce", nonce)');
  });
});
