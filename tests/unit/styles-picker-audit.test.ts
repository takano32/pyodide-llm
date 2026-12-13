// T2090: Audit & contract unit tests for src/styles/picker.css and its imported
// picker partials (tokens, modal, filters, cards, detail) — @import graph, mobile 375px
// responsive overflow safety, CSS custom-property tokens, and a11y focus/motion/contrast rules.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const STYLES_DIR = path.resolve(ROOT, "src/styles");
const ENTRY_PATH = path.join(STYLES_DIR, "picker.css");
const ENTRY_CSS = fs.readFileSync(ENTRY_PATH, "utf8");

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function parseImports(css: string): string[] {
  const clean = stripCssComments(css);
  return Array.from(clean.matchAll(/@import\s+["']([^"']+)["']\s*;/g)).map((m) => m[1] ?? "");
}

function assertBalancedBraces(css: string, label: string): void {
  const clean = stripCssComments(css);
  let depth = 0;
  for (const ch of clean) {
    if (ch === "{") depth += 1;
    else if (ch === "}") depth -= 1;
    expect(depth, `${label}: negative brace depth`).toBeGreaterThanOrEqual(0);
  }
  expect(depth, `${label}: unclosed braces`).toBe(0);
}

const IMPORTS = parseImports(ENTRY_CSS);
const PARTIAL_CONTENTS = new Map<string, string>(
  IMPORTS.map((rel) => [rel, fs.readFileSync(path.resolve(STYLES_DIR, rel), "utf8")]),
);
const COMBINED_PICKER_CSS = Array.from(PARTIAL_CONTENTS.entries())
  .filter(([rel]) => rel !== "./tokens.css")
  .map(([, content]) => content)
  .join("\n");

describe("src/styles/picker.css @import structure & syntax hygiene (T2090)", () => {
  it("imports tokens.css first followed by modal, filters, cards, and detail partials with zero remote URLs", () => {
    expect(IMPORTS).toEqual([
      "./tokens.css",
      "./picker/modal.css",
      "./picker/filters.css",
      "./picker/cards.css",
      "./picker/detail.css",
    ]);

    for (const rel of IMPORTS) {
      expect(rel).not.toMatch(/^https?:\/\//);
      const resolved = path.resolve(STYLES_DIR, rel);
      expect(fs.existsSync(resolved), `${rel} must exist`).toBe(true);
      const content = PARTIAL_CONTENTS.get(rel) ?? "";
      expect(content.length, `${rel} non-empty`).toBeGreaterThan(0);
      assertBalancedBraces(content, rel);
      // Partials must not introduce circular or nested @import chains
      expect(parseImports(content), `${rel} has no nested @import`).toEqual([]);
    }
  });
});

describe("picker stylesheet CSS custom-property token usage (T2090)", () => {
  it("defines CSS custom properties in tokens.css and consumes var(--*) tokens across picker partials", () => {
    const tokensCss = PARTIAL_CONTENTS.get("./tokens.css") ?? "";
    const definedTokens = new Set(Array.from(tokensCss.matchAll(/(--[a-z0-9-]+)\s*:/gi)).map((m) => m[1]));
    expect(definedTokens.size).toBeGreaterThan(10);

    const usedVars = Array.from(COMBINED_PICKER_CSS.matchAll(/var\(\s*(--[a-z0-9-]+)/gi)).map((m) => m[1]);
    expect(usedVars.length).toBeGreaterThan(20);
    // At least a substantial set of used tokens are backed by tokens.css definitions
    const backed = usedVars.filter((name) => definedTokens.has(name));
    expect(backed.length).toBeGreaterThan(10);
  });
});

describe("picker mobile 375px compatibility & overflow safety (T2090)", () => {
  it("includes mobile breakpoints (<= 820px, <= 640px, <= 480px) and overflow-prevention primitives", () => {
    expect(COMBINED_PICKER_CSS).toMatch(/@media\s*\(max-width:\s*820px\)/);
    expect(COMBINED_PICKER_CSS).toMatch(/@media\s*\(max-width:\s*640px\)/);
    expect(COMBINED_PICKER_CSS).toContain("max-width: 480px");
    expect(COMBINED_PICKER_CSS).toContain("min-width: 0");
    expect(COMBINED_PICKER_CSS).toContain("overflow-wrap: anywhere");
    expect(COMBINED_PICKER_CSS).toContain("overflow-x: auto");
    expect(COMBINED_PICKER_CSS).toContain("text-overflow: ellipsis");
    // Guard hover effects for touch devices
    expect(COMBINED_PICKER_CSS).toContain("@media (hover: hover)");
  });

  it("avoids fixed pixel widths wider than a 375px mobile viewport on non-media-guarded base rules", () => {
    const clean = stripCssComments(COMBINED_PICKER_CSS);
    // Check no explicit `width: 400px` .. `9999px` (without max-width / min() / clamp())
    const wideFixedWidths = Array.from(clean.matchAll(/(?<![a-z-])width\s*:\s*(\d+)px\s*;/g))
      .map((m) => Number(m[1]))
      .filter((px) => px > 375);
    expect(wideFixedWidths).toEqual([]);
  });
});

describe("picker accessibility focus visibility, motion, and contrast contracts (T2090)", () => {
  it("provides :focus-visible styling across interactive picker controls and respects reduced motion & high contrast", () => {
    const modalCss = PARTIAL_CONTENTS.get("./picker/modal.css") ?? "";
    const requiredFocusSelectors = [
      ".picker-trigger:focus-visible",
      ".picker-close:focus-visible",
      ".picker-search:focus-visible",
      ".picker-chip:focus-visible",
      ".picker-load-btn:focus-visible",
      ".picker-family-header:focus-visible",
      ".picker-variant:focus-visible",
    ];
    for (const sel of requiredFocusSelectors) {
      expect(modalCss, `${sel} focus-visible ring`).toContain(sel);
    }
    expect(modalCss).toContain("@media (prefers-reduced-motion: reduce)");
    expect(modalCss).toContain("@media (prefers-contrast: more)");
  });
});
