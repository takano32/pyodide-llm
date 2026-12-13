// tests/unit/styles-decide-audit.test.ts (T2085): Audit & contract tests for src/styles/decide.css
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const DECIDE_CSS_PATH = resolve(ROOT, "src/styles/decide.css");
const TOKENS_CSS_PATH = resolve(ROOT, "src/styles/tokens.css");

const DECIDE_CSS = readFileSync(DECIDE_CSS_PATH, "utf8");
const TOKENS_CSS = readFileSync(TOKENS_CSS_PATH, "utf8");

function stripCssComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "");
}

function hasBalancedBracesAndParens(src: string): boolean {
  const clean = stripCssComments(src);
  let braces = 0;
  let parens = 0;
  for (const ch of clean) {
    if (ch === "{") braces++;
    else if (ch === "}") braces--;
    else if (ch === "(") parens++;
    else if (ch === ")") parens--;
    if (braces < 0 || parens < 0) return false;
  }
  return braces === 0 && parens === 0;
}

describe("decide.css syntax and CSS custom-property token contracts", () => {
  it("imports ./tokens.css, has balanced braces/parens, and resolves every referenced CSS variable in tokens.css", () => {
    expect(DECIDE_CSS).toContain('@import "./tokens.css";');
    expect(hasBalancedBracesAndParens(DECIDE_CSS)).toBe(true);

    const definedTokens = new Set([...TOKENS_CSS.matchAll(/(--[a-z0-9-]+)\s*:/g)].map((m) => m[1] ?? ""));
    const referencedTokens = [...DECIDE_CSS.matchAll(/var\(\s*(--[a-z0-9-]+)/g)].map((m) => m[1] ?? "");
    expect(referencedTokens.length).toBeGreaterThanOrEqual(10);

    for (const token of referencedTokens) {
      expect(definedTokens.has(token), `Missing token definition in tokens.css for ${token}`).toBe(true);
    }

    // tokens.css provides dark-mode overrides for theme contrast
    expect(TOKENS_CSS).toContain("@media (prefers-color-scheme: dark)");
  });

  it("styles semantic status badges with theme tokens rather than hardcoded background/text hex values", () => {
    expect(DECIDE_CSS).toContain(".badge-enforced, .badge-valid { color: var(--ok); border-color: var(--ok); }");
    expect(DECIDE_CSS).toContain(".badge-disabled { color: var(--muted); }");
    expect(DECIDE_CSS).toContain(".badge-fallback { color: var(--warn); border-color: var(--warn); }");
    expect(DECIDE_CSS).toContain(".badge-invalid { color: var(--err); border-color: var(--err); }");
    expect(DECIDE_CSS).toContain("body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.6; }");
  });
});

describe("decide.css mobile 375px compatibility and overflow safety", () => {
  it("uses border-box sizing, wrapping flex rows, max-width: 100% form controls, and scrollable pre blocks", () => {
    expect(DECIDE_CSS).toContain("* { box-sizing: border-box; }");
    expect(DECIDE_CSS).toContain("header, main { max-width: 792px; margin-inline: auto; padding: 12px 16px; }");
    expect(DECIDE_CSS).toMatch(/header\s*\{[^}]*flex-wrap:\s*wrap/);
    expect(DECIDE_CSS).toMatch(/\.actions\s*\{[^}]*flex-wrap:\s*wrap/);
    expect(DECIDE_CSS).toMatch(/\.status-badges\s*\{[^}]*flex-wrap:\s*wrap/);
    expect(DECIDE_CSS).toMatch(/select,\s*textarea,\s*button\s*\{[^}]*max-width:\s*100%/);
    expect(DECIDE_CSS).toMatch(/\.schema-details pre\s*\{[^}]*overflow-x:\s*auto/);
  });

  it("adapts .opt-row grid columns below 480px so 375px viewports never overflow horizontally", () => {
    expect(DECIDE_CSS).toContain(".opt-row > * { min-width: 0; }");
    expect(DECIDE_CSS).toContain("@media (max-width: 480px)");
    expect(DECIDE_CSS).toContain("grid-template-columns: minmax(0, 110px) 1fr 48px;");
  });
});

describe("decide.css accessibility focus visibility and i18n toggle", () => {
  it("defines a visible :focus-visible outline and never suppresses focus outlines", () => {
    expect(DECIDE_CSS).toMatch(/:focus-visible\s*\{[^}]*outline:\s*2px solid/);
    expect(DECIDE_CSS).toMatch(/:focus-visible\s*\{[^}]*outline-offset:\s*2px/);
    expect(DECIDE_CSS).not.toMatch(/outline:\s*(none|0)\b/);
    expect(DECIDE_CSS).toContain(".lang-toggle");
  });
});
