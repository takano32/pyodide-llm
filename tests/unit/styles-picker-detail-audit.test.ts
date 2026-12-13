import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function readFile(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

function hasBalancedBraces(css: string): boolean {
  let depth = 0;
  for (const ch of css) {
    if (ch === "{") depth += 1;
    else if (ch === "}") depth -= 1;
    if (depth < 0) return false;
  }
  return depth === 0;
}

const DETAIL_CSS = readFile("src/styles/picker/detail.css");
const MODAL_CSS = readFile("src/styles/picker/modal.css");
const CARDS_CSS = readFile("src/styles/picker/cards.css");
const TOKENS_CSS = readFile("src/styles/tokens.css");

describe("Stylesheet audit: src/styles/picker/detail.css (T2087)", () => {
  it("has balanced CSS syntax, zero !important overrides, and never suppresses focus outlines", () => {
    expect(hasBalancedBraces(DETAIL_CSS)).toBe(true);
    expect(DETAIL_CSS).not.toContain("!important");
    expect(DETAIL_CSS).not.toMatch(/outline\s*:\s*(?:none|0)\b/i);
  });

  it("ensures mobile 375px compatibility and responsive overflow safety", () => {
    // Stacked mobile breakpoint at <= 820px (covers 375px viewports cleanly).
    expect(DETAIL_CSS).toContain("@media (max-width: 820px)");
    expect(DETAIL_CSS).toContain("border-left: 0;");
    expect(DETAIL_CSS).toContain("border-top: 1px solid var(--line, #e4e4e7);");
    expect(DETAIL_CSS).toContain("max-height: 34dvh;");

    // Flex overflow, scroll containment, and safe wrapping for long model names/repo slugs.
    expect(DETAIL_CSS).toContain("min-height: 0;");
    expect(DETAIL_CSS).toContain("overflow-y: auto;");
    expect(DETAIL_CSS).toContain("overscroll-behavior: contain;");
    expect(DETAIL_CSS).toContain("overflow-wrap: anywhere;");
    expect(DETAIL_CSS).toContain("flex-wrap: wrap;");

    // Hover rules are gated behind @media (hover: hover) for touch devices.
    const hoverMediaCount = (DETAIL_CSS.match(/@media\s*\(hover:\s*hover\)/g) ?? []).length;
    expect(hoverMediaCount).toBeGreaterThanOrEqual(2);

    // No fixed pixel width/min-width >= 300px that could overflow a 375px viewport (excluding max-width media queries).
    expect(DETAIL_CSS).not.toMatch(/(?<![a-z-])(?:min-)?width\s*:\s*(?:[3-9]\d{2}|[1-9]\d{3,})px/);
  });

  it("uses CSS custom-property design tokens defined in tokens.css with dark-mode support", () => {
    const usedVars = new Set<string>();
    for (const match of DETAIL_CSS.matchAll(/var\((--[a-z0-9-]+)(?:\s*,[^)]+)?\)/g)) {
      const name = match[1];
      if (name) usedVars.add(name);
    }

    expect(usedVars.size).toBeGreaterThanOrEqual(6);
    for (const token of [
      "--line",
      "--bg",
      "--muted",
      "--picker-accent-fill",
      "--picker-line-strong",
      "--panel",
      "--accent",
      "--bad",
    ]) {
      expect(usedVars.has(token), `detail.css should use ${token}`).toBe(true);
      expect(TOKENS_CSS, `tokens.css must define ${token}`).toContain(`${token}:`);
    }

    expect(DETAIL_CSS).toContain("@media (prefers-color-scheme: dark)");
    expect(DETAIL_CSS).toContain('.picker-preview-sticky[data-scrolled="true"]');
  });

  it("preserves WCAG 44px mobile tap targets and visible :focus-visible rings across picker stylesheets", () => {
    // 44px touch target sizing for detail action buttons in cards.css
    expect(CARDS_CSS).toContain("@media (pointer: coarse), (max-width: 720px)");
    expect(CARDS_CSS).toContain(".picker-load-btn");
    expect(CARDS_CSS).toContain(".picker-pin-btn");
    expect(CARDS_CSS).toContain(".picker-delete-btn");
    expect(CARDS_CSS).toContain("min-height: 44px;");

    // Explicit :focus-visible outline for detail action buttons in modal.css
    expect(MODAL_CSS).toContain(".picker-load-btn:focus-visible");
    expect(MODAL_CSS).toContain(".picker-pin-btn:focus-visible");
    expect(MODAL_CSS).toContain(".picker-delete-btn:focus-visible");
    expect(MODAL_CSS).toContain(".picker-other-btn:focus-visible");
    expect(MODAL_CSS).toContain("outline: 2px solid var(--accent, #2563eb);");

    // Disabled delete button clearly indicates non-interactive wait state
    expect(DETAIL_CSS).toContain(".picker-delete-btn:disabled");
    expect(DETAIL_CSS).toContain("cursor: wait;");
  });
});
