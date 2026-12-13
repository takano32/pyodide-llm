import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const MESSAGES_CSS_PATH = path.resolve(import.meta.dirname, "../../src/styles/chat/messages.css");
const MESSAGES_CSS = readFileSync(MESSAGES_CSS_PATH, "utf-8");

function extractRuleBlock(css: string, selectorPrefix: string): string {
  const escaped = selectorPrefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = css.match(new RegExp(`${escaped}\\s*\\{([^}]*)\\}`));
  if (!match) {
    throw new Error(`Missing CSS rule block for selector: ${selectorPrefix}`);
  }
  return match[1];
}

describe("T2899: narrow-viewport wrapping for message metadata rows (messages.css)", () => {
  it("constrains .message flex column width so metadata cannot force horizontal overflow", () => {
    const rule = extractRuleBlock(MESSAGES_CSS, ".message");
    expect(rule).toMatch(/display:\s*flex/);
    expect(rule).toMatch(/flex-direction:\s*column/);
    expect(rule).toMatch(/min-width:\s*0/);
    expect(rule).toMatch(/max-width:\s*100%/);
  });

  it("enables wrap-safe overflow and readable line-height on .meta and its children", () => {
    const metaRule = extractRuleBlock(MESSAGES_CSS, ".meta");
    expect(metaRule).toMatch(/min-width:\s*0/);
    expect(metaRule).toMatch(/max-width:\s*100%/);
    expect(metaRule).toMatch(/overflow-wrap:\s*anywhere/);
    expect(metaRule).toMatch(/line-height:\s*1\.4/);
    expect(metaRule).not.toMatch(/white-space:\s*nowrap/);

    const summaryRule = extractRuleBlock(MESSAGES_CSS, ".meta > summary, #load > summary");
    expect(summaryRule).toMatch(/min-width:\s*0/);
    expect(summaryRule).toMatch(/overflow-wrap:\s*anywhere/);

    const detailBodyRule = extractRuleBlock(MESSAGES_CSS, ".meta > div, #load-stats > div");
    expect(detailBodyRule).toMatch(/min-width:\s*0/);
    expect(detailBodyRule).toMatch(/overflow-wrap:\s*anywhere/);
  });

  it("configures .meta-line with flex-wrap, row/column gap, and shrinkable children", () => {
    const metaLineRule = extractRuleBlock(MESSAGES_CSS, ".meta-line");
    expect(metaLineRule).toMatch(/display:\s*flex/);
    expect(metaLineRule).toMatch(/flex-wrap:\s*wrap/);
    expect(metaLineRule).toMatch(/(?:^|[\s;])gap:\s*0\.2em\s+0\.35em/);
    expect(metaLineRule).toMatch(/min-width:\s*0/);
    expect(metaLineRule).toMatch(/max-width:\s*100%/);
    expect(metaLineRule).toMatch(/overflow-wrap:\s*anywhere/);
    expect(metaLineRule).not.toMatch(/white-space:\s*nowrap/);

    const metaChildRule = extractRuleBlock(MESSAGES_CSS, ".meta-line > .meta");
    expect(metaChildRule).toMatch(/min-width:\s*0/);
    expect(metaChildRule).toMatch(/max-width:\s*100%/);

    const seedBesideRule = extractRuleBlock(MESSAGES_CSS, ".meta-line > .seed-beside");
    expect(seedBesideRule).toMatch(/min-width:\s*0/);
    expect(seedBesideRule).toMatch(/max-width:\s*100%/);
    expect(seedBesideRule).toMatch(/overflow-wrap:\s*anywhere/);
  });

  it("includes narrow mobile viewport adjustments at max-width: 480px", () => {
    const mediaMatch = MESSAGES_CSS.match(
      /@media\s*\(max-width:\s*480px\)\s*\{([\s\S]*?\n)\}/,
    );
    expect(mediaMatch).not.toBeNull();
    const mediaBody = mediaMatch ? mediaMatch[1] : "";
    expect(mediaBody).toMatch(/\.meta,\s*\.meta-line\s*\{[^}]*line-height:\s*1\.45/);
    expect(mediaBody).toMatch(/\.meta-line\s*\{[^}]*gap:\s*0\.25em\s+0\.4em/);
    expect(mediaBody).toMatch(/\.meta > div\s*\{[^}]*padding-left:\s*0\.8em/);
  });
});
