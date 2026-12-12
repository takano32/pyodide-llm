import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { MARKDOWN_PURIFY_CONFIG, wrapResponsiveTables } from "../../src/page/markdown.ts";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T992: Mobile Markdown table responsive scroll wrapper & cell wrapping", () => {
  it("keeps MARKDOWN_PURIFY_CONFIG strict (no raw div tag) while wrapping tables post-sanitize", () => {
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).not.toContain("div");
    expect(MARKDOWN_PURIFY_CONFIG.ALLOWED_TAGS).toContain("table");
    const mdSrc = fs.readFileSync(path.join(ROOT, "src/page/markdown.ts"), "utf8");
    expect(mdSrc).toContain("export function wrapResponsiveTables");
    expect(mdSrc).toContain('wrap.className = "md-table-wrap"');
    expect(mdSrc).toContain("wrapResponsiveTables(");
    // Safe no-op in Node when document is undefined
    const dummy = {} as DocumentFragment;
    expect(wrapResponsiveTables(dummy)).toBe(dummy);
  });

  it("styles .md-table-wrap for horizontal touch scrolling and readable cell wrapping", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.markdown\s+\.md-table-wrap\s*\{[^}]*max-width:\s*100%;[^}]*overflow-x:\s*auto;/);
    expect(css).toMatch(/\.markdown\s+\.md-table-wrap\s*>\s*table\s*\{[^}]*min-width:\s*100%;/);
    expect(css).toMatch(/\.markdown\s+:is\(th,\s*td\)\s*\{[^}]*overflow-wrap:\s*break-word;/);
  });
});
