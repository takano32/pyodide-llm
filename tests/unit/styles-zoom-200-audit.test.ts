// tests/unit/styles-zoom-200-audit.test.ts (T2099):
// Audit & contract tests for src/styles/chat.css, src/styles/chat/*.css, and src/styles/tokens.css
// verifying 200% system font-size zoom safety (relative rem/em sizing, flexible min-height/overflow,
// word-wrapping, and zero clipped fixed-pixel heights on text containers).
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const CHAT_CSS_DIR = "src/styles/chat";
const CHAT_CSS_FILES = readdirSync(CHAT_CSS_DIR)
  .filter((name) => name.endsWith(".css"))
  .sort()
  .map((name) => path.join(CHAT_CSS_DIR, name));

const ALL_STYLESHEETS = ["src/styles/tokens.css", "src/styles/chat.css", ...CHAT_CSS_FILES] as const;

// Non-text chrome/icon/track/thumbnail/dot selectors where fixed px height is intentional and safe at 200% zoom
const ALLOWED_FIXED_PX_HEIGHT_SELECTORS = [
  /^\.ribbon\b/,
  /^\.github-corner\s+svg$/,
  /^(header\s+)?\.open$/,
  /^#settings-open$/,
  /^#settings-open\.changed::after$/,
  /^#attach-open$/,
  /^#attach-open\.changed::after$/,
  /^#run$/,
  /^#voice-mic$/,
  /^progress$/,
  /^\.context-meter-track$/,
  /^\.image-thumb$/,
  /divider|sep|rule/i,
] as const;

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function readStyle(filePath: string): string {
  return readFileSync(filePath, "utf-8");
}

type CssBlock = {
  selector: string;
  body: string;
};

/** Lightweight CSS rule extractor that descends into @media/@supports blocks and yields leaf selector+body pairs. */
function extractRuleBlocks(css: string): CssBlock[] {
  const clean = stripCssComments(css);
  const blocks: CssBlock[] = [];

  const scan = (input: string): void => {
    let i = 0;
    while (i < input.length) {
      const open = input.indexOf("{", i);
      if (open === -1) break;
      const header = input.slice(i, open).trim();
      let depth = 1;
      let j = open + 1;
      while (j < input.length && depth > 0) {
        if (input[j] === "{") depth += 1;
        else if (input[j] === "}") depth -= 1;
        j += 1;
      }
      const inner = input.slice(open + 1, j - 1);
      if (header.startsWith("@media") || header.startsWith("@supports")) {
        scan(inner);
      } else if (!header.startsWith("@keyframes")) {
        // Strip leading at-rule statements like @import before the selector
        const selector = header.replace(/^[\s\S]*;\s*/, "").trim();
        if (selector) blocks.push({ selector, body: inner });
      }
      i = j;
    }
  };

  scan(clean);
  return blocks;
}

describe("Chat & token stylesheets 200% system font-size zoom audit (T2099)", () => {
  it("loads tokens.css and all modular chat stylesheets from src/styles/chat.css", () => {
    const entry = readStyle("src/styles/chat.css");
    expect(entry).toContain('@import "./tokens.css";');
    for (const part of ["base.css", "messages.css", "composer.css", "drawer.css", "panels.css", "mobile.css", "print.css"]) {
      expect(entry, `chat.css missing ${part}`).toContain(`@import "./chat/${part}";`);
    }
    expect(CHAT_CSS_FILES.length).toBeGreaterThanOrEqual(7);
  });

  it("uses exclusively relative rem/em font sizes (zero fixed px/pt font-size declarations) and never locks root font-size", () => {
    let relativeFontSizeCount = 0;

    for (const file of ALL_STYLESHEETS) {
      const clean = stripCssComments(readStyle(file));
      const fixedMatches = clean.match(/font-size\s*:\s*[0-9]+(?:\.[0-9]+)?(?:px|pt|cm|mm|in)\b/gi) ?? [];
      expect(fixedMatches, `${file} must not declare fixed px/pt font-size`).toEqual([]);

      const relMatches = clean.match(/font-size\s*:\s*[0-9]+(?:\.[0-9]+)?(?:rem|em|%)\b/gi) ?? [];
      relativeFontSizeCount += relMatches.length;

      // Root elements (:root, html, body) must not clamp root font-size to pixels
      for (const block of extractRuleBlocks(clean)) {
        if (/^(:root|html|body)(\s*,\s*(:root|html|body))*$/.test(block.selector)) {
          expect(block.body, `${file} ${block.selector} must not fix font-size`).not.toMatch(/font-size\s*:\s*[0-9]+px/i);
        }
      }
    }

    expect(relativeFontSizeCount).toBeGreaterThan(20);
  });

  it("never sets fixed px heights on text containers (only on non-text icons, tracks, thumbnails, dividers, or dots)", () => {
    const violations: string[] = [];

    for (const file of ALL_STYLESHEETS) {
      for (const block of extractRuleBlocks(readStyle(file))) {
        // Match explicit `height: Npx` (excluding min-height / max-height / line-height)
        const hasFixedPxHeight = /(?:^|[;\s])height\s*:\s*([0-9]+(?:\.[0-9]+)?)px\b/i.exec(block.body);
        if (!hasFixedPxHeight) continue;

        const pxValue = Number(hasFixedPxHeight[1]);
        // Hairline 1px rules/dividers are decorative, not text containers
        if (pxValue <= 1) continue;

        const selectors = block.selector.split(",").map((s) => s.trim());
        const allAllowed = selectors.every((sel) =>
          ALLOWED_FIXED_PX_HEIGHT_SELECTORS.some((re) => re.test(sel)),
        );
        if (!allAllowed) {
          violations.push(`${file} -> ${block.selector} { height: ${pxValue}px }`);
        }
      }
    }

    expect(violations, "Unexpected fixed px height on potential text container").toEqual([]);
  });

  it("enforces overflow-wrap/word-break, flexible wrapping, and em-scaled heights on text & composer containers", () => {
    const base = readStyle("src/styles/chat/base.css");
    const messages = readStyle("src/styles/chat/messages.css");
    const composer = readStyle("src/styles/chat/composer.css");
    const drawer = readStyle("src/styles/chat/drawer.css");
    const panels = readStyle("src/styles/chat/panels.css");

    // Unitless body line-height and wrapping header
    expect(base).toMatch(/body\s*\{[^}]*line-height:\s*1\.6/);
    expect(base).toMatch(/header\s*\{[^}]*flex-wrap:\s*wrap/);
    expect(base).toMatch(/\.models\s*\{[^}]*min-width:\s*0/);

    // Chat bubbles, chips, tables, and status line wrap and expand cleanly at 200% zoom
    expect(messages).toMatch(/\.bubble\s*\{[^}]*overflow-wrap:\s*anywhere/);
    expect(messages).toMatch(/\.bubble\s*\{[^}]*max-width:\s*100%/);
    expect(messages).toMatch(/\.intro-chip\s*\{[^}]*min-height:\s*32px/);
    expect(messages).toMatch(/\.intro-chip\s*\{[^}]*overflow-wrap:\s*anywhere/);
    expect(messages).toMatch(/\.markdown\s*:is\(th,\s*td\)\s*\{[^}]*overflow-wrap:\s*break-word/);
    expect(messages).toMatch(/#status\s*\{[^}]*min-height:\s*1\.4em/);

    // Composer input scales max-height in em and scrolls instead of clipping; sheets scroll vertically
    expect(composer).toMatch(/#prompt\s*\{[^}]*max-height:\s*calc\(7\.5em\s*\+\s*12px\)/);
    expect(composer).toMatch(/#prompt\s*\{[^}]*overflow-y:\s*auto/);
    expect(composer).toMatch(/\.sheet\s*\{[^}]*overflow-y:\s*auto/);

    // Error action bar wraps cleanly; preformatted code/RAG/support blocks scroll or wrap
    expect(drawer).toMatch(/\.error-actions\s*\{[^}]*flex-wrap:\s*wrap/);
    expect(panels).toMatch(/\.code-card-section\s+pre\s*\{[^}]*overflow:\s*auto/);
    expect(panels).toMatch(/\.rag-preview-body\s*\{[^}]*overflow:\s*auto/);
  });

  it("keeps src/styles/tokens.css theme and forced-colors tokens independent of fixed typography sizes", () => {
    const tokens = readStyle("src/styles/tokens.css");
    expect(tokens).toContain(":root {");
    expect(tokens).toContain("@media (prefers-color-scheme: dark)");
    expect(tokens).toContain("@media (forced-colors: active)");
    expect(tokens).toContain(':root[data-theme="light"]');
    expect(tokens).toContain(':root[data-theme="dark"]');
    expect(stripCssComments(tokens)).not.toMatch(/font-size\s*:/i);
  });
});
