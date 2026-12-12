import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T991: Mobile KaTeX .katex-display overflow prevention & smooth horizontal scroll", () => {
  it("constrains .katex-display and .katex-block with max-width: 100% and overflow-x: auto", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(
      /\.markdown\s+\.katex-block,\s*\.markdown\s+\.katex-display\s*\{[^}]*max-width:\s*100%;[^}]*overflow-x:\s*auto;[^}]*overflow-y:\s*hidden;/,
    );
    expect(css).toMatch(/\.markdown\s+\.katex-display\s*\{[^}]*-webkit-overflow-scrolling:\s*touch;/);
  });

  it("emits .katex-block and .katex-inline wrappers in markdown-enhance.ts", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/markdown-enhance.ts"), "utf8");
    expect(src).toContain('"katex-block"');
    expect(src).toContain('"katex-inline"');
    expect(src).toContain("displayMode: isBlock");
  });
});
