import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T990: Mobile long code-block horizontal scroll & sticky copy button (>= 36px)", () => {
  it("styles .code-copy-btn with position: sticky and >= 36px tap target", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.markdown\s+\.code-toolbar\s*\{[^}]*position:\s*sticky;/);
    expect(css).toMatch(/\.markdown\s+\.code-copy-btn\s*\{[^}]*position:\s*sticky;[^}]*right:\s*6px;/);
    expect(css).toMatch(/\.markdown\s+\.code-copy-btn\s*\{[^}]*min-width:\s*36px;[^}]*min-height:\s*36px;/);
    expect(css).toMatch(/\.markdown\s+pre\s*\{[^}]*overflow-x:\s*auto;[^}]*max-width:\s*100%;/);
  });

  it("wires attachCodeCopyButtons in draw.ts and exposes en/ja i18n copy keys", () => {
    const drawTs = fs.readFileSync(path.join(ROOT, "src/page/draw.ts"), "utf8");
    expect(drawTs).toContain("export function attachCodeCopyButtons");
    expect(drawTs).toContain("attachCodeCopyButtons(element);");
    expect(drawTs).toContain("code-block-wrap");
    expect(drawTs).toContain("code-copy-btn");

    const en = fs.readFileSync(path.join(ROOT, "src/page/locales/en.ts"), "utf8");
    const ja = fs.readFileSync(path.join(ROOT, "src/page/locales/ja.ts"), "utf8");
    for (const key of ['"code.copy"', '"code.copied"', '"code.copyFailed"']) {
      expect(en).toContain(key);
      expect(ja).toContain(key);
    }
  });
});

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

describe("T995: Mobile attachment chip rows horizontal scroll & >= 36px delete buttons", () => {
  it("keeps #rag-bar, #audio-attach-bar, and #vision in single-row horizontal scroll on mobile", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(
      /#rag-bar\[data-has-items="true"\],\s*#audio-attach-bar\[data-has-items="true"\],\s*#vision\[data-has-items="true"\]\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/,
    );
    expect(css).toMatch(/\.rag-doc-list,\s*\.image-previews\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/);
  });

  it("guarantees >= 36x36px touch targets for all individual remove buttons", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(
      /\.rag-chip-remove,\s*\.audio-remove-btn,\s*#image-clear,\s*\.image-thumb-actions\s+button\s*\{[^}]*min-width:\s*36px;[^}]*min-height:\s*36px;/,
    );
  });
});

describe("T997: Mobile ModelPicker horizontal-scrolling filter chips & compact list density", () => {
  it("keeps picker shelf and filter chip rows horizontally scrollable with snap and >= 36px targets", () => {
    const css = readCssBundle("src/styles/picker.css");
    expect(css).toMatch(/\.picker-chips-row\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;[^}]*scroll-snap-type:\s*x\s+proximity;/);
    expect(css).toMatch(/\.picker-shelf-chip,\s*\.picker-chip\s*\{[^}]*min-height:\s*36px;/);
    expect(css).toMatch(/\.picker-meta-controls\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/);
  });

  it("compacts picker list padding and row spacing on <= 640px for higher above-the-fold model density", () => {
    const css = readCssBundle("src/styles/picker.css");
    expect(css).toMatch(/@media\s*\(max-width:\s*640px\)[\s\S]*?\.picker-list\s*\{[^}]*padding:\s*0\.45rem\s+0\.6rem;/);
  });
});

describe("T999: Landscape safe-area-inset-left/right support for notch / Dynamic Island devices", () => {
  it("applies safe-area-inset-left and safe-area-inset-right with 0px fallback across #chat, header, footer, .sheet, and .history-drawer", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.sheet\s*\{[^}]*env\(safe-area-inset-right,\s*0px\)[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/body\.landscape-compact\s+#chat\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)[^}]*env\(safe-area-inset-right,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?#chat\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?\.history-drawer\s*\{[^}]*env\(safe-area-inset-left,\s*0px\)/);
    expect(css).toMatch(/@media\s*\(orientation:\s*landscape\)[\s\S]*?\.scroll-to-bottom-btn\s*\{[^}]*env\(safe-area-inset-right,\s*0px\)/);
  });
});
