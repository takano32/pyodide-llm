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
