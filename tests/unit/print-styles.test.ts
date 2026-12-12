// tests/unit/print-styles.test.ts (T1480):
// Unit tests verifying @media print stylesheet for clean conversation log printing/PDF export.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);
const CHAT_CSS = path.join(ROOT, "src/styles/chat.css");
const PRINT_CSS = path.join(ROOT, "src/styles/chat/print.css");

describe("Print stylesheet for conversation logs (T1480)", () => {
  it("src/styles/chat.css imports ./chat/print.css", () => {
    const chatCss = fs.readFileSync(CHAT_CSS, "utf8");
    expect(chatCss).toMatch(/@import\s+["']\.\/chat\/print\.css["'];/);
  });

  it("src/styles/chat/print.css defines @media print with white background, dark text, and visible overflow", () => {
    const printCss = fs.readFileSync(PRINT_CSS, "utf8");
    expect(printCss).toContain("@media print");
    expect(printCss).toContain("background: #fff;");
    expect(printCss).toContain("color: #000;");
    expect(printCss).toContain("overflow: visible;");
    expect(printCss).toContain("height: auto;");
  });

  it("hides header, composer, settings, history, popovers, and interactive chrome in print", () => {
    const printCss = fs.readFileSync(PRINT_CSS, "utf8");
    expect(printCss).toContain("display: none !important;");
    for (const selector of [
      "header",
      "form",
      "#composer",
      ".composer",
      "#settings",
      "#history-drawer",
      ".history-host",
      ".shortcuts-modal",
      ".github-corner",
      ".branch-bar",
      ".audio-attach-bar",
      "[popover]",
      "button.copy",
    ]) {
      expect(printCss, `Missing hidden selector: ${selector}`).toContain(selector);
    }
  });

  it("wraps code blocks cleanly and avoids breaking pre blocks across pages", () => {
    const printCss = fs.readFileSync(PRINT_CSS, "utf8");
    expect(printCss).toContain("white-space: pre-wrap;");
    expect(printCss).toContain("overflow-wrap: anywhere;");
    expect(printCss).toContain("word-break: break-word;");
    expect(printCss).toContain("break-inside: avoid;");
    expect(printCss).toContain("page-break-inside: avoid;");
    expect(printCss).toContain("border: 1px solid #ccc;");
  });
});
