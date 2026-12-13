// T2897: Audit tests for mobile PWA standalone mode (@media (display-mode: standalone))
// safe-area insets, overscroll-behavior, and touch-action compatibility in src/styles/chat/mobile.css.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const MOBILE_CSS_PATH = path.resolve(ROOT, "src/styles/chat/mobile.css");

function extractMediaBlock(css: string, mediaHeader: string): string {
  const startIdx = css.indexOf(mediaHeader);
  if (startIdx < 0) return "";
  const openBrace = css.indexOf("{", startIdx);
  if (openBrace < 0) return "";
  let depth = 0;
  for (let i = openBrace; i < css.length; i += 1) {
    const ch = css[i];
    if (ch === "{") depth += 1;
    else if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return css.slice(openBrace + 1, i);
      }
    }
  }
  return "";
}

describe("T2897: mobile.css standalone PWA (display-mode: standalone) rules", () => {
  const css = fs.readFileSync(MOBILE_CSS_PATH, "utf8");
  const standaloneBlock = extractMediaBlock(css, "@media (display-mode: standalone)");

  it("defines a balanced @media (display-mode: standalone) block", () => {
    expect(standaloneBlock.length).toBeGreaterThan(0);

    // Ensure overall braces in mobile.css remain balanced
    let depth = 0;
    for (const ch of css) {
      if (ch === "{") depth += 1;
      else if (ch === "}") depth -= 1;
      expect(depth).toBeGreaterThanOrEqual(0);
    }
    expect(depth).toBe(0);
  });

  it("applies all four safe-area-inset-* env() variables with 0px fallbacks", () => {
    for (const inset of [
      "env(safe-area-inset-top, 0px)",
      "env(safe-area-inset-bottom, 0px)",
      "env(safe-area-inset-left, 0px)",
      "env(safe-area-inset-right, 0px)",
    ]) {
      expect(standaloneBlock).toContain(inset);
    }
    expect(standaloneBlock).toContain("header");
    expect(standaloneBlock).toContain("footer");
    expect(standaloneBlock).toContain("#chat");
    expect(standaloneBlock).toContain(".history-drawer");
    expect(standaloneBlock).toContain(".scroll-to-bottom-btn");
  });

  it("prevents shell pull-to-refresh / bounce while keeping vertical chat scroll and back-gesture compatibility", () => {
    expect(standaloneBlock).toContain("overscroll-behavior: none;");
    expect(standaloneBlock).toContain("overscroll-behavior-y: contain;");
    expect(standaloneBlock).toContain("touch-action: pan-y;");
    expect(standaloneBlock).toContain("overscroll-behavior: contain;");
  });

  it("preserves existing mobile viewport, keyboard-open, and drawer-scroll-lock rules", () => {
    expect(css).toContain("@media (max-width: 640px)");
    expect(css).toContain("body.keyboard-open");
    expect(css).toContain("body.landscape-compact");
    expect(css).toContain("body.drawer-scroll-lock #chat");
    expect(css).toContain("touch-action: none;");
  });
});
