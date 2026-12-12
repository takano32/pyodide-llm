import { describe, expect, it } from "vitest";
import { hasActiveTextSelection, shouldSuppressTouchGesture } from "../../src/page/mobile-ui.ts";
import { readCssBundle } from "../lib/read-css.ts";

describe("T1000: mobile text selection & touch gesture conflict guard", () => {
  it("detects non-empty active text selections safely", () => {
    expect(hasActiveTextSelection(() => ({ toString: () => "selected text" }))).toBe(true);
    expect(hasActiveTextSelection(() => ({ toString: () => "   " }))).toBe(false);
    expect(hasActiveTextSelection(() => null)).toBe(false);
    expect(
      hasActiveTextSelection(() => {
        throw new Error("denied");
      }),
    ).toBe(false);
  });

  it("suppresses custom swipe gestures during text selection, multi-touch, or editable focus", () => {
    expect(shouldSuppressTouchGesture({ hasSelection: true })).toBe(true);
    expect(shouldSuppressTouchGesture({ hasSelection: false, isMultiTouch: true })).toBe(true);
    expect(shouldSuppressTouchGesture({ hasSelection: false, targetEditable: true })).toBe(true);
    expect(shouldSuppressTouchGesture({ hasSelection: false, isMultiTouch: false, targetEditable: false })).toBe(false);
  });

  it("enables text selection on chat bubbles and disables selection on overlay buttons", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.bubble\s*\{[^}]*user-select:\s*text/);
    expect(css).toMatch(/\.bubble\s*\{[^}]*-webkit-touch-callout:\s*default/);
    expect(css).toMatch(/\.code-copy-btn,\s*\.scroll-to-bottom-btn,\s*#cancel-load\s*\{[^}]*user-select:\s*none/);
  });
});
