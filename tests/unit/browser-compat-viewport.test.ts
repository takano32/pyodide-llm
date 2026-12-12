// tests/unit/browser-compat-viewport.test.ts (T2770):
// Cross-browser compatibility tests for CSS 100dvh and visualViewport synchronization.

import { readCssBundle } from "../lib/read-css.ts";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { computeViewportKeyboardState } from "../../src/page/mobile-ui.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser 100dvh and visualViewport sync (T2770)", () => {
  it("iOS Safari visualViewport shrink sets appHeightPx and keyboardOpen without double-shrinking", () => {
    const state = computeViewportKeyboardState({
      innerWidth: 390,
      innerHeight: 844,
      visualWidth: 390,
      visualHeight: 492,
      visualScale: 1,
      promptFocused: true,
    });
    expect(state.appHeightPx).toBe(492);
    expect(state.keyboardOpen).toBe(true);
    expect(state.isPinchZoomed).toBe(false);
  });

  it("pinch-zoom ignores visualViewport shrink so layout does not collapse", () => {
    const state = computeViewportKeyboardState({
      innerWidth: 390,
      innerHeight: 844,
      visualWidth: 195,
      visualHeight: 422,
      visualScale: 2.0,
      promptFocused: false,
    });
    expect(state.isPinchZoomed).toBe(true);
    expect(state.appHeightPx).toBe(844);
    expect(state.keyboardOpen).toBe(false);
    expect(state.landscapeCompact).toBe(false);
  });

  it("idle landscape mobile (667x375) classifies landscapeCompact without false keyboardOpen", () => {
    const state = computeViewportKeyboardState({
      innerWidth: 667,
      innerHeight: 375,
      visualWidth: 667,
      visualHeight: 375,
      visualScale: 1,
      promptFocused: false,
    });
    expect(state.landscapeCompact).toBe(true);
    expect(state.keyboardOpen).toBe(false);
  });

  it("falls back cleanly to innerWidth/innerHeight when visualViewport is unavailable", () => {
    const state = computeViewportKeyboardState({
      innerWidth: 1280,
      innerHeight: 800,
      promptFocused: false,
    });
    expect(state.appHeightPx).toBe(800);
    expect(state.keyboardOpen).toBe(false);
  });

  it("chat.css uses var(--app-height, 100dvh) with 100% baseline fallback", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toContain("html, body { height: 100%;");
    expect(css).toContain("height: var(--app-height, 100dvh);");
    expect(css).toContain("max-height: var(--app-height, 100dvh);");
  });
});
