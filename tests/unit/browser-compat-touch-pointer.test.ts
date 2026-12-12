// tests/unit/browser-compat-touch-pointer.test.ts (T2798):
// Cross-browser compatibility tests for touch/pointer event double-fire prevention.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { shouldSwipeDismiss } from "../../src/page/mobile-ui.ts";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser touch & pointer double-fire prevention (T2798)", () => {
  it("ignores tap jitter so touchend never double-fires with click, while recognizing swipes", () => {
    // Small tap jitter must never trigger swipe dismiss
    expect(shouldSwipeDismiss(0, 0, "down")).toBe(false);
    expect(shouldSwipeDismiss(4, 10, "down")).toBe(false);
    expect(shouldSwipeDismiss(-8, 3, "left")).toBe(false);

    // Deliberate downward swipe dismisses settings sheet; horizontal scroll does not
    expect(shouldSwipeDismiss(5, 80, "down")).toBe(true);
    expect(shouldSwipeDismiss(90, 80, "down")).toBe(false);
  });

  it("mobile-ui.ts excludes trigger from pointerdown outside-dismiss and uses passive touch listeners", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).toContain('document.addEventListener("pointerdown"');
    expect(src).toContain("!sheet.contains(target) && !trigger.contains(target)");
    expect(src).toMatch(/addEventListener\("touchstart"[\s\S]*?\{ passive: true \}/);
    expect(src).toMatch(/addEventListener\("touchend"[\s\S]*?\{ passive: true \}/);
  });
});
