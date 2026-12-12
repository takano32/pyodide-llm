import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { detectBranchSwipeDirection } from "../../src/page/branches.ts";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T996: Mobile #branch-bar >= 36px touch targets & swipe branch switching", () => {
  it("classifies horizontal swipes into prev (-1), next (+1), and ignores short/vertical gestures", () => {
    expect(detectBranchSwipeDirection(60, 5)).toBe(-1);
    expect(detectBranchSwipeDirection(-60, -8)).toBe(1);
    expect(detectBranchSwipeDirection(20, 0)).toBe(0);
    expect(detectBranchSwipeDirection(50, 50)).toBe(0);
    expect(detectBranchSwipeDirection(-45, 40)).toBe(0);
  });

  it("styles .branch-bar buttons with >= 36x36px touch targets and wires passive touch listeners", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/\.branch-bar\s+button\s*\{[^}]*min-width:\s*36px;[^}]*min-height:\s*36px;/);
    expect(css).toMatch(/\.branch-bar\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*overflow-x:\s*auto;/);
    const brSrc = fs.readFileSync(path.join(ROOT, "src/page/branches.ts"), "utf8");
    expect(brSrc).toContain("detectBranchSwipeDirection");
    expect(brSrc).toContain('addEventListener("touchstart"');
    expect(brSrc).toContain('addEventListener("touchend"');
  });
});
