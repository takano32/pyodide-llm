import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { shouldCloseLoadStatsOnEvent } from "../../src/page/mobile-ui.ts";
import { readCssBundle } from "../lib/read-css.ts";

const ROOT = path.resolve(import.meta.dirname, "../..");

describe("T989: Mobile #status tap -> accessible #load-stats popover & outside-tap close", () => {
  it("closes #load on Escape or outside tap only when open", () => {
    expect(shouldCloseLoadStatsOnEvent({ isOpen: true, key: "Escape" })).toBe(true);
    expect(shouldCloseLoadStatsOnEvent({ isOpen: true, key: "Enter" })).toBe(false);
    expect(shouldCloseLoadStatsOnEvent({ isOpen: false, key: "Escape" })).toBe(false);
    expect(shouldCloseLoadStatsOnEvent({ isOpen: true, targetInsideLoad: false })).toBe(true);
    expect(shouldCloseLoadStatsOnEvent({ isOpen: true, targetInsideLoad: true })).toBe(false);
    expect(shouldCloseLoadStatsOnEvent({ isOpen: false, targetInsideLoad: false })).toBe(false);
  });

  it("wires aria-expanded, aria-controls, outside pointerdown, and Escape close in mobile-ui.ts and main.ts", () => {
    const mobileUi = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(mobileUi).toContain("export function mountLoadStatsPopover");
    expect(mobileUi).toContain('aria-controls", "load-stats"');
    expect(mobileUi).toContain("aria-expanded");
    const mainTs = fs.readFileSync(path.join(ROOT, "src/page/main.ts"), "utf8");
    expect(mainTs).toContain("mountLoadStatsPopover()");
  });

  it("styles #load[open] > #load-stats as a floating bounded popover card on narrow viewports", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toMatch(/#load\[open\]\s*>\s*#load-stats\s*\{[\s\S]*?position:\s*absolute;/);
    expect(css).toMatch(/#load\[open\]\s*>\s*#load-stats\s*\{[\s\S]*?overscroll-behavior:\s*contain;/);
    expect(css).toMatch(/#load\[open\]\s*\{\s*overflow:\s*visible;\s*\}/);
  });
});
