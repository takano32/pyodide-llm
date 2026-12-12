// tests/unit/browser-compat-focus.test.ts (T2772):
// Cross-browser compatibility contract tests for focus({ preventScroll: true }).

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser focus({ preventScroll: true }) scroll-jump prevention (T2772)", () => {
  it("mobile-ui.ts and settings.ts pass { preventScroll: true } when focusing popover triggers/controls", () => {
    const mobileUi = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    const settings = fs.readFileSync(path.join(ROOT, "src/page/settings.ts"), "utf8");

    const mobileCalls = [...mobileUi.matchAll(/\.focus\(([^)]*)\)/g)];
    expect(mobileCalls.length).toBeGreaterThanOrEqual(4);
    for (const m of mobileCalls) {
      expect(m[1]).toContain("preventScroll: true");
    }

    const settingsCalls = [...settings.matchAll(/\.focus\(([^)]*)\)/g)];
    expect(settingsCalls.length).toBeGreaterThanOrEqual(1);
    for (const m of settingsCalls) {
      expect(m[1]).toContain("preventScroll: true");
    }
  });
});
