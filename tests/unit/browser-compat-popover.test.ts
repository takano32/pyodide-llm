// tests/unit/browser-compat-popover.test.ts (T2769):
// Cross-browser compatibility contract tests for Popover API (`popover`, `:popover-open`, `beforetoggle`, fallback).

import { readCssBundle } from "../lib/read-css.ts";
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

describe("Cross-browser Popover API compatibility (T2769)", () => {
  it("index.html declares popover sheets with matching popovertarget / aria-controls attributes", () => {
    const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
    expect(html).toMatch(/id="settings"[^>]*\bpopover\b/);
    expect(html).toMatch(/id="repository"[^>]*\bpopover\b/);
    expect(html).toMatch(/id="attach-sheet"[^>]*\bpopover\b/);
    expect(html).toMatch(/id="settings-open"[^>]*popovertarget="settings"[^>]*aria-controls="settings"/);
    expect(html).toMatch(/id="attach-open"[^>]*popovertarget="attach-sheet"[^>]*aria-controls="attach-sheet"/);
  });

  it("mobile-ui.ts guards showPopover/hidePopover and wraps :popover-open checks in try/catch", () => {
    const src = fs.readFileSync(path.join(ROOT, "src/page/mobile-ui.ts"), "utf8");
    expect(src).toContain('typeof el.showPopover === "function" && typeof el.hidePopover === "function"');
    expect(src).toContain('sheet.dataset.popoverFallback = "true"');
    const matches = [...src.matchAll(/\.matches\(":popover-open"\)/g)];
    expect(matches.length).toBeGreaterThanOrEqual(3);
    for (const m of matches) {
      const before = src.slice(Math.max(0, (m.index ?? 0) - 240), m.index ?? 0);
      expect(before).toContain("try {");
    }
  });

  it("chat.css provides fallback open/closed styles for browsers without native Popover API", () => {
    const css = readCssBundle("src/styles/chat.css");
    expect(css).toContain('.sheet[data-popover-fallback="true"]:not([data-open="true"])');
    expect(css).toContain('.sheet[data-popover-fallback="true"][data-open="true"]');
  });

  it("beforetoggle listeners are wired for settings, repository, and attach-sheet", () => {
    for (const rel of ["src/page/mobile-ui.ts", "src/page/settings.ts", "src/page/choose.ts", "src/page/main.ts"]) {
      const src = fs.readFileSync(path.join(ROOT, rel), "utf8");
      expect(src).toContain('addEventListener("beforetoggle"');
    }
  });
});
