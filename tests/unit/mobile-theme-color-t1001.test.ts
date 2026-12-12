import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  resolveThemeColor,
  THEME_COLOR_DARK,
  THEME_COLOR_LIGHT,
} from "../../src/page/mobile-ui.ts";

describe("T1001: prefers-color-scheme and manual theme-color sync", () => {
  it("resolves theme-color from explicit data-theme or prefers-color-scheme", () => {
    expect(resolveThemeColor(null, false)).toBe(THEME_COLOR_LIGHT);
    expect(resolveThemeColor(null, true)).toBe(THEME_COLOR_DARK);
    expect(resolveThemeColor("auto", true)).toBe(THEME_COLOR_DARK);
    expect(resolveThemeColor("light", true)).toBe(THEME_COLOR_LIGHT);
    expect(resolveThemeColor("dark", false)).toBe(THEME_COLOR_DARK);
  });

  it("declares light/dark media theme-color meta tags in index.html and data-theme overrides in tokens.css", () => {
    const html = readFileSync("index.html", "utf8");
    expect(html).toContain(`content="${THEME_COLOR_LIGHT}" media="(prefers-color-scheme: light)"`);
    expect(html).toContain(`content="${THEME_COLOR_DARK}" media="(prefers-color-scheme: dark)"`);
    const tokens = readFileSync("src/styles/tokens.css", "utf8");
    expect(tokens).toContain(':root[data-theme="light"]');
    expect(tokens).toContain(':root[data-theme="dark"]');
  });
});
