import { readdirSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { getLoadedShikiLanguages, highlightCodeToHtml } from "../../src/page/markdown-enhance.ts";
import { SHIKI_LANG_LOADERS, SHIKI_THEME_LOADERS } from "../../src/page/shiki-langs.ts";

describe("T1021: Shiki per-language & per-theme lazy loading", () => {
  it("never modulepreloads any Shiki grammar, engine, or theme chunk in dist/index.html", () => {
    const html = readFileSync("dist/index.html", "utf8");
    const preloads = [...html.matchAll(/<link\s+rel="modulepreload"[^>]*href="([^"]+)"/g)].map((m) => m[1]);
    for (const href of preloads) {
      expect(href).not.toMatch(/shiki-|engine-javascript|markdown-enhance|github-dark|github-light/);
    }
    const astroFiles = readdirSync("dist/_astro");
    expect(astroFiles.some((f) => /^shiki-typescript\..*\.js$/.test(f))).toBe(true);
    expect(astroFiles.some((f) => /^shiki-python\..*\.js$/.test(f))).toBe(true);
  });

  it("loads only the requested language grammar and theme on demand", async () => {
    expect(Object.keys(SHIKI_THEME_LOADERS)).toEqual(["github-dark", "github-light"]);
    expect(Object.keys(SHIKI_LANG_LOADERS).length).toBeGreaterThanOrEqual(15);
    const html = await highlightCodeToHtml('{"ok": true}', "json");
    expect(html).toContain("<pre");
    const loaded = getLoadedShikiLanguages();
    expect(loaded.has("json")).toBe(true);
    expect(loaded.has("typescript")).toBe(false);
    expect(loaded.has("python")).toBe(false);
  });
});
