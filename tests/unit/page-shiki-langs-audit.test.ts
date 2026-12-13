import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { SHIKI_LANG_LOADERS, SHIKI_THEME_LOADERS, type ShikiThemeName } from "../../src/page/shiki-langs.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const SHIKI_LANGS_PATH = resolve(ROOT, "src/page/shiki-langs.ts");
const MARKDOWN_ENHANCE_PATH = resolve(ROOT, "src/page/markdown-enhance.ts");

function readSource(filePath: string): string {
  return readFileSync(filePath, "utf8");
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/shiki-langs.ts audit (T2062)", () => {
  it("enforces lazy-load chunking boundary with zero runtime static imports", () => {
    const src = readSource(SHIKI_LANGS_PATH);
    const code = stripComments(src);
    const enhanceCode = stripComments(readSource(MARKDOWN_ENHANCE_PATH));

    // Only type-only top-level imports are allowed.
    const topLevelImports = code.match(/^\s*import\s+[^\n]+/gm) ?? [];
    expect(topLevelImports).toHaveLength(1);
    expect(topLevelImports[0]).toMatch(/^\s*import\s+type\s+/);

    // Must never import the monolithic "shiki" bundle.
    expect(code).not.toMatch(/import\(\s*["']shiki["']\s*\)/);
    expect(code).not.toMatch(/from\s+["']shiki["']/);

    // Every theme and language entry must map 1:1 to a literal dynamic import for Vite chunk splitting.
    for (const theme of Object.keys(SHIKI_THEME_LOADERS)) {
      expect(code).toContain(`import("@shikijs/themes/${theme}")`);
    }
    for (const lang of Object.keys(SHIKI_LANG_LOADERS)) {
      expect(code).toContain(`import("@shikijs/langs/${lang}")`);
    }

    // markdown-enhance.ts loads shiki-langs.ts strictly via type-only import + dynamic import.
    expect(enhanceCode).not.toMatch(/^\s*import\s+(?!type\b)[^\n]*shiki-langs\.ts/m);
    expect(enhanceCode).toContain('import("./shiki-langs.ts")');
  });

  it("satisfies strict TypeScript hygiene without casts or suppressions", () => {
    const src = readSource(SHIKI_LANGS_PATH);
    const code = stripComments(src);

    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(code).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/[a-zA-Z0-9_)\]]!\./);
  });

  it("covers every alias target in markdown-enhance.ts and keeps keys canonical and sorted", () => {
    const enhanceCode = stripComments(readSource(MARKDOWN_ENHANCE_PATH));
    const aliasBlock = /const\s+LANG_ALIASES\s*:\s*Record<string,\s*string>\s*=\s*\{([\s\S]*?)\};/.exec(enhanceCode);
    expect(aliasBlock).not.toBeNull();

    const targets = new Set<string>();
    for (const match of (aliasBlock?.[1] ?? "").matchAll(/:\s*"([a-z0-9_+-]+)"/g)) {
      if (match[1]) targets.add(match[1]);
    }
    expect(targets.size).toBeGreaterThan(0);
    for (const target of targets) {
      expect(target in SHIKI_LANG_LOADERS).toBe(true);
    }

    const langKeys = Object.keys(SHIKI_LANG_LOADERS);
    const sortedKeys = [...langKeys].sort();
    expect(langKeys).toEqual(sortedKeys);
    for (const key of langKeys) {
      expect(key).toBe(key.toLowerCase());
    }
    // Curated language set stays compact to limit emitted chunk count.
    expect(langKeys.length).toBeGreaterThanOrEqual(10);
    expect(langKeys.length).toBeLessThanOrEqual(25);
  });

  it("resolves theme and language loaders to valid Shiki registrations on demand", async () => {
    const themes: ShikiThemeName[] = ["github-dark", "github-light"];
    expect(Object.keys(SHIKI_THEME_LOADERS).sort()).toEqual(themes);

    for (const themeName of themes) {
      const mod = await SHIKI_THEME_LOADERS[themeName]();
      expect(mod.default).toBeDefined();
      expect(mod.default.name).toBe(themeName);
    }

    const sampleLangs = ["typescript", "python", "wgsl", "json"];
    for (const lang of sampleLangs) {
      const loader = SHIKI_LANG_LOADERS[lang];
      expect(typeof loader).toBe("function");
      if (!loader) continue;
      const mod = await loader();
      expect(Array.isArray(mod.default)).toBe(true);
      expect(mod.default.length).toBeGreaterThan(0);
    }
  });
});
