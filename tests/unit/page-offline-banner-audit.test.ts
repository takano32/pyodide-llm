// T2016: Audit & contract unit tests for src/page/components/OfflineBanner.tsx
// covering accessibility, mobile 375px CSS, lazy-load boundary, offline/online state,
// i18n copy, and strict TypeScript compliance.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const COMPONENT_PATH = path.resolve(ROOT, "src/page/components/OfflineBanner.tsx");
const DRAWER_CSS_PATH = path.resolve(ROOT, "src/styles/chat/drawer.css");
const PANELS_CSS_PATH = path.resolve(ROOT, "src/styles/chat/panels.css");
const PRINT_CSS_PATH = path.resolve(ROOT, "src/styles/chat/print.css");

const SOURCE = fs.readFileSync(COMPONENT_PATH, "utf8");
const DRAWER_CSS = fs.readFileSync(DRAWER_CSS_PATH, "utf8");
const PANELS_CSS = fs.readFileSync(PANELS_CSS_PATH, "utf8");
const PRINT_CSS = fs.readFileSync(PRINT_CSS_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("OfflineBanner.tsx strict TypeScript & lazy-load boundary (T2016)", () => {
  it("contains zero any, @ts-ignore/@ts-expect-error, type casts, or non-null assertions", () => {
    const clean = stripComments(SOURCE);
    expect(clean).not.toMatch(/:\s*any\b/);
    expect(clean).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(clean).not.toMatch(/\w+!\./);
    expect(clean).not.toMatch(/\w+!\)/);
  });

  it("stays lightweight at the page shell boundary without importing runtime/WASM/GPU modules", () => {
    const imports = Array.from(SOURCE.matchAll(/^import\s+.*?from\s+["']([^"']+)["'];/gm)).map((m) => m[1]);
    expect(imports).toEqual(["preact", "preact/hooks", "../offline.ts", "../store.ts"]);
    for (const spec of imports) {
      expect(spec).not.toContain("runtime/");
      expect(spec).not.toContain("pyodide");
      expect(spec).not.toContain("gpu");
    }
  });
});

describe("OfflineBanner.tsx accessibility & offline/online state contracts (T2016)", () => {
  it("declares live-region semantics (role='status', aria-live='polite') and accessible controls", () => {
    expect(SOURCE).toContain('id="offline-banner"');
    expect(SOURCE).toContain('class="offline-banner"');
    expect(SOURCE).toContain('role="status"');
    expect(SOURCE).toContain('aria-live="polite"');
    expect(SOURCE).toContain('data-offline="true"');
    expect(SOURCE).toContain('<span class="offline-banner-dot" aria-hidden="true" />');
    expect(SOURCE).toContain('type="button"');
    expect(SOURCE).toContain('data-offline-filter-btn="1"');
  });

  it("manages offline listener lifecycle, online early-return, safe trigger click, and null anchor guard", () => {
    expect(SOURCE).toContain("useEffect(() => attachOfflineListener(), []);");
    expect(SOURCE).toContain("if (!isOffline.value) return null;");
    expect(SOURCE).toContain("const keptCount = keptModelIds.value.size;");
    expect(SOURCE).toContain("window.dispatchEvent(new Event(OFFLINE_KEPT_FILTER_EVENT));");
    expect(SOURCE).toContain("if (trigger instanceof HTMLButtonElement && !trigger.disabled)");
    expect(SOURCE).toContain("export function mountOfflineBanner(anchor: HTMLElement | null): void");
    expect(SOURCE).toContain("if (!anchor) return;");
  });

  it("provides localized Japanese copy for both cached-model and empty-cache offline states", () => {
    expect(SOURCE).toContain("オフラインモード — キャッシュ済みモデルのみ利用可能（保存済み: ${keptCount} 件）");
    expect(SOURCE).toContain("オフラインモード — ローカルファイルを開くか、オンラインでモデルを保存してください");
    expect(SOURCE).toContain("保存済みモデルを選ぶ");
  });
});

describe("OfflineBanner mobile 375px, contrast, and print CSS contracts (T2016)", () => {
  it("defines flex layout in drawer.css, 44px mobile touch target & high-contrast border in panels.css, and print hiding", () => {
    expect(DRAWER_CSS).toMatch(/\.offline-banner\s*\{[\s\S]*?display:\s*flex;/);
    expect(DRAWER_CSS).toMatch(/\.offline-banner-dot\s*\{[\s\S]*?flex-shrink:\s*0;/);
    expect(DRAWER_CSS).toMatch(/\.offline-banner-text\s*\{[\s\S]*?flex:\s*1;/);

    expect(PANELS_CSS).toMatch(/@media\s*\(max-width:\s*640px\)\s*\{[\s\S]*?\.offline-banner-action\s*\{[\s\S]*?min-height:\s*44px;/);
    expect(PANELS_CSS).toMatch(/@media\s*\(prefers-contrast:\s*more\)\s*\{[\s\S]*?\.offline-banner-action\s*\{[\s\S]*?border-width:\s*2px;/);
    expect(PRINT_CSS).toContain(".offline-banner");
  });
});
