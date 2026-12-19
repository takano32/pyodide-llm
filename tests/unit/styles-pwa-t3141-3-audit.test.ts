// tests/unit/styles-pwa-t3141-3-audit.test.ts (T3141.3.1 & T3141.3.3):
// Comprehensive audit & contract tests covering all 18 CSS files in src/styles/**/*.css
// and all 6 PWA / COI assets under public/*.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();

function walkFiles(dir: string, extFilter?: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkFiles(full, extFilter));
    } else if (!extFilter || entry.name.endsWith(extFilter)) {
      out.push(path.relative(ROOT, full).replaceAll("\\", "/"));
    }
  }
  return out.sort();
}

function readRel(rel: string): string {
  return fs.readFileSync(path.join(ROOT, rel), "utf8");
}

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, "");
}

function hasBalancedDelimiters(css: string): boolean {
  const clean = stripCssComments(css);
  let braces = 0;
  let parens = 0;
  for (const ch of clean) {
    if (ch === "{") braces++;
    else if (ch === "}") braces--;
    else if (ch === "(") parens++;
    else if (ch === ")") parens--;
    if (braces < 0 || parens < 0) return false;
  }
  return braces === 0 && parens === 0;
}

const EXPECTED_CSS_FILES = [
  "src/styles/benchmark.css",
  "src/styles/chat-critical.css",
  "src/styles/chat.css",
  "src/styles/chat/base.css",
  "src/styles/chat/composer.css",
  "src/styles/chat/drawer.css",
  "src/styles/chat/messages.css",
  "src/styles/chat/mobile.css",
  "src/styles/chat/overlays.css",
  "src/styles/chat/panels.css",
  "src/styles/chat/print.css",
  "src/styles/decide.css",
  "src/styles/picker.css",
  "src/styles/picker/cards.css",
  "src/styles/picker/detail.css",
  "src/styles/picker/filters.css",
  "src/styles/picker/modal.css",
  "src/styles/tokens.css",
] as const;

const EXPECTED_PUBLIC_FILES = [
  "public/coi-test/index.html",
  "public/coi-test/sw.js",
  "public/coi-test/worker.js",
  "public/coi.js",
  "public/icon-192.png",
  "public/icon-512.png",
  "public/icon.svg",
  "public/manifest.webmanifest",
] as const;

describe("T3141.3.1: Audit all 18 CSS files in src/styles/**/*.css", () => {
  const actualCssFiles = walkFiles(path.join(ROOT, "src/styles"), ".css");
  const tokensCss = readRel("src/styles/tokens.css");

  it("accounts for all 18 CSS files with balanced delimiters and zero remote @import URLs", () => {
    expect(actualCssFiles).toEqual([...EXPECTED_CSS_FILES]);
    expect(actualCssFiles).toHaveLength(18);

    for (const rel of actualCssFiles) {
      const css = readRel(rel);
      expect(css.trim().length, `${rel} must be non-empty`).toBeGreaterThan(0);
      expect(hasBalancedDelimiters(css), `${rel} must have balanced braces/parens`).toBe(true);
      expect(stripCssComments(css), `${rel} must not use remote @import`).not.toMatch(/@import\s+["']https?:\/\//i);
    }
  });

  it("resolves every referenced CSS custom property across all 18 files against tokens.css or local declarations", () => {
    const definedVars = new Set<string>(["--app-height"]);
    for (const rel of actualCssFiles) {
      for (const m of stripCssComments(readRel(rel)).matchAll(/(--[a-z0-9-]+)\s*:/gi)) {
        if (m[1]) definedVars.add(m[1]);
      }
    }

    for (const rel of actualCssFiles) {
      for (const m of stripCssComments(readRel(rel)).matchAll(/var\(\s*(--[a-z0-9-]+)/gi)) {
        const name = m[1];
        expect(definedVars.has(name), `${rel} references undefined CSS variable ${name}`).toBe(true);
      }
    }

    for (const entry of [
      "src/styles/benchmark.css",
      "src/styles/chat.css",
      "src/styles/chat-critical.css",
      "src/styles/decide.css",
      "src/styles/picker.css",
    ]) {
      expect(readRel(entry), `${entry} must import ./tokens.css`).toMatch(/@import\s+["']\.\/tokens\.css["'];/);
    }
  });

  it("enforces tokenized colors, dark-mode contrast safety, and prefers-contrast: more visibility", () => {
    expect(tokensCss).toContain("@media (prefers-color-scheme: dark)");
    expect(tokensCss).toContain("@media (forced-colors: active)");
    expect(tokensCss).toContain("@media (prefers-contrast: more)");
    expect(tokensCss).toContain("@media (prefers-contrast: more) and (prefers-color-scheme: dark)");

    // No hardcoded #4c9aff focus ring or raw status hexes in audited interactive stylesheets
    for (const rel of [
      "src/styles/benchmark.css",
      "src/styles/decide.css",
      "src/styles/chat/messages.css",
      "src/styles/chat/composer.css",
      "src/styles/chat/drawer.css",
      "src/styles/chat/panels.css",
    ]) {
      const clean = stripCssComments(readRel(rel));
      expect(clean, `${rel} must not hardcode #4c9aff`).not.toContain("#4c9aff");
      expect(clean, `${rel} must not hardcode #dc2626`).not.toContain("#dc2626");
      expect(clean, `${rel} must not hardcode #ef4444`).not.toContain("#ef4444");
      expect(clean, `${rel} must not hardcode #eab308`).not.toContain("#eab308");
      expect(clean, `${rel} must not hardcode #d97706`).not.toContain("#d97706");
    }

    // Dark-mode accent-fill text contrast must use var(--accent-text), never hardcoded #ffffff
    expect(readRel("src/styles/chat/composer.css")).toContain(
      '#run[data-state="stop"] { background: var(--bad); color: var(--accent-text); }',
    );
    expect(readRel("src/styles/picker/detail.css")).toContain(
      "background: var(--picker-accent-fill);\n  color: var(--accent-text);",
    );
    expect(readRel("src/styles/picker/filters.css")).toContain(
      "background: var(--picker-accent-fill);\n  border-color: var(--picker-accent-fill);\n  color: var(--accent-text);",
    );

    // High-contrast rules across all primary surfaces
    for (const rel of [
      "src/styles/tokens.css",
      "src/styles/benchmark.css",
      "src/styles/decide.css",
      "src/styles/chat/mobile.css",
      "src/styles/chat/drawer.css",
      "src/styles/chat/overlays.css",
      "src/styles/chat/panels.css",
      "src/styles/picker/modal.css",
    ]) {
      expect(readRel(rel), `${rel} must support prefers-contrast: more`).toContain("@media (prefers-contrast: more)");
    }
  });

  it("enforces narrow mobile (375x667 & 375x300 keyboard-open) overflow safety", () => {
    const benchmarkCss = readRel("src/styles/benchmark.css");
    const decideCss = readRel("src/styles/decide.css");
    const baseCss = readRel("src/styles/chat/base.css");
    const composerCss = readRel("src/styles/chat/composer.css");
    const drawerCss = readRel("src/styles/chat/drawer.css");
    const messagesCss = readRel("src/styles/chat/messages.css");
    const mobileCss = readRel("src/styles/chat/mobile.css");
    const overlaysCss = readRel("src/styles/chat/overlays.css");
    const panelsCss = readRel("src/styles/chat/panels.css");

    expect(benchmarkCss).toContain("overflow-x: clip");
    expect(benchmarkCss).toContain("min-width: 0");
    expect(decideCss).toContain("overflow-x: clip");
    expect(decideCss).toContain("min-width: 0");
    expect(baseCss).toContain("box-sizing: border-box");
    expect(messagesCss).toContain("overflow-x: hidden");
    expect(composerCss).toContain("repeat(2, minmax(0, 1fr))");
    expect(panelsCss).toContain("repeat(2, minmax(0, 1fr))");
    expect(drawerCss).toContain("max-width: 100vw");
    expect(overlaysCss).toContain("box-sizing: border-box");
    expect(mobileCss).toContain("body.keyboard-open");
    expect(mobileCss).toContain("@media (max-width: 640px) and (max-height: 440px)");
    expect(mobileCss).toContain("@media (display-mode: standalone)");
  });

  it("enforces >=36px tap targets and critical-path :focus-visible outline visibility", () => {
    const baseCss = readRel("src/styles/chat/base.css");
    const benchmarkCss = readRel("src/styles/benchmark.css");
    const decideCss = readRel("src/styles/decide.css");
    const messagesCss = readRel("src/styles/chat/messages.css");
    const drawerCss = readRel("src/styles/chat/drawer.css");
    const modalCss = readRel("src/styles/picker/modal.css");

    // Critical-path :focus-visible in chat/base.css + benchmark.css + decide.css + picker/modal.css
    for (const [label, css] of [
      ["chat/base.css", baseCss],
      ["benchmark.css", benchmarkCss],
      ["decide.css", decideCss],
      ["picker/modal.css", modalCss],
    ] as const) {
      expect(css, `${label} must define :focus-visible outline`).toMatch(/:focus-visible\s*\{[^}]*outline:\s*2px\s+solid\s+var\(--accent/);
    }

    // >=36px tap target checks
    expect(baseCss).toMatch(/\.open\s*\{[^}]*width:\s*36px;[^}]*height:\s*36px;/);
    expect(messagesCss).toContain("@media (pointer: coarse), (max-width: 640px) { .intro-chip { min-height: 36px; } }");
    expect(modalCss).toMatch(/\.picker-trigger\s*\{[^}]*min-height:\s*36px;/);
    expect(benchmarkCss).toMatch(/button,\s*select\s*\{[^}]*min-height:\s*36px;/);
    expect(decideCss).toMatch(/select,\s*textarea,\s*button\s*\{[^}]*min-height:\s*36px;/);
    expect(drawerCss).toMatch(/\.history-toggle\s*\{[^}]*min-height:\s*36px;/);
  });
});

describe("T3141.3.3: Audit all 6 assets under public/*", () => {
  const actualPublicFiles = walkFiles(path.join(ROOT, "public"));

  it("accounts for all 6 public assets", () => {
    expect(actualPublicFiles).toEqual([...EXPECTED_PUBLIC_FILES]);
    expect(actualPublicFiles).toHaveLength(8);
  });

  it("validates public/manifest.webmanifest icons, shortcuts (/decide/, /benchmark/), start_url, scope, and display", () => {
    const manifest = JSON.parse(readRel("public/manifest.webmanifest")) as {
      name: string;
      short_name: string;
      description: string;
      start_url: string;
      scope: string;
      display: string;
      background_color: string;
      theme_color: string;
      icons: Array<{ src: string; sizes: string; type: string; purpose?: string }>;
      shortcuts: Array<{
        name: string;
        short_name?: string;
        description?: string;
        url: string;
        icons?: Array<{ src: string; sizes: string; type: string }>;
      }>;
    };

    expect(manifest.name).toBe("Pyodide LLM");
    expect(manifest.short_name).toBe("Pyodide LLM");
    expect(manifest.description.length).toBeGreaterThan(20);
    expect(manifest.start_url).toBe("./");
    expect(manifest.scope).toBe("./");
    expect(manifest.display).toBe("standalone");
    expect(manifest.background_color).toMatch(/^#[0-9a-f]{6}$/i);
    expect(manifest.theme_color).toMatch(/^#[0-9a-f]{6}$/i);

    // Icons: at least 'any' and 'maskable', all resolving to existing files under public/
    expect(Array.isArray(manifest.icons)).toBe(true);
    const purposes = new Set(manifest.icons.map((i) => i.purpose));
    expect(purposes.has("any")).toBe(true);
    expect(purposes.has("maskable")).toBe(true);
    for (const icon of manifest.icons) {
      const relAsset = path.join("public", icon.src.replace(/^\.\//, ""));
      expect(fs.existsSync(path.join(ROOT, relAsset)), `icon ${icon.src} must exist`).toBe(true);
      if (icon.type === "image/svg+xml") {
        expect(icon.sizes).toBe("any");
      } else {
        expect(icon.type).toBe("image/png");
        expect(icon.sizes).toMatch(/^\d+x\d+$/);
      }
    }

    // Shortcuts must include /decide/ and /benchmark/
    expect(Array.isArray(manifest.shortcuts)).toBe(true);
    const shortcutUrls = manifest.shortcuts.map((s) => s.url);
    expect(shortcutUrls).toContain("./decide/");
    expect(shortcutUrls).toContain("./benchmark/");
    for (const sc of manifest.shortcuts) {
      expect(sc.name.trim().length).toBeGreaterThan(0);
      expect(sc.url.startsWith("./")).toBe(true);
      for (const icon of sc.icons ?? []) {
        const relAsset = path.join("public", icon.src.replace(/^\.\//, ""));
        expect(fs.existsSync(path.join(ROOT, relAsset)), `shortcut icon ${icon.src} must exist`).toBe(true);
      }
    }
  });

  it("validates public/icon.svg is CSP-safe and matches manifest theme_color", () => {
    const svg = readRel("public/icon.svg");
    expect(svg).toContain('xmlns="http://www.w3.org/2000/svg"');
    expect(svg).toContain('viewBox="0 0 128 128"');
    expect(svg).toContain('fill="#0f172a"');
    expect(svg).not.toMatch(/<script/i);
    expect(svg).not.toMatch(/https?:\/\/(?!www\.w3\.org\/2000\/svg)/i);
  });

  it("validates public/coi.js COOP/COEP headers, offline boot lifecycle, and CSP consistency", () => {
    const coi = readRel("public/coi.js");

    // Cross-Origin Isolation headers
    expect(coi).toContain('headers.set("Cross-Origin-Opener-Policy", "same-origin")');
    expect(coi).toContain('headers.set("Cross-Origin-Embedder-Policy", "require-corp")');
    expect(coi).toContain("if (response.status === 0) return response;");
    expect(coi).toContain('if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;');

    // Offline boot & cache lifecycle
    expect(coi).toContain('searchParams.get("offline") !== "0"');
    expect(coi).toContain('data.type === "precache-shell"');
    expect(coi).toContain("await quietly(forget())");
    expect(coi).toContain("await quietly(purgeOldCaches())");
    expect(coi).toContain("ignoreSearch: true");
    expect(coi).toContain("self.skipWaiting()");
    expect(coi).toContain("self.clients.claim()");

    // CSP safety: no eval/new Function, and only expected origins cached
    expect(coi).not.toMatch(/\beval\s*\(|new\s+Function\s*\(/);
    expect(coi).toContain('"cdn.jsdelivr.net"');
    expect(coi).toContain('"data.jsdelivr.com"');

    // Verify all 3 HTML entrypoints declare CSP compatible with coi.js & manifest
    for (const htmlRel of ["index.html", "benchmark/index.html", "decide/index.html"]) {
      const html = readRel(htmlRel);
      expect(html, `${htmlRel} must declare CSP`).toContain('http-equiv="Content-Security-Policy"');
      expect(html, `${htmlRel} must allow worker-src 'self' blob:`).toContain("worker-src 'self' blob:");
      expect(html, `${htmlRel} must link manifest.webmanifest`).toContain("manifest.webmanifest");
    }
  });

  it("validates public/coi-test/* diagnostic assets (sw.js, index.html, worker.js)", () => {
    const sw = readRel("public/coi-test/sw.js");
    const html = readRel("public/coi-test/index.html");
    const worker = readRel("public/coi-test/worker.js");

    expect(sw).toContain('headers.set("Cross-Origin-Opener-Policy", "same-origin")');
    expect(sw).toContain('headers.set("Cross-Origin-Embedder-Policy", coep)');
    expect(sw).toContain("if (response.status === 0) return response;");
    expect(sw).toContain("self.skipWaiting()");
    expect(sw).toContain("self.clients.claim()");

    expect(html).toContain('navigator.serviceWorker.register(`sw.js?coep=${coep}`, { scope: "./" })');
    expect(html).toContain("self.crossOriginIsolated");
    expect(html).toContain('new Worker("worker.js", { type: "module" })');

    expect(worker).toContain("Atomics.store");
    expect(worker).toContain("Atomics.notify");
    expect(worker).toContain("self.crossOriginIsolated");
  });
});
