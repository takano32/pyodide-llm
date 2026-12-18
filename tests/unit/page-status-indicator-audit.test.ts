// T2017: Audit & contract unit tests for src/page/components/StatusIndicator.tsx
// covering strict TypeScript compliance, lightweight page-shell boundary, accessibility
// (aria-live="off" to prevent per-token SR spam), mobile 375px CSS, and state rendering.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { isGenerating, streamedTokens } from "../../src/page/store.ts";

const ROOT = process.cwd();
const COMPONENT_PATH = path.resolve(ROOT, "src/page/components/StatusIndicator.tsx");
const MOBILE_CSS_PATH = path.resolve(ROOT, "src/styles/chat/mobile.css");
const MAIN_TS_PATH = path.resolve(ROOT, "src/page/main.ts");

const SOURCE = fs.readFileSync(COMPONENT_PATH, "utf8");
const MOBILE_CSS = fs.readFileSync(MOBILE_CSS_PATH, "utf8");
const MAIN_TS = fs.readFileSync(MAIN_TS_PATH, "utf8");

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("StatusIndicator.tsx strict TypeScript & lazy-load boundary (T2017)", () => {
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
    expect(imports).toEqual(["preact", "../i18n.ts", "../store.ts"]);
    for (const spec of imports) {
      expect(spec).not.toContain("runtime/");
      expect(spec).not.toContain("pyodide");
      expect(spec).not.toContain("gpu");
      expect(spec).not.toContain("kernels");
    }
  });
});

describe("StatusIndicator.tsx accessibility, state guards, and mounting contracts (T2017)", () => {
  it("sets aria-live='off' on telemetry badge to avoid per-token screen-reader announcements", () => {
    expect(SOURCE).toContain('<span class="signal-telemetry" aria-live="off"');
  });

  it("returns null when idle (not generating and 0 tokens) and renders compact token counts when active", () => {
    expect(SOURCE).toContain("if (!isGenerating.value && streamedTokens.value === 0) return null;");
    expect(SOURCE).toContain("isGenerating.value ? `Streaming (${streamedTokens.value} tok)` : `${streamedTokens.value} tok`");
  });

  it("guards null mount container and creates #signal-status-host wired from main.ts", () => {
    expect(SOURCE).toContain("export function mountStatusIndicator(container: HTMLElement | null)");
    expect(SOURCE).toContain("if (!container) return;");
    expect(SOURCE).toContain('host.id = "signal-status-host";');
    expect(SOURCE).toContain("render(<StatusIndicator />, host);");
    expect(MAIN_TS).toContain('mountStatusIndicator(document.getElementById("status"));');
  });

  it("keeps reactive store signals (isGenerating, streamedTokens) initialized cleanly at idle state", () => {
    expect(typeof isGenerating.value).toBe("boolean");
    expect(typeof streamedTokens.value).toBe("number");
    expect(isGenerating.value).toBe(false);
    expect(streamedTokens.value).toBe(0);
  });
});

describe("StatusIndicator mobile 375px CSS contract (T2017)", () => {
  it("prevents flex squashing and wrapping of #signal-status-host on narrow mobile viewports", () => {
    expect(MOBILE_CSS).toMatch(/#signal-status-host\s*\{[\s\S]*?flex:\s*none;[\s\S]*?white-space:\s*nowrap;/);
  });
});
