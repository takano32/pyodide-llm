// T2900: Audit & regression tests for `src/styles/chat/overlays.css` —
// verifies unified 150ms-200ms ease-out overlay/modal/drawer/popover motion tokens
// and complete `@media (prefers-reduced-motion: reduce)` compliance.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const OVERLAYS_CSS_PATH = resolve(process.cwd(), "src/styles/chat/overlays.css");

function readOverlaysCss(): string {
  return readFileSync(OVERLAYS_CSS_PATH, "utf8");
}

function extractDurationMs(css: string, varName: string): number | null {
  const re = new RegExp(`${varName}\\s*:\\s*(\\d+(?:\\.\\d+)?)ms`);
  const match = css.match(re);
  return match?.[1] ? Number(match[1]) : null;
}

function extractReducedMotionBlock(css: string): string {
  const marker = "@media (prefers-reduced-motion: reduce)";
  const start = css.indexOf(marker);
  if (start < 0) return "";
  const openBrace = css.indexOf("{", start);
  if (openBrace < 0) return "";
  let depth = 0;
  for (let i = openBrace; i < css.length; i += 1) {
    const ch = css[i];
    if (ch === "{") depth += 1;
    if (ch === "}") {
      depth -= 1;
      if (depth === 0) {
        return css.slice(openBrace + 1, i);
      }
    }
  }
  return "";
}

describe("T2900: overlays.css unified 150ms-200ms ease-out motion & reduced-motion audit", () => {
  it("defines overlay motion duration tokens strictly within 150ms-200ms and ease-out timing", () => {
    const css = readOverlaysCss();

    const fast = extractDurationMs(css, "--overlay-motion-fast");
    const base = extractDurationMs(css, "--overlay-motion-duration");
    const slow = extractDurationMs(css, "--overlay-motion-slow");

    expect(fast).not.toBeNull();
    expect(base).not.toBeNull();
    expect(slow).not.toBeNull();
    for (const ms of [fast, base, slow]) {
      expect(ms).toBeGreaterThanOrEqual(150);
      expect(ms).toBeLessThanOrEqual(200);
    }
    expect(css).toMatch(/--overlay-motion-ease\s*:\s*ease-out\s*;/);
  });

  it("applies unified overlay motion tokens across banners, toasts, stepper, modals, drawers, and popovers", () => {
    const css = readOverlaysCss();

    const requiredSelectors = [
      ".ephemeral-storage-banner",
      ".ephemeral-storage-dismiss",
      ".recovery-toast",
      ".recovery-toast-btn",
      ".boot-phase-step",
      ".prompt-preview-box",
      '[role="dialog"]',
      '[data-overlay="modal"]',
      '[data-overlay="drawer"]',
      '[data-overlay="popover"]',
    ];
    for (const sel of requiredSelectors) {
      expect(css).toContain(sel);
    }

    // No raw non-token transition durations outside 150ms-200ms ease-out
    const transitionMatches = [...css.matchAll(/transition\s*:([^;]+);/g)];
    expect(transitionMatches.length).toBeGreaterThanOrEqual(6);
    for (const match of transitionMatches) {
      const value = match[1]?.trim() ?? "";
      if (value === "none") continue;
      expect(value).toContain("var(--overlay-motion-");
      expect(value).toContain("var(--overlay-motion-ease)");
    }
  });

  it("disables transitions and animations cleanly inside @media (prefers-reduced-motion: reduce)", () => {
    const css = readOverlaysCss();
    const reducedBlock = extractReducedMotionBlock(css);
    expect(reducedBlock.length).toBeGreaterThan(0);

    expect(reducedBlock).toContain("--overlay-motion-fast: 0ms");
    expect(reducedBlock).toContain("--overlay-motion-duration: 0ms");
    expect(reducedBlock).toContain("--overlay-motion-slow: 0ms");
    expect(reducedBlock).toContain("animation: none");
    expect(reducedBlock).toContain("transition: none");

    for (const sel of [
      ".boot-skeleton-bar",
      ".ephemeral-storage-banner",
      ".recovery-toast",
      ".boot-phase-step",
      '[role="dialog"]',
      '[data-overlay="modal"]',
      '[data-overlay="drawer"]',
      '[data-overlay="popover"]',
    ]) {
      expect(reducedBlock).toContain(sel);
    }
  });
});
