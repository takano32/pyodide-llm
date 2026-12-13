// tests/unit/page-remaining-audit.test.ts (T2058):
// Audit and behavioral contract tests for src/page/remaining.ts (lazy-load boundary, ETA/speed smoothing,
// formatting edge cases, bilingual i18n, ARIA status stepper, mobile compactness, and strict TS cleanliness).
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  advanced,
  buildBootPhaseSteps,
  formatEta,
  formatSpeedMb,
  inferBootPhase,
  leftSaid,
  renderBootPhaseStepperHtml,
  STILL_MS,
  secondsLeft,
  speedBytesPerSecond,
} from "../../src/page/remaining.ts";

const ROOT = process.cwd();
const REMAINING_TS = fs.readFileSync(path.resolve(ROOT, "src/page/remaining.ts"), "utf8");

function stripComments(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

describe("page/remaining.ts static audit (T2058)", () => {
  it("preserves lazy-load boundary (type-only imports, zero DOM/viewport coupling) and strict TS cleanliness", () => {
    const code = stripComments(REMAINING_TS);
    const imports = code.match(/^\s*import\s+.*$/gm) ?? [];
    expect(imports.length).toBe(1);
    expect(imports[0]).toMatch(/^\s*import\s+type\s+/);

    expect(code).not.toMatch(/\b(document|window|innerHTML|outerHTML|eval|innerWidth)\b/);
    expect(code).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(REMAINING_TS).not.toMatch(/@ts-(?:ignore|expect-error)/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/catch\s*\{\s*\}/);
  });
});

describe("page/remaining.ts ETA, speed smoothing, and formatting (T2058)", () => {
  it("tracks plain average for first 10s, EWMA afterwards, resets on byte drop, and suppresses stalled/early ETAs", () => {
    expect(STILL_MS).toBe(10_000);

    // Initial report: no speed yet
    const s0 = advanced(undefined, 0, 1000);
    expect(s0.speed).toBeUndefined();
    expect(secondsLeft(s0, 10_000_000, 2000)).toBeUndefined();

    // Non-advancing timestamp is ignored
    expect(advanced(s0, 500, 1000)).toBe(s0);
    expect(advanced(s0, 500, 900)).toBe(s0);

    // At +2s (< FIRST=3s): speed known, but ETA still suppressed
    const s1 = advanced(s0, 2_000_000, 3000);
    expect(s1.speed).toBeCloseTo(1_000_000, 3);
    expect(secondsLeft(s1, 10_000_000, 3000)).toBeUndefined();
    expect(speedBytesPerSecond(s1, 3000)).toBeCloseTo(1_000_000, 3);

    // At +4s (>= FIRST=3s): ETA reported (~6s left for 6 MB at 1 MB/s)
    const s2 = advanced(s1, 4_000_000, 5000);
    expect(secondsLeft(s2, 10_000_000, 5000)).toBeCloseTo(6, 5);

    // After MEMORY=10s (at +15s): EWMA smoothly blends faster burst (4 MB/s) with prior 1 MB/s
    const s3 = advanced(s2, 4_000_000 + 40_000_000, 15_000);
    expect(s3.speed).toBeGreaterThan(1_000_000);
    expect(s3.speed).toBeLessThan(4_000_000);

    // Stalled >= STILL_MS (10s without new bytes): both ETA and speed become undefined
    expect(secondsLeft(s3, 100_000_000, 25_000)).toBeUndefined();
    expect(speedBytesPerSecond(s3, 25_000)).toBeUndefined();

    // Completed download (bytes >= total): ETA is undefined
    expect(secondsLeft(s2, 4_000_000, 5000)).toBeUndefined();

    // Restarted download (bytes < previous bytes): resets cleanly
    const restarted = advanced(s2, 1000, 6000);
    expect(restarted).toEqual({ began: 6000, first: 1000, at: 6000, bytes: 1000, moved: 6000 });
  });

  it("formats leftSaid, formatSpeedMb, and formatEta cleanly across edge cases and compact mobile widths", () => {
    expect(leftSaid(undefined)).toBe("");
    expect(leftSaid(0.2)).toBe(" · about 1 s left");
    expect(leftSaid(7.4)).toBe(" · about 7 s left");
    expect(leftSaid(38)).toBe(" · about 40 s left");
    expect(leftSaid(124)).toBe(" · about 120 s left");

    expect(formatSpeedMb(undefined)).toBe("");
    expect(formatSpeedMb(0)).toBe("");
    expect(formatSpeedMb(-5)).toBe("");
    expect(formatSpeedMb(Number.NaN)).toBe("");
    expect(formatSpeedMb(Number.POSITIVE_INFINITY)).toBe("");
    expect(formatSpeedMb(12_450_000)).toBe("12.4 MB/s");

    expect(formatEta(undefined)).toBe("");
    expect(formatEta(0)).toBe("");
    expect(formatEta(-10)).toBe("");
    expect(formatEta(Number.NaN)).toBe("");
    expect(formatEta(Number.POSITIVE_INFINITY)).toBe("");
    expect(formatEta(0.4)).toBe("1s");
    expect(formatEta(45)).toBe("45s");
    expect(formatEta(130)).toBe("2m 10s");
    expect(formatEta(65)).toBe("1m 05s");
  });
});

describe("page/remaining.ts boot-phase i18n & ARIA stepper (T2058)", () => {
  it("infers boot phases for both English and Japanese status lines and renders accessible stepper HTML", () => {
    expect(inferBootPhase("")).toBe("pyodide");
    expect(inferBootPhase("Loading Pyodide runtime...")).toBe("pyodide");
    expect(inferBootPhase("Compiling WebGPU shader kernels")).toBe("kernels");
    expect(inferBootPhase("カーネルを読込中")).toBe("kernels");
    expect(inferBootPhase("Downloading model weights")).toBe("model");
    expect(inferBootPhase("モデルをダウンロード中")).toBe("model");
    expect(inferBootPhase("Model ready")).toBe("ready");
    expect(inferBootPhase("準備完了")).toBe("ready");

    const enSteps = buildBootPhaseSteps("kernels", "en");
    expect(enSteps).toEqual([
      { id: "pyodide", label: "Fetch Pyodide", state: "done" },
      { id: "kernels", label: "Load Kernels", state: "active" },
      { id: "model", label: "Prepare Model", state: "pending" },
    ]);

    const jaReady = buildBootPhaseSteps("ready", "ja");
    expect(jaReady.every((s) => s.state === "done")).toBe(true);
    expect(jaReady[0].label).toBe("Pyodide 取得");

    const activeHtml = renderBootPhaseStepperHtml("model", "en");
    expect(activeHtml).toContain('role="status"');
    expect(activeHtml).toContain('aria-live="polite"');
    expect(activeHtml).toContain('aria-hidden="true"');
    expect(activeHtml).toContain("boot-skeleton-bar");

    const readyHtml = renderBootPhaseStepperHtml("ready", "ja");
    expect(readyHtml).toContain('data-active-phase="ready"');
    expect(readyHtml).not.toContain("boot-skeleton-bar");
  });
});
