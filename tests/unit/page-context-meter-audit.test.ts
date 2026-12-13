// tests/unit/page-context-meter-audit.test.ts (T2019):
// Audit & contract tests for src/page/context-meter.ts covering mobile 375px CSS,
// lazy-load boundary, ARIA progressbar/live-region semantics, CJK/i18n token estimation,
// strict TypeScript compliance, and DOM mount/update/toast behavior.
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CONTEXT_WARN_RATIO,
  computeAdaptiveDebounceMs,
  computeContextMeterState,
  createDebouncedTokenEstimator,
  estimateDraftTokensFast,
  formatCompressionToast,
  getContextMeter,
  mountContextMeterUI,
} from "../../src/page/context-meter.ts";

const CONTEXT_METER_SRC = readFileSync("src/page/context-meter.ts", "utf-8");
const MAIN_SRC = readFileSync("src/page/main.ts", "utf-8");
const INDEX_HTML = readFileSync("index.html", "utf-8");
const MOBILE_CSS = readFileSync("src/styles/chat/mobile.css", "utf-8");
const PANELS_CSS = readFileSync("src/styles/chat/panels.css", "utf-8");

function stripComments(src: string): string {
  return src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

class MockClassList {
  private readonly classes = new Set<string>();
  toggle(name: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.classes.has(name)) {
        this.classes.delete(name);
        return false;
      }
      this.classes.add(name);
      return true;
    }
    if (force) {
      this.classes.add(name);
      return true;
    }
    this.classes.delete(name);
    return false;
  }
  contains(name: string): boolean {
    return this.classes.has(name);
  }
}

class MockHTMLElement {
  hidden = true;
  title = "";
  textContent = "";
  readonly style: { width: string } = { width: "" };
  readonly classList = new MockClassList();
  private readonly attrs = new Map<string, string>();
  setAttribute(name: string, value: string): void {
    this.attrs.set(name, value);
  }
  getAttribute(name: string): string | null {
    return this.attrs.get(name) ?? null;
  }
}

describe("src/page/context-meter.ts (T2019 static audit)", () => {
  it("enforces strict TypeScript compliance (zero any, zero ts-ignore/expect-error, zero as casts, zero non-null assertions)", () => {
    const code = stripComments(CONTEXT_METER_SRC);
    expect(code).not.toMatch(/\bany\b/);
    expect(CONTEXT_METER_SRC).not.toContain("@ts-ignore");
    expect(CONTEXT_METER_SRC).not.toContain("@ts-expect-error");
    expect(code).not.toMatch(/\bas\s+[A-Za-z_]/);
    // Uses runtime instanceof HTMLElement narrowing instead of unsafe casts
    expect(code).toContain("if (bar instanceof HTMLElement)");
  });

  it("preserves the lazy-load boundary (zero static imports in context-meter.ts, dynamic import in main.ts)", () => {
    const code = stripComments(CONTEXT_METER_SRC);
    expect(code).not.toMatch(/^\s*import\s/m);
    expect(MAIN_SRC).toContain('import("./context-meter.ts")');
    expect(MAIN_SRC).not.toMatch(/^\s*import\s+.*from\s+["']\.\/context-meter\.ts["']/m);
  });

  it("maintains mobile 375px layout and keyboard-open compaction rules in CSS", () => {
    expect(PANELS_CSS).toContain(".context-meter { display: flex;");
    expect(PANELS_CSS).toContain(".context-meter-track { flex: 1;");
    expect(MOBILE_CSS).toContain(".context-meter {");
    expect(MOBILE_CSS).toContain("#context-meter-label {\n    display: none;");
    expect(MOBILE_CSS).toContain(".context-meter.ctx-warn #context-meter-label {");
    expect(MOBILE_CSS).toContain("body.keyboard-open footer #context-meter,");
    expect(MOBILE_CSS).toContain("body.keyboard-open footer #context-toast,");
    expect(MOBILE_CSS).toContain("@media (max-width: 640px) and (max-height: 440px)");
  });

  it("declares ARIA progressbar and polite status live-region markup in index.html", () => {
    expect(INDEX_HTML).toContain('id="context-meter"');
    expect(INDEX_HTML).toContain('id="context-meter-bar"');
    expect(INDEX_HTML).toContain('role="progressbar"');
    expect(INDEX_HTML).toContain('aria-valuemin="0"');
    expect(INDEX_HTML).toContain('aria-valuenow="0"');
    expect(INDEX_HTML).toContain('aria-valuemax="4096"');
    expect(INDEX_HTML).toContain('id="context-meter-label"');
    expect(INDEX_HTML).toContain('id="context-toast"');
    expect(INDEX_HTML).toContain('role="status"');
    expect(INDEX_HTML).toContain('aria-live="polite"');
  });
});

describe("src/page/context-meter.ts (T2019 state, i18n/CJK, debounce, and DOM ARIA behavior)", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("computes clamped context ratios, warning threshold at 85%, and hybrid/O(1) memory states", () => {
    expect(CONTEXT_WARN_RATIO).toBe(0.85);

    const belowWarn = computeContextMeterState(849, 1000);
    expect(belowWarn.warning).toBe(false);
    expect(belowWarn.percent).toBe(85);
    expect(belowWarn.label).toContain("849");
    expect(belowWarn.label).toContain("1,000");

    const atWarn = computeContextMeterState(850, 1000);
    expect(atWarn.warning).toBe(true);
    expect(atWarn.tooltip).toContain("85%");

    // Clamps negative used and zero/negative max safely
    const clamped = computeContextMeterState(-50, 0);
    expect(clamped.used).toBe(0);
    expect(clamped.max).toBe(1);
    expect(clamped.ratio).toBe(0);
    expect(clamped.warning).toBe(false);

    // Pure recurrent O(1) model never triggers KV warning even at 100%
    const recurrent = computeContextMeterState(4096, 4096, {
      totalLayers: 24,
      attendingLayers: 0,
      kvBytes: 123456,
      recurrentStateBytes: 16 * 1024 * 1024,
    });
    expect(recurrent.isConstantMemory).toBe(true);
    expect(recurrent.kvBytes).toBe(0);
    expect(recurrent.warning).toBe(false);
    expect(recurrent.label).toContain("O(1) state: 16.0 MiB");

    // Hybrid model reports both KV and recurrent state
    const hybrid = computeContextMeterState(3500, 4096, {
      totalLayers: 32,
      attendingLayers: 8,
      kvBytes: 24 * 1024 * 1024,
      recurrentStateBytes: 4 * 1024 * 1024,
    });
    expect(hybrid.isHybrid).toBe(true);
    expect(hybrid.warning).toBe(true);
    expect(hybrid.label).toContain("KV 24.0 MiB + 4.00 MiB state");
  });

  it("estimates CJK vs Latin/ASCII tokens accurately and caps sampling work on >8 KiB pastes", () => {
    expect(estimateDraftTokensFast("")).toBe(0);

    // 40 Latin chars -> ~10 tokens (0.25/char)
    const latin = "abcdefghij".repeat(4);
    expect(estimateDraftTokensFast(latin)).toBe(10);

    // 40 Japanese Hiragana/Katakana/Kanji chars -> 30 tokens (0.75/char)
    const japanese = "日本語のテキスト入力をテストしますあいう".repeat(2);
    expect(japanese.length).toBe(40);
    expect(estimateDraftTokensFast(japanese)).toBe(30);

    // 40 Korean Hangul chars -> 30 tokens (0.75/char)
    const korean = "안녕하세요테스트문장".repeat(4);
    expect(korean.length).toBe(40);
    expect(estimateDraftTokensFast(korean)).toBe(30);

    // Large paste (>8192 chars) scales O(1) sample proportionally
    const hugeLatin = "abcd".repeat(10_000); // 40,000 chars -> ~10,000 tokens
    const est = estimateDraftTokensFast(hugeLatin);
    expect(est).toBeGreaterThan(9_500);
    expect(est).toBeLessThan(10_500);
  });

  it("scales adaptive debounce delays and deduplicates/cancels scheduled estimates cleanly", () => {
    expect(computeAdaptiveDebounceMs(-10)).toBe(80);
    expect(computeAdaptiveDebounceMs(999)).toBe(80);
    expect(computeAdaptiveDebounceMs(1_000)).toBe(180);
    expect(computeAdaptiveDebounceMs(8_000)).toBe(320);
    expect(computeAdaptiveDebounceMs(32_000)).toBe(480);

    vi.useFakeTimers();
    const seen: [number, string][] = [];
    const est = createDebouncedTokenEstimator((tokens, text) => {
      seen.push([tokens, text]);
    });

    expect(est.schedule("hello world")).toBe(80);
    expect(est.pending()).toBe(true);
    vi.advanceTimersByTime(80);
    expect(est.pending()).toBe(false);
    expect(seen).toHaveLength(1);

    // Scheduling identical text is a zero-delay no-op
    expect(est.schedule("hello world")).toBe(0);
    expect(est.pending()).toBe(false);

    // Cancel drops pending timer without invoking callback
    expect(est.schedule("new draft text")).toBe(80);
    est.cancel();
    expect(est.pending()).toBe(false);
    vi.advanceTimersByTime(200);
    expect(seen).toHaveLength(1);
  });

  it("updates ARIA progressbar attributes, warning class, and auto-dismissing compression toast when mounted", () => {
    vi.useFakeTimers();

    const container = new MockHTMLElement();
    const bar = new MockHTMLElement();
    const labelEl = new MockHTMLElement();
    const toastEl = new MockHTMLElement();

    const elements = new Map<string, MockHTMLElement>([
      ["context-meter", container],
      ["context-meter-bar", bar],
      ["context-meter-label", labelEl],
      ["context-toast", toastEl],
    ]);

    vi.stubGlobal("HTMLElement", MockHTMLElement);
    vi.stubGlobal("document", {
      getElementById: (id: string) => elements.get(id) ?? null,
    });

    const handle = mountContextMeterUI();
    expect(getContextMeter()).toBe(handle);

    const state = handle.update(3600, 4096);
    expect(state.warning).toBe(true);
    expect(container.hidden).toBe(false);
    expect(container.classList.contains("ctx-warn")).toBe(true);
    expect(container.title).toContain("85%");
    expect(bar.style.width).toBe(`${state.percent}%`);
    expect(bar.getAttribute("aria-valuenow")).toBe("3600");
    expect(bar.getAttribute("aria-valuemax")).toBe("4096");
    expect(labelEl.textContent).toBe(state.label);

    handle.notifyCompressed(512);
    expect(toastEl.hidden).toBe(false);
    expect(toastEl.textContent).toBe(formatCompressionToast(512));

    vi.advanceTimersByTime(5999);
    expect(toastEl.hidden).toBe(false);
    vi.advanceTimersByTime(1);
    expect(toastEl.hidden).toBe(true);
  });
});
