// tests/unit/page-thermal-badge-audit.test.ts (T2068, T3158.2.2): Audit & unit/contract tests for src/page/thermal-badge.ts
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  THERMAL_UPDATE_EVENT,
  type ThermalSnapshot,
  isThermalSnapshot,
  mountThermalBadgeUI,
  thermalBadgeText,
  updateThermalBadgeElement,
} from "../../src/page/thermal-badge.ts";

const ROOT = process.cwd();
const BADGE_PATH = resolve(ROOT, "src/page/thermal-badge.ts");
const MAIN_PATH = resolve(ROOT, "src/page/main.ts");
const HTML_PATH = resolve(ROOT, "index.html");
const CSS_PATH = resolve(ROOT, "src/styles/chat/panels.css");

const SOURCE = readFileSync(BADGE_PATH, "utf8");
const MAIN_SOURCE = readFileSync(MAIN_PATH, "utf8");
const HTML = readFileSync(HTML_PATH, "utf8");
const CSS = readFileSync(CSS_PATH, "utf8");

function makeSnapshot(overrides: Partial<ThermalSnapshot> = {}): ThermalSnapshot {
  return {
    state: "nominal",
    recentTps: 24,
    baselineTps: 24,
    ratio: 1,
    recommendedThreads: 4,
    recommendedBatch: 64,
    changed: false,
    ...overrides,
  };
}

describe("thermalBadgeText formatting across ThermalState values", () => {
  it("returns empty string for nominal and concise thread/batch labels for throttled and recovering", () => {
    expect(thermalBadgeText(makeSnapshot({ state: "nominal" }))).toBe("");
    expect(
      thermalBadgeText(
        makeSnapshot({
          state: "throttled",
          recentTps: 10,
          ratio: 0.42,
          recommendedThreads: 2,
          recommendedBatch: 32,
          changed: true,
        }),
      ),
    ).toBe("Thermal throttle: reduced load (2T / B32)");
    expect(
      thermalBadgeText(
        makeSnapshot({
          state: "recovering",
          recentTps: 20,
          ratio: 0.83,
          recommendedThreads: 3,
          recommendedBatch: 48,
          changed: true,
        }),
      ),
    ).toBe("Thermal recovering (3T / B48)");
    expect(
      thermalBadgeText(
        makeSnapshot({
          state: "throttled",
          recommendedThreads: 1,
          recommendedBatch: 1,
        }),
      ),
    ).toBe("Thermal throttle: reduced load (1T / B1)");
  });
});

describe("isThermalSnapshot validation", () => {
  it("accepts valid snapshots and rejects malformed or non-finite payloads", () => {
    expect(isThermalSnapshot(makeSnapshot())).toBe(true);
    expect(isThermalSnapshot(makeSnapshot({ state: "throttled", changed: true }))).toBe(true);
    expect(isThermalSnapshot(makeSnapshot({ state: "recovering" }))).toBe(true);
    expect(isThermalSnapshot(null)).toBe(false);
    expect(isThermalSnapshot("throttled")).toBe(false);
    expect(isThermalSnapshot({ ...makeSnapshot(), state: "overheated" })).toBe(false);
    expect(isThermalSnapshot({ ...makeSnapshot(), recentTps: Number.NaN })).toBe(false);
    expect(isThermalSnapshot({ ...makeSnapshot(), ratio: Number.POSITIVE_INFINITY })).toBe(false);
    expect(isThermalSnapshot({ ...makeSnapshot(), changed: "yes" })).toBe(false);
  });
});

describe("updateThermalBadgeElement and mountThermalBadgeUI DOM behavior", () => {
  it("updates textContent, hidden, and data-thermal-state safely and no-ops when #thermal-badge is missing", () => {
    const attrs = new Map<string, string>();
    const fakeEl = {
      textContent: "",
      hidden: true,
      setAttribute(name: string, value: string) {
        attrs.set(name, value);
      },
    };
    let present = true;
    const prevDocument = globalThis.document;
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: {
        getElementById(id: string) {
          return present && id === "thermal-badge" ? fakeEl : null;
        },
      },
    });

    try {
      updateThermalBadgeElement(
        makeSnapshot({ state: "throttled", recommendedThreads: 2, recommendedBatch: 16, changed: true }),
      );
      expect(fakeEl.textContent).toBe("Thermal throttle: reduced load (2T / B16)");
      expect(fakeEl.hidden).toBe(false);
      expect(attrs.get("data-thermal-state")).toBe("throttled");

      updateThermalBadgeElement(
        makeSnapshot({ state: "recovering", recommendedThreads: 3, recommendedBatch: 32, changed: true }),
      );
      expect(fakeEl.textContent).toBe("Thermal recovering (3T / B32)");
      expect(fakeEl.hidden).toBe(false);
      expect(attrs.get("data-thermal-state")).toBe("recovering");

      updateThermalBadgeElement(makeSnapshot({ state: "nominal" }));
      expect(fakeEl.textContent).toBe("");
      expect(fakeEl.hidden).toBe(true);
      expect(attrs.get("data-thermal-state")).toBe("nominal");

      // Missing DOM element must no-op without throwing
      present = false;
      expect(() => updateThermalBadgeElement(makeSnapshot({ state: "throttled" }))).not.toThrow();
    } finally {
      Object.defineProperty(globalThis, "document", {
        configurable: true,
        value: prevDocument,
      });
    }
  });

  it("mounts pyodide:thermal listener, ignores invalid events, cleans up, and is SSR-safe", () => {
    // SSR / Node environment (document undefined) must no-op cleanly
    expect(() => updateThermalBadgeElement(makeSnapshot({ state: "throttled" }))).not.toThrow();
    const ssrCleanup = mountThermalBadgeUI(null);
    expect(() => ssrCleanup()).not.toThrow();

    const attrs = new Map<string, string>();
    const fakeEl = {
      textContent: "",
      hidden: true,
      setAttribute(name: string, value: string) {
        attrs.set(name, value);
      },
    };
    const bus = new EventTarget();
    const prevDocument = globalThis.document;
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: {
        getElementById(id: string) {
          return id === "thermal-badge" ? fakeEl : null;
        },
      },
    });

    try {
      const cleanup = mountThermalBadgeUI(bus);
      bus.dispatchEvent(
        new CustomEvent(THERMAL_UPDATE_EVENT, {
          detail: makeSnapshot({ state: "throttled", recommendedThreads: 2, recommendedBatch: 24, changed: true }),
        }),
      );
      expect(fakeEl.textContent).toBe("Thermal throttle: reduced load (2T / B24)");
      expect(fakeEl.hidden).toBe(false);
      expect(attrs.get("data-thermal-state")).toBe("throttled");

      // Invalid payload must leave badge state untouched
      bus.dispatchEvent(new CustomEvent(THERMAL_UPDATE_EVENT, { detail: { state: "invalid" } }));
      expect(fakeEl.textContent).toBe("Thermal throttle: reduced load (2T / B24)");

      cleanup();
      bus.dispatchEvent(
        new CustomEvent(THERMAL_UPDATE_EVENT, {
          detail: makeSnapshot({ state: "nominal" }),
        }),
      );
      expect(fakeEl.textContent).toBe("Thermal throttle: reduced load (2T / B24)");
    } finally {
      Object.defineProperty(globalThis, "document", {
        configurable: true,
        value: prevDocument,
      });
    }
  });
});

describe("thermal-badge.ts accessibility, mobile 375px styling, lazy-load boundary, and strict TS audit", () => {
  it("declares #thermal-badge with aria-live='polite' and hidden in index.html, and compact pill CSS without inline widths", () => {
    expect(HTML).toContain('<span id="thermal-badge" class="thermal-badge" hidden aria-live="polite"></span>');
    expect(CSS).toContain(".thermal-badge {");
    expect(CSS).toContain(".thermal-badge[hidden] { display: none; }");
    expect(CSS).toContain('.thermal-badge[data-thermal-state="throttled"]');
    expect(CSS).toContain('.thermal-badge[data-thermal-state="recovering"]');

    // XSS-safe textContent only, no innerHTML, no inline style mutation
    expect(SOURCE).toContain("el.textContent = label;");
    expect(SOURCE).not.toContain("innerHTML");
    expect(SOURCE).not.toMatch(/\.style\b/);
  });

  it("wires mountThermalBadgeUI lazily from src/page/main.ts", () => {
    expect(MAIN_SOURCE).toContain('import("./thermal-badge.ts")');
    expect(MAIN_SOURCE).toContain("mountThermalBadgeUI()");
  });

  it("preserves lazy-load boundary (zero imports) and strict TypeScript cleanliness", () => {
    expect(SOURCE).not.toMatch(/^\s*import\b/m);
    expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
  });
});
