import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type MessageKey, loadLocaleCatalog } from "../../src/page/i18n.ts";
import {
  SHORTCUTS,
  mountKeyboardShortcuts,
  shouldIgnorePlainKey,
  triggerEditLastMessage,
} from "../../src/page/shortcuts.ts";

const ROOT = process.cwd();
const SHORTCUTS_PATH = join(ROOT, "src/page/shortcuts.ts");

function stripCommentsAndStrings(src: string): string {
  return src
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/(^|[^:\\])\/\/.*$/gm, "$1")
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``");
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("T2063: src/page/shortcuts.ts audit (mobile 375px, shortcut safety, ARIA modal, i18n, strict TS)", () => {
  it("enforces strict TypeScript compliance, mobile neutrality, lazy boundary, and ARIA modal contracts", () => {
    const src = readFileSync(SHORTCUTS_PATH, "utf8");
    const codeOnly = stripCommentsAndStrings(src);

    // Strict TypeScript guardrails: zero any, @ts-ignore/@ts-expect-error, or `as` casts
    expect(codeOnly).not.toMatch(/\bany\b/);
    expect(src).not.toContain("@ts-ignore");
    expect(src).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+[A-Za-z_{[]/);

    // Mobile 375px safety: no hardcoded pixel widths or inline style assignments
    expect(src).not.toMatch(/\d+px/);
    expect(codeOnly).not.toContain(".style.");

    // Lean module boundary: only imports ./i18n.ts
    const imports = [...src.matchAll(/from\s+["']([^"']+)["']/g)].map((m) => m[1]);
    expect(imports).toEqual(["./i18n.ts"]);

    // ARIA modal dialog + focus trap + focus restoration + clean AbortController teardown
    expect(src).toContain('setAttribute("role", "dialog")');
    expect(src).toContain('setAttribute("aria-modal", "true")');
    expect(src).toContain('setAttribute("aria-labelledby", "shortcuts-title")');
    expect(src).toContain("previousFocus.focus()");
    expect(src).toContain('ev.key === "Tab"');
    expect(src).toContain('ev.key === "Escape"');
    expect(src).toContain("new AbortController()");
    expect(src).toContain("return () => ac.abort()");
    // Touch/mobile fallback trigger inside #settings
    expect(src).toContain('btn.id = "shortcuts-open"');
  });

  it("defines unique, browser-safe SHORTCUTS and complete en/ja i18n translations", async () => {
    expect(SHORTCUTS.length).toBeGreaterThanOrEqual(7);

    const keys = SHORTCUTS.map((s) => s.keys);
    const labelKeys = SHORTCUTS.map((s) => s.labelKey);
    expect(new Set(keys).size).toBe(keys.length);
    expect(new Set(labelKeys).size).toBe(labelKeys.length);

    // Avoid browser-reserved Ctrl+N / Ctrl+H / Ctrl+T / Ctrl+W conflicts
    for (const k of keys) {
      expect(k).not.toMatch(/\bCtrl\+[NHTW]\b/i);
    }

    const [en, ja] = await Promise.all([loadLocaleCatalog("en"), loadLocaleCatalog("ja")]);
    const requiredKeys: MessageKey[] = [
      "shortcuts.title",
      "shortcuts.close",
      "shortcuts.openFromSettings",
      ...labelKeys,
    ];
    for (const key of requiredKeys) {
      expect(typeof en[key]).toBe("string");
      expect(en[key].trim().length).toBeGreaterThan(0);
      expect(typeof ja[key]).toBe("string");
      expect(ja[key].trim().length).toBeGreaterThan(0);
      expect(ja[key]).not.toBe(en[key]);
    }
  });

  it("ignores plain keys inside INPUT, TEXTAREA, SELECT, and contentEditable targets", () => {
    // Safe in Node when HTMLElement is undefined
    expect(shouldIgnorePlainKey(null)).toBe(false);

    class FakeHTMLElement {
      readonly tagName: string;
      readonly isContentEditable: boolean;
      constructor(tagName: string, isContentEditable = false) {
        this.tagName = tagName;
        this.isContentEditable = isContentEditable;
      }
    }
    vi.stubGlobal("HTMLElement", FakeHTMLElement);

    expect(shouldIgnorePlainKey(null)).toBe(false);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("DIV"))).toBe(false);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("BUTTON"))).toBe(false);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("INPUT"))).toBe(true);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("TEXTAREA"))).toBe(true);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("SELECT"))).toBe(true);
    expect(shouldIgnorePlainKey(new FakeHTMLElement("DIV", true))).toBe(true);
  });

  it("triggers branch-edit button or falls back to copying the latest user message into #prompt", () => {
    class FakeButton {
      disabled = false;
      hidden = false;
      clicked = 0;
      click(): void {
        this.clicked++;
      }
    }
    class FakeTextArea {
      disabled = false;
      value = "";
      focused = 0;
      dispatched: string[] = [];
      focus(): void {
        this.focused++;
      }
      dispatchEvent(ev: Event): boolean {
        this.dispatched.push(ev.type);
        return true;
      }
    }

    vi.stubGlobal("HTMLButtonElement", FakeButton);
    vi.stubGlobal("HTMLTextAreaElement", FakeTextArea);

    const editBtn = new FakeButton();
    const prompt = new FakeTextArea();
    const userTurns = [{ textContent: "  First question  " }, { textContent: "  Latest question  " }];

    const makeDoc = (withEditBtn: FakeButton | null, turns: Array<{ textContent: string }>): Document => {
      const stub = {
        getElementById(id: string) {
          if (id === "branch-edit-btn") return withEditBtn;
          if (id === "prompt") return prompt;
          return null;
        },
        querySelectorAll() {
          return turns;
        },
      };
      return Object.assign(Object.create(null), stub);
    };

    // 1. Active branch-edit button takes priority
    expect(triggerEditLastMessage(makeDoc(editBtn, userTurns))).toBe(true);
    expect(editBtn.clicked).toBe(1);
    expect(prompt.value).toBe("");

    // 2. Hidden or disabled branch-edit button falls back to #prompt
    editBtn.hidden = true;
    expect(triggerEditLastMessage(makeDoc(editBtn, userTurns))).toBe(true);
    expect(prompt.value).toBe("Latest question");
    expect(prompt.focused).toBe(1);
    expect(prompt.dispatched).toEqual(["input"]);

    // 3. Empty user message history returns false without mutating prompt
    prompt.value = "";
    expect(triggerEditLastMessage(makeDoc(null, []))).toBe(false);
    expect(prompt.value).toBe("");

    // 4. Disabled prompt returns false
    prompt.disabled = true;
    expect(triggerEditLastMessage(makeDoc(null, userTurns))).toBe(false);
  });

  it("returns a safe no-op cleanup when mounted without a DOM (SSR/Node)", () => {
    const teardown = mountKeyboardShortcuts();
    expect(typeof teardown).toBe("function");
    expect(() => teardown()).not.toThrow();
  });
});
