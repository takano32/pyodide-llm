import { describe, expect, it } from "vitest";
import { setLocale, t } from "../../src/page/i18n.ts";
import { SHORTCUTS, shouldIgnorePlainKey } from "../../src/page/shortcuts.ts";

describe("T1474 desktop keyboard shortcuts", () => {
  it("lists all core desktop shortcuts including history toggle and last-message re-edit", () => {
    const keys = SHORTCUTS.map((s) => s.keys);
    expect(keys).toContain("Ctrl+Enter / Cmd+Enter");
    expect(keys).toContain("Esc");
    expect(keys).toContain("/");
    expect(keys).toContain("Alt+N");
    expect(keys).toContain("Alt+H");
    expect(keys).toContain("Alt+E");
    expect(keys).toContain("?");
    expect(SHORTCUTS.length).toBe(7);
  });

  it("provides non-empty EN and JA translations for every shortcut entry and settings trigger", () => {
    for (const locale of ["en", "ja"] as const) {
      setLocale(locale);
      for (const item of SHORTCUTS) {
        expect(t(item.labelKey).trim().length).toBeGreaterThan(0);
      }
      expect(t("shortcuts.openFromSettings").trim().length).toBeGreaterThan(0);
    }
  });

  it("handles null target safely in shouldIgnorePlainKey", () => {
    expect(shouldIgnorePlainKey(null)).toBe(false);
  });
});
