import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const COMPONENTS_DIR = resolve(import.meta.dirname, "../../src/page/components");
const TSX_FILES = readdirSync(COMPONENTS_DIR)
  .filter((name) => name.endsWith(".tsx"))
  .sort();

const COMPONENT_SOURCES = new Map<string, string>(
  TSX_FILES.map((name) => [name, readFileSync(resolve(COMPONENTS_DIR, name), "utf8")]),
);

function sourceOf(filename: string): string {
  const src = COMPONENT_SOURCES.get(filename);
  if (src === undefined) throw new Error(`Missing component source: ${filename}`);
  return src;
}

describe("T2100: src/page/components/*.tsx inventory & exported signatures", () => {
  it("covers every Preact TSX component and verifies expected exported symbols", () => {
    expect(TSX_FILES).toEqual([
      "HistoryDrawer.tsx",
      "ModelCard.tsx",
      "ModelDetails.tsx",
      "ModelPicker.tsx",
      "ModelPickerFilters.tsx",
      "OfflineBanner.tsx",
      "StatusIndicator.tsx",
    ]);

    const expectedExports: Record<string, readonly string[]> = {
      "HistoryDrawer.tsx": ["renderThreadToChat", "HistoryDrawer", "mountHistoryDrawer"],
      "ModelCard.tsx": ["optionIdFor", "ModelCard", "ModelFamilyList"],
      "ModelDetails.tsx": ["ModelDetails"],
      "ModelPicker.tsx": ["ModelPicker", "mountModelPicker"],
      "ModelPickerFilters.tsx": [
        "TAG_LABELS",
        "SIZE_LABELS",
        "parseSort",
        "ModelPickerShelves",
        "ModelPickerFilters",
      ],
      "OfflineBanner.tsx": ["OfflineBanner", "mountOfflineBanner"],
      "StatusIndicator.tsx": ["StatusIndicator", "mountStatusIndicator"],
    };

    for (const [file, symbols] of Object.entries(expectedExports)) {
      const src = sourceOf(file);
      for (const sym of symbols) {
        expect(src, `${file} missing export ${sym}`).toMatch(
          new RegExp(`export\\s+(?:function|const)\\s+${sym}\\b`),
        );
      }
    }
  });
});

describe("T2100: strict TypeScript & XSS hygiene across all Preact TSX components", () => {
  it("has zero any, @ts-ignore, non-const casts, bare catch, dangerouslySetInnerHTML, or untyped buttons", () => {
    for (const [file, src] of COMPONENT_SOURCES) {
      expect(src, `${file} must not use any`).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(src, `${file} must not use @ts-ignore/@ts-expect-error`).not.toMatch(
        /@ts-ignore|@ts-expect-error/,
      );
      expect(src, `${file} must not use non-const type assertions`).not.toMatch(
        /\bas\s+(?!const\b)[A-Za-z_]/,
      );
      expect(src, `${file} must not use bare catch {}`).not.toMatch(/catch\s*\{\s*\}/);
      expect(src, `${file} must not use dangerouslySetInnerHTML`).not.toContain(
        "dangerouslySetInnerHTML",
      );

      // Every <button> element must explicitly declare type="button" or type="submit".
      const buttonOpenTags = src.match(/<button\b[\s\S]*?>/g) ?? [];
      for (const tag of buttonOpenTags) {
        expect(tag, `${file} has <button> without explicit type`).toMatch(
          /\btype="(?:button|submit)"/,
        );
      }
    }
  });
});

describe("T2100: ARIA, keyboard navigation, and i18n contracts", () => {
  it("enforces ARIA dialog, combobox, listbox, switch, live-region, and keyboard contracts", () => {
    const picker = sourceOf("ModelPicker.tsx");
    expect(picker).toContain('role="dialog"');
    expect(picker).toContain('aria-modal="true"');
    expect(picker).toContain('aria-labelledby="picker-title"');
    expect(picker).toContain('role="combobox"');
    expect(picker).toContain("aria-activedescendant={activeOptionId}");
    expect(picker).toContain('aria-controls="picker-model-list"');
    expect(picker).toContain("event.isComposing");
    expect(picker).toContain('event.key === "Escape"');
    expect(picker).toContain('event.key === "Tab"');
    expect(picker).toContain('event.key === "ArrowDown"');
    expect(picker).toContain('event.key === "ArrowUp"');
    expect(picker).toContain('event.key === "Home"');
    expect(picker).toContain('event.key === "End"');
    expect(picker).toContain('event.key === "Enter"');
    expect(picker).toContain('from "../i18n.ts"');
    expect(picker).toContain("onLocaleChange");
    expect(picker).toContain('t("picker.title"');
    expect(picker).toContain('t("picker.showing"');

    const card = sourceOf("ModelCard.tsx");
    expect(card).toContain('role="listbox"');
    expect(card).toContain('role="option"');
    expect(card).toContain("aria-selected=");
    expect(card).toContain("aria-expanded={isExpanded}");
    expect(card).toContain('role="status"');
    expect(card).toContain("picker-opt-${modelId.replace(/[^a-zA-Z0-9_-]/g");

    const details = sourceOf("ModelDetails.tsx");
    expect(details).toContain('aria-label="Model details"');
    expect(details).toContain("aria-pressed=");

    const filters = sourceOf("ModelPickerFilters.tsx");
    expect(filters).toContain('role="switch"');
    expect(filters).toContain("aria-checked=");
    expect(filters).toContain("aria-pressed=");
    expect(filters).toContain('role="group"');
    expect(filters).toContain('aria-label="Filter by maker"');
    expect(filters).toContain('aria-label="Sort models"');
    expect(filters).toContain('value === "size-asc" || value === "size-desc" || value === "name"');

    const history = sourceOf("HistoryDrawer.tsx");
    expect(history).toContain("aria-expanded={open}");
    expect(history).toContain('aria-controls="history-drawer"');
    expect(history).toContain('aria-label="会話履歴"');
    expect(history).toContain('e.key === "Escape"');
    expect(history).toContain('role="status"');
    expect(history).toContain('aria-live="polite"');

    const offline = sourceOf("OfflineBanner.tsx");
    expect(offline).toContain('role="status"');
    expect(offline).toContain('aria-live="polite"');

    const status = sourceOf("StatusIndicator.tsx");
    expect(status).toContain('aria-live="off"');
  });

  it("verifies mount helpers guard null hosts and clean up listeners/scroll-locks", () => {
    const history = sourceOf("HistoryDrawer.tsx");
    expect(history).toContain("if (!header) return;");
    expect(history).toContain('document.body.classList.remove("drawer-scroll-lock")');

    const picker = sourceOf("ModelPicker.tsx");
    expect(picker).toContain("if (!selectEl || !selectEl.parentElement) return;");
    expect(picker).toContain('window.removeEventListener("keydown", onKeyDown)');
    expect(picker).toContain("window.removeEventListener(OFFLINE_KEPT_FILTER_EVENT, onOfflineFilter)");

    const offline = sourceOf("OfflineBanner.tsx");
    expect(offline).toContain("if (!anchor) return;");
    expect(offline).toContain("useEffect(() => attachOfflineListener(), []);");

    const status = sourceOf("StatusIndicator.tsx");
    expect(status).toContain("if (!container) return;");
  });
});
