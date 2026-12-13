import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(new URL("../..", import.meta.url).pathname);

function readFile(relPath: string): string {
  return fs.readFileSync(path.join(ROOT, relPath), "utf8");
}

const MODEL_DETAILS_SRC = readFile("src/page/components/ModelDetails.tsx");
const DETAIL_CSS = readFile("src/styles/picker/detail.css");
const MAIN_TS = readFile("src/page/main.ts");

describe("UI component audit: src/page/components/ModelDetails.tsx (T2013)", () => {
  it("satisfies strict TypeScript cleanliness with readonly props and zero unsafe escapes", () => {
    const codeOnly = MODEL_DETAILS_SRC.replace(/\/\/.*$/gm, "");
    expect(codeOnly).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(MODEL_DETAILS_SRC).not.toContain("@ts-ignore");
    expect(MODEL_DETAILS_SRC).not.toContain("@ts-expect-error");
    expect(codeOnly).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(codeOnly).not.toContain("dangerouslySetInnerHTML");

    // Exported types and component signature
    expect(MODEL_DETAILS_SRC).toContain("export type ModelCompatibility = ReturnType<typeof assessCompatibility>;");
    expect(MODEL_DETAILS_SRC).toContain("export function ModelDetails({");

    // All 12 component props are declared readonly
    const readonlyProps = MODEL_DETAILS_SRC.match(/readonly\s+[a-zA-Z0-9_]+\s*:/g);
    expect(readonlyProps).toHaveLength(12);
  });

  it("enforces ARIA landmark, heading/dl semantics, keyboard-safe buttons, and pressed/disabled states", () => {
    expect(MODEL_DETAILS_SRC).toContain("<aside");
    expect(MODEL_DETAILS_SRC).toContain('aria-label="Model details"');
    expect(MODEL_DETAILS_SRC).toContain('<h3 class="picker-preview-title">{previewMeta.name}</h3>');
    expect(MODEL_DETAILS_SRC).toContain('<dl class="picker-specs">');

    // Every <button> must explicitly specify type="button" for keyboard/form safety.
    const buttonTags = MODEL_DETAILS_SRC.match(/<button[\s\S]*?>/g) ?? [];
    expect(buttonTags.length).toBeGreaterThanOrEqual(4);
    for (const tag of buttonTags) {
      expect(tag).toContain('type="button"');
    }

    // Pin toggle exposes aria-pressed, delete button disables while deleting.
    expect(MODEL_DETAILS_SRC).toContain('aria-pressed={isPinned ? "true" : "false"}');
    expect(MODEL_DETAILS_SRC).toContain("disabled={deletingId === previewMeta.id}");
    expect(MODEL_DETAILS_SRC).toContain('data-scrolled={String(previewScrolled)}');
  });

  it("guards optional metadata, renders required badges, and provides a safe empty state", () => {
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta && previewCompat ? (");
    expect(MODEL_DETAILS_SRC).toContain('<p class="picker-preview-note">No model selected.</p>');

    // Required picker badges & device/compat metadata
    expect(MODEL_DETAILS_SRC).toContain("data-device-class={previewMeta.deviceClass}");
    expect(MODEL_DETAILS_SRC).toContain("data-level={previewCompat.level}");
    expect(MODEL_DETAILS_SRC).toContain("picker-badge-buffer");
    expect(MODEL_DETAILS_SRC).toContain("formatBytes(previewMeta.downloadBytes)");
    expect(MODEL_DETAILS_SRC).toContain("formatBytes(previewCompat.estimatedMemoryBytes)");
    expect(MODEL_DETAILS_SRC).toContain("key={tag}");

    // Optional fields guarded against undefined/empty values
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta.license && (");
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta.sourceRepo && (");
    expect(MODEL_DETAILS_SRC).toContain("{previewCompat.alternativeId && previewCompat.alternativeName && (");
    expect(MODEL_DETAILS_SRC).toContain('onClick={() => onChooseModel(previewCompat.alternativeId ?? "")}');
    expect(MODEL_DETAILS_SRC).toContain('class="picker-alt-link"');
  });

  it("supports mobile 375px responsive layout and stays behind the lazy-loaded ModelPicker boundary", () => {
    // Mobile 375px layout rules in detail.css: stacked pane, safe wrapping, touch-aware hover.
    expect(DETAIL_CSS).toContain("@media (max-width: 820px)");
    expect(DETAIL_CSS).toContain("max-height: 34dvh;");
    expect(DETAIL_CSS).toContain("overflow-wrap: anywhere;");
    expect(DETAIL_CSS).toContain("flex-wrap: wrap;");
    expect(DETAIL_CSS).toContain("@media (hover: hover)");

    // Lazy-load boundary: main.ts dynamically imports ModelPicker.tsx and does not statically import ModelDetails.tsx.
    expect(MAIN_TS).toContain('import("./components/ModelPicker.tsx")');
    expect(MAIN_TS).not.toContain("ModelDetails");
  });

  it("keeps user-facing labels clear and free of raw placeholder tokens", () => {
    for (const label of [
      "Reload model",
      "Load model",
      "Unpin",
      "Pin",
      "Deleting...",
      "Delete",
      "Maker",
      "Download",
      "Est. memory",
      "Backend",
      "Storage",
      "License",
      "Source",
      "Lightweight alternative:",
    ]) {
      expect(MODEL_DETAILS_SRC).toContain(label);
    }
    expect(MODEL_DETAILS_SRC).not.toMatch(/\b(?:TBD|FIXME|XXX)\b/);
  });
});
