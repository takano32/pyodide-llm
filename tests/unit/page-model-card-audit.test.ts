// tests/unit/page-model-card-audit.test.ts (T2012): Audit & contract tests for src/page/components/ModelCard.tsx
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const MODEL_CARD_PATH = resolve(process.cwd(), "src/page/components/ModelCard.tsx");
const SOURCE = readFileSync(MODEL_CARD_PATH, "utf8");

describe("ModelCard optionIdFor DOM ID sanitization contract", () => {
  it("exports optionIdFor sanitizing arbitrary model IDs into valid HTML/ARIA option IDs", () => {
    expect(SOURCE).toContain("export function optionIdFor(modelId: string): string");
    expect(SOURCE).toContain('return `picker-opt-${modelId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;');

    const sanitize = (modelId: string): string => `picker-opt-${modelId.replace(/[^a-zA-Z0-9_-]/g, "_")}`;
    expect(sanitize("qwen2.5-0.5b-q4")).toBe("picker-opt-qwen2_5-0_5b-q4");
    expect(sanitize("org/model:v1.2 (fp16)")).toBe("picker-opt-org_model_v1_2__fp16_");
    expect(sanitize("simple_id-123")).toBe("picker-opt-simple_id-123");
    expect(sanitize("a/b@c")).toMatch(/^picker-opt-[a-zA-Z0-9_-]+$/);
  });
});

describe("ModelCard.tsx accessibility (ARIA & keyboard) contracts", () => {
  it("implements listbox/option semantics, active-descendant IDs, and disclosure ARIA attributes", () => {
    expect(SOURCE).toContain('id="picker-model-list"');
    expect(SOURCE).toContain('role="listbox"');
    expect(SOURCE).toContain('aria-label="Model families"');
    expect(SOURCE).toContain('role="option"');
    expect(SOURCE).toContain("id={optionIdFor(item.id)}");
    expect(SOURCE).toContain('aria-selected={isFocused ? "true" : "false"}');
    expect(SOURCE).toContain('aria-current={isCurrent ? "true" : undefined}');
    expect(SOURCE).toContain("aria-expanded={isExpanded}");
    expect(SOURCE).toContain("aria-controls={variantsId}");
    expect(SOURCE).toContain('role="status"');
    expect(SOURCE).toContain('aria-live="polite"');
  });

  it("marks decorative glyphs aria-hidden and gives every <button> an explicit type='button'", () => {
    expect(SOURCE).toContain('<span aria-hidden="true">★ </span>');
    expect(SOURCE).toContain('<span aria-hidden="true">{isExpanded ? "▾ " : "▸ "}</span>');

    const buttonTags = [...SOURCE.matchAll(/<button\b[\s\S]*?>/g)].map((m) => m[0]);
    expect(buttonTags.length).toBe(4);
    for (const tag of buttonTags) {
      expect(tag).toContain('type="button"');
    }
  });
});

describe("ModelCard.tsx mobile 375px layout, lazy-load boundary, and interaction contracts", () => {
  it("avoids hardcoded inline pixel widths so CSS handles 375px mobile viewports cleanly", () => {
    expect(SOURCE).not.toMatch(/\bstyle\s*=\s*\{/);
    expect(SOURCE).not.toMatch(/\bwidth\s*:\s*["']?\d+px/);
    expect(SOURCE).toContain('class="picker-variant"');
    expect(SOURCE).toContain('class="picker-variant-label"');
    expect(SOURCE).toContain('class="picker-variant-badges"');
  });

  it("preserves lazy-load boundary by importing only lightweight metadata/types (no runtime/worker/Pyodide)", () => {
    const imports = [...SOURCE.matchAll(/from\s+["']([^"']+)["']/g)].map((m) => m[1] ?? "");
    expect(imports.length).toBeGreaterThanOrEqual(2);
    for (const spec of imports) {
      expect(spec).not.toMatch(/worker|forward|pyodide|runtime\/gpu|shaders/);
    }
  });

  it("supports pin/current/OPFS/device/compatibility badges and preview/choose/empty-filter callbacks", () => {
    expect(SOURCE).toContain("assessCompatibility(item.entry, env)");
    expect(SOURCE).toContain("formatBytes(item.downloadBytes)");
    expect(SOURCE).toContain("isPinned");
    expect(SOURCE).toContain("isCurrent");
    expect(SOURCE).toContain("isKept");
    expect(SOURCE).toContain("onClick={() => onFocus(item.id)}");
    expect(SOURCE).toContain("onDblClick={() => onChoose(item.id)}");
    expect(SOURCE).toContain("onClick={onShowAllDevices}");
    expect(SOURCE).toContain("onClick={onResetFilters}");
  });
});

describe("ModelCard.tsx strict TypeScript cleanliness", () => {
  it("contains zero any, zero @ts-ignore/@ts-expect-error, and zero unsafe type assertions", () => {
    expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(SOURCE).not.toContain("@ts-ignore");
    expect(SOURCE).not.toContain("@ts-expect-error");
    expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    expect(SOURCE).toContain("readonly item: PickerModelMeta;");
    expect(SOURCE).toContain("readonly families: readonly PickerFamilyGroup[];");
  });
});
