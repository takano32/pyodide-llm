// T2592: Comprehensive audit & regression tests for ModelDetails.tsx, license full-text URLs
// & attribution helpers, parameter/quantization/capability metadata (PickerModelMeta),
// mobile/dark/a11y rules in detail.css, and EN/JA i18n picker key parity.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, MODELS, sources } from "../../src/models/listed.ts";
import { MOBILE_MAX_BUFFER_BYTES, modelBytes, weightsFor } from "../../src/models/memory.ts";
import {
  assessCompatibility,
  formatBytes,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";
import { loadLocaleCatalog } from "../../src/page/i18n.ts";
import { en } from "../../src/page/locales/en.ts";

const ROOT = process.cwd();
const MODEL_DETAILS_SRC = readFileSync(
  resolve(ROOT, "src/page/components/ModelDetails.tsx"),
  "utf8",
);
const SOURCES_LIST_SRC = readFileSync(resolve(ROOT, "src/page/sources-list.ts"), "utf8");
const DETAIL_CSS = readFileSync(resolve(ROOT, "src/styles/picker/detail.css"), "utf8");

describe("T2592: ModelDetails.tsx, license full-text attribution, metadata/badges, a11y, and i18n audit", () => {
  it("verifies license full-text URLs, attribution mapping, and safe external link hygiene", () => {
    // Every LICENSE_TEXTS URL must be a valid HTTPS URL (no javascript: or insecure http:).
    const licenseTextEntries = Object.entries(LICENSE_TEXTS);
    expect(licenseTextEntries.length).toBeGreaterThan(0);
    for (const [repo, url] of licenseTextEntries) {
      expect(LICENSES[repo]).toBeTruthy();
      const parsed = new URL(url);
      expect(parsed.protocol).toBe("https:");
    }

    // Every NOTICE maps to a repository with a declared license.
    const noticeEntries = Object.entries(NOTICES);
    expect(noticeEntries.length).toBeGreaterThan(0);
    for (const [repo, notice] of noticeEntries) {
      expect(LICENSES[repo]).toBeTruthy();
      expect(notice.trim().length).toBeGreaterThan(0);
    }

    // Every catalog source entry has a non-empty repo, license, and model name list.
    const allSources = sources();
    expect(allSources.length).toBeGreaterThan(0);
    for (const group of allSources) {
      expect(group.repo.length).toBeGreaterThan(0);
      expect(group.license.length).toBeGreaterThan(0);
      expect(group.names.length).toBeGreaterThan(0);
    }

    // sources-list.ts resolves full license text links cleanly (LOCAL_LICENSE -> LICENSE_TEXTS -> HF repo).
    expect(SOURCES_LIST_SRC).toContain("LOCAL_LICENSE[repo] ?? LICENSE_TEXTS[repo] ?? repoHref");
    expect(SOURCES_LIST_SRC).toContain("https://huggingface.co/${repo}");

    // ModelDetails.tsx renders license & sourceRepo safely without raw HTML injection or unsafe target="_blank".
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta.license && (");
    expect(MODEL_DETAILS_SRC).toContain("<dt>License</dt>");
    expect(MODEL_DETAILS_SRC).toContain("<dd>{previewMeta.license}</dd>");
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta.sourceRepo && (");
    expect(MODEL_DETAILS_SRC).toContain("<dt>Source</dt>");
    expect(MODEL_DETAILS_SRC).toContain('<dd class="picker-mono">{previewMeta.sourceRepo}</dd>');
    expect(MODEL_DETAILS_SRC).not.toContain("dangerouslySetInnerHTML");

    // Any external anchor with target="_blank" in ModelDetails.tsx must include rel="noopener".
    const blankAnchors = MODEL_DETAILS_SRC.match(/<a\b[^>]*target="_blank"[^>]*>/g) ?? [];
    for (const anchor of blankAnchors) {
      expect(anchor).toMatch(/\brel="[^"]*\bnoopener\b[^"]*"/);
    }
  });

  it("verifies parameter count, quantization bitwidth, size formatting, and capability badges across catalog models", () => {
    // formatBytes handles B, KB, MB, and GB cleanly for ModelDetails <dd> display.
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(48_000)).toBe("48 KB");
    expect(formatBytes(92_000_000)).toBe("92 MB");
    expect(formatBytes(4_300_000_000)).toBe("4.30 GB");
    expect(formatBytes(10_100_000_000)).toBe("10.1 GB");

    // Representative capability coverage: thinking + vision + ternary (hf-ternary-bonsai-2-27b-thinking).
    const ternaryVision = entryOf("hf-ternary-bonsai-2-27b-thinking");
    expect(ternaryVision).toBeDefined();
    if (!ternaryVision) return;
    const ternaryMeta = normalizeModelMeta(ternaryVision);
    expect(ternaryMeta.paramsB).toBe(27.0);
    expect(ternaryMeta.contextLength).toBe(32768);
    expect(ternaryMeta.architecture).toBe("qwen3");
    expect(ternaryMeta.tags).toEqual(expect.arrayContaining(["japanese", "thinking", "vision"]));
    expect(weightsFor(ternaryVision, null, 8)).toBe("ternary");
    expect(modelBytes(ternaryVision, true)).toBe(7_200_000_000);

    // Representative translation model (hf-plamo-3-translate-0.8b-q2) carries translation tag & LICENSE_TEXTS link.
    const translationEntry = entryOf("hf-plamo-3-translate-0.8b-q2");
    expect(translationEntry).toBeDefined();
    if (!translationEntry) return;
    const translationMeta = normalizeModelMeta(translationEntry);
    expect(translationMeta.tags).toContain("translation");
    expect(translationMeta.license.length).toBeGreaterThan(0);

    // Representative built-in lightweight model (tiny-lm) carries site + japanese tags and fits mobile WebGPU.
    const tinyEntry = entryOf("tiny-lm");
    expect(tinyEntry).toBeDefined();
    if (!tinyEntry) return;
    const tinyMeta = normalizeModelMeta(tinyEntry);
    expect(tinyMeta.tags).toEqual(expect.arrayContaining(["japanese", "site"]));
    const tinyCompat = assessCompatibility(tinyEntry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(tinyCompat.level).toBe("comfortable");
    expect(tinyCompat.bufferWarning).toBeUndefined();

    // ModelDetails.tsx renders deviceClass, compat level, GPU buffer limit, OPFS badge, and dynamic capability tags.
    expect(MODEL_DETAILS_SRC).toContain("data-device-class={previewMeta.deviceClass}");
    expect(MODEL_DETAILS_SRC).toContain("{previewMeta.deviceClassLabel}");
    expect(MODEL_DETAILS_SRC).toContain("data-level={previewCompat.level}");
    expect(MODEL_DETAILS_SRC).toContain("{previewCompat.label}");
    expect(MODEL_DETAILS_SRC).toContain("GPU buffer limit");
    expect(MODEL_DETAILS_SRC).toContain("Saved in OPFS");
    expect(MODEL_DETAILS_SRC).toContain("previewMeta.tags.map((tag) =>");

    // All catalog models normalize cleanly with valid license/maker/sizeBand/deviceClass fields.
    expect(MODELS.length).toBeGreaterThan(0);
    for (const model of MODELS) {
      const meta = normalizeModelMeta(model);
      expect(meta.id).toBe(model.id);
      expect(meta.makerLabel.length).toBeGreaterThan(0);
      expect(meta.deviceClassLabel.length).toBeGreaterThan(0);
      expect(meta.downloadBytes).toBeGreaterThanOrEqual(0);
    }
  });

  it("enforces ARIA semantics, keyboard-safe controls, sticky scroll state, and mobile 375px CSS rules", () => {
    // Landmark, heading, and definition list semantics
    expect(MODEL_DETAILS_SRC).toContain("<aside");
    expect(MODEL_DETAILS_SRC).toContain('aria-label="Model details"');
    expect(MODEL_DETAILS_SRC).toContain('<h3 class="picker-preview-title">{previewMeta.name}</h3>');
    expect(MODEL_DETAILS_SRC).toContain('<dl class="picker-specs">');
    expect(MODEL_DETAILS_SRC).toContain('data-scrolled={String(previewScrolled)}');
    expect(MODEL_DETAILS_SRC).toContain(
      "onScroll={(event) => onScroll(event.currentTarget.scrollTop > 4)}",
    );

    // Every <button> explicitly sets type="button" to prevent accidental form submission.
    const buttons = MODEL_DETAILS_SRC.match(/<button[\s\S]*?>/g) ?? [];
    expect(buttons.length).toBeGreaterThanOrEqual(4);
    for (const btn of buttons) {
      expect(btn).toContain('type="button"');
    }
    expect(MODEL_DETAILS_SRC).toContain('aria-pressed={isPinned ? "true" : "false"}');
    expect(MODEL_DETAILS_SRC).toContain("disabled={deletingId === previewMeta.id}");

    // Strict TypeScript hygiene in ModelDetails.tsx
    const codeOnly = MODEL_DETAILS_SRC.replace(/\/\/.*$/gm, "");
    expect(codeOnly).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(MODEL_DETAILS_SRC).not.toContain("@ts-ignore");
    expect(MODEL_DETAILS_SRC).not.toContain("@ts-expect-error");

    // Responsive mobile & dark-mode / touch-hover rules in src/styles/picker/detail.css
    expect(DETAIL_CSS).toContain("@media (max-width: 820px)");
    expect(DETAIL_CSS).toContain("max-height: 34dvh;");
    expect(DETAIL_CSS).toContain("overflow-wrap: anywhere;");
    expect(DETAIL_CSS).toContain("overscroll-behavior: contain;");
    expect(DETAIL_CSS).toContain("@media (prefers-color-scheme: dark)");
    expect(DETAIL_CSS).toContain("@media (hover: hover)");
  });

  it("maintains complete EN/JA i18n key parity and placeholder preservation for picker keys", async () => {
    const ja = await loadLocaleCatalog("ja");
    const enMap = new Map(Object.entries(en));
    const jaMap = new Map(Object.entries(ja));
    expect([...jaMap.keys()].sort()).toEqual([...enMap.keys()].sort());

    const pickerEntries = [...enMap.entries()].filter(([key]) => key.startsWith("picker."));
    expect(pickerEntries.length).toBeGreaterThanOrEqual(8);

    const placeholderPattern = /\{[a-zA-Z0-9_]+\}/g;
    for (const [key, enVal] of pickerEntries) {
      const jaVal = jaMap.get(key) ?? "";
      expect(enVal.trim().length).toBeGreaterThan(0);
      expect(jaVal.trim().length).toBeGreaterThan(0);

      const enPlaceholders = (enVal.match(placeholderPattern) ?? []).sort();
      const jaPlaceholders = (jaVal.match(placeholderPattern) ?? []).sort();
      expect(jaPlaceholders).toEqual(enPlaceholders);
    }
  });
});
