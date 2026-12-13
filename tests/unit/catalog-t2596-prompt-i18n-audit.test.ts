// T2596: Audit & regression tests for per-model default `prompt` / `placeholder`
// JA/EN localization consistency, naturalness, and i18n dictionary parity across
// `catalog/models.json`, `CATALOG_RECIPES`, `MODELS`, and `src/page/locales/{en,ja}.ts`.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_RECIPES } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { MODELS } from "../../src/models/listed.ts";
import { loadLocaleCatalog, type MessageKey, t } from "../../src/page/i18n.ts";
import { en } from "../../src/page/locales/en.ts";
import { ja } from "../../src/page/locales/ja.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");

const JA_CHAR_PATTERN = /[\u3040-\u30ff\u4e00-\u9fff]/;
const STUB_PATTERN = /\b(?:TODO|TBD|FIXME|XXX|LOREM IPSUM)\b|\?\?\?/i;
// Disallow replacement char (U+FFFD) and ASCII control characters except LF (\x0a).
const BROKEN_CHAR_PATTERN = /\uFFFD|[\u0000-\u0009\u000b-\u001f\u007f]/;
const INTERPOLATION_TOKEN_PATTERN = /\{([a-zA-Z0-9_]+)\}/g;

// Japanese-capable models whose default prompt or placeholder is intentionally in English:
// - EN->JA translation models supply an English source sentence to translate into Japanese.
// - Multilingual SmolLM3 3B entries currently use English default prompt/placeholder.
const INTENTIONAL_EN_PROMPT_ON_JA_MODELS = new Set([
  "firefox-en-ja",
  "hf-lfm2-350m-enjp-mt-to-japanese",
  "hf-plamo-3-translate-0.8b",
  "hf-plamo-3-translate-0.8b-q2",
  "hf-plamo-3-translate-2b",
  "hf-plamo-3-translate-2b-q2",
  "hf-plamo-3-translate-8b",
  "hf-smollm3-3b",
  "hf-smollm3-3b-thinking",
]);

const INTENTIONAL_EN_PLACEHOLDER_ON_JA_MODELS = new Set([
  "firefox-en-ja",
  "hf-lfm2-350m-enjp-mt-to-japanese",
  "hf-smollm3-3b",
  "hf-smollm3-3b-thinking",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModels(): Record<string, unknown>[] {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed.models)) {
    throw new Error("catalog/models.json missing expected models array");
  }
  const result: Record<string, unknown>[] = [];
  for (const item of parsed.models) {
    if (isRecord(item)) result.push(item);
  }
  return result;
}

function hasBalancedPairs(text: string, open: string, close: string): boolean {
  let depth = 0;
  for (const ch of text) {
    if (ch === open) depth += 1;
    else if (ch === close) {
      depth -= 1;
      if (depth < 0) return false;
    }
  }
  return depth === 0;
}

function extractInterpolationTokens(text: string): string[] {
  const tokens: string[] = [];
  for (const match of text.matchAll(INTERPOLATION_TOKEN_PATTERN)) {
    const token = match[1];
    if (token) tokens.push(token);
  }
  return tokens.sort();
}

describe("T2596: catalog default prompt & placeholder audit", () => {
  const rawModels = loadRawCatalogModels();

  it("ensures every catalog model has non-empty, clean, stub-free, balanced prompt and placeholder", () => {
    expect(MODELS.length).toBe(rawModels.length);
    expect(MODELS.length).toBeGreaterThan(0);

    const rawById = new Map<string, Record<string, unknown>>();
    for (const raw of rawModels) {
      if (typeof raw.id === "string") rawById.set(raw.id, raw);
    }

    for (const entry of MODELS) {
      const raw = rawById.get(entry.id);
      const recipe = CATALOG_RECIPES.recipes[entry.id];
      expect(raw, `missing raw entry for ${entry.id}`).toBeDefined();
      expect(recipe, `missing recipe for ${entry.id}`).toBeDefined();

      // Raw catalog, split recipe, and runtime MODELS agree verbatim.
      expect(raw?.prompt, `raw prompt mismatch for ${entry.id}`).toBe(entry.prompt);
      expect(raw?.placeholder, `raw placeholder mismatch for ${entry.id}`).toBe(entry.placeholder);
      expect(recipe?.prompt, `recipe prompt mismatch for ${entry.id}`).toBe(entry.prompt);
      expect(recipe?.placeholder, `recipe placeholder mismatch for ${entry.id}`).toBe(
        entry.placeholder,
      );

      for (const [field, value] of [
        ["prompt", entry.prompt],
        ["placeholder", entry.placeholder],
      ] as const) {
        expect(typeof value, `${entry.id}.${field} must be string`).toBe("string");
        expect(value.trim().length, `${entry.id}.${field} must be non-empty`).toBeGreaterThan(0);
        expect(value, `${entry.id}.${field} has leading/trailing whitespace`).toBe(value.trim());
        expect(value, `${entry.id}.${field} has broken/control chars`).not.toMatch(
          BROKEN_CHAR_PATTERN,
        );
        expect(value, `${entry.id}.${field} contains stub marker`).not.toMatch(STUB_PATTERN);

        for (const [open, close] of [
          ["(", ")"],
          ["（", "）"],
          ["「", "」"],
          ["『", "』"],
          ["【", "】"],
        ] as const) {
          expect(
            hasBalancedPairs(value, open, close),
            `${entry.id}.${field} has unbalanced ${open}${close}: ${value}`,
          ).toBe(true);
        }
      }

      // Default prompt must not contain unexpanded template placeholders.
      expect(entry.prompt, `${entry.id}.prompt has raw {prompt}`).not.toContain("{prompt");
    }
  });

  it("aligns default prompt & placeholder language with each model's japanese flag and task role", () => {
    for (const entry of MODELS) {
      const promptHasJa = JA_CHAR_PATTERN.test(entry.prompt);
      const placeholderHasJa = JA_CHAR_PATTERN.test(entry.placeholder);

      if (!entry.japanese) {
        expect(
          promptHasJa,
          `non-Japanese model ${entry.id} should not have Japanese prompt: ${entry.prompt}`,
        ).toBe(false);
        expect(
          placeholderHasJa,
          `non-Japanese model ${entry.id} should not have Japanese placeholder: ${entry.placeholder}`,
        ).toBe(false);
      } else {
        if (!INTENTIONAL_EN_PROMPT_ON_JA_MODELS.has(entry.id)) {
          expect(
            promptHasJa,
            `Japanese model ${entry.id} should have Japanese prompt: ${entry.prompt}`,
          ).toBe(true);
        }
        if (!INTENTIONAL_EN_PLACEHOLDER_ON_JA_MODELS.has(entry.id)) {
          expect(
            placeholderHasJa,
            `Japanese model ${entry.id} should have Japanese placeholder: ${entry.placeholder}`,
          ).toBe(true);
        }
      }

      // Coding-focused English models should use a coding prompt and placeholder.
      if (entry.placeholder.includes("Ask for code")) {
        expect(entry.prompt.toLowerCase()).toContain("python");
      }

      // Translation models should provide translation-oriented guidance in placeholder.
      if (entry.id.includes("translate") || entry.id.includes("-en-ja") || entry.id.includes("-ja-en")) {
        expect(
          entry.placeholder.includes("translate") ||
            entry.placeholder.includes("Translate") ||
            entry.placeholder.includes("訳す") ||
            entry.placeholder.includes("訳したい"),
          `translation model ${entry.id} placeholder should mention translation: ${entry.placeholder}`,
        ).toBe(true);
      }
    }
  });

  it("renders every model's default prompt cleanly through its configured chat template", () => {
    for (const entry of MODELS) {
      if (!entry.template) continue;
      const rendered = filled(entry.template, entry.prompt);
      expect(rendered.length, `${entry.id} rendered prompt should be non-empty`).toBeGreaterThan(0);
      expect(rendered, `${entry.id} rendered prompt still contains {prompt}`).not.toContain(
        "{prompt",
      );
      expect(rendered, `${entry.id} rendered prompt should embed default prompt`).toContain(
        entry.prompt.trim(),
      );
    }
  });
});

describe("T2596: JA/EN i18n prompt, placeholder, and message dictionary audit", () => {
  const enKeys = Object.keys(en).sort();
  const jaKeys = Object.keys(ja).sort();

  it("maintains exact key parity and clean, balanced values across en.ts and ja.ts", () => {
    expect(enKeys).toEqual(jaKeys);
    expect(enKeys.length).toBeGreaterThan(0);

    for (const key of enKeys as MessageKey[]) {
      const enVal = en[key];
      const jaVal = ja[key];

      for (const [locale, value] of [
        ["en", enVal],
        ["ja", jaVal],
      ] as const) {
        expect(typeof value, `${locale}.${key} must be string`).toBe("string");
        expect(value.trim().length, `${locale}.${key} must be non-empty`).toBeGreaterThan(0);
        expect(value, `${locale}.${key} has broken/control chars`).not.toMatch(BROKEN_CHAR_PATTERN);
        expect(value, `${locale}.${key} contains stub marker`).not.toMatch(STUB_PATTERN);

        for (const [open, close] of [
          ["(", ")"],
          ["（", "）"],
        ] as const) {
          expect(
            hasBalancedPairs(value, open, close),
            `${locale}.${key} has unbalanced ${open}${close}: ${value}`,
          ).toBe(true);
        }
      }

      // Interpolation tokens ({model}, {count}, etc.) must match identically in both locales.
      expect(
        extractInterpolationTokens(jaVal),
        `interpolation mismatch for key ${key}`,
      ).toEqual(extractInterpolationTokens(enVal));

      // Trailing ellipsis formatting stays consistent between EN and JA.
      expect(
        jaVal.endsWith("..."),
        `ellipsis mismatch for key ${key} (en=${enVal}, ja=${jaVal})`,
      ).toBe(enVal.endsWith("..."));
    }
  });

  it("provides localized prompt/placeholder UI keys and interpolates parameters in both locales", async () => {
    await loadLocaleCatalog("ja");

    const promptRelatedKeys: MessageKey[] = [
      "chat.promptPlaceholder",
      "picker.searchPlaceholder",
      "shortcuts.send",
      "chat.send",
      "chat.clear",
      "picker.title",
      "picker.showing",
      "lang.toggle",
      "lang.toggleAria",
    ];

    for (const key of promptRelatedKeys) {
      expect(en[key].trim().length).toBeGreaterThan(0);
      expect(ja[key].trim().length).toBeGreaterThan(0);
      if (key !== "lang.toggle") {
        expect(JA_CHAR_PATTERN.test(ja[key]), `ja.${key} should contain Japanese text`).toBe(true);
      }
    }

    // Language toggle labels point to the opposite language.
    expect(en["lang.toggle"]).toBe("日本語");
    expect(ja["lang.toggle"]).toBe("EN");

    // Interpolation works cleanly in both locales without leaving raw {token} placeholders.
    const enSearch = t("picker.searchPlaceholder", { count: MODELS.length }, "en");
    const jaSearch = t("picker.searchPlaceholder", { count: MODELS.length }, "ja");
    expect(enSearch).toContain(String(MODELS.length));
    expect(jaSearch).toContain(String(MODELS.length));
    expect(enSearch).not.toContain("{count}");
    expect(jaSearch).not.toContain("{count}");

    const enShowing = t("picker.showing", { shown: 10, total: 237, families: 42 }, "en");
    const jaShowing = t("picker.showing", { shown: 10, total: 237, families: 42 }, "ja");
    expect(enShowing).not.toMatch(INTERPOLATION_TOKEN_PATTERN);
    expect(jaShowing).not.toMatch(INTERPOLATION_TOKEN_PATTERN);
  });
});
