/**
 * Static and runtime contract check for ja/en i18n dictionary integrity (T927.3.1).
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  type MessageKey,
  loadLocaleCatalog,
  detectInitialLocale,
  getLocale,
  setLocale,
  t,
  toggleLocale,
} from "../../src/page/i18n.ts";

const enCatalog = await loadLocaleCatalog("en");
const jaCatalog = await loadLocaleCatalog("ja");
const enKeys = Object.keys(enCatalog).sort();
const jaKeys = Object.keys(jaCatalog).sort();

// 1. Exact key parity between en and ja
assert.deepEqual(jaKeys, enKeys, "ja and en message catalogs must have identical keys");

// 2. Non-empty translations and identical {placeholder} sets across locales
const placeholderRe = /\{([a-zA-Z0-9_]+)\}/g;
function extractPlaceholders(text: string): string[] {
  const found: string[] = [];
  for (const m of text.matchAll(placeholderRe)) {
    if (m[1]) found.push(m[1]);
  }
  return found.sort();
}

for (const key of enKeys) {
  const k = key as MessageKey;
  const enVal = enCatalog[k];
  const jaVal = jaCatalog[k];
  assert.ok(enVal.trim().length > 0, `Empty en translation for ${k}`);
  assert.ok(jaVal.trim().length > 0, `Empty ja translation for ${k}`);
  assert.deepEqual(
    extractPlaceholders(jaVal),
    extractPlaceholders(enVal),
    `Placeholder mismatch for key ${k}: en=${enVal} vs ja=${jaVal}`,
  );
}

// 3. Locale detection, interpolation, and toggle behavior
assert.equal(detectInitialLocale(null, "ja-JP"), "ja");
assert.equal(detectInitialLocale(null, "en-US"), "en");
assert.equal(detectInitialLocale("en", "ja-JP"), "en");
assert.equal(detectInitialLocale("ja", "en-US"), "ja");

setLocale("en");
assert.equal(getLocale(), "en");
assert.equal(t("status.loadingModel", { model: "tiny-lm" }), "Loading tiny-lm...");
assert.equal(t("status.progress", { done: 3, total: 10 }), "Progress: 3 / 10");

assert.equal(toggleLocale(), "ja");
assert.equal(t("status.loadingModel", { model: "tiny-lm" }), "tiny-lm を読み込み中...");
assert.equal(t("status.progress", { done: 3, total: 10 }), "進捗: 3 / 10");

// 4. Every data-i18n attribute across all 3 HTML pages must reference a valid key
const attrRe = /data-i18n(?:-(?:placeholder|aria))?="([^"]+)"/g;
const validKeys = new Set(enKeys);
for (const htmlPath of ["index.html", "benchmark/index.html", "decide/index.html"]) {
  const html = readFileSync(htmlPath, "utf-8");
  const matches = Array.from(html.matchAll(attrRe));
  assert.ok(matches.length > 0, `${htmlPath} should contain at least one data-i18n attribute`);
  for (const m of matches) {
    const key = m[1];
    assert.ok(key && validKeys.has(key), `${htmlPath} references unknown i18n key: ${String(key)}`);
  }
}

console.log(`i18n-check: ok (${enKeys.length} ja/en keys, placeholders, and 3-page attributes verified)`);
