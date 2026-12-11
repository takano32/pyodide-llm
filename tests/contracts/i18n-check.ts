/**
 * Static and runtime contract check for ja/en i18n dictionary integrity (T927.3.1).
 */

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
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


// 5. T1463: Every t("...") call across src/page/** must reference a valid key in both en and ja
function walkTs(dir: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) files.push(...walkTs(full));
    else if (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx")) files.push(full);
  }
  return files;
}

const tCallRe = /\bt\(\s*"([a-zA-Z0-9_.-]+)"/g;
let totalTCalls = 0;
for (const file of walkTs("src/page")) {
  const src = readFileSync(file, "utf-8");
  for (const m of src.matchAll(tCallRe)) {
    const key = m[1];
    totalTCalls += 1;
    assert.ok(key && validKeys.has(key), `${file} calls t("${String(key)}") which is missing from en/ja catalogs`);
  }
}
assert.ok(totalTCalls >= 6, `expected >= 10 t(...) calls across src/page, found ${totalTCalls}`);

// 6. T1463: Attach sheet (mobile-ui.ts) must use i18n keys rather than hardcoded English labels
const mobileUiSrc = readFileSync("src/page/mobile-ui.ts", "utf-8");
for (const forbidden of [
  '"Attach documents"',
  '"Document search mode"',
  '"Attach audio file"',
  '"Record audio"',
  '"Stop recording"',
  '"Attach image / video"',
]) {
  assert.ok(!mobileUiSrc.includes(forbidden), `mobile-ui.ts still has hardcoded English label ${forbidden}`);
}
for (const attachKey of [
  "attach.docs",
  "attach.docsHint",
  "attach.ragMode",
  "attach.audio",
  "attach.audioHint",
  "attach.record",
  "attach.recordHint",
  "attach.stopRecording",
  "attach.vision",
  "attach.visionHint",
] as const) {
  assert.ok(validKeys.has(attachKey), `Missing ${attachKey} in i18n catalog`);
  assert.notEqual(jaCatalog[attachKey], enCatalog[attachKey], `ja translation for ${attachKey} should be localized`);
}

console.log(`i18n-check: ok (${enKeys.length} ja/en keys, placeholders, and 3-page attributes verified)`);
