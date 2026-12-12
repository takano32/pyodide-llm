// tests/contracts/picker-ui-check.ts (T800.5): verifies model picker completeness (100% of MODELS),
// ?model= / FORMER_IDS resolution, OPFS shelf priority, recent/pinned persistence helpers, and
// native <select id="model"> + mobile CSS compatibility.
//
//   node tests/contracts/picker-ui-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { FORMER_IDS, MODELS, entryOf } from "../../src/models.ts";
import {
  PICKER_MODELS,
  assessCompatibility,
  filterAndSortModels,
  groupByFamily,
} from "../../src/models/picker-meta.ts";
import { MOBILE_MAX_BUFFER_BYTES } from "../../src/models/memory.ts";
import { loadLocaleCatalog, t } from "../../src/page/i18n.ts";
import {
  MAX_RECENT_MODELS,
  type StorageLike,
  loadPinnedModels,
  loadRecentModels,
  recordRecentModel,
  togglePinnedModel,
} from "../../src/page/picker-state.ts";

// 1. 100% of MODELS selectable through family grouping and unfiltered picker list
const allUnfiltered = filterAndSortModels(PICKER_MODELS, { worksOnly: false });
assert.equal(allUnfiltered.length, MODELS.length, "unfiltered picker must expose 100% of MODELS");
const familySelectable = new Set(groupByFamily(allUnfiltered).flatMap((f) => f.models.map((m) => m.id)));
for (const m of MODELS) {
  assert.ok(familySelectable.has(m.id), `model ${m.id} must be reachable via family cards`);
}

// 2. ?model= and FORMER_IDS resolve to models present in PICKER_MODELS
const pickerIds = new Set(PICKER_MODELS.map((m) => m.id));
for (const [oldId, currentId] of Object.entries(FORMER_IDS)) {
  const resolved = entryOf(oldId);
  assert.ok(resolved, `FORMER_IDS entry ${oldId} must resolve via entryOf`);
  assert.equal(resolved.id, currentId, `FORMER_IDS ${oldId} must map to ${currentId}`);
  assert.ok(pickerIds.has(resolved.id), `resolved model ${resolved.id} must exist in PICKER_MODELS`);
}

// 3. OPFS kept shelf priority and keptOnly filter
const keptIds = new Set(["tiny-lm", "stories260K"]);
const keptOnlyList = filterAndSortModels(PICKER_MODELS, { worksOnly: false, keptOnly: true, keptIds });
assert.deepEqual(
  new Set(keptOnlyList.map((m) => m.id)),
  keptIds,
  "keptOnly must return exact OPFS kept models",
);
const recommendedOrder = filterAndSortModels(PICKER_MODELS, { worksOnly: false, keptIds, sort: "recommended" });
assert.ok(
  keptIds.has(recommendedOrder[0]?.id ?? "") && keptIds.has(recommendedOrder[1]?.id ?? ""),
  "OPFS kept models must sort to top in recommended order",
);

// 4. Recent and pinned persistence helpers (dedup, LIFO, cap, ignore synthetic IDs)
const mem = new Map<string, string>();
const store: StorageLike = {
  getItem: (key) => mem.get(key) ?? null,
  setItem: (key, value) => {
    mem.set(key, value);
  },
};

assert.deepEqual(loadRecentModels(store), []);
recordRecentModel("tiny-lm", store);
recordRecentModel("stories260K", store);
recordRecentModel("local", store);
recordRecentModel("__other__", store);
recordRecentModel("tiny-lm", store);
assert.deepEqual(loadRecentModels(store), ["tiny-lm", "stories260K"]);

for (let i = 0; i < MAX_RECENT_MODELS + 3; i++) {
  recordRecentModel(`model-${i}`, store);
}
assert.equal(loadRecentModels(store).length, MAX_RECENT_MODELS, "recent list must be capped");

assert.deepEqual(loadPinnedModels(store), []);
togglePinnedModel("tiny-lm", store);
assert.deepEqual(loadPinnedModels(store), ["tiny-lm"]);
togglePinnedModel("tiny-lm", store);
assert.deepEqual(loadPinnedModels(store), []);

// 5. DOM & responsive CSS compatibility: native <select id="model"> preserved + mobile breakpoint present
const indexHtml = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
assert.match(indexHtml, /<select id="model"/, "index.html must keep <select id=\"model\"> for ?model= and E2E");

const pickerCss = [
  "../../src/styles/picker.css",
  "../../src/styles/tokens.css",
  "../../src/styles/picker/modal.css",
  "../../src/styles/picker/filters.css",
  "../../src/styles/picker/cards.css",
  "../../src/styles/picker/detail.css",
].map((rel) => fs.readFileSync(fileURLToPath(new URL(rel, import.meta.url)), "utf8")).join("\n");
assert.match(pickerCss, /\.picker-native-select\b/, "picker.css must style .picker-native-select");
assert.match(pickerCss, /@media\s*\(max-width:\s*(?:720|820)px\)/, "picker.css must include mobile breakpoint");
assert.match(pickerCss, /\.picker-family\s*\{[^}]*flex-shrink:\s*0;/, "picker.css must prevent .picker-family from collapsing in flex column");

// 6. Bilingual Japanese search aliases, NFKC full-width normalization, vision mmproj tag, and family sort order
assert.ok(filterAndSortModels(PICKER_MODELS, { worksOnly: false, query: "翻訳" }).length > 0, "Japanese alias 翻訳 must match translation models");
assert.ok(filterAndSortModels(PICKER_MODELS, { worksOnly: false, query: "思考" }).length > 0, "Japanese alias 思考 must match thinking models");
assert.ok(filterAndSortModels(PICKER_MODELS, { worksOnly: false, query: "軽量" }).length > 0, "Japanese alias 軽量 must match lightweight models");
assert.ok(filterAndSortModels(PICKER_MODELS, { worksOnly: false, query: "ｑｗｅｎ３" }).length > 0, "Full-width NFKC query must match Qwen3");
assert.ok(filterAndSortModels(PICKER_MODELS, { worksOnly: false, tags: ["vision"] }).length > 0, "Vision tag must match mmproj models");
const byName = groupByFamily(allUnfiltered, "name");
assert.ok(byName.length > 1 && byName[0].familyLabel.localeCompare(byName[1].familyLabel) <= 0, "groupByFamily(name) must sort by familyLabel");
assert.match(pickerCss, /prefers-reduced-motion/, "picker.css must respect prefers-reduced-motion");
const pickerTsx = ["ModelPicker.tsx", "ModelPickerFilters.tsx", "ModelCard.tsx", "ModelDetails.tsx"]
  .map((f) => fs.readFileSync(fileURLToPath(new URL(`../../src/page/components/${f}`, import.meta.url)), "utf8"))
  .join("\n");
assert.match(pickerTsx, /role="switch"/, "ModelPicker must render boolean filters as accessible toggle switches");
assert.match(pickerTsx, /id="picker-filter-panel"/, "ModelPicker must always render the filter panel");
assert.doesNotMatch(pickerTsx, /filtersOpen/, "ModelPicker filter panel must always be visible without a collapse gate");
assert.match(pickerTsx, /toggleShelfModel/, "ModelPicker shelf chips must toggle selection off when clicked again");
assert.match(pickerTsx, /aria-pressed=\{isShelfSelected \? "true" : "false"\}/, "ModelPicker shelf chips must expose aria-pressed toggle state");
assert.match(pickerCss, /\.picker-switch\b/, "picker.css must style .picker-switch");
assert.match(pickerTsx, /class="picker-maker"/, "ModelPicker must render maker filter dropdown");
assert.match(pickerCss, /\.picker-maker\b/, "picker.css must style .picker-maker");
assert.match(pickerTsx, /class="picker-delete-btn"/, "ModelPicker must render Delete button in preview card for kept models");
assert.match(pickerTsx, /deleteKeptModel/, "ModelPicker Delete button must invoke deleteKeptModel");
assert.match(pickerCss, /\.picker-delete-btn\b/, "picker.css must style .picker-delete-btn");


// 7. T920.3.2 & T920.3.3: maxBufferSize (683 MiB) caution badge, lightweight alternative, and high-RAM clean pass
const largeModel = entryOf("hf-qwen3-1.7b") ?? MODELS.find((m) => (m.converted ?? 0) > MOBILE_MAX_BUFFER_BYTES);
assert.ok(largeModel, "must have a >683 MiB model for buffer check");
const mobileCompat = assessCompatibility(largeModel, {
  deviceMemory: 4,
  hasWebGpu: true,
  maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
});
assert.ok(mobileCompat.bufferWarning, "low maxBufferSize (683 MiB) must emit bufferWarning");
assert.ok(mobileCompat.alternativeId, "exceeded buffer/memory model must offer lightweight alternative");

const tinyModel = entryOf("tiny-lm");
assert.ok(tinyModel, "tiny-lm must exist");
const desktopCompat = assessCompatibility(tinyModel, {
  deviceMemory: 8,
  hasWebGpu: true,
  maxBufferSize: 4 * 2 ** 30,
});
assert.equal(desktopCompat.level, "comfortable", "high-memory desktop must mark tiny-lm comfortable");
assert.equal(desktopCompat.bufferWarning, undefined, "high-memory desktop must not emit bufferWarning");
assert.equal(desktopCompat.alternativeId, undefined, "comfortable model must not show alternative link");

assert.match(pickerTsx, /picker-badge-buffer/, "ModelDetails must render .picker-badge-buffer");
assert.match(pickerTsx, /picker-alt-link/, "ModelDetails must render .picker-alt-link");

// 8. T2014: ModelPicker EN/JA i18n parity, mobile zoom/keyboard/contrast CSS, and lazy-load boundary
await loadLocaleCatalog("ja");
const pickerKeys = [
  "picker.triggerAria",
  "picker.title",
  "picker.searchPlaceholder",
  "picker.searchAria",
  "picker.clearSearch",
  "picker.close",
  "picker.showing",
  "picker.kbdHint",
  "picker.otherRepo",
] as const;
for (const key of pickerKeys) {
  const enVal = t(key, { model: "tiny-lm", count: 10, shown: 5, total: 10, families: 2 }, "en");
  const jaVal = t(key, { model: "tiny-lm", count: 10, shown: 5, total: 10, families: 2 }, "ja");
  assert.ok(enVal.length > 0 && jaVal.length > 0, `Empty picker i18n string for ${key}`);
  assert.notEqual(enVal, jaVal, `Untranslated Japanese picker string for ${key}`);
  assert.ok(!enVal.includes("{") && !jaVal.includes("{"), `Uninterpolated picker placeholder for ${key}`);
}
assert.match(pickerTsx, /onLocaleChange/, "ModelPicker must subscribe to locale changes");
assert.match(pickerCss, /font-size:\s*1rem/, "picker modal.css must set 1rem mobile search font-size to prevent iOS zoom");
assert.match(pickerCss, /@media\s*\(max-height:\s*420px\)/, "picker modal.css must compact layout for 375x300 virtual keyboard");
assert.match(pickerCss, /min-height:\s*44px/, "picker modal.css must enforce 44px touch targets on narrow mobile");
assert.match(pickerCss, /prefers-contrast:\s*more/, "picker modal.css must include high-contrast rules");
const mainTs = fs.readFileSync(fileURLToPath(new URL("../../src/page/main.ts", import.meta.url)), "utf8");
assert.match(mainTs, /import\(["']\.\/components\/ModelPicker\.tsx["']\)/, "ModelPicker must remain dynamically imported from main.ts");
assert.doesNotMatch(mainTs, /^import\s+.*from\s+["']\.\/components\/ModelPicker\.tsx["']/m, "ModelPicker must not be statically imported in main.ts");

console.log(
  `picker-ui-check: ok (${MODELS.length}/${MODELS.length} selectable, ${Object.keys(FORMER_IDS).length} FORMER_IDS, OPFS & recent/pin helpers, mobile CSS)`,
);
