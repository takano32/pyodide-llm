// tests/contracts/picker-meta-check.ts (T800.1): verifies normalized picker metadata covers 100%
// of MODELS, family grouping preserves every model, and assessCompatibility handles deviceMemory
// and size boundaries cleanly.
//
//   node tests/contracts/picker-meta-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";
import { DEFAULT_MODEL, MODELS, modelBytes } from "../../src/models.ts";
import {
  PICKER_MAKERS,
  PICKER_MODELS,
  assessCompatibility, assessOffloadCompatibility,
  filterAndSortModels,
  formatBytes,
  groupByFamily,
  sizeBandOf,
} from "../../src/models/picker-meta.ts";

// 1. 100% coverage of MODELS with valid familyId, familyLabel, variantLabel, sizeBand
assert.equal(PICKER_MODELS.length, MODELS.length, "PICKER_MODELS must cover 100% of MODELS");
const seenIds = new Set<string>();
for (const item of PICKER_MODELS) {
  assert.ok(!seenIds.has(item.id), `duplicate picker id: ${item.id}`);
  seenIds.add(item.id);
  assert.ok(item.familyId.length > 0, `empty familyId for ${item.id}`);
  assert.ok(item.familyLabel.length > 0, `empty familyLabel for ${item.id}`);
  assert.ok(item.variantLabel.length > 0, `empty variantLabel for ${item.id}`);
  assert.ok(item.estimatedMemoryBytes > 0, `non-positive estimatedMemoryBytes for ${item.id}`);
}

// 2. Family grouping preserves every single model without loss or duplication
const families = groupByFamily(PICKER_MODELS);
assert.ok(families.length > 10 && families.length < PICKER_MODELS.length, "families should meaningfully group variants");
const groupedIds = new Set(families.flatMap((family) => family.models.map((m) => m.id)));
assert.equal(groupedIds.size, MODELS.length, "groupByFamily must preserve 100% of MODELS");

// 3. Recommended presets exist and include DEFAULT_MODEL
const defaultMeta = PICKER_MODELS.find((m) => m.id === DEFAULT_MODEL.id);
assert.ok(defaultMeta, "DEFAULT_MODEL must exist in PICKER_MODELS");
assert.equal(defaultMeta.recommended, "default", "DEFAULT_MODEL must have recommended === 'default'");

// 4. Size bands
assert.equal(sizeBandOf(33e6), "tiny");
assert.equal(sizeBandOf(250e6), "small");
assert.equal(sizeBandOf(900e6), "medium");
assert.equal(sizeBandOf(3e9), "large");
assert.equal(formatBytes(33e6), "33 MB");
assert.equal(formatBytes(1.5e9), "1.50 GB");

// 5. Compatibility boundary checks
const tiny = MODELS.find((m) => m.id === "tiny-lm");
assert.ok(tiny, "tiny-lm must exist");
assert.equal(assessCompatibility(tiny, { deviceMemory: 4, hasWebGpu: false }).level, "comfortable");
assert.equal(assessCompatibility(tiny, { deviceMemory: 4, hasWebGpu: true }).backendHint, "WebGPU + CPU");

// Find a large desktop-only model (> 4 GB download/loaded)
const huge = MODELS.find((m) => (modelBytes(m, true) ?? 0) > 4e9);
assert.ok(huge, "catalog must contain a >4GB model for boundary testing");
assert.equal(
  assessCompatibility(huge, { deviceMemory: 4, hasWebGpu: false }).level,
  "exceeds",
  `expected ${huge.id} to exceed 4 GB deviceMemory`,
);
// Unknown deviceMemory (Safari/Firefox) should never hard-exceed; large models warn as heavy
const unknownEnv = assessCompatibility(huge, { deviceMemory: undefined });
assert.equal(unknownEnv.level, "heavy", `expected ${huge.id} to be heavy when deviceMemory is unknown`);

// 6. Filtering and sorting
const allUnfiltered = filterAndSortModels(PICKER_MODELS, { worksOnly: false });
assert.equal(allUnfiltered.length, MODELS.length, "unfiltered list must return all MODELS");

const worksOn4Gb = filterAndSortModels(PICKER_MODELS, { worksOnly: true }, { deviceMemory: 4 });
assert.ok(worksOn4Gb.length > 0 && worksOn4Gb.length < MODELS.length, "worksOnly on 4GB should filter out huge models");
assert.ok(!worksOn4Gb.some((m) => m.id === huge.id), "huge model must be excluded when worksOnly=true on 4GB");

const keptFirst = filterAndSortModels(
  PICKER_MODELS,
  { worksOnly: false, keptIds: new Set(["stories260K"]), sort: "recommended" },
  {},
);
assert.equal(keptFirst[0]?.id, "stories260K", "kept models must sort to top in recommended sort");

const bySizeAsc = filterAndSortModels(PICKER_MODELS, { worksOnly: false, sort: "size-asc" });
const firstSize = bySizeAsc[0]?.downloadBytes ?? 0;
const lastSize = bySizeAsc[bySizeAsc.length - 1]?.downloadBytes ?? 0;
assert.ok(firstSize <= lastSize, "size-asc must be monotonic");

// 7. variantLabel must not repeat the organization prefix already shown in familyLabel
const fxEnJa = PICKER_MODELS.find((m) => m.id === "firefox-en-ja");
assert.equal(fxEnJa?.familyLabel, "Mozilla Firefox Translations");
assert.equal(fxEnJa?.variantLabel, "English → Japanese", "firefox-en-ja variantLabel must not repeat Mozilla");
const gemma270 = PICKER_MODELS.find((m) => m.id === "hf-gemma-3-270m");
assert.equal(gemma270?.familyLabel, "Google Gemma 3");
assert.equal(gemma270?.variantLabel, "270M", "gemma-3-270m variantLabel must not repeat Google");
const atemoya = PICKER_MODELS.find((m) => m.id === "hf-qwen3.5-0.8b-japanese-sft-v2.5");
assert.ok(atemoya?.variantLabel.startsWith("Atemoya "), "third-party finetune must keep its organization prefix");
const lineSft = PICKER_MODELS.find((m) => m.id === "hf-japanese-large-lm-1.7b-instruction-sft");
assert.equal(lineSft?.familyId, "line-japanese-large-lm", "LINE instruction-sft must group with LINE japanese-large-lm");
assert.equal(lineSft?.variantLabel, "1.7B instruction-sft", "LINE instruction-sft must not repeat family name");
const sparkJp = PICKER_MODELS.find((m) => m.id === "hf-spark-x2.5-4b-japanese");
assert.equal(sparkJp?.familyId, "spark-x2.5", "Atemoya Spark-X2.5 must group under Spark-X2.5");
assert.equal(sparkJp?.variantLabel, "Atemoya 4B Japanese");
const stableLm = PICKER_MODELS.find((m) => m.id === "hf-japanese-stablelm-instruct-gamma-7b");
assert.equal(stableLm?.familyId, "japanese-stablelm");
assert.equal(stableLm?.variantLabel, "Instruct Gamma 7B");

// Maker classification: 100% of models have a maker, counts match, and fine-tuner beats base architecture
assert.ok(PICKER_MAKERS.length >= 20, "PICKER_MAKERS must cover all major model makers");
const totalMakerCount = PICKER_MAKERS.reduce((sum, item) => sum + item.count, 0);
assert.equal(totalMakerCount, PICKER_MODELS.length, "PICKER_MAKERS counts must sum to PICKER_MODELS.length");
for (const item of PICKER_MODELS) {
  assert.ok(item.makerId.length > 0 && item.makerLabel.length > 0, `model ${item.id} must have a maker`);
}
const swallowQwen = PICKER_MODELS.find((m) => m.id === "hf-qwen3-swallow-8b");
assert.equal(swallowQwen?.makerId, "science-tokyo", "Science Tokyo Qwen3 Swallow must be attributed to Science Tokyo");
const alibabaModels = filterAndSortModels(PICKER_MODELS, { worksOnly: false, maker: "alibaba" });
assert.ok(alibabaModels.length > 0 && alibabaModels.every((m) => m.makerId === "alibaba"), "maker filter must return only matching maker");
const mozillaModels = filterAndSortModels(PICKER_MODELS, { worksOnly: false, maker: "mozilla" });
assert.equal(mozillaModels.length, 3, "Mozilla maker filter must return all 3 Firefox Translations models");

console.log(
  `picker-meta-check: ok (${PICKER_MODELS.length} models in ${families.length} families, compatibility & filters verified)`,
);

// T840.2: OPFS streaming compatibility assessment
const offloadCheck = assessOffloadCompatibility(PICKER_MODELS[0].entry, { deviceMemory: 8, hasWebGpu: true }, 3 * 2 ** 30, 32 * 2 ** 30);
assert.equal(offloadCheck.offload, true);
assert.equal(offloadCheck.opfsBytes, 32 * 2 ** 30);
assert.equal(offloadCheck.level, "comfortable");

// T2081: License/sourceRepo completeness, mobile 2GB/4GB/683MiB compatibility, alternativeId integrity, and lazy-load boundary
const validIds = new Set(PICKER_MODELS.map((m) => m.id));
for (const item of PICKER_MODELS) {
  assert.ok(item.license.trim().length > 0, `empty license for ${item.id}`);
  assert.ok(item.searchText.trim().length > 0, `empty searchText for ${item.id}`);
  if (item.group === "hf") {
    assert.ok(item.sourceRepo.trim().length > 0, `empty sourceRepo for HF model ${item.id}`);
    assert.ok(item.downloadBytes > 0, `non-positive downloadBytes for HF model ${item.id}`);
  }
  const c4 = assessCompatibility(item.entry, { deviceMemory: 4, hasWebGpu: true, maxBufferSize: 683 * 2 ** 20 });
  assert.ok(c4.label.length > 0 && c4.reason.length > 0 && c4.backendHint.length > 0, `empty compatibility text for ${item.id}`);
  if (c4.alternativeId) {
    assert.ok(validIds.has(c4.alternativeId), `invalid alternativeId ${c4.alternativeId} for ${item.id}`);
  }
}
const worksOn2Gb = filterAndSortModels(PICKER_MODELS, { worksOnly: true }, { deviceMemory: 2, hasWebGpu: false });
assert.ok(worksOn2Gb.length > 0 && worksOn2Gb.length <= worksOn4Gb.length, "2GB mobile worksOnly set must be non-empty and <= 4GB set");
const mainSrc = fs.readFileSync(fileURLToPath(new URL("../../src/page/main.ts", import.meta.url)), "utf8");
assert.ok(!mainSrc.includes("picker-meta"), "src/page/main.ts must not statically import picker-meta.ts (lazy-load boundary)");
