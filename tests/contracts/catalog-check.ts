// tests/contracts/catalog-check.ts (T790.1, T790.2, T1130): verifies declarative catalog/models.json
// against catalog/schema.json, semantic invariants (license coverage, shares, quantization/size,
// family/arch), 1-to-1 parity with src/models.ts, and lossless split generation into
// catalog/generated/index.json + catalog/generated/recipes.json.
//
//   node tests/contracts/catalog-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { CATALOG_PATH } from "../../scripts/export_catalog.ts";
import {
  SCHEMA_PATH,
  validateAgainstSchema,
  validateCatalogSemantics,
  verifyCatalog,
  type CatalogData,
  type JsonSchema,
} from "../../scripts/verify_catalog.ts";
import {
  INDEX_PATH,
  RECIPES_PATH,
  reconstructCatalog,
  type CatalogDocument,
  type CatalogIndex,
  type CatalogRecipes,
} from "../../scripts/build_catalog_split.ts";

// 1. Schema validation + semantic integrity + 1-to-1 parity with src/models.ts
const parity = verifyCatalog();

// 2. Generated split files exist, index is compact, and round-trip is lossless
const rawCatalog = fs.readFileSync(CATALOG_PATH, "utf8");
const catalog = JSON.parse(rawCatalog) as CatalogDocument;
const rawIndex = fs.readFileSync(INDEX_PATH, "utf8");
const rawRecipes = fs.readFileSync(RECIPES_PATH, "utf8");
const index = JSON.parse(rawIndex) as CatalogIndex;
const recipes = JSON.parse(rawRecipes) as CatalogRecipes;

assert.equal(index.models.length, catalog.models.length, "index model count must match catalog");
assert.equal(Object.keys(recipes.recipes).length, catalog.models.length, "recipes count must match catalog");

for (const item of index.models) {
  assert.equal(typeof item.id, "string");
  assert.equal(typeof item.name, "string");
  assert.ok(item.group === "site" || item.group === "original" || item.group === "hf");
  assert.equal(typeof item.japanese, "boolean");
  assert.equal(typeof item.thinking, "boolean");
  assert.equal(typeof item.vision, "boolean");
  assert.equal(typeof item.download, "number");
  assert.equal(typeof item.note, "string");
  assert.ok(Array.isArray(item.tags));
}

const reconstructed = reconstructCatalog(index, recipes, catalog.$schema);
assert.deepStrictEqual(reconstructed, catalog, "index + recipes must round-trip losslessly to catalog/models.json");

const catalogBytes = Buffer.byteLength(rawCatalog, "utf8");
const minifiedBytes = Buffer.byteLength(JSON.stringify(catalog), "utf8");
const indexBytes = Buffer.byteLength(rawIndex, "utf8");
assert.ok(indexBytes < minifiedBytes * 0.5, `index.json (${indexBytes} B) should be < 50% of minified catalog (${minifiedBytes} B)`);

// 3. T1130 schema & semantic negative tests
const schema: JsonSchema = JSON.parse(fs.readFileSync(SCHEMA_PATH, "utf8"));
const baseModel: Record<string, unknown> = structuredClone(catalog.models[0]);
const sampleCatalog = (models: Array<Record<string, unknown>>, licenses?: Record<string, string>): CatalogData => ({
  version: catalog.version,
  defaultModel: String(models[0].id),
  groups: catalog.groups,
  formerIds: {},
  licenses: licenses ?? catalog.licenses,
  notices: catalog.notices,
  licenseTexts: catalog.licenseTexts,
  models,
});

// 3a. Valid optional family & arch pass both schema and semantic checks
const withFamilyArch = { ...structuredClone(baseModel), family: "qwen", arch: "qwen3" };
const validMetaCatalog = sampleCatalog([withFamilyArch]);
assert.deepEqual(validateAgainstSchema(schema, schema, validMetaCatalog).errors, []);
assert.deepEqual(validateCatalogSemantics(validMetaCatalog), []);

// 3b. Empty family/arch rejected by schema; whitespace-only rejected by semantics
const emptyFamily = { ...structuredClone(baseModel), family: "" };
assert.ok(validateAgainstSchema(schema, schema, sampleCatalog([emptyFamily])).errors.length > 0);
const blankArch = { ...structuredClone(baseModel), arch: "   " };
assert.ok(
  validateCatalogSemantics(sampleCatalog([blankArch])).some((e) => e.includes(".arch")),
  "whitespace-only arch must be rejected",
);

// 3c. Missing license coverage rejected
const noLicenses = sampleCatalog([structuredClone(baseModel)], {});
assert.ok(
  validateCatalogSemantics(noLicenses).some((e) => e.includes("missing from catalog.licenses")),
  "missing license mapping must be rejected",
);

// 3d. Broken or duplicate shares rejected
const badShares = { ...structuredClone(baseModel), shares: ["nonexistent-id", String(baseModel.id), String(baseModel.id)] };
const sharesErrors = validateCatalogSemantics(sampleCatalog([badShares]));
assert.ok(sharesErrors.some((e) => e.includes("not found in catalog.models")));
assert.ok(sharesErrors.some((e) => e.includes("duplicate target")));

// 3e. Non-positive size & invalid dtype rejected
const badQuant = {
  ...structuredClone(baseModel),
  download: 0,
  converted: -10,
  options: { dtype: "invalid_quant" },
};
const quantErrors = validateCatalogSemantics(sampleCatalog([badQuant]));
assert.ok(quantErrors.some((e) => e.includes(".download")));
assert.ok(quantErrors.some((e) => e.includes(".converted")));
assert.ok(quantErrors.some((e) => e.includes(".options.dtype")));

console.log(
  `catalog-check: ok (${parity.totalModels} models; index.json ${indexBytes} B vs ${catalogBytes} B full / ${minifiedBytes} B minified; lossless round-trip + T1130 negative checks)`,
);
