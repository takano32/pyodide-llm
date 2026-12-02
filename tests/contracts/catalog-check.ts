// tests/contracts/catalog-check.ts (T790.1, T790.2): verifies declarative catalog/models.json against
// catalog/schema.json, 1-to-1 parity with src/models.ts, and lossless split generation into
// catalog/generated/index.json + catalog/generated/recipes.json.
//
//   node tests/contracts/catalog-check.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import { CATALOG_PATH } from "../../scripts/export_catalog.ts";
import { verifyCatalog } from "../../scripts/verify_catalog.ts";
import {
  INDEX_PATH,
  RECIPES_PATH,
  reconstructCatalog,
  type CatalogDocument,
  type CatalogIndex,
  type CatalogRecipes,
} from "../../scripts/build_catalog_split.ts";

// 1. Schema validation + 1-to-1 parity with src/models.ts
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

console.log(
  `catalog-check: ok (${parity.totalModels} models; index.json ${indexBytes} B vs ${catalogBytes} B full / ${minifiedBytes} B minified; lossless round-trip)`,
);
