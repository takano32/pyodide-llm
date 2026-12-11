// tests/contracts/catalog-check.ts (T790.1, T790.2, T1130, T1414): verifies declarative catalog/models.json
// against catalog/schema.json, semantic invariants, and lossless split generation via Python SSOT scripts.
//
//   node tests/contracts/catalog-check.ts
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../..", import.meta.url));
const CATALOG_PATH = path.join(root, "catalog", "models.json");
const INDEX_PATH = path.join(root, "catalog", "generated", "index.json");
const RECIPES_PATH = path.join(root, "catalog", "generated", "recipes.json");

const verifyRes = spawnSync("python3", ["scripts/verify_catalog.py"], { cwd: root, encoding: "utf8" });
assert.equal(verifyRes.status, 0, `verify_catalog.py failed: ${verifyRes.stderr || verifyRes.stdout}`);

const splitRes = spawnSync("python3", ["scripts/build_catalog_split.py", "--check"], { cwd: root, encoding: "utf8" });
assert.equal(splitRes.status, 0, `build_catalog_split.py --check failed: ${splitRes.stderr || splitRes.stdout}`);

const catalog = JSON.parse(fs.readFileSync(CATALOG_PATH, "utf8")) as { models: { id: string }[] };
const index = JSON.parse(fs.readFileSync(INDEX_PATH, "utf8")) as { models: { id: string; name: string; group: string; japanese: boolean; thinking: boolean; vision: boolean; download: number; note: string; tags: string[] }[] };
const recipes = JSON.parse(fs.readFileSync(RECIPES_PATH, "utf8")) as { recipes: Record<string, unknown> };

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

console.log(`catalog-check: ok (${catalog.models.length} models verified via Python SSOT verify_catalog.py & build_catalog_split.py)`);
