// scripts/build_catalog_split.ts (T790.2): build-time split generator that reads catalog/models.json
// and emits:
//   - catalog/generated/index.json   (lightweight list-rendering index)
//   - catalog/generated/recipes.json (grouped full conversion/format/sampling recipes loaded on selection)
// Also verifies that index.json is significantly smaller than catalog/models.json and that
// (index + recipes) round-trips losslessly back to catalog/models.json.
//
//   node scripts/build_catalog_split.ts
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { CATALOG_PATH } from "./export_catalog.ts";

const root = fileURLToPath(new URL("..", import.meta.url));
export const GENERATED_DIR = path.join(root, "catalog", "generated");
export const INDEX_PATH = path.join(GENERATED_DIR, "index.json");
export const RECIPES_PATH = path.join(GENERATED_DIR, "recipes.json");

export type GroupId = "site" | "original" | "hf";

export type CatalogModel = Record<string, unknown> & {
  id: string;
  name: string;
  note: string;
  japanese: boolean;
  group?: GroupId;
  thinks?: boolean;
  pfml?: true;
  download?: number;
  bytes?: number;
  weights?: string;
  hf?: {
    weights?: string;
    mmproj?: unknown;
  };
  translation?: unknown;
};

export type CatalogDocument = {
  $schema?: string;
  version: number;
  defaultModel: string;
  groups: Record<string, string>;
  formerIds: Record<string, string>;
  licenses: Record<string, string>;
  notices: Record<string, string>;
  licenseTexts: Record<string, string>;
  models: CatalogModel[];
};

export type IndexEntry = {
  id: string;
  name: string;
  group: GroupId;
  japanese: boolean;
  thinking: boolean;
  vision: boolean;
  download: number;
  note: string;
  tags: string[];
};

export type CatalogIndex = {
  version: number;
  defaultModel: string;
  groups: Record<string, string>;
  formerIds: Record<string, string>;
  models: IndexEntry[];
};

export type CatalogRecipes = {
  version: number;
  licenses: Record<string, string>;
  notices: Record<string, string>;
  licenseTexts: Record<string, string>;
  recipes: Record<string, Record<string, unknown>>;
};

function deriveTags(entry: CatalogModel): string[] {
  const tags: string[] = [];
  if (entry.japanese) tags.push("japanese");
  if (entry.thinks) tags.push("thinking");
  if (entry.hf?.mmproj) tags.push("vision");
  if (entry.translation || entry.pfml) tags.push("translation");
  if (typeof entry.hf?.weights === "string" && entry.hf.weights.toLowerCase().endsWith(".gguf")) {
    tags.push("gguf");
  }
  if (entry.weights === "ternary" || entry.weights === "binary") {
    tags.push(entry.weights);
  }
  return tags;
}

export function splitCatalog(catalog: CatalogDocument): { index: CatalogIndex; recipes: CatalogRecipes } {
  const indexModels: IndexEntry[] = [];
  const recipeMap: Record<string, Record<string, unknown>> = {};

  for (const entry of catalog.models) {
    const group: GroupId = entry.group ?? "site";
    const thinking = Boolean(entry.thinks);
    const vision = Boolean(entry.hf?.mmproj);
    const download = typeof entry.download === "number" ? entry.download : Number(entry.bytes ?? 0);

    indexModels.push({
      id: entry.id,
      name: entry.name,
      group,
      japanese: entry.japanese,
      thinking,
      vision,
      download,
      note: entry.note,
      tags: deriveTags(entry),
    });

    const recipe: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(entry)) {
      if (key === "id" || key === "name" || key === "note" || key === "japanese") continue;
      if (key === "group" && value !== "site") continue;
      if (key === "thinks" && value === true) continue;
      if (key === "download" && "hf" in entry) continue;
      recipe[key] = value;
    }
    recipeMap[entry.id] = recipe;
  }

  return {
    index: {
      version: catalog.version,
      defaultModel: catalog.defaultModel,
      groups: catalog.groups,
      formerIds: catalog.formerIds,
      models: indexModels,
    },
    recipes: {
      version: catalog.version,
      licenses: catalog.licenses,
      notices: catalog.notices,
      licenseTexts: catalog.licenseTexts,
      recipes: recipeMap,
    },
  };
}

export function reconstructCatalog(
  index: CatalogIndex,
  recipes: CatalogRecipes,
  schemaRef = "./schema.json",
): CatalogDocument {
  const models: CatalogModel[] = index.models.map((item) => {
    const recipe = recipes.recipes[item.id];
    assert.ok(recipe, `Missing recipe for model id "${item.id}"`);
    const entry: Record<string, unknown> = {
      ...recipe,
      id: item.id,
      name: item.name,
      note: item.note,
      japanese: item.japanese,
    };
    if (item.group !== "site") {
      entry.group = item.group;
    }
    if (item.thinking && !("thinks" in recipe)) {
      entry.thinks = true;
    }
    if ("hf" in recipe && !("download" in recipe)) {
      entry.download = item.download;
    }
    return entry as CatalogModel;
  });

  return {
    $schema: schemaRef,
    version: index.version,
    defaultModel: index.defaultModel,
    groups: index.groups,
    formerIds: index.formerIds,
    licenses: recipes.licenses,
    notices: recipes.notices,
    licenseTexts: recipes.licenseTexts,
    models,
  };
}

export function buildCatalogSplit(
  catalogPath = CATALOG_PATH,
  indexPath = INDEX_PATH,
  recipesPath = RECIPES_PATH,
  checkOnly = false,
) {
  const rawCatalog = fs.readFileSync(catalogPath, "utf8");
  const catalog = JSON.parse(rawCatalog) as CatalogDocument;
  const { index, recipes } = splitCatalog(catalog);

  const indexJson = `${JSON.stringify(index)}\n`;
  const recipesJson = `${JSON.stringify(recipes)}\n`;

  if (checkOnly) {
    const existingIndex = fs.existsSync(indexPath) ? fs.readFileSync(indexPath, "utf8") : "";
    const existingRecipes = fs.existsSync(recipesPath) ? fs.readFileSync(recipesPath, "utf8") : "";
    if (existingIndex !== indexJson || existingRecipes !== recipesJson) {
      throw new Error(
        "catalog/generated/{index,recipes}.json is out of sync with catalog/models.json; run `node scripts/build_catalog_split.ts`",
      );
    }
  } else {
    fs.mkdirSync(path.dirname(indexPath), { recursive: true });
    fs.mkdirSync(path.dirname(recipesPath), { recursive: true });
    if (!fs.existsSync(indexPath) || fs.readFileSync(indexPath, "utf8") !== indexJson) {
      fs.writeFileSync(indexPath, indexJson, "utf8");
    }
    if (!fs.existsSync(recipesPath) || fs.readFileSync(recipesPath, "utf8") !== recipesJson) {
      fs.writeFileSync(recipesPath, recipesJson, "utf8");
    }
  }

  // Verify lossless round-trip from the generated JSON files
  const parsedIndex = JSON.parse(fs.readFileSync(indexPath, "utf8")) as CatalogIndex;
  const parsedRecipes = JSON.parse(fs.readFileSync(recipesPath, "utf8")) as CatalogRecipes;
  const reconstructed = reconstructCatalog(parsedIndex, parsedRecipes, catalog.$schema);
  assert.deepStrictEqual(reconstructed, catalog, "Split catalog did not round-trip losslessly");

  const catalogBytes = Buffer.byteLength(rawCatalog, "utf8");
  const catalogMinifiedBytes = Buffer.byteLength(JSON.stringify(catalog), "utf8");
  const indexBytes = Buffer.byteLength(indexJson, "utf8");
  const recipesBytes = Buffer.byteLength(recipesJson, "utf8");

  assert.ok(
    indexBytes < catalogMinifiedBytes * 0.5,
    `Expected index.json (${indexBytes} B) to be < 50% of minified catalog (${catalogMinifiedBytes} B)`,
  );

  return {
    totalModels: index.models.length,
    catalogBytes,
    catalogMinifiedBytes,
    indexBytes,
    recipesBytes,
    ratioVsFull: indexBytes / catalogBytes,
    ratioVsMinified: indexBytes / catalogMinifiedBytes,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const checkOnly = process.argv.includes("--check");
  const stats = buildCatalogSplit(CATALOG_PATH, INDEX_PATH, RECIPES_PATH, checkOnly);
  const pctFull = (stats.ratioVsFull * 100).toFixed(1);
  const pctMin = (stats.ratioVsMinified * 100).toFixed(1);
  console.log(
    `build_catalog_split: ok (${stats.totalModels} models; index.json=${stats.indexBytes} B = ${pctFull}% of catalog/models.json [${stats.catalogBytes} B], ` +
      `${pctMin}% of minified [${stats.catalogMinifiedBytes} B]; recipes.json=${stats.recipesBytes} B; lossless round-trip verified${checkOnly ? ", verified 0 drift" : ""})`,
  );
}
