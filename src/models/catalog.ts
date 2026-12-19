// Data-driven model catalog loader (T790.3): reads the build-time split artifacts
// catalog/generated/index.json (lightweight list index) and catalog/generated/recipes.json
// (full model recipes, licenses, notices, and license texts).
import rawIndex from "../../catalog/generated/index.json" with { type: "json" };
import rawRecipes from "../../catalog/generated/recipes.json" with { type: "json" };
import type { Entry } from "./builders.ts";
export {
  DEFAULT_INDEX_MODEL,
  indexEntryOf,
  loadCatalogEntriesAsync,
  loadLicensesAsync,
  loadModelEntryAsync,
  loadRecipes,
  loadSourcesAsync,
  resolveCatalogId,
  type CatalogRecipesData,
  type CatalogSource,
} from "./catalog-index.ts";

export type CatalogIndexEntry = {
  readonly id: string;
  readonly name: string;
  readonly group: "site" | "original" | "hf";
  readonly japanese: boolean;
  readonly thinking: boolean;
  readonly vision: boolean;
  readonly download: number;
  readonly note: string;
  readonly tags: readonly string[];
};

export const CATALOG_INDEX = rawIndex;
export const CATALOG_RECIPES = rawRecipes;

export const CATALOG_GROUPS: Readonly<Record<string, string>> = rawIndex.groups;
export const CATALOG_DEFAULT_ID: string = rawIndex.defaultModel;
export const CATALOG_FORMER_IDS: Readonly<Record<string, string>> = rawIndex.formerIds;
export const CATALOG_LICENSES: Record<string, string> = rawRecipes.licenses;
export const CATALOG_NOTICES: Record<string, string> = rawRecipes.notices;
export const CATALOG_LICENSE_TEXTS: Record<string, string> = rawRecipes.licenseTexts;

const RECIPES_BY_ID: Record<string, Record<string, unknown>> = rawRecipes.recipes;
function isEntry(val: unknown): val is Entry {
  return typeof val === "object" && val !== null && "id" in val && typeof val.id === "string";
}

export function loadModelEntry(id: string): Entry | undefined {
  const item = rawIndex.models.find((m) => m.id === id);
  if (!item) return undefined;
  return assembleEntry(item);
}

function assembleEntry(item: (typeof rawIndex.models)[number]): Entry {
  const recipe = RECIPES_BY_ID[item.id] ?? {};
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
  if (!isEntry(entry)) throw new Error(`Invalid catalog entry: ${item.id}`);
  return entry;
}

export function loadCatalogEntries(): Entry[] {
  return rawIndex.models.map(assembleEntry);
}
