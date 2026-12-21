// Lightweight index-only catalog + lazy dynamic loader for catalog/generated/recipes.json (T3155.2.1).
// Keeps the 1.76 MB recipes payload out of the static models.*.js initial bundle so Vite emits it as a
// separate async chunk fetched on demand and cached by public/coi.js under /_astro/recipes.*.js.
import rawIndex from "../../catalog/generated/index.json" with { type: "json" };
import type { Entry } from "./builders.ts";
import { named } from "../runtime/updated.ts";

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

export type CatalogRecipesData = {
  readonly version: number;
  readonly licenses: Record<string, string>;
  readonly notices: Record<string, string>;
  readonly licenseTexts: Record<string, string>;
  readonly recipes: Record<string, Record<string, unknown>>;
};

export type CatalogSource = {
  repo: string;
  license: string;
  notice?: string;
  names: string[];
};

export const CATALOG_INDEX = rawIndex;
export const CATALOG_GROUPS: Readonly<Record<string, string>> = rawIndex.groups;
export const CATALOG_DEFAULT_ID: string = rawIndex.defaultModel;
export const CATALOG_FORMER_IDS: Readonly<Record<string, string>> = rawIndex.formerIds;

const INDEX_BY_ID = new Map<string, (typeof rawIndex.models)[number]>(
  rawIndex.models.map((item) => [item.id, item]),
);

const DEFAULT_GENERATION = {
  steps: 0,
  temperature: 0.7,
  topp: 0.9,
  repetition_penalty: 1.1,
} as const;

let recipesPromise: Promise<CatalogRecipesData> | undefined;
let loadedRecipes: CatalogRecipesData | undefined;

function isRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null;
}

function isEntry(val: unknown): val is Entry {
  return isRecord(val) && "id" in val && typeof val.id === "string";
}

function isCatalogRecipesData(val: unknown): val is CatalogRecipesData {
  if (!isRecord(val)) return false;
  return (
    typeof Reflect.get(val, "version") === "number" &&
    isRecord(Reflect.get(val, "licenses")) &&
    isRecord(Reflect.get(val, "notices")) &&
    isRecord(Reflect.get(val, "licenseTexts")) &&
    isRecord(Reflect.get(val, "recipes"))
  );
}

export function resolveCatalogId(id: string | null | undefined): string | undefined {
  if (!id) return undefined;
  return CATALOG_FORMER_IDS[id] ?? id;
}

export function assembleEntryFromRecipe(
  item: (typeof rawIndex.models)[number],
  recipe: Record<string, unknown>,
): Entry {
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

function assembleIndexOnlyEntry(item: (typeof rawIndex.models)[number]): Entry {
  if (loadedRecipes) {
    return assembleEntryFromRecipe(item, loadedRecipes.recipes[item.id] ?? {});
  }
  const entry: Record<string, unknown> = {
    id: item.id,
    name: item.name,
    note: item.note,
    japanese: item.japanese,
    download: item.download,
    options: {},
    generation: { ...DEFAULT_GENERATION },
    prompt: "",
    placeholder: "",
  };
  if (item.group !== "site") {
    entry.group = item.group;
  }
  if (item.thinking) {
    entry.thinks = true;
  }
  if (!isEntry(entry)) throw new Error(`Invalid index catalog entry: ${item.id}`);
  return entry;
}

export function indexEntryOf(id: string | null | undefined): Entry | undefined {
  const named = resolveCatalogId(id);
  if (!named) return undefined;
  const item = INDEX_BY_ID.get(named);
  if (!item) return undefined;
  return assembleIndexOnlyEntry(item);
}

const defaultIndexItem = INDEX_BY_ID.get(CATALOG_DEFAULT_ID);
if (!defaultIndexItem) {
  throw new Error(`The default model ${CATALOG_DEFAULT_ID} is not in the index.`);
}
export const DEFAULT_INDEX_MODEL: Entry = assembleIndexOnlyEntry(defaultIndexItem);

export function loadRecipes(): Promise<CatalogRecipesData> {
  if (!recipesPromise) {
    recipesPromise = named(
      import.meta.url,
      () => import("../../catalog/generated/recipes.json", { with: { type: "json" } }),
    ).then((mod) => {
      const data: unknown = mod.default;
      if (!isCatalogRecipesData(data)) {
        throw new Error("Invalid catalog/generated/recipes.json payload");
      }
      loadedRecipes = data;
      return data;
    }).catch((err) => {
      recipesPromise = undefined;
      throw err;
    });
  }
  return recipesPromise;
}

export async function loadModelEntryAsync(id: string | null | undefined): Promise<Entry | undefined> {
  const named = resolveCatalogId(id);
  if (!named) return undefined;
  const item = INDEX_BY_ID.get(named);
  if (!item) return undefined;
  const data = await loadRecipes();
  return assembleEntryFromRecipe(item, data.recipes[item.id] ?? {});
}

export async function loadCatalogEntriesAsync(): Promise<Entry[]> {
  const data = await loadRecipes();
  return rawIndex.models.map((item) => assembleEntryFromRecipe(item, data.recipes[item.id] ?? {}));
}

export async function loadLicensesAsync(): Promise<{
  readonly licenses: Record<string, string>;
  readonly notices: Record<string, string>;
  readonly licenseTexts: Record<string, string>;
}> {
  const data = await loadRecipes();
  return {
    licenses: data.licenses,
    notices: data.notices,
    licenseTexts: data.licenseTexts,
  };
}

export async function loadSourcesAsync(models?: readonly Entry[]): Promise<CatalogSource[]> {
  const [data, list] = await Promise.all([
    loadRecipes(),
    models ? Promise.resolve(models) : loadCatalogEntriesAsync(),
  ]);
  const bySource = new Map<string, CatalogSource>();
  for (const entry of list) {
    const own = entry.hf?.repo ?? entry.source;
    for (const repo of new Set([entry.original, entry.hf?.vocabulary?.repo, own].filter((r): r is string => Boolean(r)))) {
      let group = bySource.get(repo);
      if (!group) {
        group = { repo, license: data.licenses[repo], notice: data.notices[repo], names: [] };
        bySource.set(repo, group);
      }
      const kind = repo === own && entry.hf?.weights?.endsWith(".gguf") ? "GGUF" : "copy";
      group.names.push(entry.original && repo !== entry.original ? `${entry.name} (${kind})` : entry.name);
    }
  }
  return [...bySource.values()];
}
