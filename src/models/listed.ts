// Data-driven model list (T790.3): assembled from catalog/generated/index.json + recipes.json
// via src/models/catalog.ts, preserving every export and ordering invariant of src/models.ts.
import {
  CATALOG_DEFAULT_ID,
  CATALOG_FORMER_IDS,
  CATALOG_GROUPS,
  CATALOG_LICENSES,
  CATALOG_NOTICES,
  loadCatalogEntries,
} from "./catalog.ts";
import type { Entry } from "./builders.ts";

export const GROUPS = CATALOG_GROUPS;
export const MODELS: Entry[] = loadCatalogEntries();

export const writesJapanese = (entry: Pick<Entry, "japanese">) => entry.japanese;

export const DEFAULT_MODEL = listedAs(CATALOG_DEFAULT_ID);
function listedAs(id: string): Entry {
  const entry = MODELS.find((entry) => entry.id === id);
  if (!entry) throw new Error(`The default model ${id} is not in the list.`);
  return entry;
}

export const FORMER_IDS: Readonly<Record<string, string>> = CATALOG_FORMER_IDS;

export const entryOf = (id: string | null | undefined) => {
  const named = id ? FORMER_IDS[id] ?? id : undefined;
  return MODELS.find((entry) => entry.id === named);
};

type Source = { repo: string; license: string; notice?: string; names: string[] };
export const sourceOf = (entry: Entry) => entry.hf?.repo ?? entry.source;

export function sources(models = MODELS): Source[] {
  const bySource = new Map<string, Source>();
  for (const entry of models) {
    const own = sourceOf(entry);
    for (const repo of new Set([entry.original, entry.hf?.vocabulary?.repo, own].filter((repo): repo is string => Boolean(repo)))) {
      let group = bySource.get(repo);
      if (!group) {
        group = { repo, license: CATALOG_LICENSES[repo], notice: CATALOG_NOTICES[repo], names: [] };
        bySource.set(repo, group);
      }
      const kind = repo === own && entry.hf?.weights?.endsWith(".gguf") ? "GGUF" : "copy";
      group.names.push(entry.original && repo !== entry.original ? `${entry.name} (${kind})` : entry.name);
    }
  }
  return [...bySource.values()];
}
