// scripts/update_catalog_entry.ts (T894.2.1): Semi-automated Hugging Face revision pin &
// download byte-size recalculation CLI for catalog/models.json.
//
//   node scripts/update_catalog_entry.ts --id hf-tinyllama-1.1b-chat [--revision main] [--dry-run]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
export const CATALOG_PATH = path.join(root, "catalog", "models.json");
const DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)";

export type HubSibling = {
  rfilename: string;
  size?: number;
  lfs?: { size?: number };
};

export type HubModelInfo = {
  sha: string;
  siblings: HubSibling[];
};

export type CatalogModelEntry = {
  id: string;
  download?: number;
  hf?: {
    repo?: string;
    revision?: string;
    weights?: string | string[];
    config?: string;
    tokenizer?: string;
  };
  [key: string]: unknown;
};

export type CatalogDocument = {
  models: CatalogModelEntry[];
  [key: string]: unknown;
};

export type UpdateResult = {
  id: string;
  repo: string;
  previousRevision: string;
  nextRevision: string;
  previousDownload?: number;
  nextDownload?: number;
  matchedFiles: string[];
  dryRun: boolean;
};

/** Fetch latest commit SHA and sibling file byte sizes from the Hugging Face Hub API. */
export async function fetchHubModelInfo(
  repo: string,
  revision = "main",
  fetchImpl: typeof fetch = fetch,
): Promise<HubModelInfo> {
  const url = `https://huggingface.co/api/models/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`;
  const res = await fetchImpl(url, {
    headers: { "User-Agent": DEFAULT_USER_AGENT },
  });
  if (!res.ok) {
    throw new Error(`HF API returned HTTP ${res.status} for ${repo}@${revision}`);
  }
  const data = (await res.json()) as { sha?: unknown; siblings?: unknown };
  if (typeof data.sha !== "string" || !/^[0-9a-f]{40}$/i.test(data.sha)) {
    throw new Error(`HF API returned invalid commit sha for ${repo}@${revision}: ${String(data.sha)}`);
  }
  const siblings = Array.isArray(data.siblings)
    ? data.siblings.filter((s): s is HubSibling => Boolean(s && typeof s === "object" && typeof (s as HubSibling).rfilename === "string"))
    : [];
  return { sha: data.sha, siblings };
}

/** Apply SHA pinning and download byte recalculation to a catalog entry in memory. */
export function applyCatalogEntryUpdate(entry: CatalogModelEntry, info: HubModelInfo): {
  updated: CatalogModelEntry;
  matchedFiles: string[];
  nextDownload?: number;
} {
  if (!entry.hf?.repo) {
    throw new Error(`Catalog entry '${entry.id}' has no hf.repo`);
  }
  const sizeMap = new Map<string, number>();
  for (const s of info.siblings) {
    const sz = s.lfs?.size ?? s.size;
    if (typeof sz === "number" && sz >= 0) sizeMap.set(s.rfilename, sz);
  }
  const files: string[] = [];
  if (Array.isArray(entry.hf.weights)) files.push(...entry.hf.weights);
  else if (entry.hf.weights) files.push(entry.hf.weights);
  if (entry.hf.config) files.push(entry.hf.config);
  if (entry.hf.tokenizer) files.push(entry.hf.tokenizer);

  let total = 0;
  const matchedFiles: string[] = [];
  for (const file of files) {
    const sz = sizeMap.get(file);
    if (sz !== undefined) {
      total += sz;
      matchedFiles.push(file);
    }
  }
  const nextDownload = matchedFiles.length > 0 ? total : entry.download;
  const updated: CatalogModelEntry = {
    ...entry,
    hf: {
      ...entry.hf,
      revision: info.sha,
    },
    ...(nextDownload !== undefined ? { download: nextDownload } : {}),
  };
  return { updated, matchedFiles, nextDownload };
}

/** Update a catalog entry by ID (or dry-run without writing catalog/models.json). */
export async function updateCatalogEntry(
  id: string,
  options: {
    catalogPath?: string;
    revision?: string;
    dryRun?: boolean;
    fetchImpl?: typeof fetch;
  } = {},
): Promise<{ result: UpdateResult; catalog: CatalogDocument }> {
  const catalogPath = options.catalogPath ?? CATALOG_PATH;
  const catalog = JSON.parse(fs.readFileSync(catalogPath, "utf8")) as CatalogDocument;
  const idx = catalog.models.findIndex((m) => m.id === id);
  if (idx < 0) throw new Error(`Model '${id}' not found in ${catalogPath}`);
  const entry = catalog.models[idx];
  const repo = entry.hf?.repo;
  if (!repo) throw new Error(`Model '${id}' has no hf.repo`);

  const info = await fetchHubModelInfo(repo, options.revision ?? "main", options.fetchImpl);
  const { updated, matchedFiles, nextDownload } = applyCatalogEntryUpdate(entry, info);
  const nextModels = catalog.models.slice();
  nextModels[idx] = updated;
  const nextCatalog: CatalogDocument = { ...catalog, models: nextModels };

  if (!options.dryRun) {
    fs.writeFileSync(catalogPath, `${JSON.stringify(nextCatalog, null, 2)}\n`, "utf8");
  }

  return {
    catalog: nextCatalog,
    result: {
      id,
      repo,
      previousRevision: entry.hf?.revision ?? "",
      nextRevision: info.sha,
      previousDownload: entry.download,
      nextDownload,
      matchedFiles,
      dryRun: Boolean(options.dryRun),
    },
  };
}

async function main() {
  const args = process.argv.slice(2);
  const readFlag = (name: string): string | undefined => {
    const idx = args.indexOf(name);
    return idx >= 0 ? args[idx + 1] : undefined;
  };
  const id = readFlag("--id");
  if (!id) {
    console.error("Usage: node scripts/update_catalog_entry.ts --id <model-id> [--revision main] [--dry-run]");
    process.exit(2);
  }
  const revision = readFlag("--revision") ?? "main";
  const dryRun = args.includes("--dry-run");
  const catalogPath = readFlag("--catalog") ?? CATALOG_PATH;
  const { result } = await updateCatalogEntry(id, { catalogPath, revision, dryRun });
  console.log(JSON.stringify(result, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
