// scripts/update_catalog_entry.ts (T894.2.1, T2623): Semi-automated Hugging Face revision pin &
// download byte-size recalculation CLI for catalog/models.json.
//
//   node scripts/update_catalog_entry.ts --id hf-tinyllama-1.1b-chat [--revision main] [--dry-run]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
export const CATALOG_PATH = path.join(root, "catalog", "models.json");
const DEFAULT_USER_AGENT =
  "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)";
const SHA_PATTERN = /^[0-9a-f]{40}$/i;

export const USAGE =
  "Usage: node scripts/update_catalog_entry.ts --id <model-id> [--revision main] [--catalog <path>] [--dry-run]";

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

export type ParsedCliArgs =
  | { help: true }
  | {
      help: false;
      id: string;
      revision: string;
      dryRun: boolean;
      catalogPath: string;
    };

export class CliArgumentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CliArgumentError";
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isHubSibling(value: unknown): value is HubSibling {
  if (!isRecord(value) || typeof value.rfilename !== "string") {
    return false;
  }
  if (value.size !== undefined && typeof value.size !== "number") {
    return false;
  }
  if (value.lfs !== undefined) {
    if (!isRecord(value.lfs)) return false;
    if (value.lfs.size !== undefined && typeof value.lfs.size !== "number") return false;
  }
  return true;
}

function isCatalogModelEntry(value: unknown): value is CatalogModelEntry {
  return isRecord(value) && typeof value.id === "string";
}

function isCatalogDocument(value: unknown): value is CatalogDocument {
  return isRecord(value) && Array.isArray(value.models) && value.models.every(isCatalogModelEntry);
}

/** Parse and validate CLI arguments without mutating process state. */
export function parseCliArgs(argv: readonly string[], defaultCatalogPath = CATALOG_PATH): ParsedCliArgs {
  let id: string | undefined;
  let revision = "main";
  let dryRun = false;
  let catalogPath = defaultCatalogPath;

  const readOptionValue = (flag: string, inlineValue: string | undefined, index: number): { value: string; nextIndex: number } => {
    if (inlineValue !== undefined) {
      if (!inlineValue.trim()) {
        throw new CliArgumentError(`Option '${flag}' requires a non-empty value`);
      }
      return { value: inlineValue, nextIndex: index };
    }
    const next = argv[index + 1];
    if (next === undefined || next.startsWith("-") || !next.trim()) {
      throw new CliArgumentError(`Option '${flag}' requires a non-empty value`);
    }
    return { value: next, nextIndex: index + 1 };
  };

  for (let i = 0; i < argv.length; i += 1) {
    const rawArg = argv[i];
    if (rawArg === "--help" || rawArg === "-h") {
      return { help: true };
    }
    if (rawArg === "--dry-run") {
      dryRun = true;
      continue;
    }
    const eqIdx = rawArg.indexOf("=");
    const flag = eqIdx >= 0 ? rawArg.slice(0, eqIdx) : rawArg;
    const inlineValue = eqIdx >= 0 ? rawArg.slice(eqIdx + 1) : undefined;

    if (flag === "--id") {
      const parsed = readOptionValue("--id", inlineValue, i);
      id = parsed.value;
      i = parsed.nextIndex;
      continue;
    }
    if (flag === "--revision") {
      const parsed = readOptionValue("--revision", inlineValue, i);
      revision = parsed.value;
      i = parsed.nextIndex;
      continue;
    }
    if (flag === "--catalog") {
      const parsed = readOptionValue("--catalog", inlineValue, i);
      catalogPath = parsed.value;
      i = parsed.nextIndex;
      continue;
    }
    if (rawArg.startsWith("-")) {
      throw new CliArgumentError(`Unknown option '${rawArg}'`);
    }
    throw new CliArgumentError(`Unexpected positional argument '${rawArg}'`);
  }

  if (!id) {
    throw new CliArgumentError("Missing required option '--id <model-id>'");
  }
  return { help: false, id, revision, dryRun, catalogPath };
}

/** Fetch latest commit SHA and sibling file byte sizes from the Hugging Face Hub API. */
export async function fetchHubModelInfo(
  repo: string,
  revision = "main",
  fetchImpl: typeof fetch = fetch,
): Promise<HubModelInfo> {
  if (!repo.trim()) {
    throw new Error("HF repository name must be non-empty");
  }
  if (!revision.trim()) {
    throw new Error(`HF revision must be non-empty for ${repo}`);
  }
  const url = `https://huggingface.co/api/models/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`;
  const res = await fetchImpl(url, {
    headers: { "User-Agent": DEFAULT_USER_AGENT },
  });
  if (!res.ok) {
    throw new Error(`HF API returned HTTP ${res.status} for ${repo}@${revision}`);
  }
  const data: unknown = await res.json();
  if (!isRecord(data)) {
    throw new Error(`HF API returned non-object JSON payload for ${repo}@${revision}`);
  }
  if (typeof data.sha !== "string" || !SHA_PATTERN.test(data.sha)) {
    throw new Error(`HF API returned invalid commit sha for ${repo}@${revision}: ${String(data.sha)}`);
  }
  const siblings = Array.isArray(data.siblings) ? data.siblings.filter(isHubSibling) : [];
  return { sha: data.sha, siblings };
}

/** Apply SHA pinning and download byte recalculation to a catalog entry in memory. */
export function applyCatalogEntryUpdate(
  entry: CatalogModelEntry,
  info: HubModelInfo,
): {
  updated: CatalogModelEntry;
  matchedFiles: string[];
  nextDownload?: number;
} {
  if (!entry.hf?.repo) {
    throw new Error(`Catalog entry '${entry.id}' has no hf.repo`);
  }
  if (!SHA_PATTERN.test(info.sha)) {
    throw new Error(`Invalid commit sha '${info.sha}' for '${entry.id}'`);
  }
  const sizeMap = new Map<string, number>();
  for (const s of info.siblings) {
    const sz = s.lfs?.size ?? s.size;
    if (typeof sz === "number" && Number.isFinite(sz) && sz >= 0) sizeMap.set(s.rfilename, sz);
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
  if (!id.trim()) {
    throw new Error("Model ID must be non-empty");
  }
  const catalogPath = options.catalogPath ?? CATALOG_PATH;
  if (!fs.existsSync(catalogPath)) {
    throw new Error(`Catalog file not found: ${catalogPath}`);
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(catalogPath, "utf8"));
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to parse catalog JSON at ${catalogPath}: ${msg}`);
  }
  if (!isCatalogDocument(parsed)) {
    throw new Error(`Invalid catalog document schema in ${catalogPath}: expected top-level models array`);
  }
  const catalog = parsed;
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
  let parsedArgs: ParsedCliArgs;
  try {
    parsedArgs = parseCliArgs(process.argv.slice(2));
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`Error: ${msg}`);
    console.error(USAGE);
    process.exit(2);
  }
  if (parsedArgs.help) {
    console.log(USAGE);
    return;
  }
  try {
    const { result } = await updateCatalogEntry(parsedArgs.id, {
      catalogPath: parsedArgs.catalogPath,
      revision: parsedArgs.revision,
      dryRun: parsedArgs.dryRun,
    });
    console.log(JSON.stringify(result, null, 2));
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`Error: ${msg}`);
    process.exit(1);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await main();
}
