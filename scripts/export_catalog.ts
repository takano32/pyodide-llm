// scripts/export_catalog.ts (T790.1 / T2614): exports MODELS, GROUPS, LICENSES, NOTICES, LICENSE_TEXTS,
// DEFAULT_MODEL, and FORMER_IDS from src/models.ts into declarative catalog/models.json with 1-to-1 parity.
//
//   node scripts/export_catalog.ts [--output <path>]
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  DEFAULT_MODEL,
  FORMER_IDS,
  GROUPS,
  LICENSES,
  LICENSE_TEXTS,
  MODELS,
  NOTICES,
} from "../src/models.ts";

const root = fileURLToPath(new URL("..", import.meta.url));
export const CATALOG_PATH = path.join(root, "catalog", "models.json");

export interface CliOptions {
  help: boolean;
  outputPath: string;
}

export const USAGE =
  "Usage: node scripts/export_catalog.ts [--output <path>] [--help]\n\n" +
  "Options:\n" +
  "  -o, --output <path>  Destination JSON path (default: catalog/models.json)\n" +
  "  -h, --help           Show this help message\n";

export function parseCliArgs(argv: readonly string[]): CliOptions {
  let help = false;
  let outputPath = CATALOG_PATH;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      help = true;
      continue;
    }
    if (arg === "-o" || arg === "--output") {
      const next = argv[i + 1];
      if (next === undefined || next.trim() === "" || next.startsWith("-")) {
        throw new Error(`Missing value for ${arg}`);
      }
      outputPath = path.resolve(next);
      i += 1;
      continue;
    }
    if (arg.startsWith("--output=")) {
      const value = arg.slice("--output=".length);
      if (value.trim() === "") {
        throw new Error("Missing value for --output");
      }
      outputPath = path.resolve(value);
      continue;
    }
    throw new Error(`Unknown argument: ${arg}`);
  }

  return { help, outputPath };
}

export function stripUndefined<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((item) => stripUndefined(item)) as T;
  }
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value)) {
      if (entry !== undefined) {
        out[key] = stripUndefined(entry);
      }
    }
    return out as T;
  }
  return value;
}

export function buildCatalogDocument() {
  return {
    $schema: "./schema.json",
    version: 1 as const,
    defaultModel: DEFAULT_MODEL.id,
    groups: stripUndefined(GROUPS),
    formerIds: stripUndefined(FORMER_IDS),
    licenses: stripUndefined(LICENSES),
    notices: stripUndefined(NOTICES),
    licenseTexts: stripUndefined(LICENSE_TEXTS),
    models: stripUndefined(MODELS),
  };
}

export function exportCatalog(targetPath = CATALOG_PATH) {
  if (targetPath.trim() === "") {
    throw new Error("Output path must not be empty");
  }
  if (fs.existsSync(targetPath) && fs.statSync(targetPath).isDirectory()) {
    throw new Error(`Output path is a directory: ${targetPath}`);
  }
  const catalog = buildCatalogDocument();
  fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  const text = `${JSON.stringify(catalog, null, 2)}\n`;
  fs.writeFileSync(targetPath, text, "utf8");
  const hfCount = catalog.models.filter((entry) => entry.group === "hf").length;
  return {
    targetPath,
    bytes: Buffer.byteLength(text, "utf8"),
    totalModels: catalog.models.length,
    hfModels: hfCount,
    licenses: Object.keys(catalog.licenses).length,
    groups: Object.keys(catalog.groups).length,
  };
}

export function runCli(argv: readonly string[]): number {
  try {
    const options = parseCliArgs(argv);
    if (options.help) {
      process.stdout.write(USAGE);
      return 0;
    }
    const summary = exportCatalog(options.outputPath);
    const displayTarget = path.relative(root, summary.targetPath) || summary.targetPath;
    console.log(
      `export_catalog: wrote ${summary.totalModels} models (${summary.hfModels} hf), ` +
        `${summary.groups} groups, ${summary.licenses} licenses (${summary.bytes} bytes) -> ${displayTarget}`,
    );
    return 0;
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`export_catalog: error: ${message}`);
    return 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  process.exitCode = runCli(process.argv.slice(2));
}
