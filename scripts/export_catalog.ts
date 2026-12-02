// scripts/export_catalog.ts (T790.1): exports MODELS, GROUPS, LICENSES, NOTICES, LICENSE_TEXTS, DEFAULT_MODEL,
// and FORMER_IDS from src/models.ts into declarative catalog/models.json with 1-to-1 parity.
//
//   node scripts/export_catalog.ts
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

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const summary = exportCatalog();
  console.log(
    `export_catalog: wrote ${summary.totalModels} models (${summary.hfModels} hf), ` +
      `${summary.groups} groups, ${summary.licenses} licenses (${summary.bytes} bytes) -> ${path.relative(root, summary.targetPath)}`,
  );
}
