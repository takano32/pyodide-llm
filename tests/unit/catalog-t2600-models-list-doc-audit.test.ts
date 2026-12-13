// T2600: Audit tests verifying docs/notes/adding/models-list.md stays in sync with
// catalog/schema.json, Python SSOT verification/generation scripts, and live repo paths.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = process.cwd();
const DOC_PATH = path.resolve(ROOT, "docs/notes/adding/models-list.md");
const SCHEMA_PATH = path.resolve(ROOT, "catalog/schema.json");
const BUILD_SPLIT_PATH = path.resolve(ROOT, "scripts/build_catalog_split.py");

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readStringArray(value: unknown, label: string): string[] {
  if (!Array.isArray(value) || !value.every((item): item is string => typeof item === "string")) {
    throw new Error(`Expected string array for ${label}`);
  }
  return value;
}

function readObjectKeys(value: unknown, label: string): string[] {
  if (!isRecord(value)) {
    throw new Error(`Expected object for ${label}`);
  }
  return Object.keys(value);
}

function loadSchema(): Record<string, unknown> {
  const parsed: unknown = JSON.parse(fs.readFileSync(SCHEMA_PATH, "utf8"));
  if (!isRecord(parsed)) {
    throw new Error("catalog/schema.json must be a JSON object");
  }
  return parsed;
}

function getSchemaDef(schema: Record<string, unknown>, name: string): Record<string, unknown> {
  const defs = schema.$defs;
  if (!isRecord(defs)) {
    throw new Error("catalog/schema.json missing $defs");
  }
  const def = defs[name];
  if (!isRecord(def)) {
    throw new Error(`catalog/schema.json missing $defs.${name}`);
  }
  return def;
}

describe("T2600: docs/notes/adding/models-list.md schema and Python workflow audit", () => {
  const doc = fs.readFileSync(DOC_PATH, "utf8");
  const schema = loadSchema();

  it("documents every top-level required key, GroupId, and Entry variant from catalog/schema.json", () => {
    const topRequired = readStringArray(schema.required, "top-level required");
    for (const key of topRequired) {
      expect(doc, `missing top-level required key: ${key}`).toContain(`\`${key}\``);
    }

    const groupEnum = readStringArray(getSchemaDef(schema, "GroupId").enum, "GroupId.enum");
    for (const group of groupEnum) {
      expect(doc, `missing GroupId value: ${group}`).toContain(group);
    }

    for (const variant of ["SiteEntry", "RemoteEntry", "TranslatingEntry", "LinkedEntry"]) {
      expect(getSchemaDef(schema, variant)).toBeDefined();
      expect(doc, `missing Entry variant: ${variant}`).toContain(`\`${variant}\``);
    }
  });

  it("documents every SharedEntry required field, ListOptions key, Dtype enum, and ConfigOverrides key", () => {
    const sharedRequired = readStringArray(
      getSchemaDef(schema, "SharedEntry").required,
      "SharedEntry.required",
    );
    for (const field of sharedRequired) {
      expect(doc, `missing SharedEntry required field: ${field}`).toContain(`\`${field}\``);
    }

    const listOptionKeys = readObjectKeys(
      getSchemaDef(schema, "ListOptions").properties,
      "ListOptions.properties",
    );
    for (const key of listOptionKeys) {
      expect(doc, `missing ListOptions key: ${key}`).toContain(`\`${key}\``);
    }

    const dtypeEnum = readStringArray(getSchemaDef(schema, "Dtype").enum, "Dtype.enum");
    for (const dtype of dtypeEnum) {
      expect(doc, `missing Dtype enum value: ${dtype}`).toContain(`\`${dtype}\``);
    }

    const overrideKeys = readObjectKeys(
      getSchemaDef(schema, "ConfigOverrides").properties,
      "ConfigOverrides.properties",
    );
    for (const key of overrideKeys) {
      expect(doc, `missing ConfigOverrides key: ${key}`).toContain(`\`${key}\``);
    }
  });

  it("documents the Python SSOT verification and split-generation CLI workflow", () => {
    const requiredCommands = [
      "python3 scripts/update_catalog_entry.py",
      "python3 scripts/build_catalog_split.py",
      "python3 scripts/build_catalog_split.py --check",
      "python3 scripts/verify_catalog.py",
      "python3 scripts/check_hf_links.py --summary",
      "python3 scripts/gen_schema.py --check",
      "node tests/contracts/catalog-check.ts",
      "node tests/contracts/models-check.ts",
      "node tests/contracts/bos-check.ts",
      "node tests/checks/docs-check.ts",
    ];
    for (const cmd of requiredCommands) {
      expect(doc, `missing workflow command: ${cmd}`).toContain(cmd);
    }

    const buildSplitSrc = fs.readFileSync(BUILD_SPLIT_PATH, "utf8");
    expect(buildSplitSrc).toContain("DEVICE_CLASS_IPHONE_SE_MAX = 700_000_000");
    expect(buildSplitSrc).toContain("DEVICE_CLASS_ANDROID_8GB_MAX = 2_600_000_000");
    expect(doc).toContain("700,000,000");
    expect(doc).toContain("2,600,000,000");
    expect(doc).toContain("`iphone-se`");
    expect(doc).toContain("`android-8gb`");
    expect(doc).toContain("`desktop-gpu`");
  });

  it("references only existing repository files and removes pre-T790 stale TS list files", () => {
    const referencedPaths = [
      "catalog/models.json",
      "catalog/schema.json",
      "catalog/generated/index.json",
      "catalog/generated/recipes.json",
      "src/models/catalog.ts",
      "src/models/listed.ts",
      "src/models/licenses.ts",
      "src/models/formats.ts",
      "src/models/memory.ts",
      "src/python/convert/conduct.py",
      "scripts/verify_catalog.py",
      "scripts/build_catalog_split.py",
      "scripts/check_hf_links.py",
      "scripts/update_catalog_entry.py",
      "scripts/gen_schema.py",
      "scripts/fetch_translations.py",
      "scripts/python_facts.py",
      "tests/contracts/catalog-check.ts",
      "tests/contracts/models-check.ts",
      "tests/contracts/bos-check.ts",
      "tests/checks/docs-check.ts",
      "tests/checks/dist-check.ts",
      "tests/eval/format_check.py",
      "tests/runtime/quant_sizes.py",
      "tests/runtime/start_check.py",
      "tests/runtime/answers.ts",
      "tests/scripts/write.sh",
      "tests/lib/fixed_outputs.py",
      "tests/browser/e2e.ts",
      ".github/workflows/catalog-links.yml",
    ];
    for (const relPath of referencedPaths) {
      expect(doc, `expected doc to reference ${relPath}`).toContain(relPath);
      expect(
        fs.existsSync(path.resolve(ROOT, relPath)),
        `referenced file must exist: ${relPath}`,
      ).toBe(true);
    }

    const staleReferences = [
      "hf-japanese.ts",
      "hf-japanese-large.ts",
      "hf-classics.ts",
      "hf-families.ts",
      "licenses.js",
      "built.ts",
    ];
    for (const stale of staleReferences) {
      expect(doc, `stale pre-T790 reference must be removed: ${stale}`).not.toContain(stale);
    }
  });
});
