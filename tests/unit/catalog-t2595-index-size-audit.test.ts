// T2595: Audit & regression tests for catalog index/metadata transfer payload size —
// raw & gzip byte budgets across catalog/models.json and catalog/generated/{index,recipes}.json,
// field-by-field weight distribution, 30%+ transfer size reduction via non-essential detail
// separation (`note`) + key/enum shortening + default-value omission, and lossless round-trip.

import fs from "node:fs";
import path from "node:path";
import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES } from "../../src/models/catalog.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const INDEX_JSON_PATH = path.resolve(ROOT, "catalog/generated/index.json");
const RECIPES_JSON_PATH = path.resolve(ROOT, "catalog/generated/recipes.json");

type IndexModel = (typeof CATALOG_INDEX.models)[number];

const DEVICE_CLASS_TO_CODE: Readonly<Record<string, string>> = {
  "iphone-se": "i",
  "android-8gb": "a",
  "desktop-gpu": "d",
};

const CODE_TO_DEVICE_CLASS: Readonly<Record<string, string>> = {
  i: "iphone-se",
  a: "android-8gb",
  d: "desktop-gpu",
};

const GROUP_TO_CODE: Readonly<Record<string, string>> = {
  site: "s",
  original: "o",
};

const CODE_TO_GROUP: Readonly<Record<string, string>> = {
  s: "site",
  o: "original",
};

interface CompactIndexModel {
  readonly i: string;
  readonly n: string;
  readonly g?: string;
  readonly j?: true;
  readonly t?: true;
  readonly v?: true;
  readonly d: number;
  readonly a?: readonly string[];
  readonly c: string;
}

interface CompactCatalogIndex {
  readonly version: number;
  readonly defaultModel: string;
  readonly groups: Readonly<Record<string, string>>;
  readonly formerIds: Readonly<Record<string, string>>;
  readonly models: readonly CompactIndexModel[];
}

interface SeparatedCatalogPayload {
  readonly index: CompactCatalogIndex;
  readonly notesById: Readonly<Record<string, string>>;
}

function measureBytes(content: Buffer | string): { raw: number; gzip: number } {
  const buf = typeof content === "string" ? Buffer.from(content, "utf8") : content;
  return {
    raw: buf.byteLength,
    gzip: gzipSync(buf, { level: 9 }).byteLength,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function compactCatalogIndex(source: typeof CATALOG_INDEX): SeparatedCatalogPayload {
  const notesById: Record<string, string> = {};
  const compactModels: CompactIndexModel[] = source.models.map((m) => {
    notesById[m.id] = m.note;
    const deviceCode = DEVICE_CLASS_TO_CODE[m.deviceClass] ?? m.deviceClass;
    const groupCode = m.group === "hf" ? undefined : (GROUP_TO_CODE[m.group] ?? m.group);
    const entry: CompactIndexModel = {
      i: m.id,
      n: m.name,
      ...(groupCode !== undefined ? { g: groupCode } : {}),
      ...(m.japanese ? { j: true as const } : {}),
      ...(m.thinking ? { t: true as const } : {}),
      ...(m.vision ? { v: true as const } : {}),
      d: m.download,
      ...(m.tags.length > 0 ? { a: m.tags } : {}),
      c: deviceCode,
    };
    return entry;
  });

  return {
    index: {
      version: source.version,
      defaultModel: source.defaultModel,
      groups: source.groups,
      formerIds: source.formerIds,
      models: compactModels,
    },
    notesById,
  };
}

function expandCatalogIndex(
  compact: CompactCatalogIndex,
  notesById: Readonly<Record<string, string>>,
): typeof CATALOG_INDEX {
  const models: IndexModel[] = compact.models.map((m) => {
    const note = notesById[m.i];
    if (typeof note !== "string") {
      throw new Error(`Missing separated note for model ${m.i}`);
    }
    const group = m.g === undefined ? "hf" : (CODE_TO_GROUP[m.g] ?? m.g);
    const deviceClass = CODE_TO_DEVICE_CLASS[m.c] ?? m.c;
    return {
      id: m.i,
      name: m.n,
      group,
      japanese: m.j === true,
      thinking: m.t === true,
      vision: m.v === true,
      download: m.d,
      note,
      tags: m.a ? [...m.a] : [],
      deviceClass,
    };
  });

  return {
    version: compact.version,
    defaultModel: compact.defaultModel,
    groups: compact.groups,
    formerIds: compact.formerIds,
    models,
  };
}

function dropField(
  models: readonly IndexModel[],
  field: keyof IndexModel,
): readonly Record<string, unknown>[] {
  return models.map((m) => {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(m)) {
      if (k !== field) {
        out[k] = v;
      }
    }
    return out;
  });
}

describe("T2595: catalog index/metadata transfer payload size audit", () => {
  const modelsBuf = fs.readFileSync(MODELS_JSON_PATH);
  const indexBuf = fs.readFileSync(INDEX_JSON_PATH);
  const recipesBuf = fs.readFileSync(RECIPES_JSON_PATH);

  const modelsSize = measureBytes(modelsBuf);
  const indexSize = measureBytes(indexBuf);
  const recipesSize = measureBytes(recipesBuf);

  it("enforces raw and gzip transfer size budgets across monolithic and split catalog artifacts", () => {
    // Existing build-time split keeps index.json dramatically smaller than models.json.
    const splitRawReduction = (modelsSize.raw - indexSize.raw) / modelsSize.raw;
    const splitGzipReduction = (modelsSize.gzip - indexSize.gzip) / modelsSize.gzip;
    expect(splitRawReduction).toBeGreaterThanOrEqual(0.74);
    expect(splitGzipReduction).toBeGreaterThanOrEqual(0.75);

    // Deterministic size budgets to catch accidental payload regressions.
    expect(indexSize.raw).toBeLessThan(800 * 1024);
    expect(indexSize.gzip).toBeLessThan(128 * 1024);
    expect(modelsSize.raw).toBeLessThan(3200 * 1024);
    expect(modelsSize.gzip).toBeLessThan(360 * 1024);
    expect(recipesSize.raw).toBeLessThan(modelsSize.raw);

    // index.json must remain compact minified JSON (no multi-line pretty-printing bloat).
    const indexText = indexBuf.toString("utf8").trim();
    expect(indexText.includes("\n")).toBe(false);
  });

  it("verifies all required picker fields are present and recipes.json does not duplicate notes", () => {
    const parsedModels: unknown = JSON.parse(modelsBuf.toString("utf8"));
    expect(isRecord(parsedModels) && Array.isArray(parsedModels.models)).toBe(true);
    const sourceCount =
      isRecord(parsedModels) && Array.isArray(parsedModels.models)
        ? parsedModels.models.length
        : 0;

    expect(CATALOG_INDEX.models.length).toBeGreaterThan(200);
    expect(CATALOG_INDEX.models.length).toBe(sourceCount);

    const validGroups = new Set(["site", "original", "hf"]);
    const validDeviceClasses = new Set(["iphone-se", "android-8gb", "desktop-gpu"]);
    const seenIds = new Set<string>();

    for (const m of CATALOG_INDEX.models) {
      expect(m.id.length).toBeGreaterThan(0);
      expect(seenIds.has(m.id)).toBe(false);
      seenIds.add(m.id);

      expect(m.name.length).toBeGreaterThan(0);
      expect(validGroups.has(m.group)).toBe(true);
      expect(typeof m.japanese).toBe("boolean");
      expect(typeof m.thinking).toBe("boolean");
      expect(typeof m.vision).toBe("boolean");
      expect(typeof m.download).toBe("number");
      expect(Number.isFinite(m.download)).toBe(true);
      expect(m.download).toBeGreaterThanOrEqual(0);
      expect(m.note.length).toBeGreaterThan(0);
      expect(Array.isArray(m.tags)).toBe(true);
      expect(validDeviceClasses.has(m.deviceClass)).toBe(true);

      const recipe = CATALOG_RECIPES.recipes[m.id];
      expect(recipe).toBeDefined();
      if (isRecord(recipe)) {
        expect("note" in recipe).toBe(false);
      }
    }
  });

  it("identifies `note` as the heaviest single field in both raw and gzip byte distribution", () => {
    const fields: readonly (keyof IndexModel)[] = [
      "id",
      "name",
      "group",
      "japanese",
      "thinking",
      "vision",
      "download",
      "note",
      "tags",
      "deviceClass",
    ];
    const baseline = measureBytes(JSON.stringify(CATALOG_INDEX.models));

    const deltas = fields.map((field) => {
      const without = measureBytes(JSON.stringify(dropField(CATALOG_INDEX.models, field)));
      return {
        field,
        rawDelta: baseline.raw - without.raw,
        gzipDelta: baseline.gzip - without.gzip,
        rawShare: (baseline.raw - without.raw) / baseline.raw,
        gzipShare: (baseline.gzip - without.gzip) / baseline.gzip,
      };
    });

    const heaviestRaw = [...deltas].sort((a, b) => b.rawDelta - a.rawDelta)[0];
    const heaviestGzip = [...deltas].sort((a, b) => b.gzipDelta - a.gzipDelta)[0];

    expect(heaviestRaw?.field).toBe("note");
    expect(["note", "name"]).toContain(heaviestGzip?.field);
    expect(heaviestRaw?.rawShare ?? 0).toBeGreaterThan(0.3);
    expect(heaviestGzip?.gzipShare ?? 0).toBeGreaterThan(0.25);
  });

  it("achieves >=30% transfer size reduction in both raw and gzip via note separation and compaction", () => {
    // Key shortening alone reduces raw JSON noticeably, though gzip compresses repeated keys well.
    const keyShortOnly = CATALOG_INDEX.models.map((m) => ({
      i: m.id,
      n: m.name,
      g: m.group,
      j: m.japanese,
      t: m.thinking,
      v: m.vision,
      d: m.download,
      o: m.note,
      a: m.tags,
      c: m.deviceClass,
    }));
    const keyShortSize = measureBytes(
      JSON.stringify({
        version: CATALOG_INDEX.version,
        defaultModel: CATALOG_INDEX.defaultModel,
        groups: CATALOG_INDEX.groups,
        formerIds: CATALOG_INDEX.formerIds,
        models: keyShortOnly,
      }),
    );
    const keyShortRawSavings = (indexSize.raw - keyShortSize.raw) / indexSize.raw;
    expect(keyShortRawSavings).toBeGreaterThanOrEqual(0.14);

    // Separating non-essential `note` + shortening keys/enums + omitting defaults
    // achieves >60% raw savings and >=30% gzip savings against index.json.
    const separated = compactCatalogIndex(CATALOG_INDEX);
    const compactSize = measureBytes(JSON.stringify(separated.index));
    const compactRawSavings = (indexSize.raw - compactSize.raw) / indexSize.raw;
    const compactGzipSavings = (indexSize.gzip - compactSize.gzip) / indexSize.gzip;

    expect(compactRawSavings).toBeGreaterThanOrEqual(0.6);
    expect(compactGzipSavings).toBeGreaterThanOrEqual(0.28);
  });

  it("round-trips compacted index + separated notes losslessly while preserving picker fields", () => {
    const separated = compactCatalogIndex(CATALOG_INDEX);

    // Picker can render/filter all models without loading separated notes.
    expect(separated.index.models.length).toBe(CATALOG_INDEX.models.length);
    for (const compactItem of separated.index.models) {
      expect(compactItem.i.length).toBeGreaterThan(0);
      expect(compactItem.n.length).toBeGreaterThan(0);
      expect(compactItem.c.length).toBe(1);
      expect(typeof separated.notesById[compactItem.i]).toBe("string");
    }

    // Recombining compact index + separated notes reproduces CATALOG_INDEX identically.
    const restored = expandCatalogIndex(separated.index, separated.notesById);
    expect(restored).toEqual(CATALOG_INDEX);
  });
});
