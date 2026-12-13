import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_DEFAULT_ID,
  CATALOG_FORMER_IDS,
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadCatalogEntries,
  loadModelEntry,
} from "../../src/models/catalog.ts";

const CATALOG_SRC_PATH = resolve(import.meta.dirname, "../../src/models/catalog.ts");
const CATALOG_SRC = readFileSync(CATALOG_SRC_PATH, "utf8");

describe("T2075: src/models/catalog.ts static & boundary audit", () => {
  it("enforces strict TypeScript hygiene and a pure lazy-load boundary", () => {
    expect(CATALOG_SRC).not.toMatch(/:\s*any\b|\bas\s+any\b/);
    expect(CATALOG_SRC).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(CATALOG_SRC).not.toMatch(/\bas\s+(?!const\b)[A-Za-z_]/);
    expect(CATALOG_SRC).not.toMatch(/catch\s*\{\s*\}/);

    // Must not pull in DOM, Worker, WebGPU, or Pyodide runtime dependencies.
    expect(CATALOG_SRC).not.toMatch(/\b(document|window|navigator|Worker|pyodide|GPUDevice)\b/);
    expect(CATALOG_SRC).toContain('catalog/generated/index.json" with { type: "json" }');
    expect(CATALOG_SRC).toContain('catalog/generated/recipes.json" with { type: "json" }');
    expect(CATALOG_SRC).toContain('import type { Entry } from "./builders.ts"');
    expect(CATALOG_SRC).toContain("function isEntry(val: unknown): val is Entry");
  });
});

describe("T2075: catalog schema & metadata integrity", () => {
  it("maintains 1:1 parity between index models and recipes with valid metadata", () => {
    expect(CATALOG_INDEX.version).toBe(1);
    expect(CATALOG_INDEX.models.length).toBeGreaterThan(0);

    const recipeIds = new Set(Object.keys(CATALOG_RECIPES.recipes));
    const seenIds = new Set<string>();
    const allowedGroups = new Set(Object.keys(CATALOG_GROUPS));

    for (const model of CATALOG_INDEX.models) {
      expect(model.id.length).toBeGreaterThan(0);
      expect(seenIds.has(model.id)).toBe(false);
      seenIds.add(model.id);

      expect(recipeIds.has(model.id)).toBe(true);
      expect(model.name.length).toBeGreaterThan(0);
      expect(model.note.length).toBeGreaterThan(0);
      expect(allowedGroups.has(model.group)).toBe(true);
      expect(typeof model.japanese).toBe("boolean");
      expect(typeof model.thinking).toBe("boolean");
      expect(typeof model.vision).toBe("boolean");
      expect(Number.isInteger(model.download) && model.download > 0).toBe(true);
      expect(Array.isArray(model.tags)).toBe(true);
      for (const tag of model.tags) {
        expect(typeof tag).toBe("string");
        expect(tag.length).toBeGreaterThan(0);
      }
    }

    // No orphan recipes left behind in recipes.json.
    expect(recipeIds.size).toBe(seenIds.size);

    // Default model and former IDs all resolve to active catalog IDs.
    expect(seenIds.has(CATALOG_DEFAULT_ID)).toBe(true);
    for (const [formerId, currentId] of Object.entries(CATALOG_FORMER_IDS)) {
      expect(seenIds.has(formerId)).toBe(false);
      expect(seenIds.has(currentId)).toBe(true);
    }

    // License, notice, and license-text tables are populated with non-empty strings.
    expect(Object.keys(CATALOG_LICENSES).length).toBeGreaterThan(0);
    expect(Object.keys(CATALOG_NOTICES).length).toBeGreaterThan(0);
    expect(Object.keys(CATALOG_LICENSE_TEXTS).length).toBeGreaterThan(0);
    for (const value of Object.values(CATALOG_LICENSES)) {
      expect(typeof value === "string" && value.length > 0).toBe(true);
    }
    for (const value of Object.values(CATALOG_LICENSE_TEXTS)) {
      expect(typeof value === "string" && value.length > 0).toBe(true);
    }
  });
});

describe("T2075: mobile / RAM tier (deviceClass) classification", () => {
  it("classifies every model into strictly ordered mobile/RAM tiers with a mobile-safe default", () => {
    const allowedTiers = new Set(["iphone-se", "android-8gb", "desktop-gpu"]);
    const bounds: Record<string, { count: number; min: number; max: number }> = {
      "iphone-se": { count: 0, min: Number.POSITIVE_INFINITY, max: 0 },
      "android-8gb": { count: 0, min: Number.POSITIVE_INFINITY, max: 0 },
      "desktop-gpu": { count: 0, min: Number.POSITIVE_INFINITY, max: 0 },
    };

    for (const model of CATALOG_INDEX.models) {
      expect(allowedTiers.has(model.deviceClass)).toBe(true);
      const tier = bounds[model.deviceClass];
      expect(tier).toBeDefined();
      if (tier) {
        tier.count += 1;
        tier.min = Math.min(tier.min, model.download);
        tier.max = Math.max(tier.max, model.download);
      }
    }

    const iphone = bounds["iphone-se"];
    const android = bounds["android-8gb"];
    const desktop = bounds["desktop-gpu"];
    expect(iphone.count).toBeGreaterThan(0);
    expect(android.count).toBeGreaterThan(0);
    expect(desktop.count).toBeGreaterThan(0);

    // Download footprints stay strictly monotonic across device tiers.
    expect(iphone.max).toBeLessThan(700_000_000);
    expect(iphone.max).toBeLessThan(android.min);
    expect(android.max).toBeLessThan(desktop.min);

    // The default model must remain in the lightest mobile tier.
    const defaultModel = CATALOG_INDEX.models.find((m) => m.id === CATALOG_DEFAULT_ID);
    expect(defaultModel?.deviceClass).toBe("iphone-se");
  });
});

describe("T2075: loadModelEntry & loadCatalogEntries contracts", () => {
  it("assembles entries with exact ordering, group omission, thinking, and download propagation", () => {
    expect(loadModelEntry("non-existent-model-id")).toBeUndefined();

    const defaultEntry = loadModelEntry(CATALOG_DEFAULT_ID);
    expect(defaultEntry).toBeDefined();
    expect(defaultEntry?.id).toBe(CATALOG_DEFAULT_ID);

    const entries = loadCatalogEntries();
    expect(entries.length).toBe(CATALOG_INDEX.models.length);

    for (let i = 0; i < entries.length; i += 1) {
      const entry = entries[i];
      const meta = CATALOG_INDEX.models[i];
      expect(entry.id).toBe(meta.id);
      expect(entry.name).toBe(meta.name);
      expect(entry.note).toBe(meta.note);
      expect(entry.japanese).toBe(meta.japanese);

      if (meta.group === "site") {
        expect(entry.group).toBeUndefined();
      } else {
        expect(entry.group).toBe(meta.group);
      }

      if (meta.thinking) {
        expect(Boolean(entry.thinks)).toBe(true);
      }

      if (entry.hf) {
        expect(typeof entry.download === "number" && entry.download > 0).toBe(true);
      }
    }
  });
});
