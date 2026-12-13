// T2412: Audit & regression tests for catalog model `stories15M-f32`
// (Andrej Karpathy TinyStories 15M (original)) — split catalog consistency,
// fetch URLs, MIT license attribution, byte estimates, tokenizer/template/generation
// config, and low-RAM device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  devicesOf,
  exceedsMaxBuffer,
  fits,
  MOBILE_MAX_BUFFER_BYTES,
  memoryWarning,
  modelBytes,
  PAGE_MEMORY,
  requiredMemoryGb,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const PART_BYTES = 8 * 1024 * 1024;
const MODEL_ID = "stories15M-f32";
const EXPECTED_BYTES = 60_816_028;
const EXPECTED_SOURCE = "karpathy/tinyllamas";
const EXPECTED_LICENSE = "MIT License";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (!isRecord(parsed) || !Array.isArray(parsed.models) || !isRecord(parsed.licenses)) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return { model: found, licenses: parsed.licenses };
}

describe("T2412: catalog model stories15M-f32 (Andrej Karpathy TinyStories 15M (original)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Andrej Karpathy TinyStories 15M (original)");
    expect(entry.japanese).toBe(false);
    expect(entry.group).toBe("original");
    expect(indexItem.group).toBe("original");
    expect(CATALOG_GROUPS.original).toBe("Unquantized originals");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual([]);
    expect(indexItem.download).toBe(EXPECTED_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("tinystories");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.015);
    expect(entry.context_length).toBe(512);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("original");
    expect(raw.model.bytes).toBe(EXPECTED_BYTES);
    expect(raw.model.source).toBe(EXPECTED_SOURCE);
    expect(raw.model.checkpoint).toBe("stories15M.f32");
    expect(raw.model.tokenizer).toBe("tokenizer.bin");
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("float32");
    expect(entry.note).toContain("English");
  });

  it("resolves valid site-hosted checkpoint/tokenizer URLs and Hugging Face source repo", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Site-hosted legacy llama2.c original checkpoint (no hf/url fields).
    expect(entry.hf).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.checkpoint).toBe("stories15M.f32");
    expect(entry.tokenizer).toBe("tokenizer.bin");
    expect(entry.source).toBe(EXPECTED_SOURCE);
    expect(sourceOf(entry)).toBe(EXPECTED_SOURCE);

    // Repository identifier adheres to owner/repo format and builds a valid HTTPS HF URL.
    expect(entry.source).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    const repoUrl = new URL(`https://huggingface.co/${entry.source}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe("/karpathy/tinyllamas");

    // Site asset filenames contain no path traversal and resolve cleanly under models/.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.checkpoint).toMatch(safeFilename);
    expect(entry.tokenizer).toMatch(safeFilename);

    const siteRoot = new URL("https://example.invalid/app/");
    const partsCount = Math.ceil(EXPECTED_BYTES / PART_BYTES);
    expect(partsCount).toBe(8);
    for (let part = 0; part < partsCount; part += 1) {
      const partUrl = new URL(
        `models/${entry.checkpoint}.${String(part).padStart(3, "0")}`,
        siteRoot,
      );
      expect(partUrl.origin).toBe(siteRoot.origin);
      expect(partUrl.pathname).toBe(
        `/app/models/stories15M.f32.${String(part).padStart(3, "0")}`,
      );
    }
    const tokenizerUrl = new URL(`models/${entry.tokenizer}`, siteRoot);
    expect(tokenizerUrl.origin).toBe(siteRoot.origin);
    expect(tokenizerUrl.pathname).toBe("/app/models/tokenizer.bin");
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_SOURCE]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_SOURCE]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_SOURCE]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === EXPECTED_SOURCE);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe(EXPECTED_LICENSE);
    expect(grouped?.names).toContain("Andrej Karpathy TinyStories 15M (original)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_SOURCE);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("andrej-karpathy");
    expect(pickerMeta.familyId).toBe("tinystories");
  });

  it("configures legacy llama2.c float32 tokenizer defaults, greedy sampling, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Default llama2.c float32 checkpoint + BPE tokenizer.bin requires no option overrides.
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0,
    });
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toBe(
      "Type the beginning of a story (e.g. Lily and Tom went to the park.)",
    );

    // Continuation base model: no chat template wrapper, and passthrough template preserves prompt verbatim.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("fits comfortably on low-RAM mobile devices and within mobile WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Exact loaded bytes (float32 checkpoint, not widened 3x like float16).
    expect(modelBytes(entry, true)).toBe(EXPECTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBeUndefined();

    // Low-RAM device checks: 1 GB (512 MiB half budget > ~361 MB), 2 GB, 4 GB (iPhone SE), 8 GB, unknown.
    expect(EXPECTED_BYTES + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 0.5, true)).toBe(false);
    expect(memoryWarning(entry, 0.5)).toContain(entry.name);

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on constrained mobile devices (2 GB / 4 GB).
    const lowRamMobile = assessCompatibility(entry, {
      deviceMemoryGb: 2,
      isMobile: true,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRamMobile.level).toBe("comfortable");

    const iphoneSe = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
  });
});
