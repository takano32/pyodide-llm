import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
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
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";

const MODEL_ID = "stories3_5M";
const EXPECTED_SOURCE = "ellishg/tinyllamas";
const EXPECTED_BYTES = 14_887_004;
const PART_SIZE = 8 * 1024 * 1024;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

describe("T2407: catalog model stories3_5M (Ellis Hoag TinyStories 3.5M) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const rawCatalog = readRawCatalog();
  const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);

    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Ellis Hoag TinyStories 3.5M");
    expect(entry.group).toBeUndefined();
    expect(entry.japanese).toBe(false);
    expect(entry.source).toBe(EXPECTED_SOURCE);
    expect(entry.checkpoint).toBe("stories3_5M-v4k.bin");
    expect(entry.tokenizer).toBe("tok4096.bin");
    expect(entry.bytes).toBe(EXPECTED_BYTES);
    expect(entry.family).toBe("tinystories");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.0035);
    expect(entry.context_length).toBe(512);
    expect(entry.template).toBeUndefined();
    expect(entry.hf).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog and byte estimate.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("site");
    expect(indexItem.japanese).toBe(false);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_BYTES);
    expect(indexItem.tags).toEqual([]);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.source).toBe(EXPECTED_SOURCE);
    expect(rawModel.checkpoint).toBe(recipe.checkpoint);
    expect(rawModel.tokenizer).toBe(recipe.tokenizer);
    expect(rawModel.bytes).toBe(EXPECTED_BYTES);
    expect(rawModel.family).toBe("tinystories");
    expect(rawModel.architecture).toBe("llama");
    expect(rawModel.params_b).toBe(0.0035);
    expect(rawModel.context_length).toBe(512);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed MB size in note aligns with exact byte count (~15 MB, float32).
    const roundedMb = Math.round(EXPECTED_BYTES / 1e6);
    expect(roundedMb).toBe(15);
    expect(entry.note).toContain(`${roundedMb} MB`);
    expect(entry.note).toContain("float32");
  });

  it("uses valid site-hosted checkpoint/tokenizer filenames, 2-part split, and HTTPS Hugging Face source URL", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Safe relative asset filenames (no path traversal or protocol injection).
    expect(entry.checkpoint).toMatch(/^[A-Za-z0-9._-]+\.bin$/);
    expect(entry.tokenizer).toMatch(/^[A-Za-z0-9._-]+\.bin$/);

    // Site-hosted checkpoint splits into 2 parts (.000, .001) at 8 MiB per part.
    const expectedParts = Math.ceil(EXPECTED_BYTES / PART_SIZE);
    expect(expectedParts).toBe(2);

    const siteRoot = new URL("https://example.invalid/app/");
    for (let part = 0; part < expectedParts; part += 1) {
      const partUrl = new URL(
        `models/${entry.checkpoint}.${String(part).padStart(3, "0")}`,
        siteRoot,
      );
      expect(partUrl.origin).toBe(siteRoot.origin);
      expect(partUrl.pathname).toBe(
        `/app/models/stories3_5M-v4k.bin.${String(part).padStart(3, "0")}`,
      );
    }
    const tokenizerUrl = new URL(`models/${entry.tokenizer}`, siteRoot);
    expect(tokenizerUrl.origin).toBe(siteRoot.origin);
    expect(tokenizerUrl.pathname).toBe("/app/models/tok4096.bin");

    // Source identifier resolves to a valid Hugging Face HTTPS repository URL.
    const repo = sourceOf(entry);
    expect(repo).toBe(EXPECTED_SOURCE);
    expect(repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    const hfUrl = new URL(`https://huggingface.co/${repo}`);
    expect(hfUrl.protocol).toBe("https:");
    expect(hfUrl.hostname).toBe("huggingface.co");
    expect(hfUrl.pathname).toBe("/ellishg/tinyllamas");
  });

  it("declares consistent MIT License attribution and picker maker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(LICENSES[EXPECTED_SOURCE]).toBe("MIT License");
    expect(CATALOG_RECIPES.licenses[EXPECTED_SOURCE]).toBe("MIT License");
    expect(rawCatalog.licenses[EXPECTED_SOURCE]).toBe("MIT License");
    expect(NOTICES[EXPECTED_SOURCE]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_SOURCE]).toBeUndefined();

    // Appears in aggregated catalog sources list with matching attribution.
    const credit = sources().find((s) => s.repo === EXPECTED_SOURCE);
    expect(credit).toBeDefined();
    expect(credit?.license).toBe("MIT License");
    expect(credit?.names).toContain(entry.name);

    // Picker metadata identifies source repo, license, maker, and family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_SOURCE);
    expect(meta.license).toBe("MIT License");
    expect(meta.makerId).toBe("ellis-hoag");
    expect(meta.familyId).toBe("tinystories");
  });

  it("configures float32 defaults, greedy generation, English prompt, and base-model passthrough template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({ steps: 0, temperature: 0 });
    expect(entry.prompt).toBe("Once upon a time");
    expect(entry.placeholder).toContain("story");
    expect(entry.template).toBeUndefined();

    // Continuation base model: no chat template wrapper; passthrough template preserves prompt verbatim.
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("fits comfortably on low-RAM mobile devices and within mobile WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Exact loaded bytes (float32 site checkpoint, not widened like float16).
    expect(modelBytes(entry, true)).toBe(EXPECTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBeUndefined();

    // Low-RAM device checks: 1 GB, 2 GB, 4 GB (iPhone SE), 8 GB, and unknown memory.
    expect(EXPECTED_BYTES + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on constrained mobile devices.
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
