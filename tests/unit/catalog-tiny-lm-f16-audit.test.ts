// T2410: Audit & regression tests for catalog model `tiny-lm-f16` (SB Intuitions tiny-lm 29M (original)) —
// split catalog consistency, parity with `tiny-lm`, fetch URLs, MIT license attribution,
// float16 byte/memory estimates, tokenizer/template/generation config, and device compatibility.

import fs from "node:fs";
import path from "node:path";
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
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const PART_BYTES = 8 * 1024 * 1024;
const EXPECTED_BYTES = 58_724_892;
const EXPECTED_LOADED_BYTES = EXPECTED_BYTES * 3;
const TINY_LM_INT8_BYTES = 32_891_932;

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

describe("T2410: catalog model tiny-lm-f16 (SB Intuitions tiny-lm 29M (original)) audit", () => {
  const entry = loadModelEntry("tiny-lm-f16");
  const int8Entry = loadModelEntry("tiny-lm");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "tiny-lm-f16");
  const raw = loadRawCatalogModel("tiny-lm-f16");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("tiny-lm-f16")).toEqual(entry);
    expect(entry.id).toBe("tiny-lm-f16");
    expect(entry.name).toBe("SB Intuitions tiny-lm 29M (original)");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("original");
    expect(indexItem.group).toBe("original");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("tiny-lm");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(0.029);
    expect(entry.context_length).toBe(1024);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.group).toBe("original");
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.bytes).toBe(EXPECTED_BYTES);
    expect(raw.model.source).toBe("sbintuitions/tiny-lm");
    expect(raw.model.checkpoint).toBe("tiny-lm.f16");
    expect(raw.model.tokenizer).toBe("tiny-lm.tokenizer.bin");
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("float16");
  });

  it("stays consistent with sibling quantized model tiny-lm across shared metadata and sizing", () => {
    expect(entry).toBeDefined();
    expect(int8Entry).toBeDefined();
    if (!entry || !int8Entry) return;

    // Shared lineage, tokenizer, architecture, and generation defaults.
    expect(entry.source).toBe(int8Entry.source);
    expect(entry.tokenizer).toBe(int8Entry.tokenizer);
    expect(entry.family).toBe(int8Entry.family);
    expect(entry.architecture).toBe(int8Entry.architecture);
    expect(entry.params_b).toBe(int8Entry.params_b);
    expect(entry.context_length).toBe(int8Entry.context_length);
    expect(entry.japanese).toBe(int8Entry.japanese);
    expect(entry.prompt).toBe(int8Entry.prompt);
    expect(entry.placeholder).toBe(int8Entry.placeholder);
    expect(entry.generation).toEqual(int8Entry.generation);
    expect(entry.options?.tokenizer_kind).toBe(int8Entry.options?.tokenizer_kind);
    expect(entry.options?.stop_tokens).toEqual(int8Entry.options?.stop_tokens);

    // Distinct precision, checkpoint artifact, group, and expected byte ordering (float16 > int8).
    expect(entry.options?.dtype).toBe("float16");
    expect(int8Entry.options?.dtype).toBe("int8");
    expect(entry.checkpoint).not.toBe(int8Entry.checkpoint);
    expect(entry.group).toBe("original");
    expect(int8Entry.group).toBeUndefined();

    expect(entry.bytes).toBe(EXPECTED_BYTES);
    expect(int8Entry.bytes).toBe(TINY_LM_INT8_BYTES);
    expect(EXPECTED_BYTES).toBeGreaterThan(TINY_LM_INT8_BYTES);
    expect(EXPECTED_BYTES / TINY_LM_INT8_BYTES).toBeGreaterThan(1.5);
    expect(EXPECTED_BYTES / TINY_LM_INT8_BYTES).toBeLessThan(2.2);
  });

  it("resolves valid site-hosted checkpoint/tokenizer URLs and Hugging Face source repo", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Site-hosted float16 original uses checkpoint + tokenizer (no hf/url fields).
    expect(entry.hf).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.checkpoint).toBe("tiny-lm.f16");
    expect(entry.tokenizer).toBe("tiny-lm.tokenizer.bin");
    expect(entry.source).toBe("sbintuitions/tiny-lm");
    expect(sourceOf(entry)).toBe("sbintuitions/tiny-lm");

    // Repository identifier adheres to owner/repo format and builds a valid HTTPS HF URL.
    expect(entry.source).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    const repoUrl = new URL(`https://huggingface.co/${entry.source}`);
    expect(repoUrl.protocol).toBe("https:");
    expect(repoUrl.pathname).toBe("/sbintuitions/tiny-lm");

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
      expect(partUrl.pathname).toBe(`/app/models/tiny-lm.f16.${String(part).padStart(3, "0")}`);
    }
    const tokenizerUrl = new URL(`models/${entry.tokenizer}`, siteRoot);
    expect(tokenizerUrl.origin).toBe(siteRoot.origin);
    expect(tokenizerUrl.pathname).toBe("/app/models/tiny-lm.tokenizer.bin");
  });

  it("maintains consistent MIT License attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const repo = "sbintuitions/tiny-lm";
    expect(LICENSES[repo]).toBe("MIT License");
    expect(CATALOG_RECIPES.licenses[repo]).toBe("MIT License");
    expect(raw.licenses[repo]).toBe("MIT License");
    expect(NOTICES[repo]).toBeUndefined();
    expect(LICENSE_TEXTS[repo]).toBeUndefined();

    const grouped = sources().find((item) => item.repo === repo);
    expect(grouped).toBeDefined();
    expect(grouped?.license).toBe("MIT License");
    expect(grouped?.names).toContain("SB Intuitions tiny-lm 29M (original)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(repo);
    expect(pickerMeta.license).toBe("MIT License");
    expect(pickerMeta.makerId).toBe("sb-intuitions");
    expect(pickerMeta.familyId).toBe("tiny-lm");
  });

  it("configures unigram tokenizer, stop tokens, sampling defaults, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.options).toEqual({
      dtype: "float16",
      tokenizer_kind: "unigram",
      stop_tokens: [1, 2],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.3,
    });
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toContain("富士山");

    // Continuation base model: no chat template wrapper, and passthrough template preserves prompt verbatim.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("accounts for 3x float16 load widening and fits comfortably on low-RAM mobile devices", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Float16 site checkpoint widens to float32 on load next to the file (~3x estimate in memory.ts).
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(weightsFor(entry, null, 2)).toBeUndefined();

    // Low-RAM device checks: 1 GB (512 MiB half budget > ~476 MB), 2 GB, 4 GB (iPhone SE), 8 GB, unknown.
    expect(EXPECTED_LOADED_BYTES + PAGE_MEMORY).toBeLessThan(512 * 1024 * 1024);
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on constrained mobile devices (2 GB / 4 GB).
    const lowRamMobile = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRamMobile.level).toBe("comfortable");
    expect(lowRamMobile.requiredMemoryGb).toBe(4);
    expect(lowRamMobile.bufferWarning).toBeUndefined();

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.requiredMemoryGb).toBe(4);
    expect(iphoneSe.bufferWarning).toBeUndefined();
  });
});
