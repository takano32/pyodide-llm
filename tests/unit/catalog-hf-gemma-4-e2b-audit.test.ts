// T2479: Audit & regression tests for catalog model `hf-gemma-4-e2b`
// (Google Gemma 4 E2B) — split catalog consistency, pinned HF GGUF & vocabulary
// resolve URLs, Apache License 2.0 attribution, OPFS PLE table byte estimates,
// stop-token/generation config, and desktop-only device compatibility.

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
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-gemma-4-e2b";
const EXPECTED_DOWNLOAD_BYTES = 4_967_497_152;
const EXPECTED_CONVERTED_BYTES = 5_200_000_000;
const EXPECTED_LOADED_BYTES = 2_565_551_272;
const EXPECTED_TABLE_BYTES = 2_642_411_520;
const EXPECTED_ORIGINAL_REPO = "google/gemma-4-E2B-it";
const EXPECTED_GGUF_REPO = "ggml-org/gemma-4-E2B-it-GGUF";
const EXPECTED_GGUF_REVISION = "b4243c156154b6dca9324415f8c7ccc098b4aed1";
const EXPECTED_VOCAB_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7";
const EXPECTED_LICENSE = "Apache License 2.0";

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

describe("T2479: catalog model hf-gemma-4-e2b (Google Gemma 4 E2B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Google Gemma 4 E2B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(entry.loaded).toBe(EXPECTED_LOADED_BYTES);
    expect(entry.table).toBe(EXPECTED_TABLE_BYTES);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("gemma-4");
    expect(entry.architecture).toBe("gemma4");
    expect(entry.params_b).toBe(2.0);
    expect(entry.context_length).toBe(131072);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED_BYTES);
    expect(raw.model.table).toBe(EXPECTED_TABLE_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("5.0 GB");
    expect(entry.note).toContain("5.2 GB");
    expect(entry.note).toContain("2.6 GB in memory");
    expect(entry.note).toContain("desktop only");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "gemma-4-E2B-it-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // Both repos use owner/repo format and revisions are pinned 40-char lowercase SHA-1 hashes.
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/gemma-4-E2B-it-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Google Gemma 4 E2B");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Google Gemma 4 E2B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("google");
    expect(pickerMeta.familyId).toBe("gemma-4");
  });

  it("configures tokenizer.json vocabulary, Gemma 4 stop tokens, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      stop_tokens: [1, 106, 50],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      top_k: 64,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Chat template comes from GGUF/model metadata at load time; catalog entry has no static override.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("accounts for OPFS PLE table memory savings and enforces desktop-only 8 GB compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download exceeds UNASKED_BYTES (500 MB), so page asks before starting fresh download.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // With OPFS (keeps=true), only `loaded` stays in RAM; without OPFS (keeps=false), `table` is added.
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED_BYTES + EXPECTED_TABLE_BYTES);

    // 2.57 GB + 300 MB = 2,866 MB exceeds 4 GB half-RAM budget (2 GiB) -> desktop only.
    expect(EXPECTED_LOADED_BYTES + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb, true)).toContain("2,866 MB");
      expect(memoryWarning(entry, memGb, true)).toContain(`${memGb} GB`);
    }

    // Without OPFS, memory warning reflects the full loaded + table + PAGE_MEMORY footprint (5,508 MB).
    expect(fits(entry, 4, false)).toBe(false);
    expect(memoryWarning(entry, 4, false)).toContain("5,508 MB");

    // Fits 8 GB (cap) and unknown memory devices without warnings.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb, true)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry, true)).toBe(8);
    expect(requiredMemoryGb(entry, false)).toBe(8);

    // Exceeds iPhone Safari WebGPU maxBufferSize (683 MiB), fits 4 GiB desktop adapter when OPFS keeps table.
    const fourGiB = 4 * 1024 * 1024 * 1024;
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES, true)).toBe(true);
    expect(exceedsMaxBuffer(entry, fourGiB, true)).toBe(false);
    expect(exceedsMaxBuffer(entry, fourGiB, false)).toBe(true);

    // Picker compatibility assessment: 4 GB mobile vs 8 GB desktop.
    const mobile4Gb = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: fourGiB,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
