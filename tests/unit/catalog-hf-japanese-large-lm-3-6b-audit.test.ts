// T2493: Audit & regression tests for catalog model `hf-japanese-large-lm-3.6b`
// (LINE japanese-large-lm 3.6B) — split catalog consistency, pinned Hugging Face
// safetensors/config/SentencePiece (spiece.model) fetch URLs, Apache 2.0 license
// attribution, byte estimates, base-model GPT-2 BOS=1 tokenizer/sampling config,
// and desktop-only / 8 GB memory tier & WebGPU buffer limits.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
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
  SIX_OF_EIGHT,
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
const MODEL_ID = "hf-japanese-large-lm-3.6b";
const EXPECTED_NAME = "LINE japanese-large-lm 3.6B";
const EXPECTED_DOWNLOAD = 7_237_638_964;
const EXPECTED_CONVERTED = 4_000_000_000;
const EXPECTED_REPO = "line-corporation/japanese-large-lm-3.6b";
const EXPECTED_REV = "3ffb24daf746a96f715ff6b5e161c694b510ff03";
const EXPECTED_WEIGHTS = "model.safetensors";
const EXPECTED_CONFIG = "config.json";
const EXPECTED_TOKENIZER = "spiece.model";
const EXPECTED_LICENSE = "Apache License 2.0";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

describe("T2493: catalog model hf-japanese-large-lm-3.6b (LINE japanese-large-lm 3.6B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe(EXPECTED_NAME);
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBeUndefined();
    expect(entry.family).toBe("line-japanese-large-lm");
    expect(entry.architecture).toBe("gpt2");
    expect(entry.params_b).toBe(3.6);
    expect(entry.context_length).toBe(2048);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBeUndefined();
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face safetensors, config.json, and spiece.model fetch URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    const ownerRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const commitSha = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toBe(EXPECTED_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_REV);
    expect(entry.hf.weights).toBe(EXPECTED_WEIGHTS);
    expect(entry.hf.config).toBe(EXPECTED_CONFIG);
    expect(entry.hf.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.hf.vocabulary).toBeUndefined();

    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.config).toMatch(safeFilename);
    expect(entry.hf.tokenizer).toMatch(safeFilename);

    for (const file of [EXPECTED_WEIGHTS, EXPECTED_CONFIG, EXPECTED_TOKENIZER]) {
      const url = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${file}`,
      );
      expect(url.protocol).toBe("https:");
      expect(url.hostname).toBe("huggingface.co");
      expect(url.pathname).toBe(`/${EXPECTED_REPO}/resolve/${EXPECTED_REV}/${file}`);
    }
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_REPO);
    expect(LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_LICENSES[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(CATALOG_NOTICES[EXPECTED_REPO]).toBeUndefined();
    expect(LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();
    expect(CATALOG_LICENSE_TEXTS[EXPECTED_REPO]).toBeUndefined();

    const allSources = sources();
    const repoGroup = allSources.find((item) => item.repo === EXPECTED_REPO);
    expect(repoGroup).toBeDefined();
    expect(repoGroup?.license).toBe(EXPECTED_LICENSE);
    expect(repoGroup?.names).toContain(EXPECTED_NAME);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("line");
    expect(pickerMeta.familyId).toBe("line-japanese-large-lm");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures GPT-2 BOS=1 tokenizer option, continuation base-model prompt, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({ bos: 1 });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    // Base continuation model: no chat template wrapper.
    expect(entry.template).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toBe("文章の書き出しを入力（例: 富士山は、）");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies desktop-only 8 GB tier classification, int6 downshift at <=4 GB, and WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } }, true)).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 7.24 GB safetensors download exceeds the 500 MB confirmation threshold.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at <=4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 4,000 MB + 300 MB = 4,300 MB fits in 8 GB (capped full 8 GiB budget) & unknown, but not 4 GB (2 GiB half-budget).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(8 * 1024 * 1024 * 1024);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("4,300 MB");
    expect(fits(entry, 2, true)).toBe(false);

    // 4.0 GB int8 stays within 4 GiB (2**32), so devicesOf reports only "desktop only" (not "Chrome and Firefox").
    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();

    const desktop2gibBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop2gibBuffer.level).toBe("heavy");
    expect(desktop2gibBuffer.bufferWarning).toContain("maxBufferSize");
    expect(desktop2gibBuffer.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");
    expect(lowRam4gb.alternativeId).toBeDefined();
  });
});
