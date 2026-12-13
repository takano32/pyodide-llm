// T2520: Audit & regression tests for catalog model `hf-plamo-3-translate-8b`
// (PFN PLaMo 3 Translate 8B) — split catalog consistency, pinned Hugging Face
// Q4_K_M GGUF & JSONL vocabulary fetch URLs, PLaMo Community License + notice/text
// attribution, loaded byte estimates, PFML3 translation config, and desktop-only /
// Chrome+Firefox / WebGPU buffer compatibility.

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
import { plamo } from "../../src/models/formats.ts";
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
const MODEL_ID = "hf-plamo-3-translate-8b";
const EXPECTED_NAME = "PFN PLaMo 3 Translate 8B";
const EXPECTED_DOWNLOAD = 5_280_442_080;
const EXPECTED_LOADED = 6_634_161_196;
const EXPECTED_ORIGINAL_REPO = "pfnet/plamo-3-translate-8b";
const EXPECTED_GGUF_REPO = "pfnet/plamo-3-translate-8b-GGUF";
const EXPECTED_GGUF_REV = "2234f168757f570714b333049c9d018161ec5277";
const EXPECTED_VOCAB_REV = "681bd55cf01f5412aab8881e6a4a276c948fabc1";
const EXPECTED_WEIGHTS = "plamo-3-translate-8b-Q4_K_M.gguf";
const EXPECTED_TOKENIZER = "tokenizer.jsonl";
const EXPECTED_LICENSE = "PLaMo Community License";
const EXPECTED_NOTICE = "Built with PLaMo";
const EXPECTED_ORIGINAL_LICENSE_URL = `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/blob/${EXPECTED_VOCAB_REV}/LICENSE/en`;
const EXPECTED_GGUF_LICENSE_URL = `https://huggingface.co/${EXPECTED_GGUF_REPO}/blob/${EXPECTED_GGUF_REV}/LICENSE/en`;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
  notices: Record<string, unknown>;
  licenseTexts: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (
    !isRecord(parsed) ||
    !Array.isArray(parsed.models) ||
    !isRecord(parsed.licenses) ||
    !isRecord(parsed.notices) ||
    !isRecord(parsed.licenseTexts)
  ) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return {
    model: found,
    licenses: parsed.licenses,
    notices: parsed.notices,
    licenseTexts: parsed.licenseTexts,
  };
}

describe("T2520: catalog model hf-plamo-3-translate-8b (PFN PLaMo 3 Translate 8B) audit", () => {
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
    expect(indexItem.tags).toEqual(["japanese", "translation", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.rebuilt).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("plamo-3-translate");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_LOADED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("4-bit");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain(EXPECTED_NOTICE);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("pins valid Hugging Face Q4_K_M GGUF weight and JSONL vocabulary fetch URLs", () => {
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

    expect(entry.hf.repo).toBe(EXPECTED_GGUF_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_GGUF_REV);
    expect(entry.hf.weights).toBe(EXPECTED_WEIGHTS);
    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    const vocab = entry.hf.vocabulary;
    expect(vocab).toBeDefined();
    if (!vocab) return;
    expect(vocab.repo).toBe(EXPECTED_ORIGINAL_REPO);
    expect(vocab.revision).toBe(EXPECTED_VOCAB_REV);
    expect(vocab.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(vocab.repo).toMatch(ownerRepo);
    expect(vocab.revision).toMatch(commitSha);
    expect(vocab.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains PLaMo Community License, notice, and pinned license URLs across licenses.ts and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    expect(LICENSES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(LICENSES[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);

    expect(NOTICES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(NOTICES[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);

    expect(LICENSE_TEXTS[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_ORIGINAL_REPO]).toBe(
      EXPECTED_ORIGINAL_LICENSE_URL,
    );
    expect(raw.licenseTexts[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);

    expect(LICENSE_TEXTS[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);
    expect(raw.licenseTexts[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);

    for (const urlStr of [EXPECTED_ORIGINAL_LICENSE_URL, EXPECTED_GGUF_LICENSE_URL]) {
      const parsed = new URL(urlStr);
      expect(parsed.protocol).toBe("https:");
      expect(parsed.hostname).toBe("huggingface.co");
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(originalGroup?.names).toContain(EXPECTED_NAME);

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(ggufGroup?.names).toContain(`${EXPECTED_NAME} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3-translate");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures PFML3 translation mode, PLaMo BOS/stop tokens, native block conversion, and greedy decoding", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({
      dtype: "int8",
      blocks: true,
    });
    expect(entry.options).toEqual(plamo);
    expect(entry.pfml).toBe(true);
    expect(entry.template).toBeUndefined();
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0,
    });
    expect(entry.prompt).toBe("The weather is nice today. Let's go for a walk.");
    expect(entry.placeholder).toContain("Type text to translate");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies loaded byte estimates, desktop-only Chrome+Firefox tier, and WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // `loaded` reports exact block-kept footprint regardless of OPFS availability.
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(EXPECTED_LOADED).toBeGreaterThan(2 ** 32);

    // 5.28 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Explicit `conversion.dtype: "int8"` takes precedence over `?bits=6` and low deviceMemory.
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, "6", 4)).toBe("int8");

    // 6,634 MB + 300 MB = 6,934 MB exceeds 4 GiB; fits at DEVICE_MEMORY_CAP (8 GB) or unknown, not <= 4 GB.
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(entry.name);
      expect(memoryWarning(entry, memGb)).toContain("6,934 MB");
    }

    // 6.6 GB loaded > 4 GiB Safari buffer ceiling → desktop only + Chrome and Firefox.
    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop16gb = assessCompatibility(entry, {
      deviceMemory: 16,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop16gb.level).toBe("comfortable");
    expect(desktop16gb.bufferWarning).toBeUndefined();

    const desktop8gb4gibBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gibBuf.level).toBe("heavy");
    expect(desktop8gb4gibBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gibBuf.alternativeId).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.alternativeId).toBeDefined();
    expect(mobile4gb.alternativeName).toBeDefined();
  });
});
