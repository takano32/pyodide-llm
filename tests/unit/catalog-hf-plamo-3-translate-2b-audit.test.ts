// T2478: Audit & regression tests for catalog model `hf-plamo-3-translate-2b`
// (PFN PLaMo 3 Translate 2B) — split catalog consistency, Hugging Face
// GGUF Q4_K_M & JSONL vocabulary fetch URLs, PLaMo Community License + notice/text
// attribution, loaded byte estimates, PFML3 translation config, and desktop-only device fit.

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
const MODEL_ID = "hf-plamo-3-translate-2b";
const EXPECTED_DOWNLOAD = 1_807_199_392;
const EXPECTED_LOADED = 2_270_399_532;
const EXPECTED_ORIGINAL_REPO = "pfnet/plamo-3-translate-2b";
const EXPECTED_GGUF_REPO = "pfnet/plamo-3-translate-2b-GGUF";
const EXPECTED_GGUF_REV = "232fbd7916519edecddfdae0beae7e76fe70453f";
const EXPECTED_VOCAB_REV = "355637cc04db67195ba87a97da85eaf1d52a22e8";
const EXPECTED_WEIGHTS = "plamo-3-translate-2b-Q4_K_M.gguf";
const EXPECTED_TOKENIZER = "tokenizer.jsonl";
const EXPECTED_LICENSE = "PLaMo Community License";
const EXPECTED_NOTICE = "Built with PLaMo";
const EXPECTED_ORIGINAL_LICENSE_URL = `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/blob/${EXPECTED_VOCAB_REV}/LICENSE/en`;
const EXPECTED_GGUF_LICENSE_URL = `https://huggingface.co/${EXPECTED_GGUF_REPO}/blob/${EXPECTED_GGUF_REV}/LICENSE/en`;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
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

describe("T2478: catalog model hf-plamo-3-translate-2b (PFN PLaMo 3 Translate 2B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 Translate 2B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "translation", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.loaded).toBe(EXPECTED_LOADED);
    expect(entry.rebuilt).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("plamo-3-translate");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(2.0);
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
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${vocab.repo}/resolve/${vocab.revision}/${vocab.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains PLaMo Community License, notice, and pinned license URLs across licenses.ts and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBe(EXPECTED_NOTICE);
      expect(CATALOG_RECIPES.notices[repo]).toBe(EXPECTED_NOTICE);
      expect(raw.notices[repo]).toBe(EXPECTED_NOTICE);
    }

    expect(LICENSE_TEXTS[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);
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
    expect(originalGroup?.names).toContain("PFN PLaMo 3 Translate 2B");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(ggufGroup?.names).toContain("PFN PLaMo 3 Translate 2B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3-translate");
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

  it("verifies loaded byte estimates, desktop-only classification, and 8 GB memory tier", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // `loaded` reports exact block-kept footprint regardless of OPFS availability.
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);

    // 1.8 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Explicit `conversion.dtype: "int8"` takes precedence over `?bits=6` and low deviceMemory.
    expect(weightsFor(entry, null, 8)).toBe("int8");
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, "6", 4)).toBe("int8");

    // 2,270 MB + 300 MB = 2,570 MB exceeds 2 GiB (4 GB device half budget), so desktop only (8 GB tier).
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeLessThan(8 * 1024 * 1024 * 1024);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("2,570 MB");

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 2.27 GB loaded footprint exceeds both 683 MiB mobile and 2 GiB GPU buffers, fitting in 4 GiB.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const desktop2gbBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop2gbBuf.level).toBe("heavy");
    expect(desktop2gbBuf.label).toBe("GPU buffer limit");

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("heavy");
    expect(iphoneSe.reason).toContain("maxBufferSize");
    expect(iphoneSe.alternativeId).toBeDefined();
    expect(iphoneSe.alternativeName).toBeDefined();

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
  });
});
