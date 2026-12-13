// T2434: Audit & regression tests for catalog model `hf-plamo-3-translate-0.8b`
// (PFN PLaMo 3 Translate 0.8B) — split catalog consistency, pinned Hugging Face
// GGUF & vocabulary fetch URLs, PLaMo Community License + notice + license-text URL
// attribution, byte estimates, PFML translation/tokenizer config, and device-fit checks.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
  CATALOG_RECIPES,
  loadModelEntry,
} from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, MODELS, sourceOf, sources } from "../../src/models/listed.ts";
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
const MODEL_ID = "hf-plamo-3-translate-0.8b";
const EXPECTED_WEIGHTS_REPO = "pfnet/plamo-3-translate-0.8b-GGUF";
const EXPECTED_WEIGHTS_REV = "dbeb0856cb0b004b484f190bb71dd65876297013";
const EXPECTED_VOCAB_REPO = "pfnet/plamo-3-translate-0.8b";
const EXPECTED_VOCAB_REV = "cc8e88169807d5a272e8ff06db12eb0129b67f81";
const EXPECTED_DOWNLOAD_BYTES = 573_123_200;
const EXPECTED_LOADED_BYTES = 710_892_588;
const EXPECTED_LICENSE = "PLaMo Community License";
const EXPECTED_NOTICE = "Built with PLaMo";
const EXPECTED_WEIGHTS_LICENSE_URL = `https://huggingface.co/${EXPECTED_WEIGHTS_REPO}/blob/${EXPECTED_WEIGHTS_REV}/LICENSE/en`;
const EXPECTED_VOCAB_LICENSE_URL = `https://huggingface.co/${EXPECTED_VOCAB_REPO}/blob/${EXPECTED_VOCAB_REV}/LICENSE/en`;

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

describe("T2434: catalog model hf-plamo-3-translate-0.8b (PFN PLaMo 3 Translate 0.8B) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 Translate 0.8B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_VOCAB_REPO);
    expect(entry.rebuilt).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "translation", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("plamo-3-translate");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_VOCAB_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_LOADED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain(EXPECTED_NOTICE);
  });

  it("uses pinned Hugging Face GGUF & vocabulary repos/revisions and builds valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.translation).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf || !entry.hf.vocabulary) return;

    expect(entry.hf.repo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_WEIGHTS_REV);
    expect(entry.hf.weights).toBe("plamo-3-translate-0.8b-Q4_K_M.gguf");
    expect(entry.hf.vocabulary).toEqual({
      repo: EXPECTED_VOCAB_REPO,
      revision: EXPECTED_VOCAB_REV,
      tokenizer: "tokenizer.jsonl",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toMatch(repoPattern);
    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary.repo).toMatch(repoPattern);
    expect(entry.hf.vocabulary.revision).toMatch(shaPattern);

    expect(typeof entry.hf.weights).toBe("string");
    if (typeof entry.hf.weights === "string") {
      expect(entry.hf.weights).toMatch(safeFilename);
      const weightsUrl = new URL(
        `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
      );
      expect(weightsUrl.protocol).toBe("https:");
      expect(weightsUrl.hostname).toBe("huggingface.co");
      expect(weightsUrl.pathname).toBe(
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/plamo-3-translate-0.8b-Q4_K_M.gguf`,
      );
    }

    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);
    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.jsonl`,
    );
  });

  it("maintains PLaMo Community License, notice, and pinned license-text URL attribution across sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    const expectedLicenseUrls: Record<string, string> = {
      [EXPECTED_WEIGHTS_REPO]: EXPECTED_WEIGHTS_LICENSE_URL,
      [EXPECTED_VOCAB_REPO]: EXPECTED_VOCAB_LICENSE_URL,
    };

    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_VOCAB_REPO]) {
      const expectedUrl = expectedLicenseUrls[repo];
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);

      expect(NOTICES[repo]).toBe(EXPECTED_NOTICE);
      expect(CATALOG_NOTICES[repo]).toBe(EXPECTED_NOTICE);
      expect(raw.notices[repo]).toBe(EXPECTED_NOTICE);

      expect(LICENSE_TEXTS[repo]).toBe(expectedUrl);
      expect(CATALOG_LICENSE_TEXTS[repo]).toBe(expectedUrl);
      expect(raw.licenseTexts[repo]).toBe(expectedUrl);
      const parsedLicenseUrl = new URL(expectedUrl);
      expect(parsedLicenseUrl.protocol).toBe("https:");
      expect(parsedLicenseUrl.hostname).toBe("huggingface.co");

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(EXPECTED_LICENSE);
      expect(grouped?.notice).toBe(EXPECTED_NOTICE);
      const expectedListedName =
        repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(grouped?.names).toContain(expectedListedName);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3-translate");
    expect(pickerMeta.recommended).toBe("translation");
  });

  it("configures PLaMo 3 PFML translation format, JSONL tokenizer, BOS/stop tokens, and greedy decoding", () => {
    expect(entry).toBeDefined();
    if (!entry || !entry.hf?.vocabulary) return;

    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.jsonl");
    expect(entry.conversion).toEqual({ dtype: "int8", blocks: true });
    expect(entry.options).toEqual({
      bos: 1,
      stop_tokens: [1, 16],
    });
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

  it("verifies byte estimates, download confirmation threshold, and device-fit classification", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.loaded).toBe(EXPECTED_LOADED_BYTES);
    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED_BYTES);

    // 573 MB GGUF download exceeds UNASKED_BYTES (500 MB), so user confirmation is requested.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);
    expect(asksBefore(indexItem)).toBe(true);
    expect(weightsFor(entry, null, 4)).toBe("int8");

    // 711 MB + 300 MB PAGE_MEMORY = 1011 MB: exceeds 1 GB half-budget (512 MiB), fits 2 GB+ (1024 MiB+).
    expect(EXPECTED_LOADED_BYTES + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_LOADED_BYTES + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);

    expect(fits(entry, 1, false)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain(entry.name);
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const iphoneSe = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
  });
});
