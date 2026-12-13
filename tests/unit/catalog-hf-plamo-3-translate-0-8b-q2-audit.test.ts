// T2431: Audit & regression tests for catalog model `hf-plamo-3-translate-0.8b-q2`
// (PFN PLaMo 3 Translate 0.8B (2-bit)) — split catalog consistency, pinned GGUF &
// vocabulary URLs, PLaMo Community License + "Built with PLaMo" notice/licenseText,
// Q2_K block-kept byte estimates, tokenizer.jsonl + pfml translation config, and
// low-RAM/mobile WebGPU device compatibility.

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
const MODEL_ID = "hf-plamo-3-translate-0.8b-q2";
const EXPECTED_DOWNLOAD = 410_135_168;
const EXPECTED_LOADED = 597_867_564;
const EXPECTED_ORIGINAL_REPO = "pfnet/plamo-3-translate-0.8b";
const EXPECTED_GGUF_REPO = "pfnet/plamo-3-translate-0.8b-GGUF";
const EXPECTED_GGUF_REV = "dbeb0856cb0b004b484f190bb71dd65876297013";
const EXPECTED_VOCAB_REV = "cc8e88169807d5a272e8ff06db12eb0129b67f81";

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

describe("T2431: catalog model hf-plamo-3-translate-0.8b-q2 audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 Translate 0.8B (2-bit)");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "translation", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("plamo-3-translate");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.loaded).toBe(EXPECTED_LOADED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("410 MB (GGUF)");
    expect(entry.note).toContain("598 MB");
    expect(entry.note).toContain("2-bit");
    expect(entry.note).toContain("Built with PLaMo");
  });

  it("defines pinned Hugging Face GGUF weights and separate PLaMo vocabulary URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf.repo).toBe(EXPECTED_GGUF_REPO);
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
    expect(entry.hf.revision).toBe(EXPECTED_GGUF_REV);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.weights).toBe("plamo-3-translate-0.8b-Q2_K.gguf");
    expect(entry.hf.weights.endsWith(".gguf")).toBe(true);

    expect(entry.hf.vocabulary).toBeDefined();
    if (!entry.hf.vocabulary) return;
    expect(entry.hf.vocabulary.repo).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf.vocabulary.revision).toBe(EXPECTED_VOCAB_REV);
    expect(entry.hf.vocabulary.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.jsonl");

    const ggufUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/plamo-3-translate-0.8b-Q2_K.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.jsonl`,
    );
  });

  it("enforces PLaMo Community License, Built with PLaMo notice, and pinned licenseText URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const repoRevs: readonly [string, string][] = [
      [EXPECTED_ORIGINAL_REPO, EXPECTED_VOCAB_REV],
      [EXPECTED_GGUF_REPO, EXPECTED_GGUF_REV],
    ];

    for (const [repo, rev] of repoRevs) {
      const expectedLicenseUrl = `https://huggingface.co/${repo}/blob/${rev}/LICENSE/en`;
      expect(LICENSES[repo]).toBe("PLaMo Community License");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("PLaMo Community License");
      expect(raw.licenses[repo]).toBe("PLaMo Community License");

      expect(NOTICES[repo]).toBe("Built with PLaMo");
      expect(CATALOG_RECIPES.notices[repo]).toBe("Built with PLaMo");
      expect(raw.notices[repo]).toBe("Built with PLaMo");

      expect(LICENSE_TEXTS[repo]).toBe(expectedLicenseUrl);
      expect(CATALOG_RECIPES.licenseTexts[repo]).toBe(expectedLicenseUrl);
      expect(raw.licenseTexts[repo]).toBe(expectedLicenseUrl);
      expect(new URL(expectedLicenseUrl).protocol).toBe("https:");
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe("PLaMo Community License");
    expect(originalGroup?.notice).toBe("Built with PLaMo");
    expect(originalGroup?.names).toContain("PFN PLaMo 3 Translate 0.8B (2-bit)");
    expect(ggufGroup?.license).toBe("PLaMo Community License");
    expect(ggufGroup?.notice).toBe("Built with PLaMo");
    expect(ggufGroup?.names).toContain("PFN PLaMo 3 Translate 0.8B (2-bit) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe("PLaMo Community License");
    expect(pickerMeta.familyId).toBe("plamo-3-translate");
  });

  it("configures Q2_K block-kept conversion, PFML translation mode, and greedy decoding", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({ dtype: "int8", blocks: true });
    expect(entry.rebuilt).toBe(true);
    expect(entry.pfml).toBe(true);
    expect(entry.options).toEqual({ bos: 1, stop_tokens: [1, 16] });
    expect(entry.generation).toEqual({ steps: 0, temperature: 0 });
    expect(entry.prompt).toBe("The weather is nice today. Let's go for a walk.");
    expect(entry.placeholder).toContain("Type text to translate");

    // PFML translation uses structured formatting rather than a static chat template.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("validates loaded byte estimates, mobile WebGPU buffer fit, and low-RAM boundaries", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_LOADED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_LOADED);
    expect(asksBefore(entry)).toBe(false);

    // Block-kept conversion fixes dtype to "int8" regardless of ?bits= overrides.
    expect(weightsFor(entry, null, 4)).toBe("int8");
    expect(weightsFor(entry, "6", 4)).toBe("int8");

    // 598 MB + 300 MB PAGE_MEMORY ≈ 898 MB (> 512 MiB for 1 GB, < 1 GiB for 2 GB).
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_LOADED + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);

    expect(fits(entry, 1)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("PFN PLaMo 3 Translate 0.8B (2-bit)");
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 598 MB fits within iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    const lowRam1Gb = assessCompatibility(entry, { deviceMemory: 1, hasWebGpu: false });
    expect(lowRam1Gb.level).toBe("heavy");

    const iphone4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphone4Gb.level).toBe("comfortable");
  });
});
