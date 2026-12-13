// T2423: Audit & regression tests for catalog model `hf-lfm2-350m-enjp-mt-to-japanese`
// (Liquid AI LFM2 350M ENJP-MT (English → Japanese)) — split catalog consistency,
// Hugging Face GGUF & vocabulary fetch URLs, shared weights with ja→en sibling,
// LFM Open License v1.0 attribution, byte estimates, LFM2 tokenizer & translation
// ChatML template config, and mobile device-fit judgment.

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
import { lfm2Old } from "../../src/models/formats.ts";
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
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const ROOT = process.cwd();
const MODELS_JSON_PATH = path.resolve(ROOT, "catalog/models.json");
const MODEL_ID = "hf-lfm2-350m-enjp-mt-to-japanese";
const SIBLING_ID = "hf-lfm2-350m-enjp-mt-to-english";
const EXPECTED_DOWNLOAD = 379_215_648;
const EXPECTED_CONVERTED = 399_000_000;
const EXPECTED_ORIGINAL_REPO = "LiquidAI/LFM2-350M-ENJP-MT";
const EXPECTED_GGUF_REPO = "LiquidAI/LFM2-350M-ENJP-MT-GGUF";
const EXPECTED_GGUF_REV = "889c88c3d3681b4f342ae210a1d2a1369aba0e10";
const EXPECTED_VOCAB_REV = "80367784d525777ad7565b24534ba5810eeac59f";
const EXPECTED_WEIGHTS = "LFM2-350M-ENJP-MT-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "LFM Open License v1.0";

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

describe("T2423: catalog model hf-lfm2-350m-enjp-mt-to-japanese (Liquid AI LFM2 350M ENJP-MT (English -> Japanese)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const sibling = loadModelEntry(SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Liquid AI LFM2 350M ENJP-MT (English \u2192 Japanese)");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("lfm2");
    expect(entry.architecture).toBe("lfm2");
    expect(entry.params_b).toBe(0.35);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("translates English \u2192 \u65e5\u672c\u8a9e");
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED / 1e6)} MB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("pins valid Hugging Face GGUF weight and vocabulary fetch URLs shared with ja->en sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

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

    // Bidirectional sibling shares the exact same HF weights and vocabulary artifact.
    expect(sibling.hf).toEqual(entry.hf);
    expect(sibling.shares).toEqual(entry.shares);
    expect(sibling.download).toBe(entry.download);
    expect(sibling.converted).toBe(entry.converted);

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

  it("maintains consistent LFM Open License v1.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);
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
    expect(originalGroup?.names).toContain(entry.name);

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain(`${entry.name} (GGUF)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("liquid-ai");
    expect(pickerMeta.familyId).toBe("lfm2");
  });

  it("configures LFM2 special tokens, en->ja ChatML translation prompt template, and MT sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(lfm2Old);
    expect(entry.template).toBe(
      "<|im_start|>system\nTranslate to Japanese.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 1,
      min_p: 0.1,
      repetition_penalty: 1.05,
    });
    expect(entry.prompt).toBe(
      "Mount Fuji is the highest mountain in Japan, and many people climb it in summer.",
    );
    expect(entry.placeholder).toBe("Type English text to translate into Japanese");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "<|im_start|>system\nTranslate to Japanese.<|im_end|>\n<|im_start|>user\nMount Fuji is the highest mountain in Japan, and many people climb it in summer.<|im_end|>\n<|im_start|>assistant\n",
    );
  });

  it("verifies converted byte estimates, int6 fallback on 1 GB RAM, and mobile WebGPU compatibility", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    // 379 MB download stays under the 500 MB confirmation threshold.
    expect(asksBefore(entry)).toBe(false);

    // Automatic dtype selection: default (undefined) at 2/4/8 GB, auto-downshifts to int6 at 1 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 1)).toBe("int8");

    // 399 MB + 300 MB = 699 MB fits in 2 GB (1 GiB half budget), 4 GB, 8 GB, unknown, but not 1 GB (512 MiB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 1, true)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain(entry.name);
    expect(memoryWarning(entry, 1)).toContain("699 MB");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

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
