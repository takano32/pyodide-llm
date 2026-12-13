// T2424: Audit & regression tests for catalog model `hf-lfm2-350m-enjp-mt-to-english`
// (Liquid AI LFM2 350M ENJP-MT (Japanese -> English)) — split catalog consistency,
// pinned Hugging Face GGUF & vocabulary fetch URLs, LFM Open License v1.0 attribution,
// byte estimates, tokenizer/translation template/generation config, and device-fit checks.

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
const MODEL_ID = "hf-lfm2-350m-enjp-mt-to-english";
const SIBLING_ID = "hf-lfm2-350m-enjp-mt-to-japanese";
const EXPECTED_WEIGHTS_REPO = "LiquidAI/LFM2-350M-ENJP-MT-GGUF";
const EXPECTED_WEIGHTS_REV = "889c88c3d3681b4f342ae210a1d2a1369aba0e10";
const EXPECTED_VOCAB_REPO = "LiquidAI/LFM2-350M-ENJP-MT";
const EXPECTED_VOCAB_REV = "80367784d525777ad7565b24534ba5810eeac59f";
const EXPECTED_DOWNLOAD_BYTES = 379_215_648;
const EXPECTED_CONVERTED_BYTES = 399_000_000;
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

describe("T2424: catalog model hf-lfm2-350m-enjp-mt-to-english audit", () => {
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
    expect(entry.name).toBe("Liquid AI LFM2 350M ENJP-MT (Japanese \u2192 English)");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_VOCAB_REPO);
    expect(entry.shares).toEqual([SIBLING_ID, MODEL_ID]);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("lfm2");
    expect(entry.architecture).toBe("lfm2");
    expect(entry.params_b).toBe(0.35);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_VOCAB_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB`);
    expect(entry.note).toContain(`${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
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
    expect(entry.hf.weights).toBe("LFM2-350M-ENJP-MT-Q8_0.gguf");
    expect(entry.hf.vocabulary).toEqual({
      repo: EXPECTED_VOCAB_REPO,
      revision: EXPECTED_VOCAB_REV,
      tokenizer: "tokenizer.json",
    });
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);

    // Both repos adhere to owner/repo and revisions are full 40-char lowercase Git SHAs.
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
        `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/LFM2-350M-ENJP-MT-Q8_0.gguf`,
      );
    }

    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);
    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );

    // Shared weight pair with sibling English -> Japanese entry.
    const sibling = entryOf(SIBLING_ID);
    expect(sibling).toBeDefined();
    expect(sibling?.hf).toEqual(entry.hf);
  });

  it("maintains consistent LFM Open License v1.0 attribution across weights repo, base repo, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const grouped = allSources.find((item) => item.repo === repo);
      expect(grouped).toBeDefined();
      expect(grouped?.license).toBe(EXPECTED_LICENSE);
      const expectedListedName =
        repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(grouped?.names).toContain(expectedListedName);
    }

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("liquid-ai");
    expect(pickerMeta.familyId).toBe("lfm2");
  });

  it("configures LFM2 special tokens, ChatML Japanese->English translation template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry || !entry.hf?.vocabulary) return;

    expect(entry.hf.vocabulary.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      specials: ["<|im_start|>", "<|im_end|>", "Mathias", "python"],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 1,
      min_p: 0.1,
      repetition_penalty: 1.05,
    });

    expect(entry.template).toBe(
      "<|im_start|>system\nTranslate to English.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
    );
    expect(entry.prompt).toBe("富士山は日本でいちばん高い山で、夏には多くの人が登ります。");
    expect(entry.placeholder).toContain("英語に訳したい日本語");

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain("<|im_start|>system\nTranslate to English.<|im_end|>");
    expect(rendered).toContain(`<|im_start|>user\n${entry.prompt}<|im_end|>`);
    expect(rendered.endsWith("<|im_start|>assistant\n")).toBe(true);
  });

  it("verifies byte estimates, download confirmation threshold, and device-fit classification", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    // 379 MB GGUF download stays below UNASKED_BYTES (500 MB), so no extra confirmation prompt is needed.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);
    expect(asksBefore(indexItem)).toBe(false);
    expect(weightsFor(entry, null, 4)).toBeUndefined();

    // 399 MB + 300 MB PAGE_MEMORY = 699 MB: exceeds 1 GB half-budget (512 MiB), fits 2 GB+ (1024 MiB+).
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);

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
