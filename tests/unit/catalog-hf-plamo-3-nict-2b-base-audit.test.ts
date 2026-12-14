// T2480: Audit & regression tests for catalog model `hf-plamo-3-nict-2b-base`
// (PFN PLaMo 3 NICT 2B base) — split catalog consistency, Hugging Face GGUF
// Q8_0 & JSONL vocabulary (with overrides) fetch URLs, PLaMo Community License
// + notice/text attribution, byte estimates, base continuation config, and
// desktop-only device fit.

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
const MODEL_ID = "hf-plamo-3-nict-2b-base";
const EXPECTED_DOWNLOAD = 2_769_399_808;
const EXPECTED_CONVERTED = 2_900_000_000;
const EXPECTED_ORIGINAL_REPO = "pfnet/plamo-3-translate-2b";
const EXPECTED_GGUF_REPO = "mmnga-o/plamo-3-nict-2b-base-gguf";
const EXPECTED_GGUF_REV = "0b028e355d6847732cef68a7d49757b9cde3a784";
const EXPECTED_VOCAB_REV = "355637cc04db67195ba87a97da85eaf1d52a22e8";
const EXPECTED_WEIGHTS = "plamo-3-nict-2b-base-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.jsonl";
const EXPECTED_LICENSE = "PLaMo Community License";
const EXPECTED_NOTICE = "Built with PLaMo";
const EXPECTED_ORIGINAL_LICENSE_URL = `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/blob/${EXPECTED_VOCAB_REV}/LICENSE/en`;
const EXPECTED_GGUF_LICENSE_URL = "https://plamo.preferredai.jp/info/plamo-community-license-en";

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

describe("T2480: catalog model hf-plamo-3-nict-2b-base (PFN PLaMo 3 NICT 2B base) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 NICT 2B base");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.loaded).toBeUndefined();
    expect(entry.rebuilt).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("plamo-3");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(2.0);
    expect(entry.context_length).toBe(4096);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.rebuilt).toBe(true);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain(EXPECTED_NOTICE);
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face Q8_0 GGUF weight and JSONL vocabulary fetch URLs with config overrides", () => {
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
    expect(vocab.overrides).toEqual({
      max_position_embeddings: 4096,
      rope_scaling_factor: 1,
      eos_token_id: 2,
      tie_word_embeddings: true,
    });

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

  it("maintains PLaMo Community License, notice, and license URLs across licenses.ts and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    expect(LICENSES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);

    expect(LICENSES[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(CATALOG_RECIPES.licenses[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(raw.licenses[EXPECTED_GGUF_REPO]).toBe(EXPECTED_LICENSE);
    expect(NOTICES[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[EXPECTED_GGUF_REPO]).toBe(EXPECTED_NOTICE);

    expect(LICENSE_TEXTS[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_ORIGINAL_REPO]).toBe(
      EXPECTED_ORIGINAL_LICENSE_URL,
    );
    expect(raw.licenseTexts[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_ORIGINAL_LICENSE_URL);

    expect(LICENSE_TEXTS[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);
    expect(CATALOG_RECIPES.licenseTexts[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);
    expect(raw.licenseTexts[EXPECTED_GGUF_REPO]).toBe(EXPECTED_GGUF_LICENSE_URL);

    expect(new URL(EXPECTED_ORIGINAL_LICENSE_URL).hostname).toBe("huggingface.co");
    expect(new URL(EXPECTED_GGUF_LICENSE_URL).hostname).toBe("plamo.preferredai.jp");

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(originalGroup?.names).toContain("PFN PLaMo 3 NICT 2B base");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(ggufGroup?.names).toContain("PFN PLaMo 3 NICT 2B base (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures base text-continuation mode with PLaMo BOS/EOS tokens and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.pfml).toBeUndefined();
    expect(entry.template).toBeUndefined();
    expect(entry.options).toEqual({
      bos: 1,
      stop_tokens: [2],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("今日の天気は");
    expect(entry.placeholder).toContain("文章の書き出しを入力");
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
  });

  it("verifies converted byte estimates, desktop-only classification, and 8 GB memory tier", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 2.8 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Unconstrained conversion falls back to int6 on low-memory devices and stays default on 8 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");

    // 2.9 GB + 300 MB = 3.2 GB exceeds 2 GiB (4 GB half-budget) and fits 4 GiB (8 GB half-budget).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("3,200 MB");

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

    const desktop2gbBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop2gbBuf.level).toBe("heavy");
    expect(desktop2gbBuf.reason).toContain("maxBufferSize");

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
