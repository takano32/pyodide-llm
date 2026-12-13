// T2481: Audit & regression tests for catalog model `hf-gemma-2-2b-jpn`
// (Google Gemma 2 2B JPN) — split catalog consistency, pinned Hugging Face GGUF &
// vocabulary fetch URLs, Gemma Terms of Use attribution & notice, byte estimates,
// tokenizer/template/generation config, and desktop-only / WebGPU buffer compatibility.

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
const MODEL_ID = "hf-gemma-2-2b-jpn";
const EXPECTED_NAME = "Google Gemma 2 2B JPN";
const EXPECTED_DOWNLOAD_BYTES = 2_784_495_776;
const EXPECTED_CONVERTED_BYTES = 2_900_000_000;
const EXPECTED_GGUF_REPO = "bartowski/gemma-2-2b-jpn-it-GGUF";
const EXPECTED_GGUF_REVISION = "bd1518c8610c36695a89c3d7df74ae8bf61e72c2";
const EXPECTED_WEIGHTS = "gemma-2-2b-jpn-it-Q8_0.gguf";
const EXPECTED_VOCAB_REPO = "hpprc/gemma-2-2b-jpn-it";
const EXPECTED_VOCAB_REVISION = "4cf0b12a1e7a141ede84d0eebd6102aaebbae65e";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_ORIGINAL_REPO = "google/gemma-2-2b-jpn-it";
const EXPECTED_LICENSE = "Gemma Terms of Use";
const EXPECTED_GEMMA_NOTICE =
  "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function loadRawCatalogModel(id: string): {
  model: Record<string, unknown>;
  licenses: Record<string, unknown>;
  notices: Record<string, unknown>;
} {
  const parsed: unknown = JSON.parse(fs.readFileSync(MODELS_JSON_PATH, "utf8"));
  if (
    !isRecord(parsed) ||
    !Array.isArray(parsed.models) ||
    !isRecord(parsed.licenses) ||
    !isRecord(parsed.notices)
  ) {
    throw new Error("catalog/models.json missing expected top-level fields");
  }
  const found = parsed.models.find((item) => isRecord(item) && item.id === id);
  if (!isRecord(found)) {
    throw new Error(`Model ${id} not found in catalog/models.json`);
  }
  return { model: found, licenses: parsed.licenses, notices: parsed.notices };
}

describe("T2481: catalog model hf-gemma-2-2b-jpn (Google Gemma 2 2B JPN) audit", () => {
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
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);

    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("gemma-2");
    expect(entry.architecture).toBe("gemma2");
    expect(entry.params_b).toBe(2.0);
    expect(entry.context_length).toBe(8192);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("2.8 GB (GGUF)");
    expect(entry.note).toContain("int8 2.9 GB");
    expect(entry.note).toContain("desktop only");
  });

  it("resolves valid Hugging Face GGUF & vocabulary repositories, pinned revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_VOCAB_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);
    expect(entry.original).toMatch(repoPattern);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Gemma Terms of Use attribution and required notice across all three repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_VOCAB_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    // Official Google repo carries the mandatory Gemma Terms of Use notice.
    expect(NOTICES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);
    expect(raw.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);

    const allSources = sources();
    const groupedOriginal = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.notice).toBe(EXPECTED_GEMMA_NOTICE);
    expect(groupedOriginal?.names).toContain(EXPECTED_NAME);

    const groupedGguf = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain(`${EXPECTED_NAME} (GGUF)`);

    const groupedVocab = allSources.find((item) => item.repo === EXPECTED_VOCAB_REPO);
    expect(groupedVocab).toBeDefined();
    expect(groupedVocab?.license).toBe(EXPECTED_LICENSE);
    expect(groupedVocab?.names).toContain(`${EXPECTED_NAME} (copy)`);

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("google");
    expect(pickerMeta.familyId).toBe("gemma-2");
    expect(pickerMeta.sizeBand).toBe("large");
    expect(pickerMeta.deviceClass).toBe("desktop-gpu");
  });

  it("configures Gemma 2 instruct sampling defaults and built-in template prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      top_k: 64,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");

    // Gemma 2 uses tokenizer/built-in chat template rather than an inline catalog template string.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
    expect(filled("{prompt}", "価格 $& / $$ テスト")).toBe("価格 $& / $$ テスト");
  });

  it("enforces download confirmation, desktop-only 8 GB tier, int6 downshift, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 2.78 GB download exceeds 500 MB unasked ceiling.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (2.9 GB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // 2.9 GB + 300 MB = 3.2 GB exceeds 4 GB half-budget (2 GiB), so int6 triggers at 1/2/4 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(EXPECTED_NAME);
      expect(memoryWarning(entry, memGb)).toContain("3,200 MB");
    }
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 2.9 GB exceeds both iPhone Safari 683 MiB and 2 GiB WebGPU buffer ceilings, fits 4 GiB.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(false);

    const desktop8gb4gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gBuf.level).toBe("comfortable");
    expect(desktop8gb4gBuf.bufferWarning).toBeUndefined();

    const desktop8gb2gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb2gBuf.level).toBe("heavy");
    expect(desktop8gb2gBuf.label).toBe("GPU buffer limit");
    expect(desktop8gb2gBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb2gBuf.alternativeId).toBeDefined();

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("heavy");
    expect(mobile4gb.bufferWarning).toContain("maxBufferSize");

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
    expect(lowRam2gb.alternativeId).toBeDefined();
  });
});
