// T2460: Audit & regression tests for catalog model `hf-tinyswallow-1.5b`
// (Sakana AI TinySwallow 1.5B) — split catalog consistency, Hugging Face GGUF/vocabulary URLs,
// Apache 2.0 license attribution, int8/int6 byte estimates, Qwen2 base-model passthrough template
// & tokenizer config, and 1 GB / 2 GB / 4 GB / 8 GB + WebGPU maxBufferSize compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 1_646_572_992;
const EXPECTED_CONVERTED_BYTES = 1_700_000_000;
const ORIGINAL_REPO = "SakanaAI/TinySwallow-1.5B";
const GGUF_REPO = "mmnga/TinySwallow-1.5B-gguf";
const GGUF_REVISION = "717ac6b609f797f36cac88055beff8d8520f8d70";
const GGUF_WEIGHTS = "TinySwallow-1.5B-Q8_0.gguf";
const VOCAB_REVISION = "535d1322615c9f8171c3d60b10ef6955cc896fe9";
const VOCAB_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Apache License 2.0";
const ONE_GIB_BUFFER_BYTES = 1024 * 1024 * 1024;
const TWO_GIB_BUFFER_BYTES = 2 * 1024 * 1024 * 1024;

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

describe("T2460: catalog model hf-tinyswallow-1.5b (Sakana AI TinySwallow 1.5B) audit", () => {
  const entry = loadModelEntry("hf-tinyswallow-1.5b");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-tinyswallow-1.5b");
  const raw = loadRawCatalogModel("hf-tinyswallow-1.5b");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-tinyswallow-1.5b")).toEqual(entry);
    expect(entry.id).toBe("hf-tinyswallow-1.5b");
    expect(entry.name).toBe("Sakana AI TinySwallow 1.5B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("tinyswallow");
    expect(entry.architecture).toBe("qwen2");
    expect(entry.params_b).toBe(1.5);
    expect(entry.context_length).toBe(32768);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(entry.original).toBe(ORIGINAL_REPO);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.group).toBe("hf");
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.6 GB (GGUF)");
    expect(entry.note).toContain("int8 1.7 GB");
  });

  it("resolves pinned Hugging Face GGUF weights, vocabulary repo, and safe HTTPS URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted GGUF model has no local site checkpoint/tokenizer or direct url field.
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toBeDefined();
    if (!entry.hf) return;

    expect(entry.hf.repo).toBe(GGUF_REPO);
    expect(entry.hf.revision).toBe(GGUF_REVISION);
    expect(entry.hf.weights).toBe(GGUF_WEIGHTS);
    expect(entry.hf.vocabulary).toEqual({
      repo: ORIGINAL_REPO,
      revision: VOCAB_REVISION,
      tokenizer: VOCAB_TOKENIZER,
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    // Owner/repo format, 40-char pinned git SHAs, and safe filenames (no path traversal).
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    for (const repo of [ORIGINAL_REPO, entry.hf.repo]) {
      expect(repo).toMatch(repoPattern);
      const repoUrl = new URL(`https://huggingface.co/${repo}`);
      expect(repoUrl.protocol).toBe("https:");
      expect(repoUrl.hostname).toBe("huggingface.co");
    }

    expect(entry.hf.revision).toMatch(shaPattern);
    expect(entry.hf.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights?.endsWith(".gguf")).toBe(true);
    expect(entry.hf.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(`/${GGUF_REPO}/resolve/${GGUF_REVISION}/${GGUF_WEIGHTS}`);

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary?.repo}/resolve/${entry.hf.vocabulary?.revision}/${entry.hf.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${ORIGINAL_REPO}/resolve/${VOCAB_REVISION}/${VOCAB_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const recipeLicenses: Readonly<Record<string, string | undefined>> = CATALOG_RECIPES.licenses;
    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(recipeLicenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);

    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Sakana AI TinySwallow 1.5B");

    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Sakana AI TinySwallow 1.5B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("sakana-ai");
    expect(pickerMeta.familyId).toBe("tinyswallow");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures Qwen2 BOS/stop tokens, sampling defaults, and explicit passthrough base-model template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りは");
    expect(entry.placeholder).toContain("富士山");

    // Base continuation model explicitly overrides GGUF chat template with passthrough `{prompt}`.
    expect(entry.template).toBe("{prompt}");
    expect(filled(entry.template ?? "", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("triggers exceeds on 2GB devices, fits 4GB+ RAM, and enforces 2GiB WebGPU buffer sizing", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Default int8 converted size (1.7 GB) and int6 quantized estimate (~1.32 GB).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // Download size (~1.65 GB) exceeds UNASKED_BYTES (500 MB), so asksBefore() prompts before fetch.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // 1.7 GB + 300 MB = 2.0 GB exceeds 2 GB device's 1 GiB half-budget (and 85% = 1.825 GB), fits 4 GB (2 GiB half-budget).
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBe(2_000_000_000);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(2048 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 1 GB & 2 GB warn; 4 GB, 8 GB, and unknown memory devices fit cleanly.
    expect(fits(entry, 1)).toBe(false);
    expect(fits(entry, 2)).toBe(false);
    expect(memoryWarning(entry, 2)).toContain("Sakana AI TinySwallow 1.5B");
    expect(memoryWarning(entry, 2)).toContain("2 GB");
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    // 1.7 GB exceeds both 683 MiB mobile and 1 GiB WebGPU buffer ceilings, but fits a 2 GiB buffer limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, ONE_GIB_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, TWO_GIB_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment across 2 GB (exceeds 85%), 4 GB (683 MiB ceiling), and 8 GB (2 GiB buffer).
    const lowRam2Gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2Gb.level).toBe("exceeds");
    expect(lowRam2Gb.requiredMemoryGb).toBe(4);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");
    expect(mobile4Gb.label).toBe("GPU buffer limit");
    expect(mobile4Gb.bufferWarning).toContain("683 MiB");
    expect(mobile4Gb.alternativeId).toBeDefined();

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: TWO_GIB_BUFFER_BYTES,
    });
    expect(desktop8Gb.level).toBe("comfortable");
    expect(desktop8Gb.bufferWarning).toBeUndefined();
  });
});
