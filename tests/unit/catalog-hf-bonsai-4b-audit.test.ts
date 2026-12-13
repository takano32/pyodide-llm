// T2430: Audit & regression tests for catalog model `hf-bonsai-4b` (Prism ML Bonsai 4B) —
// split catalog consistency, Hugging Face 1-bit GGUF/vocabulary URLs, Apache 2.0 license
// attribution, binary/int8/int6 byte estimates, Qwen3 no-thinking template & tokenizer config,
// and low-RAM mobile device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSE_TEXTS, LICENSES, NOTICES } from "../../src/models/licenses.ts";
import { entryOf, sourceOf, sources } from "../../src/models/listed.ts";
import {
  asksBefore,
  BINARY_OF_EIGHT,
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
const EXPECTED_DOWNLOAD_BYTES = 572_270_624;
const EXPECTED_CONVERTED_BYTES = 566_000_000;
const ORIGINAL_REPO = "prism-ml/Bonsai-4B-unpacked";
const GGUF_REPO = "prism-ml/Bonsai-4B-gguf";
const GGUF_REVISION = "78f2c2bacd0904ffaba24b4873ed975e5818354a";
const GGUF_WEIGHTS = "Bonsai-4B-Q1_0.gguf";
const VOCAB_REVISION = "b2529e9641629dce5e6be5fa44492bc249f1a58a";
const VOCAB_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Apache License 2.0";
const EXPECTED_TEMPLATE =
  "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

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

describe("T2430: catalog model hf-bonsai-4b (Prism ML Bonsai 4B) audit", () => {
  const entry = loadModelEntry("hf-bonsai-4b");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-bonsai-4b");
  const raw = loadRawCatalogModel("hf-bonsai-4b");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-bonsai-4b")).toEqual(entry);
    expect(entry.id).toBe("hf-bonsai-4b");
    expect(entry.name).toBe("Prism ML Bonsai 4B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf", "binary"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.weights).toBe("binary");
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(entry.original).toBe(ORIGINAL_REPO);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.group).toBe("hf");
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.weights).toBe("binary");
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1-bit weights");
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`1-bit ${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
  });

  it("resolves pinned Hugging Face Q1_0 GGUF weights, vocabulary repo, and safe HTTPS URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted 1-bit GGUF model has no local site checkpoint/tokenizer or direct url field.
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
    expect(entry.hf.weights).toMatch(/Q1_0\.gguf$/);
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
    expect(originalGroup?.names).toContain("Prism ML Bonsai 4B");

    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Prism ML Bonsai 4B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("prism-ml");
    expect(pickerMeta.familyId).toBe("bonsai");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures binary quantization, Qwen3 BOS/stop tokens, and no-thinking chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.weights).toBe("binary");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
      rope_scaling: {},
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.5,
      topp: 0.85,
      repetition_penalty: 1,
    });
    expect(entry.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Explicit Qwen3 no-thinking chat template pre-closes empty <think> block.
    expect(entry.template).toBe(EXPECTED_TEMPLATE);
    expect(filled(entry.template ?? "", entry.prompt)).toBe(
      `<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("preserves 1-bit binary sizing, triggers pre-fetch confirmation, and fits 2GB+ mobile devices", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Default binary footprint stays at 566 MB; explicit int8/int6 requests widen via BINARY_OF_EIGHT.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    const asInt8 = EXPECTED_CONVERTED_BYTES / BINARY_OF_EIGHT;
    expect(modelBytes({ ...entry, conversion: { dtype: "int8" } })).toBeCloseTo(asInt8, 0);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      asInt8 * SIX_OF_EIGHT,
      0,
    );

    // Download size (~572 MB) exceeds UNASKED_BYTES (500 MB), so asksBefore() prompts before fetch.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic weightsFor() preserves native "binary" quantization regardless of RAM tier.
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("binary");
    }
    expect(weightsFor(entry, "8", 4)).toBe("int8");
    expect(weightsFor(entry, "6", 4)).toBe("int6");

    // 1 GB device warns (566 MB + 300 MB = 866 MB > 512 MiB); 2 GB / 4 GB / 8 GB / unknown fit.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(1024 * 1024 * 1024);
    expect(fits(entry, 1)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("Prism ML Bonsai 4B");
    expect(memoryWarning(entry, 1)).toContain("1 GB");
    for (const memGb of [2, 4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment on 2 GB and 4 GB mobile profiles.
    const lowRamMobile = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRamMobile.level).toBe("comfortable");
    expect(lowRamMobile.requiredMemoryGb).toBe(4);
    expect(lowRamMobile.bufferWarning).toBeUndefined();

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("comfortable");
    expect(iphoneSe.requiredMemoryGb).toBe(4);
    expect(iphoneSe.bufferWarning).toBeUndefined();
  });
});
