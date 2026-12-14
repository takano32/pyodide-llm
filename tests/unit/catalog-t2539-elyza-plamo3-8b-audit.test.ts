// T2539: Audit & regression tests for 8B Japanese catalog models:
// - `hf-llama-3-elyza-jp-8b` (Llama-3-ELYZA-JP 8B)
// - `hf-plamo-3-nict-8b-base` (PFN PLaMo 3 NICT 8B base)
// Verifies split catalog consistency, pinned HF GGUF & vocabulary resolve URLs,
// Meta Llama 3 / PLaMo Community License attribution (including notices & licenseTexts),
// >8 GiB 16 GB desktop memory tier, template/tokenizer config, and compatibility assessment.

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
const EIGHT_GIB = 8 * 1024 * 1024 * 1024;
const SIXTEEN_GIB = 16 * 1024 * 1024 * 1024;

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

describe("T2539: catalog model hf-llama-3-elyza-jp-8b (Llama-3-ELYZA-JP 8B) audit", () => {
  const MODEL_ID = "hf-llama-3-elyza-jp-8b";
  const EXPECTED_DOWNLOAD = 8_540_770_592;
  const EXPECTED_CONVERTED = 9_000_000_000;
  const ORIGINAL_REPO = "elyza/Llama-3-ELYZA-JP-8B";
  const GGUF_REPO = "mmnga/Llama-3-ELYZA-JP-8B-gguf";
  const GGUF_REV = "1a5f8f625074ccb91568fa858402dc43c5170856";
  const VOCAB_REV = "e6c316496ee7d9a11710c50229e8cb39b6b0a4a3";
  const EXPECTED_LICENSE = "Meta Llama 3 Community License";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Llama-3-ELYZA-JP 8B");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("elyza");
    expect(entry.architecture).toBe("llama");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(8192);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.5 GB");
    expect(entry.note).toContain("9.0 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "Llama-3-ELYZA-JP-8B-Q8_0.gguf",
      vocabulary: {
        repo: ORIGINAL_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/Llama-3-ELYZA-JP-8B-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.json`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent Meta Llama 3 Community License attribution across licenses.ts and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("Llama-3-ELYZA-JP 8B");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Llama-3-ELYZA-JP 8B (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("elyza");
    expect(pickerMeta.familyId).toBe("elyza");
  });

  it("configures tokenizer.json vocabulary, Llama 3 header template with {prompt:trim}, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({});
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("<|start_header_id|>system<|end_header_id|>");
    expect(entry.template).toContain("<|start_header_id|>user<|end_header_id|>\n\n{prompt:trim}");
    expect(entry.template.endsWith("<|start_header_id|>assistant<|end_header_id|>\n\n")).toBe(true);

    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toContain(`<|start_header_id|>user<|end_header_id|>\n\n${entry.prompt}<|eot_id|>`);
    expect(rendered).not.toContain("{prompt:trim}");
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 9.0 GB + 300 MB = 9,300 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("9,300 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("9,300 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});

describe("T2539: catalog model hf-plamo-3-nict-8b-base (PFN PLaMo 3 NICT 8B base) audit", () => {
  const MODEL_ID = "hf-plamo-3-nict-8b-base";
  const EXPECTED_DOWNLOAD = 8_601_238_080;
  const EXPECTED_CONVERTED = 9_100_000_000;
  const ORIGINAL_REPO = "pfnet/plamo-3-translate-8b";
  const GGUF_REPO = "mmnga-o/plamo-3-nict-8b-base-gguf";
  const GGUF_REV = "e4b163b3a62041244c1e27f842a665fcafece191";
  const VOCAB_REV = "681bd55cf01f5412aab8881e6a4a276c948fabc1";
  const EXPECTED_LICENSE = "PLaMo Community License";
  const EXPECTED_NOTICE = "Built with PLaMo";

  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("PFN PLaMo 3 NICT 8B base");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.rebuilt).toBe(true);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("plamo-3");
    expect(entry.architecture).toBe("plamo3");
    expect(entry.params_b).toBe(8.0);
    expect(entry.context_length).toBe(4096);

    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("8.6 GB");
    expect(entry.note).toContain("9.1 GB");
    expect(entry.note).toContain(EXPECTED_NOTICE);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and PLaMo 3 jsonl vocabulary with overrides safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: GGUF_REPO,
      revision: GGUF_REV,
      weights: "plamo-3-nict-8b-base-Q8_0.gguf",
      vocabulary: {
        repo: ORIGINAL_REPO,
        revision: VOCAB_REV,
        tokenizer: "tokenizer.jsonl",
        overrides: {
          max_position_embeddings: 4096,
          rope_scaling_factor: 1,
          eos_token_id: 2,
          tie_word_embeddings: true,
        },
      },
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const ggufUrl = new URL(
      `https://huggingface.co/${GGUF_REPO}/resolve/${GGUF_REV}/plamo-3-nict-8b-base-Q8_0.gguf`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");

    const vocabUrl = new URL(
      `https://huggingface.co/${ORIGINAL_REPO}/resolve/${VOCAB_REV}/tokenizer.jsonl`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
  });

  it("maintains consistent PLaMo Community License, Built with PLaMo notice, and license text URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [ORIGINAL_REPO, GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBe(EXPECTED_NOTICE);
      expect(raw.notices[repo]).toBe(EXPECTED_NOTICE);
      const textUrl = LICENSE_TEXTS[repo];
      expect(textUrl).toBeDefined();
      expect(raw.licenseTexts[repo]).toBe(textUrl);
      if (textUrl) {
        expect(new URL(textUrl).protocol).toBe("https:");
      }
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(originalGroup?.names).toContain("PFN PLaMo 3 NICT 8B base");

    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(ggufGroup?.names).toContain("PFN PLaMo 3 NICT 8B base (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("pfn");
    expect(pickerMeta.familyId).toBe("plamo-3");
  });

  it("configures PLaMo 3 BOS/EOS options, sampling defaults, and base-model prompt handling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.jsonl");
    expect(entry.conversion).toEqual({});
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
    expect(entry.placeholder).toContain("富士山");

    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("requires 16 GB 64-bit desktop tier (>8 GiB int8 + page memory) and warns even at 8 GB cap", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      0,
    );

    // 9.1 GB + 300 MB = 9,400 MB exceeds even the 8 GB deviceMemory cap (8 GiB = 8,590 MB).
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(EIGHT_GIB);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("9,400 MB");
    }
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(fits(entry, 8, true)).toBe(false);
    expect(memoryWarning(entry, 8)).toContain("9,400 MB");
    expect(memoryWarning(entry, 8)).toContain("8 GB or more");
    expect(fits(entry, undefined, true)).toBe(true);
    expect(memoryWarning(entry, undefined)).toBe("");

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB)).toBe(true);
    expect(exceedsMaxBuffer(entry, SIXTEEN_GIB)).toBe(false);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("exceeds");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB,
    });
    expect(desktop8Gb.level).toBe("heavy");
    expect(desktop8Gb.bufferWarning).toBeDefined();
    expect(desktop8Gb.alternativeId).toBeDefined();

    const desktop32Gb = assessCompatibility(entry, {
      deviceMemory: 32,
      hasWebGpu: true,
      maxBufferSize: SIXTEEN_GIB,
    });
    expect(desktop32Gb.level).toBe("comfortable");
  });
});
