// T2420: Audit & regression tests for catalog model `hf-gemma-3-270m` (Google Gemma 3 270M) —
// split catalog consistency, Hugging Face GGUF/vocabulary URLs, Gemma Terms of Use attribution
// and mandatory notice, int8/int6 byte estimates, tokenizer/template/generation config, and
// low-RAM device compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 291_546_144;
const EXPECTED_CONVERTED_BYTES = 302_000_000;
const ORIGINAL_REPO = "google/gemma-3-270m-it";
const GGUF_REPO = "unsloth/gemma-3-270m-it-GGUF";
const GGUF_REVISION = "c90975dbd40c0c7b275fefaae758c3415c906238";
const GGUF_WEIGHTS = "gemma-3-270m-it-Q8_0.gguf";
const VOCAB_REPO = "unsloth/gemma-3-270m-it";
const VOCAB_REVISION = "23cf460f6bb16954176b3ddcc8d4f250501458a9";
const VOCAB_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Gemma Terms of Use";
const EXPECTED_NOTICE =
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

describe("T2420: catalog model hf-gemma-3-270m (Google Gemma 3 270M) audit", () => {
  const entry = loadModelEntry("hf-gemma-3-270m");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-gemma-3-270m");
  const raw = loadRawCatalogModel("hf-gemma-3-270m");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-gemma-3-270m")).toEqual(entry);
    expect(entry.id).toBe("hf-gemma-3-270m");
    expect(entry.name).toBe("Google Gemma 3 270M");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("iphone-se");
    expect(deviceClassOf(indexItem.download)).toBe("iphone-se");

    expect(entry.family).toBe("gemma-3");
    expect(entry.architecture).toBe("gemma3");
    expect(entry.params_b).toBe(0.27);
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
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`int8 ${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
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
      repo: VOCAB_REPO,
      revision: VOCAB_REVISION,
      tokenizer: VOCAB_TOKENIZER,
    });
    expect(sourceOf(entry)).toBe(GGUF_REPO);

    // Owner/repo format, 40-char pinned git SHAs, and safe asset filenames (no path traversal).
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    for (const repo of [ORIGINAL_REPO, entry.hf.repo, entry.hf.vocabulary?.repo]) {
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
    expect(vocabUrl.pathname).toBe(`/${VOCAB_REPO}/resolve/${VOCAB_REVISION}/${VOCAB_TOKENIZER}`);
  });

  it("maintains consistent Gemma Terms of Use attribution and notice across all 3 repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const recipeLicenses: Readonly<Record<string, string | undefined>> = CATALOG_RECIPES.licenses;
    for (const repo of [ORIGINAL_REPO, GGUF_REPO, VOCAB_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(recipeLicenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    // Mandatory Gemma attribution notice is attached to the original Google repo.
    expect(NOTICES[ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(CATALOG_RECIPES.notices[ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(raw.notices[ORIGINAL_REPO]).toBe(EXPECTED_NOTICE);
    expect(NOTICES[GGUF_REPO]).toBeUndefined();
    expect(NOTICES[VOCAB_REPO]).toBeUndefined();

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === GGUF_REPO);
    const vocabGroup = allSources.find((item) => item.repo === VOCAB_REPO);

    expect(originalGroup).toBeDefined();
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.notice).toBe(EXPECTED_NOTICE);
    expect(originalGroup?.names).toContain("Google Gemma 3 270M");

    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Google Gemma 3 270M (GGUF)");

    expect(vocabGroup).toBeDefined();
    expect(vocabGroup?.license).toBe(EXPECTED_LICENSE);
    expect(vocabGroup?.names).toContain("Google Gemma 3 270M (copy)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("google");
    expect(pickerMeta.familyId).toBe("gemma-3");
  });

  it("configures Gemma 3 stop tokens, sampling defaults, tokenizer.json, and instruction prompt", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      stop_tokens: [1, 2, 106],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      top_k: 64,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Chat template is derived from GGUF metadata at conversion time rather than hardcoded in catalog.
    expect(entry.template).toBeUndefined();
    const gemmaTurnTemplate =
      "<start_of_turn>user\n{prompt:trim}<end_of_turn>\n<start_of_turn>model\n";
    expect(filled(gemmaTurnTemplate, `  ${entry.prompt}\n`)).toBe(
      `<start_of_turn>user\n${entry.prompt}<end_of_turn>\n<start_of_turn>model\n`,
    );
  });

  it("sizes int8/int6 weights accurately and fits 2GB+ mobile devices within WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Converted int8 weight estimate and automatic int6 fallback under 1 GB RAM.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // Download size (~292 MB) stays below UNASKED_BYTES (500 MB), so no pre-fetch confirmation prompt.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeLessThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(false);

    // weightsFor() falls back to int6 on 1 GB devices where int8 + PAGE_MEMORY (602 MB) > 512 MiB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(512 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 2)).toBe("int8");

    // 1 GB device warns; 2 GB, 4 GB (iPhone SE), 8 GB, and unknown memory devices fit cleanly.
    expect(fits(entry, 1)).toBe(false);
    expect(memoryWarning(entry, 1)).toContain("Google Gemma 3 270M");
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
