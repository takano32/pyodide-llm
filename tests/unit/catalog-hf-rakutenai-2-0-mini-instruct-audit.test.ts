// T2459: Audit & regression tests for catalog model `hf-rakutenai-2.0-mini-instruct`
// (RakutenAI 2.0 mini instruct) — split catalog consistency, pinned HF GGUF & vocabulary
// resolve URLs, Apache License 2.0 attribution, byte estimates, SentencePiece/instruct template
// config, and mobile/desktop device compatibility.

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
const MODEL_ID = "hf-rakutenai-2.0-mini-instruct";
const EXPECTED_DOWNLOAD_BYTES = 1_631_976_352;
const EXPECTED_CONVERTED_BYTES = 1_700_000_000;
const EXPECTED_ORIGINAL_REPO = "Rakuten/RakutenAI-2.0-mini-instruct";
const EXPECTED_GGUF_REPO = "mmnga/RakutenAI-2.0-mini-instruct-gguf";
const EXPECTED_GGUF_REVISION = "9bd2900dd7bff11c248fb510d4297b3a88817b76";
const EXPECTED_VOCAB_REVISION = "6d902489587d324b7d5e201299e4e1a169f3a40b";
const EXPECTED_LICENSE = "Apache License 2.0";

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

describe("T2459: catalog model hf-rakutenai-2.0-mini-instruct (RakutenAI 2.0 mini instruct) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("RakutenAI 2.0 mini instruct");
    expect(entry.japanese).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("rakutenai");
    expect(entry.architecture).toBe("mistral");
    expect(entry.params_b).toBe(1.5);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.6 GB");
    expect(entry.note).toContain("1.7 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and SentencePiece tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "RakutenAI-2.0-mini-instruct-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.model",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // Both repos use owner/repo format and revisions are pinned 40-char lowercase SHA-1 hashes.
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
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(ggufUrl.protocol).toBe("https:");
    expect(ggufUrl.hostname).toBe("huggingface.co");
    expect(ggufUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/RakutenAI-2.0-mini-instruct-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.model`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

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
    expect(originalGroup?.names).toContain("RakutenAI 2.0 mini instruct");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("RakutenAI 2.0 mini instruct (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("rakuten");
    expect(pickerMeta.familyId).toBe("rakutenai");
  });

  it("configures SentencePiece vocabulary, USER/ASSISTANT instruct template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.model");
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

    // Instruct template trims user prompt and places it between USER: and ASSISTANT:.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("USER: {prompt:trim} ASSISTANT:");

    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toContain(`USER: ${entry.prompt} ASSISTANT:`);
    expect(rendered).not.toContain("{prompt:trim}");
    expect(rendered.endsWith("ASSISTANT:")).toBe(true);
  });

  it("enforces download confirmation, selects int6 on 2 GB devices, and flags mobile WebGPU buffer ceiling", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download exceeds UNASKED_BYTES (500 MB), so page asks before starting fresh download.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Converted int8 footprint is 1.7 GB; int6 scales cleanly by SIX_OF_EIGHT (~1.32 GB).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // 1.7 GB + 300 MB = 2,000 MB exceeds 1 GB and 2 GB half-RAM budgets -> auto-selects int6 and warns.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("2,000 MB");
      expect(memoryWarning(entry, memGb)).toContain(`${memGb} GB`);
    }

    // Fits 4 GB (2 GiB = 2,147 MB >= 2,000 MB), 8 GB, and unknown memory devices without warnings.
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 1.7 GB exceeds iPhone Safari WebGPU maxBufferSize (683 MiB), fits 2 GiB desktop adapter.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: mobile WebGPU buffer limit vs desktop 8 GB.
    const mobile4Gb = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8Gb.level).toBe("comfortable");
  });
});
