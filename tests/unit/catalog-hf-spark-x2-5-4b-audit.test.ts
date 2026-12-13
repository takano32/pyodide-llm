// T2508: Audit & regression tests for catalog model `hf-spark-x2.5-4b`
// (Spark-X2.5 4B (no thinking)) — split catalog consistency, pinned HF GGUF & vocabulary
// resolve URLs, Apache License 2.0 attribution, byte estimates, Spark-X2.5 special tokens /
// no-thinking template, and desktop-only 8 GB+ / 64-bit WASM compatibility.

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
const MODEL_ID = "hf-spark-x2.5-4b";
const SIBLING_THINKING_ID = "hf-spark-x2.5-4b-thinking";
const EXPECTED_DOWNLOAD_BYTES = 4_375_021_152;
const EXPECTED_CONVERTED_BYTES = 4_600_000_000;
const EXPECTED_ORIGINAL_REPO = "XHToken/Spark-X2.5-4B";
const EXPECTED_GGUF_REPO = "XHToken/Spark-X2.5-4B-GGUF";
const EXPECTED_GGUF_REVISION = "9826e0be84e6e6e8b9668abc91421109a1df1e2d";
const EXPECTED_VOCAB_REVISION = "0bcb35678590218655dff3765b9e61c83b35e9c4";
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

describe("T2508: catalog model hf-spark-x2.5-4b (Spark-X2.5 4B (no thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Spark-X2.5 4B (no thinking)");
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
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("spark-x2.5");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([SIBLING_THINKING_ID, MODEL_ID]);
    expect(loadModelEntry(SIBLING_THINKING_ID)).toBeDefined();

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("4.4 GB");
    expect(entry.note).toContain("4.6 GB");
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face Q8_0 GGUF weights and vocabulary tokenizer URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "Spark-X2.5-4B-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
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
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/Spark-X2.5-4B-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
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
    expect(originalGroup?.names).toContain("Spark-X2.5 4B (no thinking)");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Spark-X2.5 4B (no thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("iflytek");
    expect(pickerMeta.familyId).toBe("spark-x2.5");
  });

  it("configures Spark-X2.5 special tokens, no-thinking template, and sampling defaults", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe("tokenizer.json");
    expect(entry.conversion).toEqual({});
    expect(entry.options?.bos).toBe(0);
    expect(entry.options?.stop_tokens).toEqual([0, 1]);
    expect(entry.options?.specials).toHaveLength(24);
    expect(entry.options?.specials).toEqual(
      expect.arrayContaining([
        "<|System|>",
        "<|User|>",
        "<|Bot|>",
        "<think>",
        "</think>",
        "<｜start▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
      ]),
    );
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // No-thinking template appends </think> right after <|Bot|> and substitutes {prompt}.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("<|User|>{prompt}<｜end▁of▁sentence｜>");
    expect(entry.template.endsWith("<|Bot|></think>")).toBe(true);

    const rendered = filled(entry.template, entry.prompt);
    expect(rendered).toContain(`<|User|>${entry.prompt}<｜end▁of▁sentence｜>`);
    expect(rendered).not.toContain("{prompt}");
    expect(rendered.endsWith("<|Bot|></think>")).toBe(true);
  });

  it("marks desktop-only 8 GB+ / 64-bit WASM tier, auto-selects int6 on <=4 GB, and checks WebGPU buffer limits", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download exceeds UNASKED_BYTES (500 MB), so page asks before starting fresh download.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Converted int8 footprint is 4.6 GB; int6 scales cleanly by SIX_OF_EIGHT (~3.58 GB).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // 4.6 GB + 300 MB = 4,900 MB exceeds 4 GB half-RAM budget (2 GiB) -> desktop only.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2, 4]) {
      expect(weightsFor(entry, null, memGb)).toBe("int6");
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("4,900 MB");
      expect(memoryWarning(entry, memGb)).toContain(`${memGb} GB`);
    }

    // Fits 8 GB (DEVICE_MEMORY_CAP) and unknown memory devices without warnings.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    // 4.6 GB exceeds 4 GiB (2**32), requiring 64-bit WASM memory ("Chrome and Firefox") + "desktop only".
    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 4.6 GB exceeds mobile (683 MiB), 2 GiB, and 4 GiB GPU buffers, fitting 8 GiB desktop adapter.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");
    expect(desktop8gb.bufferWarning).toBeUndefined();

    const desktop4gbBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop4gbBuf.level).toBe("heavy");
    expect(desktop4gbBuf.label).toBe("GPU buffer limit");
    expect(desktop4gbBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop4gbBuf.alternativeId).toBeDefined();

    const lowRam4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: false,
    });
    expect(lowRam4gb.level).toBe("exceeds");
  });
});
