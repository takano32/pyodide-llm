// T2468: Audit & regression tests for catalog model `hf-spark-x2.5-1.7b-thinking`
// (Spark-X2.5 1.7B (thinking)) — split catalog consistency, Hugging Face GGUF &
// vocabulary fetch URLs, Apache 2.0 license attribution, byte estimates,
// Spark-X2.5 thinking template/tokenizer config, and device-fit / WebGPU buffer limits.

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
import {
  ASKED_JAPANESE,
  SPARK_AT_ONCE,
  SPARK_THINKING,
  spark,
} from "../../src/models/formats.ts";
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
const MODEL_ID = "hf-spark-x2.5-1.7b-thinking";
const SIBLING_ID = "hf-spark-x2.5-1.7b";
const EXPECTED_DOWNLOAD = 1_820_112_704;
const EXPECTED_CONVERTED = 1_900_000_000;
const EXPECTED_ORIGINAL_REPO = "XHToken/Spark-X2.5-1.7B";
const EXPECTED_GGUF_REPO = "XHToken/Spark-X2.5-1.7B-GGUF";
const EXPECTED_GGUF_REV = "1f7fa33b1245c14730da39e125714ad3a327901b";
const EXPECTED_VOCAB_REV = "14d6e83c13c7add2b62a7c39b2131f4ed1cddcf8";
const EXPECTED_WEIGHTS = "Spark-X2.5-1.7B-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.json";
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

describe("T2468: catalog model hf-spark-x2.5-1.7b-thinking (Spark-X2.5 1.7B (thinking)) audit", () => {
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
    expect(entry.name).toBe("Spark-X2.5 1.7B (thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.family).toBe("spark-x2.5");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(1.7);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain(`${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("GGUF");
    expect(entry.note).toContain("int8");
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face GGUF weight and separate vocabulary fetch URLs shared with sibling", () => {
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

    // Thinking and non-thinking Spark-X2.5 1.7B entries share the exact same HF weight/vocab source.
    expect(sibling.hf).toEqual(entry.hf);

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

  it("maintains consistent Apache License 2.0 attribution across licenses.ts, recipes, and sources()", () => {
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
    expect(originalGroup?.names).toContain("Spark-X2.5 1.7B (thinking)");

    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Spark-X2.5 1.7B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("iflytek");
    expect(pickerMeta.familyId).toBe("spark-x2.5");
  });

  it("configures Spark-X2.5 BOS/specials/stop tokens, thinking template, and thinking budget", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual(spark);
    expect(entry.template).toBe(SPARK_THINKING);
    expect(entry.template).toMatch(/<think>$/);
    expect(sibling.template).toBe(SPARK_AT_ONCE);
    expect(sibling.template).toMatch(/<\/think>$/);

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.generation.thinking).toBeGreaterThan(0);
    expect(entry.generation.thinking).toBeLessThan(entry.context_length ?? 0);

    expect(entry.prompt).toBe(ASKED_JAPANESE.prompt);
    expect(entry.placeholder).toBe(ASKED_JAPANESE.placeholder);

    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      "<|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜>" +
        "<|User|>これからの流行りを3つ挙げてください。<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>",
    );
  });

  it("verifies download confirmation, int6 downshift on <= 4 GB RAM, and WebGPU maxBufferSize limit", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED * SIX_OF_EIGHT, 0);

    // 1.8 GB download exceeds the 500 MB unasked threshold, so confirmation is required.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Automatic dtype selection: default (undefined) at 8 GB, auto-downshifts to int6 at 4/2/1 GB.
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 1,900 MB + 300 MB = 2,200 MB exceeds 4 GB half budget (2 GiB), fits in 8 GB and unknown.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeLessThan(4 * 1024 * 1024 * 1024);
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }
    expect(fits(entry, 4, true)).toBe(false);
    expect(memoryWarning(entry, 4)).toContain(entry.name);
    expect(memoryWarning(entry, 4)).toContain("2,200 MB");

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 1.9 GB int8 weights exceed iPhone Safari's 683 MiB WebGPU maxBufferSize ceiling.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(false);

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 ** 3,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const mobile8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile8gb.level).toBe("heavy");
    expect(mobile8gb.label).toBe("GPU buffer limit");
    expect(mobile8gb.reason).toContain("maxBufferSize");
    expect(mobile8gb.alternativeId).toBeDefined();
    expect(mobile8gb.alternativeName).toBeDefined();

    const iphoneSe = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(iphoneSe.level).toBe("heavy");
    expect(iphoneSe.label).toBe("Heavy");
    expect(iphoneSe.reason).toContain("maxBufferSize");
    expect(iphoneSe.alternativeId).toBeDefined();
    expect(iphoneSe.alternativeName).toBeDefined();

    // 2,200 MB exceeds 85% of 2 GiB (1,825 MB), so 2 GB RAM reports "exceeds".
    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2gb.level).toBe("exceeds");
  });
});
