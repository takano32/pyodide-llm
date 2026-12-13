// T2470: Audit & regression tests for catalog model `hf-spark-x2.6-1.7b-thinking`
// (Spark-X2.6 1.7B (thinking)) — split catalog consistency, shared-weight parity with
// `hf-spark-x2.6-1.7b`, Hugging Face GGUF/vocabulary URLs, Apache 2.0 license attribution,
// thinking template/specials/budget config, and desktop-only (8 GB tier) device compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 1_820_113_440;
const EXPECTED_CONVERTED_BYTES = 1_900_000_000;
const ORIGINAL_REPO = "XHToken/Spark-X2.6-1.7B";
const GGUF_REPO = "XHToken/Spark-X2.6-1.7B-GGUF";
const GGUF_REVISION = "cdc3d8893fba4ce0687f1b49ce1e18b29cae96d0";
const GGUF_WEIGHTS = "Spark-X2.6-1.7B-Q8_0.gguf";
const VOCAB_REVISION = "3b9c837215b1a216ba48bca05607c8c509fef0d4";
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

describe("T2470: catalog model hf-spark-x2.6-1.7b-thinking (Spark-X2.6 1.7B (thinking)) audit", () => {
  const entry = loadModelEntry("hf-spark-x2.6-1.7b-thinking");
  const siblingNoThink = loadModelEntry("hf-spark-x2.6-1.7b");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-spark-x2.6-1.7b-thinking");
  const raw = loadRawCatalogModel("hf-spark-x2.6-1.7b-thinking");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-spark-x2.6-1.7b-thinking")).toEqual(entry);
    expect(entry.id).toBe("hf-spark-x2.6-1.7b-thinking");
    expect(entry.name).toBe("Spark-X2.6 1.7B (thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("spark-x2.6");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(1.7);
    expect(entry.context_length).toBe(32768);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(entry.original).toBe(ORIGINAL_REPO);
    expect(entry.shares).toEqual(["hf-spark-x2.6-1.7b-thinking", "hf-spark-x2.6-1.7b"]);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.group).toBe("hf");
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("1.8 GB (GGUF)");
    expect(entry.note).toContain("int8 1.9 GB");
    expect(entry.note).toContain("desktop only");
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
    expect(originalGroup?.names).toContain("Spark-X2.6 1.7B (thinking)");

    expect(ggufGroup).toBeDefined();
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("Spark-X2.6 1.7B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("iflytek");
    expect(pickerMeta.familyId).toBe("spark-x2.6");
    expect(pickerMeta.asksBefore).toBe(true);
  });

  it("configures Spark-X2.6 thinking specials, template, thinking budget, and sibling weight sharing", () => {
    expect(entry).toBeDefined();
    expect(siblingNoThink).toBeDefined();
    if (!entry || !siblingNoThink) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options?.bos).toBe(0);
    expect(entry.options?.stop_tokens).toEqual([0, 1]);
    expect(entry.options?.specials).toBeDefined();
    expect(entry.options?.specials?.length).toBe(24);
    for (const token of [
      "<｜start▁of▁sentence｜>",
      "<｜end▁of▁sentence｜>",
      "<|System|>",
      "<|User|>",
      "<|Bot|>",
      "<think>",
      "</think>",
      "<tool_call>",
      "</tool_call>",
    ]) {
      expect(entry.options?.specials).toContain(token);
    }

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Thinking template sets thinking_effort=high and opens `<|Bot|><think>`.
    expect(entry.template).toBeDefined();
    expect(entry.template).toContain("thinking_effort=high");
    expect(entry.template?.endsWith("<|Bot|><think>")).toBe(true);
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain(`<|User|>${entry.prompt}<｜end▁of▁sentence｜>`);
    expect(rendered.endsWith("<|Bot|><think>")).toBe(true);

    // Shares identical HF weights/vocabulary with no-thinking sibling, differing in thinking mode.
    expect(siblingNoThink.hf).toEqual(entry.hf);
    expect(siblingNoThink.shares).toEqual(entry.shares);
    expect(siblingNoThink.generation.thinking).toBeUndefined();
    expect(siblingNoThink.template?.endsWith("<|Bot|></think>")).toBe(true);
  });

  it("classifies as desktop-only (8 GB tier) and enforces 2GiB WebGPU buffer sizing", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Default int8 converted size (1.9 GB) and int6 quantized estimate (~1.48 GB).
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      0,
    );

    // Download size (~1.82 GB) exceeds UNASKED_BYTES (500 MB), so asksBefore() prompts before fetch.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // 1.9 GB + 300 MB = 2.2 GB exceeds 4 GB device's 2 GiB half-budget → int6 fallback on 1/2/4 GB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBe(2_200_000_000);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(2048 * 1024 * 1024);
    expect(weightsFor(entry, null, 1)).toBe("int6");
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // 1 GB, 2 GB, and 4 GB devices warn; 8 GB and unknown memory devices fit cleanly.
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Spark-X2.6 1.7B (thinking)");
    }
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    // Desktop-only classification and 8 GB minimum memory tier.
    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);

    // 1.9 GB exceeds 683 MiB mobile and 1 GiB WebGPU buffer ceilings, fits 2 GiB buffer limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, ONE_GIB_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, TWO_GIB_BUFFER_BYTES)).toBe(false);

    // Picker compatibility assessment across 2 GB, 4 GB (desktop-only / buffer limit), and 8 GB desktop.
    const lowRam2Gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(lowRam2Gb.level).toBe("exceeds");
    expect(lowRam2Gb.requiredMemoryGb).toBe(8);

    const mobile4Gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4Gb.level).toBe("heavy");
    expect(mobile4Gb.requiredMemoryGb).toBe(8);
    expect(mobile4Gb.bufferWarning).toContain("683 MiB");
    expect(mobile4Gb.alternativeId).toBeDefined();

    const desktop8Gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      keeps: true,
      maxBufferSize: TWO_GIB_BUFFER_BYTES,
    });
    expect(desktop8Gb.level).toBe("comfortable");
    expect(desktop8Gb.requiredMemoryGb).toBe(8);
    expect(desktop8Gb.bufferWarning).toBeUndefined();
  });
});
