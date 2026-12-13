// T2521: Audit & regression tests for catalog model `hf-ternary-bonsai-2-27b-thinking`
// (Prism ML Ternary Bonsai 2 27B (thinking)) — split catalog consistency, pinned ternary GGUF,
// Qwen3.8 vocabulary, and mmproj vision Hugging Face URLs, shared weights with no-thinking sibling,
// Apache 2.0 license attribution, ternary byte estimates, thinking template & specials config,
// and desktop-only 16 GB tier / 64-bit browser / WebGPU buffer limits.

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  CATALOG_GROUPS,
  CATALOG_INDEX,
  CATALOG_LICENSES,
  CATALOG_LICENSE_TEXTS,
  CATALOG_NOTICES,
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
  TERNARY_OF_EIGHT,
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import {
  assessCompatibility,
  deviceClassOf,
  normalizeModelMeta,
} from "../../src/models/picker-meta.ts";

const MODEL_ID = "hf-ternary-bonsai-2-27b-thinking";
const SIBLING_ID = "hf-ternary-bonsai-2-27b";
const EXPECTED_NAME = "Prism ML Ternary Bonsai 2 27B (thinking)";
const EXPECTED_WEIGHTS_REPO = "prism-ml/Ternary-Bonsai-2-27B-gguf";
const EXPECTED_WEIGHTS_REV = "b072e1d3b35a0a630cece372c2127528e0994386";
const EXPECTED_WEIGHTS = "Ternary-Bonsai-2-27B-PTQ1_0.gguf";
const EXPECTED_MMPROJ_FILE = "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf";
const EXPECTED_MMPROJ_BYTES = 629_246_976;
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.8-27B";
const EXPECTED_VOCAB_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_DOWNLOAD = 5_946_648_928;
const EXPECTED_CONVERTED = 7_200_000_000;
const EXPECTED_TEMPLATE = "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(
    readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"),
  );
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

describe("T2521: catalog model hf-ternary-bonsai-2-27b-thinking (Prism ML Ternary Bonsai 2 27B (thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const sibling = loadModelEntry(SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const recipe = CATALOG_RECIPES.recipes[MODEL_ID];
  const rawCatalog = readRawCatalog();
  const rawModel = rawCatalog.models.find((m) => m.id === MODEL_ID);

  it("keeps metadata synchronized across catalog/models.json, generated index/recipes, and runtime entry", () => {
    expect(rawModel).toBeDefined();
    expect(indexItem).toBeDefined();
    expect(recipe).toBeDefined();
    expect(entry).toBeDefined();
    if (!rawModel || !indexItem || !recipe || !entry) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);

    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe(EXPECTED_NAME);
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.rebuilt).toBe(true);
    expect(entry.needs).toBe(16);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.weights).toBe("ternary");
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);
    expect(entry.family).toBe("ternary-bonsai");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(27.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, thinking/vision/gguf/ternary tags, and desktop-gpu device class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(true);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "vision", "gguf", "ternary"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.weights).toBe("ternary");
    expect(rawModel.rebuilt).toBe(true);
    expect(rawModel.needs).toBe(16);
    expect(rawModel.thinks).toBe(true);
    expect(rawModel.family).toBe("ternary-bonsai");
    expect(rawModel.architecture).toBe("qwen3");
    expect(rawModel.params_b).toBe(27.0);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed GB sizes and device constraints in note align with catalog values.
    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("5.9");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("7.2");
    expect(entry.note).toContain("thinks before it answers");
    expect(entry.note).toContain("ternary weights");
    expect(entry.note).toContain("5.9 GB (GGUF)");
    expect(entry.note).toContain("ternary 7.2 GB");
    expect(entry.note).toContain("desktop only (needs 16 GB of memory)");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("uses pinned ternary GGUF, Qwen3.8 vocabulary, and mmproj vision HF repos shared with no-thinking sibling", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    if (!entry || !sibling) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
      mmproj: {
        repo: EXPECTED_WEIGHTS_REPO,
        revision: EXPECTED_WEIGHTS_REV,
        file: EXPECTED_MMPROJ_FILE,
        bytes: EXPECTED_MMPROJ_BYTES,
      },
    });
    if (!entry.hf || !entry.hf.vocabulary || !entry.hf.mmproj) return;

    // Non-thinking sibling shares the exact same HF weights, vocabulary, mmproj, and byte sizes.
    expect(sibling.hf).toEqual(entry.hf);
    expect(sibling.shares).toEqual(entry.shares);
    expect(sibling.download).toBe(entry.download);
    expect(sibling.converted).toBe(entry.converted);

    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
    const ownerRepo = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const commitSha = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf.repo).toMatch(ownerRepo);
    expect(entry.hf.revision).toMatch(commitSha);
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.weights).toMatch(/\.gguf$/);

    expect(entry.hf.vocabulary.repo).toMatch(ownerRepo);
    expect(entry.hf.vocabulary.revision).toMatch(commitSha);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    expect(entry.hf.mmproj.repo).toMatch(ownerRepo);
    expect(entry.hf.mmproj.revision).toMatch(commitSha);
    expect(entry.hf.mmproj.file).toMatch(safeFilename);
    expect(entry.hf.mmproj.file).toMatch(/\.gguf$/);
    expect(entry.hf.mmproj.bytes).toBeGreaterThan(0);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );

    const mmprojUrl = new URL(
      `https://huggingface.co/${entry.hf.mmproj.repo}/resolve/${entry.hf.mmproj.revision}/${entry.hf.mmproj.file}`,
    );
    expect(mmprojUrl.protocol).toBe("https:");
    expect(mmprojUrl.hostname).toBe("huggingface.co");
    expect(mmprojUrl.pathname).toBe(
      `/${EXPECTED_WEIGHTS_REPO}/resolve/${EXPECTED_WEIGHTS_REV}/${EXPECTED_MMPROJ_FILE}`,
    );
  });

  it("declares consistent Apache License 2.0 attribution for both GGUF and Qwen3.8 repos and picker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe("Apache License 2.0");
      expect(CATALOG_LICENSES[repo]).toBe("Apache License 2.0");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
      expect(rawCatalog.licenses[repo]).toBe("Apache License 2.0");
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe("Apache License 2.0");
      const expectedLabel = repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe("Apache License 2.0");
    expect(meta.makerId).toBe("prism-ml");
    expect(meta.familyId).toBe("ternary-bonsai");
    expect(meta.sizeBand).toBe("large");
    expect(meta.deviceClass).toBe("desktop-gpu");
    expect(meta.tags).toContain("japanese");
    expect(meta.tags).toContain("thinking");
    expect(meta.tags).toContain("vision");
  });

  it("configures ternary quantization, specials, thinking budget, and trimmed thinking template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.weights).toBe("ternary");
    expect(entry.conversion).toEqual({ longest: 262144 });
    expect(entry.options.bos).toBe(248045);
    expect(entry.options.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options.specials).toHaveLength(14);
    for (const token of ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]) {
      expect(entry.options.specials).toContain(token);
    }

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      min_p: 0.05,
      thinking: 3584,
    });
    expect(sibling?.generation.thinking).toBeUndefined();
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toBe("質問や指示を入力（例: 日本の首都は？）");
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // Thinking template trims surrounding whitespace and opens a <think> block for reasoning.
    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
    expect(filled(entry.template ?? "", "価格 $& / $$ テスト")).toContain("価格 $& / $$ テスト");

    // Auto dtype selects ternary weights; explicit ?bits=8 / ?bits=6 overrides widen size estimates accordingly.
    for (const memGb of [1, 2, 4, 8, undefined]) {
      expect(weightsFor(entry, null, memGb)).toBe("ternary");
    }
    expect(weightsFor(entry, "8", 8)).toBe("int8");
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(modelBytes({ ...entry, conversion: { dtype: "int8" } })).toBeCloseTo(
      EXPECTED_CONVERTED / TERNARY_OF_EIGHT,
      0,
    );
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      (EXPECTED_CONVERTED / TERNARY_OF_EIGHT) * SIX_OF_EIGHT,
      0,
    );
  });

  it("enforces download prompt, desktop-only 16 GB tier & 64-bit browser requirements, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 5.95 GB HF download exceeds 500 MB threshold, so the UI confirms before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded ternary footprint is 7.2 GB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 7,200 MB + 300 MB PAGE_MEMORY = 7,500 MB exceeds 1/2/4 GB half-budgets, stays within 8 GiB cap & unknown.
    expect(EXPECTED_CONVERTED).toBeGreaterThan(2 ** 32);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(7_500_000_000);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain(EXPECTED_NAME);
      expect(memoryWarning(entry, memGb)).toContain("7,500 MB");
    }
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    // `needs: 16` + converted > 4 GiB requires 16 GB desktop memory and 64-bit browser (Chrome and Firefox).
    expect(devicesOf(entry)).toEqual(["desktop only (needs 16 GB of memory)", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(16);

    // 7.2 GB exceeds mobile Safari (683 MiB), 2 GiB, and 4 GiB WebGPU buffers, fitting 8 GiB desktop buffers.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    // 4 GB RAM triggers "exceeds" due to `needs: 16` (> 4 GB) and 7.5 GB footprint.
    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.requiredMemoryGb).toBe(16);
    expect(mobile4gb.alternativeId).toBeDefined();

    // Unknown deviceMemory (e.g. Firefox/Safari) warns as "heavy" because needs >= 8.
    const unknownMem = assessCompatibility(entry, {
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(unknownMem.level).toBe("heavy");
    expect(unknownMem.requiredMemoryGb).toBe(16);

    const desktop8gb4gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gBuf.level).toBe("heavy");
    expect(desktop8gb4gBuf.label).toBe("GPU buffer limit");
    expect(desktop8gb4gBuf.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gBuf.alternativeId).toBeDefined();

    const desktop8gb8gBuf = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb8gBuf.level).toBe("comfortable");
    expect(desktop8gb8gBuf.requiredMemoryGb).toBe(16);
    expect(desktop8gb8gBuf.bufferWarning).toBeUndefined();
  });
});
