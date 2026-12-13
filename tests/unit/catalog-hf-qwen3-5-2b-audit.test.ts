// T2476: Audit & regression tests for catalog model `hf-qwen3.5-2b`
// (Alibaba Qwen3.5 2B (no thinking)) — split catalog consistency, Hugging Face GGUF &
// vocabulary fetch URLs, Apache 2.0 license attribution, byte estimates,
// Qwen3.5 non-thinking template/tokenizer config, and desktop-only device-fit judgment.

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
const MODEL_ID = "hf-qwen3.5-2b";
const SIBLING_ID = "hf-qwen3.5-2b-thinking";
const EXPECTED_DOWNLOAD = 2_012_012_800;
const EXPECTED_CONVERTED = 2_100_000_000;
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.5-2B";
const EXPECTED_GGUF_REPO = "unsloth/Qwen3.5-2B-GGUF";
const EXPECTED_GGUF_REV = "f6d5376be1edb4d416d56da11e5397a961aca8ae";
const EXPECTED_VOCAB_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc";
const EXPECTED_WEIGHTS = "Qwen3.5-2B-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Apache License 2.0";
const EXPECTED_TEMPLATE =
  "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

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

describe("T2476: catalog model hf-qwen3.5-2b (Alibaba Qwen3.5 2B (no thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const sibling = loadModelEntry(SIBLING_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(sibling).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !sibling || !indexItem) return;

    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("Alibaba Qwen3.5 2B (no thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBeUndefined();
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.shares).toEqual([SIBLING_ID, MODEL_ID]);
    expect(sibling.hf).toEqual(entry.hf);
    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(2.0);
    expect(entry.context_length).toBe(131072);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`int8 ${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("desktop only");
  });

  it("pins valid Hugging Face GGUF & vocabulary repositories, commit revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted GGUF model uses `hf` with separate `vocabulary` repo (no site `checkpoint` / `url`).
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REV,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // Both repo identifiers adhere to owner/repo format and revisions are 40-char commit SHAs.
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);

    // Asset filenames contain no path traversal and resolve cleanly under HTTPS.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REV}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REV}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe(EXPECTED_LICENSE);
    expect(groupedOriginal?.names).toContain("Alibaba Qwen3.5 2B (no thinking)");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("Alibaba Qwen3.5 2B (no thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen3.5");
  });

  it("configures Qwen3.5 special tokens, non-thinking sampling defaults, and pre-closed <think> template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options.bos).toBe(248045);
    expect(entry.options.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options.specials).toBeDefined();
    expect(entry.options.specials).toContain("<think>");
    expect(entry.options.specials).toContain("</think>");
    expect(entry.options.specials).toContain("<|im_start|>");
    expect(entry.options.specials).toContain("<|im_end|>");
    expect(entry.options.specials).toHaveLength(14);

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.8,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Non-thinking template trims user prompt and pre-closes empty <think> block to answer immediately.
    expect(entry.template).toBe(EXPECTED_TEMPLATE);
    if (!entry.template) return;
    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
    expect(rendered).not.toContain("{prompt");
  });

  it("enforces desktop-only memory tier, int6 auto-fallback on <= 4 GB devices, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download (~2.01 GB) exceeds 500 MB unasked ceiling, so the page confirms before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (2.1 GB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      2,
    );

    // 2.1 GB + 300 MB = 2.4 GB exceeds 4 GB half budget (2 GiB), triggering desktop-only & int6 auto-fallback.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(2 * 1024 * 1024 * 1024);
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Alibaba Qwen3.5 2B (no thinking)");
    }
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 2.1 GB exceeds iPhone Safari 683 MiB and 1 GiB maxBufferSize, fits 2 GiB (2,147,483,648 B) desktop WebGPU limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: desktop 8 GB with 2 GiB WebGPU buffer is comfortable; 4 GB mobile is not.
    const desktop8gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemoryGb: 4,
      isMobile: true,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).not.toBe("comfortable");
  });
});
