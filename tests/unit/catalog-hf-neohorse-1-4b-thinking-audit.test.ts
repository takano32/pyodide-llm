// T2514: Audit & regression tests for catalog model `hf-neohorse-1-4b-thinking`
// (TokenRhythm NeoHorse-1 4B (thinking)) — split catalog consistency, pinned GGUF &
// vocabulary HF URLs, Apache License 2.0 attribution, thinking mode/template/specials/
// cache-sharing config, and desktop/Chrome-Firefox memory & WebGPU buffer limits.

import fs from "node:fs";
import path from "node:path";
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
import { entryOf, MODELS, sourceOf, sources } from "../../src/models/listed.ts";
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
const MODEL_ID = "hf-neohorse-1-4b-thinking";
const SIBLING_ID = "hf-neohorse-1-4b";
const EXPECTED_DOWNLOAD_BYTES = 4_482_403_072;
const EXPECTED_CONVERTED_BYTES = 4_700_000_000;
const EXPECTED_ORIGINAL_REPO = "TokenRhythm/NeoHorse-1-4B";
const EXPECTED_GGUF_REPO = "TokenRhythm/NeoHorse-1-4B-GGUF";
const EXPECTED_GGUF_REVISION = "3c5d58ca82e580b5b0b3ce6eeffd34ac7d0fd95a";
const EXPECTED_VOCAB_REVISION = "56f0584bb40578a2c33b1b40a08ccd17243ad710";
const EXPECTED_WEIGHTS = "NeoHorse-1-4B-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Apache License 2.0";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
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

describe("T2514: catalog model hf-neohorse-1-4b-thinking (TokenRhythm NeoHorse-1 4B (thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === MODEL_ID);
  const raw = loadRawCatalogModel(MODEL_ID);

  it("matches across catalog/models.json, split generated artifacts, and sibling sharing metadata", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(MODELS.some((m) => m.id === MODEL_ID)).toBe(true);
    expect(entryOf(MODEL_ID)).toEqual(entry);
    expect(entry.id).toBe(MODEL_ID);
    expect(entry.name).toBe("TokenRhythm NeoHorse-1 4B (thinking)");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.group).toBe("hf");
    expect(indexItem.group).toBe("hf");
    expect(CATALOG_GROUPS.hf).toBe("From Hugging Face, converted in this browser");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(entry.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.family).toBe("neohorse-1");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);
    const sibling = loadModelEntry(SIBLING_ID);
    expect(sibling).toBeDefined();
    expect(sibling?.hf).toEqual(entry.hf);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("4.5 GB (GGUF)");
    expect(entry.note).toContain("int8 4.7 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("resolves pinned Hugging Face GGUF weights and separate tokenizer.json URLs safely", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.checkpoint).toBeUndefined();
    expect(entry.tokenizer).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: EXPECTED_WEIGHTS,
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: EXPECTED_TOKENIZER,
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    const safeFilename = /^[A-Za-z0-9._-]+$/;

    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.weights).toMatch(/\.gguf$/);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${EXPECTED_WEIGHTS}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${EXPECTED_WEIGHTS}`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${EXPECTED_TOKENIZER}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${EXPECTED_TOKENIZER}`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across both original and GGUF repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_ORIGINAL_REPO, EXPECTED_GGUF_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(raw.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(CATALOG_NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
      expect(CATALOG_LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const allSources = sources();
    const originalGroup = allSources.find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    const ggufGroup = allSources.find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(originalGroup?.license).toBe(EXPECTED_LICENSE);
    expect(originalGroup?.names).toContain("TokenRhythm NeoHorse-1 4B (thinking)");
    expect(ggufGroup?.license).toBe(EXPECTED_LICENSE);
    expect(ggufGroup?.names).toContain("TokenRhythm NeoHorse-1 4B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("tokenrhythm");
    expect(pickerMeta.familyId).toBe("neohorse-1");
  });

  it("configures thinking budget, Qwen3-compatible special tokens, and trimmed thinking template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf?.vocabulary?.tokenizer).toBe(EXPECTED_TOKENIZER);
    expect(entry.conversion).toEqual({});
    expect(entry.options?.bos).toBe(248045);
    expect(entry.options?.stop_tokens).toEqual([248044, 248045, 248046]);
    expect(entry.options?.specials).toContain("<think>");
    expect(entry.options?.specials).toContain("</think>");
    expect(entry.options?.specials).toContain("<|im_start|>");
    expect(entry.options?.specials).toContain("<|im_end|>");
    expect(entry.options?.specials).toHaveLength(14);

    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    expect(entry.template).toBe("user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n");
    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
  });

  it("enforces download prompt, desktop/Chrome-Firefox tier, <=4 GB warning/int6 fallback, and WebGPU buffer guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(
      modelBytes({ ...entry, conversion: { dtype: "int6" } }, true),
    ).toBeCloseTo(EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT, 0);

    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // 4,700 MB + 300 MB PAGE_MEMORY = 5,000 MB -> warns & downshifts to int6 on 1/2/4 GB.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBe(5_000_000_000);
    for (const lowGb of [1, 2, 4]) {
      expect(fits(entry, lowGb, true)).toBe(false);
      expect(memoryWarning(entry, lowGb)).toContain("5,000 MB");
      expect(weightsFor(entry, null, lowGb)).toBe("int6");
    }

    for (const memGb of [8, 16, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 ** 3)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 ** 3)).toBe(false);

    for (const lowGb of [1, 2, 4]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: lowGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

    const desktop8gb4gibBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 ** 3,
    });
    expect(desktop8gb4gibBuffer.level).toBe("heavy");
    expect(desktop8gb4gibBuffer.bufferWarning).toContain("maxBufferSize");

    const desktop8gb8gibBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 ** 3,
    });
    expect(desktop8gb8gibBuffer.level).toBe("comfortable");
  });
});
