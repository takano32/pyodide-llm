// T2516: Audit & regression tests for catalog model `hf-agents-a1-4b-thinking`
// (Shanghai AI Lab Agents-A1 4B (thinking)) — split catalog consistency, Hugging Face GGUF &
// vocabulary fetch URLs, Apache 2.0 license attribution, byte estimates,
// Intern-A1 thinking template/tokenizer config, and 64-bit desktop-only device-fit judgment.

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
const MODEL_ID = "hf-agents-a1-4b-thinking";
const SIBLING_ID = "hf-agents-a1-4b";
const EXPECTED_DOWNLOAD = 4_482_404_032;
const EXPECTED_CONVERTED = 4_700_000_000;
const EXPECTED_ORIGINAL_REPO = "InternScience/Agents-A1-4B";
const EXPECTED_GGUF_REPO = "InternScience/Agents-A1-4B-Q8_0-GGUF";
const EXPECTED_GGUF_REV = "a5d63881e0ca8eee3c0f14663a5fa2a2c55e1b54";
const EXPECTED_VOCAB_REV = "945c40a4aa6f534d434a353207b8d42ecf7a5293";
const EXPECTED_WEIGHTS = "Agents-A1-4B-Q8_0.gguf";
const EXPECTED_TOKENIZER = "tokenizer.json";
const EXPECTED_LICENSE = "Apache License 2.0";
const FOUR_GIB_BYTES = 4 * 1024 * 1024 * 1024;
const EIGHT_GIB_BYTES = 8 * 1024 * 1024 * 1024;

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

describe("T2516: catalog model hf-agents-a1-4b-thinking (Shanghai AI Lab Agents-A1 4B (thinking)) audit", () => {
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
    expect(entry.name).toBe("Shanghai AI Lab Agents-A1 4B (thinking)");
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
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.shares).toEqual([MODEL_ID, SIBLING_ID]);
    expect(sibling.hf).toEqual(entry.hf);
    expect(entry.family).toBe("agents-a1");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4.0);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${(EXPECTED_DOWNLOAD / 1e9).toFixed(1)} GB (GGUF)`);
    expect(entry.note).toContain(`int8 ${(EXPECTED_CONVERTED / 1e9).toFixed(1)} GB`);
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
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
    expect(groupedOriginal?.names).toContain("Shanghai AI Lab Agents-A1 4B (thinking)");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe(EXPECTED_LICENSE);
    expect(groupedGguf?.names).toContain("Shanghai AI Lab Agents-A1 4B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe(EXPECTED_LICENSE);
    expect(pickerMeta.makerId).toBe("shanghai-ai-lab");
    expect(pickerMeta.familyId).toBe("agents-a1");
  });

  it("configures special tokens, thinking budget, and Intern-A1 open-<think> template", () => {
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
      temperature: 0.85,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Thinking template sets Intern-A1 system prompt, trims user input, and opens an unclosed <think> block.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template.startsWith("system\nYou are Intern-A1")).toBe(true);
    expect(entry.template).toContain("<|im_start|>user\n{prompt:trim}<|im_end|>\n");
    expect(entry.template.endsWith("<|im_start|>assistant\n<think>\n")).toBe(true);
    expect(entry.template).not.toContain("</think>");

    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toContain(`<|im_start|>user\n${entry.prompt}<|im_end|>\n`);
    expect(rendered.endsWith("<|im_start|>assistant\n<think>\n")).toBe(true);
    expect(rendered).not.toContain("{prompt");
  });

  it("enforces 64-bit desktop-only browser tier, int6 auto-fallback on <= 4 GB devices, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download (~4.48 GB) exceeds 500 MB unasked ceiling, so the page confirms before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (4.7 GB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED * SIX_OF_EIGHT,
      2,
    );

    // 4.7 GB exceeds 4 GiB (2^32) 32-bit Wasm address space, requiring 64-bit desktop browsers (Chrome and Firefox).
    expect(EXPECTED_CONVERTED).toBeGreaterThan(FOUR_GIB_BYTES);
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(FOUR_GIB_BYTES);
    expect(weightsFor(entry, null, 4)).toBe("int6");
    expect(weightsFor(entry, null, 8)).toBeUndefined();
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Shanghai AI Lab Agents-A1 4B (thinking)");
    }
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);
    // 4.7 GB exceeds iPhone Safari 683 MiB and 4 GiB maxBufferSize, fits 8 GiB WebGPU limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, FOUR_GIB_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, EIGHT_GIB_BYTES)).toBe(false);

    // Picker compatibility assessment: 8 GB desktop with 8 GiB WebGPU buffer is comfortable; 4 GB mobile exceeds.
    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: EIGHT_GIB_BYTES,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const mobile4gb = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile4gb.level).toBe("exceeds");
    expect(mobile4gb.bufferWarning).toBeDefined();
  });
});
