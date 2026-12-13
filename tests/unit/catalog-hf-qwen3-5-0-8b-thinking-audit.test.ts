// T2436: Audit & regression tests for catalog model `hf-qwen3.5-0.8b-thinking` (Alibaba Qwen3.5 0.8B (thinking)) —
// split catalog consistency, Hugging Face GGUF & vocabulary fetch URLs, Apache 2.0 license attribution,
// byte estimates, thinking template/tokenizer/generation config, and device compatibility.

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
const EXPECTED_DOWNLOAD_BYTES = 811_843_840;
const EXPECTED_CONVERTED_BYTES = 850_000_000;
const EXPECTED_GGUF_REPO = "unsloth/Qwen3.5-0.8B-GGUF";
const EXPECTED_GGUF_REVISION = "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0";
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.5-0.8B";
const EXPECTED_VOCAB_REVISION = "2fc06364715b967f1860aea9cf38778875588b17";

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

describe("T2436: catalog model hf-qwen3.5-0.8b-thinking (Alibaba Qwen3.5 0.8B (thinking)) audit", () => {
  const entry = loadModelEntry("hf-qwen3.5-0.8b-thinking");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-qwen3.5-0.8b-thinking");
  const raw = loadRawCatalogModel("hf-qwen3.5-0.8b-thinking");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-qwen3.5-0.8b-thinking")).toEqual(entry);
    expect(entry.id).toBe("hf-qwen3.5-0.8b-thinking");
    expect(entry.name).toBe("Alibaba Qwen3.5 0.8B (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.shares).toEqual(["hf-qwen3.5-0.8b-thinking", "hf-qwen3.5-0.8b"]);
    expect(loadModelEntry("hf-qwen3.5-0.8b")).toBeDefined();

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(131072);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.thinks).toBe(true);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain(`${Math.round(EXPECTED_DOWNLOAD_BYTES / 1e6)} MB (GGUF)`);
    expect(entry.note).toContain(`int8 ${Math.round(EXPECTED_CONVERTED_BYTES / 1e6)} MB`);
  });

  it("resolves valid Hugging Face GGUF & vocabulary repositories, pinned revisions, and asset URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // HF-hosted GGUF model uses `hf` with separate `vocabulary` repo (no site `checkpoint` / `url`).
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();
    expect(entry.hf).toEqual({
      repo: EXPECTED_GGUF_REPO,
      revision: EXPECTED_GGUF_REVISION,
      weights: "Qwen3.5-0.8B-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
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

    // Asset filenames contain no path traversal and build valid HTTPS resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/Qwen3.5-0.8B-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_ORIGINAL_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
    );
  });

  it("maintains consistent Apache License 2.0 attribution across GGUF and original repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe("Apache License 2.0");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
      expect(raw.licenses[repo]).toBe("Apache License 2.0");
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();
    }

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe("Apache License 2.0");
    expect(groupedOriginal?.names).toContain("Alibaba Qwen3.5 0.8B (thinking)");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe("Apache License 2.0");
    expect(groupedGguf?.names).toContain("Alibaba Qwen3.5 0.8B (thinking) (GGUF)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe("Apache License 2.0");
    expect(pickerMeta.makerId).toBe("alibaba");
    expect(pickerMeta.familyId).toBe("qwen3.5");
  });

  it("configures Qwen3.5 special tokens, thinking budget, and open-<think> chat template", () => {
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
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      top_k: 20,
      presence_penalty: 1.5,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");

    // Thinking template trims user prompt and opens an unclosed <think> block for chain-of-thought.
    expect(entry.template).toBeDefined();
    if (!entry.template) return;
    expect(entry.template).toContain("{prompt:trim}<|im_end|>");
    expect(entry.template.endsWith("<|im_start|>assistant\n<think>\n")).toBe(true);

    const rendered = filled(entry.template, `  ${entry.prompt}\n`);
    expect(rendered).toBe(`user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n`);
    expect(rendered).not.toContain("{prompt");
  });

  it("enforces download confirmation, int6 auto-fallback on 2 GB devices, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download (812 MB) exceeds 500 MB unasked ceiling, so the page confirms before fetching.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (850 MB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      2,
    );

    // On 2 GB devices (1024 MiB half budget < 850 MB + 300 MB = 1150 MB), weightsFor selects int6 automatically.
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // Memory fit boundaries: 1150 MB exceeds 1 GB and 2 GB half budgets, fits 4 GB (2048 MiB) and above.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Alibaba Qwen3.5 0.8B (thinking)");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 850 MB exceeds iPhone Safari 683 MiB maxBufferSize, but fits 1 GiB desktop WebGPU limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: desktop 8 GB is comfortable, while mobile with 683 MiB WebGPU buffer flags limitation.
    const desktop8gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");

    const mobile2gb = assessCompatibility(entry, {
      deviceMemoryGb: 2,
      isMobile: true,
      hasWebGpu: false,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobile2gb.level).not.toBe("comfortable");
  });
});
