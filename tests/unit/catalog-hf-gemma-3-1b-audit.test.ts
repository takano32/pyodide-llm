// T2446: Audit & regression tests for catalog model `hf-gemma-3-1b` (Google Gemma 3 1B) —
// split catalog consistency, Hugging Face GGUF & vocabulary fetch URLs, Gemma Terms of Use attribution & notice,
// byte estimates, tokenizer/template/generation config, and device compatibility.

import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CATALOG_INDEX, CATALOG_RECIPES, loadModelEntry } from "../../src/models/catalog.ts";
import { filled } from "../../src/models/filled.ts";
import { LICENSES, NOTICES } from "../../src/models/licenses.ts";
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
const EXPECTED_DOWNLOAD_BYTES = 1_069_306_400;
const EXPECTED_CONVERTED_BYTES = 1_100_000_000;
const EXPECTED_GGUF_REPO = "unsloth/gemma-3-1b-it-GGUF";
const EXPECTED_GGUF_REVISION = "f0b45be0aac41bd6a100a4b5734cad5f67255bfb";
const EXPECTED_VOCAB_REPO = "unsloth/gemma-3-1b-it";
const EXPECTED_VOCAB_REVISION = "5b11413a10db4e486ef16a20101fd028f8f2499c";
const EXPECTED_ORIGINAL_REPO = "google/gemma-3-1b-it";
const EXPECTED_GEMMA_NOTICE =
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

describe("T2446: catalog model hf-gemma-3-1b (Google Gemma 3 1B) audit", () => {
  const entry = loadModelEntry("hf-gemma-3-1b");
  const indexItem = CATALOG_INDEX.models.find((m) => m.id === "hf-gemma-3-1b");
  const raw = loadRawCatalogModel("hf-gemma-3-1b");

  it("matches across catalog/models.json, split generated artifacts, and runtime loaders", () => {
    expect(entry).toBeDefined();
    expect(indexItem).toBeDefined();
    if (!entry || !indexItem) return;

    expect(entryOf("hf-gemma-3-1b")).toEqual(entry);
    expect(entry.id).toBe("hf-gemma-3-1b");
    expect(entry.name).toBe("Google Gemma 3 1B");
    expect(entry.group).toBe("hf");
    expect(entry.japanese).toBe(true);
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);

    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    expect(entry.family).toBe("gemma-3");
    expect(entry.architecture).toBe("gemma3");
    expect(entry.params_b).toBe(1.0);
    expect(entry.context_length).toBe(32768);

    // Source catalog/models.json stays in sync with generated index & recipes.
    expect(raw.model.name).toBe(entry.name);
    expect(raw.model.group).toBe("hf");
    expect(raw.model.download).toBe(EXPECTED_DOWNLOAD_BYTES);
    expect(raw.model.converted).toBe(EXPECTED_CONVERTED_BYTES);
    expect(raw.model.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(raw.model.note).toBe(indexItem.note);
    expect(entry.note).toContain("1.1 GB (GGUF)");
    expect(entry.note).toContain("int8 1.1 GB");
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
      weights: "gemma-3-1b-it-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_VOCAB_REPO,
        revision: EXPECTED_VOCAB_REVISION,
        tokenizer: "tokenizer.json",
      },
    });
    expect(sourceOf(entry)).toBe(EXPECTED_GGUF_REPO);

    // All repo identifiers adhere to owner/repo format and revisions are 40-char commit SHAs.
    const repoPattern = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
    const shaPattern = /^[0-9a-f]{40}$/;
    expect(entry.hf?.repo).toMatch(repoPattern);
    expect(entry.hf?.revision).toMatch(shaPattern);
    expect(entry.hf?.vocabulary?.repo).toMatch(repoPattern);
    expect(entry.hf?.vocabulary?.revision).toMatch(shaPattern);
    expect(entry.original).toMatch(repoPattern);

    // Asset filenames contain no path traversal and build valid HTTPS resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf?.weights).toMatch(safeFilename);
    expect(entry.hf?.vocabulary?.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/${entry.hf?.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.pathname).toBe(
      `/${EXPECTED_GGUF_REPO}/resolve/${EXPECTED_GGUF_REVISION}/gemma-3-1b-it-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/${entry.hf?.vocabulary?.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.pathname).toBe(
      `/${EXPECTED_VOCAB_REPO}/resolve/${EXPECTED_VOCAB_REVISION}/tokenizer.json`,
    );
  });

  it("maintains consistent Gemma Terms of Use attribution and required notice across all three repos", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    for (const repo of [EXPECTED_GGUF_REPO, EXPECTED_VOCAB_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe("Gemma Terms of Use");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("Gemma Terms of Use");
      expect(raw.licenses[repo]).toBe("Gemma Terms of Use");
    }

    // Official Google repo carries the mandatory Gemma Terms of Use notice.
    expect(NOTICES[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);
    expect(CATALOG_RECIPES.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);
    expect(raw.notices[EXPECTED_ORIGINAL_REPO]).toBe(EXPECTED_GEMMA_NOTICE);

    const groupedOriginal = sources().find((item) => item.repo === EXPECTED_ORIGINAL_REPO);
    expect(groupedOriginal).toBeDefined();
    expect(groupedOriginal?.license).toBe("Gemma Terms of Use");
    expect(groupedOriginal?.notice).toBe(EXPECTED_GEMMA_NOTICE);
    expect(groupedOriginal?.names).toContain("Google Gemma 3 1B");

    const groupedGguf = sources().find((item) => item.repo === EXPECTED_GGUF_REPO);
    expect(groupedGguf).toBeDefined();
    expect(groupedGguf?.license).toBe("Gemma Terms of Use");
    expect(groupedGguf?.names).toContain("Google Gemma 3 1B (GGUF)");

    const groupedVocab = sources().find((item) => item.repo === EXPECTED_VOCAB_REPO);
    expect(groupedVocab).toBeDefined();
    expect(groupedVocab?.license).toBe("Gemma Terms of Use");
    expect(groupedVocab?.names).toContain("Google Gemma 3 1B (copy)");

    const pickerMeta = normalizeModelMeta(entry);
    expect(pickerMeta.sourceRepo).toBe(EXPECTED_GGUF_REPO);
    expect(pickerMeta.license).toBe("Gemma Terms of Use");
    expect(pickerMeta.makerId).toBe("google");
    expect(pickerMeta.familyId).toBe("gemma-3");
  });

  it("configures Gemma 3 stop tokens, sampling defaults, and prompt handling", () => {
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

    // Gemma 3 uses the model's tokenizer/built-in chat template rather than an inline catalog template string.
    expect(entry.template).toBeUndefined();
    expect(filled("{prompt}", entry.prompt)).toBe(entry.prompt);
    expect(filled("{prompt:trim}", `  ${entry.prompt}\n`)).toBe(entry.prompt);
  });

  it("enforces download confirmation, int6 auto-fallback on 2 GB devices, and WebGPU buffer bounds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // Download (~1.07 GB) exceeds 500 MB unasked ceiling, so the page confirms before fetching.
    expect(EXPECTED_DOWNLOAD_BYTES).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Byte estimates: int8 (1.1 GB) vs explicit int6 quantization.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED_BYTES);
    expect(modelBytes({ ...entry, conversion: { dtype: "int6" } })).toBeCloseTo(
      EXPECTED_CONVERTED_BYTES * SIX_OF_EIGHT,
      2,
    );

    // On 2 GB devices (1024 MiB half budget < 1.1 GB + 300 MB = 1.4 GB), weightsFor selects int6 automatically.
    expect(weightsFor(entry, null, 2)).toBe("int6");
    expect(weightsFor(entry, null, 4)).toBeUndefined();
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    // Memory fit boundaries: 1.4 GB exceeds 1 GB and 2 GB half budgets, fits 4 GB (2048 MiB) and above.
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    expect(EXPECTED_CONVERTED_BYTES + PAGE_MEMORY).toBeLessThan(2 * 1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("Google Gemma 3 1B");
    }
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);
    // 1.1 GB exceeds both iPhone Safari 683 MiB and 1 GiB maxBufferSize, fits 2 GiB desktop WebGPU limit.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // Picker compatibility assessment: desktop 8 GB with 2 GiB WebGPU buffer is comfortable; 2 GB mobile is not.
    const desktop8gb = assessCompatibility(entry, {
      deviceMemoryGb: 8,
      isMobile: false,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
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
