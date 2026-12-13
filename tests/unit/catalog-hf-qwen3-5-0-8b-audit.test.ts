import { readFileSync } from "node:fs";
import { resolve } from "node:path";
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
  UNASKED_BYTES,
  weightsFor,
} from "../../src/models/memory.ts";
import { assessCompatibility, deviceClassOf, normalizeModelMeta } from "../../src/models/picker-meta.ts";

const MODEL_ID = "hf-qwen3.5-0.8b";
const EXPECTED_WEIGHTS_REPO = "unsloth/Qwen3.5-0.8B-GGUF";
const EXPECTED_WEIGHTS_REV = "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0";
const EXPECTED_ORIGINAL_REPO = "Qwen/Qwen3.5-0.8B";
const EXPECTED_VOCAB_REV = "2fc06364715b967f1860aea9cf38778875588b17";
const EXPECTED_DOWNLOAD = 811_843_840;
const EXPECTED_CONVERTED = 850_000_000;
const EXPECTED_TEMPLATE = "user\n{prompt:trim}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface RawCatalog {
  models: Record<string, unknown>[];
  licenses: Record<string, unknown>;
}

function readRawCatalog(): RawCatalog {
  const raw: unknown = JSON.parse(readFileSync(resolve(process.cwd(), "catalog/models.json"), "utf8"));
  if (!isRecord(raw) || !Array.isArray(raw.models) || !isRecord(raw.licenses)) {
    throw new Error("Unexpected catalog/models.json top-level schema");
  }
  const models: Record<string, unknown>[] = [];
  for (const item of raw.models) {
    if (isRecord(item)) models.push(item);
  }
  return { models, licenses: raw.licenses };
}

describe("T2437: catalog model hf-qwen3.5-0.8b (Alibaba Qwen3.5 0.8B (no thinking)) audit", () => {
  const entry = loadModelEntry(MODEL_ID);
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
    expect(entry.name).toBe("Alibaba Qwen3.5 0.8B (no thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("qwen3.5");
    expect(entry.architecture).toBe("qwen3_5");
    expect(entry.params_b).toBe(0.8);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual(["hf-qwen3.5-0.8b-thinking", "hf-qwen3.5-0.8b"]);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, GGUF tag, non-thinking flag, and device class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.deviceClass).toBe("android-8gb");
    expect(deviceClassOf(indexItem.download)).toBe("android-8gb");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe("qwen3.5");
    expect(rawModel.architecture).toBe("qwen3_5");
    expect(rawModel.params_b).toBe(0.8);
    expect(rawModel.context_length).toBe(131072);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed MB sizes in note align with download (812 MB GGUF) and int8 converted (850 MB) bytes.
    expect(Math.round(EXPECTED_DOWNLOAD / 1e6)).toBe(812);
    expect(Math.round(EXPECTED_CONVERTED / 1e6)).toBe(850);
    expect(entry.note).toContain("812 MB (GGUF)");
    expect(entry.note).toContain("int8 850 MB");
  });

  it("uses pinned GGUF and vocabulary Hugging Face repos, 40-char commit SHAs, and valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: "Qwen3.5-0.8B-Q8_0.gguf",
      vocabulary: {
        repo: EXPECTED_ORIGINAL_REPO,
        revision: EXPECTED_VOCAB_REV,
        tokenizer: "tokenizer.json",
      },
    });
    if (!entry.hf || !entry.hf.vocabulary) return;

    // Repository identifiers and pinned 40-char commit SHAs.
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(entry.hf.vocabulary.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.vocabulary.revision).toMatch(/^[0-9a-f]{40}$/);

    // Relative filenames are safe and build valid HTTPS Hugging Face resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/unsloth/Qwen3.5-0.8B-GGUF/resolve/${EXPECTED_WEIGHTS_REV}/Qwen3.5-0.8B-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/Qwen/Qwen3.5-0.8B/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("declares consistent Apache License 2.0 attribution for both original and GGUF repos and picker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe("Apache License 2.0");
      expect(CATALOG_RECIPES.licenses[repo]).toBe("Apache License 2.0");
      expect(rawCatalog.licenses[repo]).toBe("Apache License 2.0");
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe("Apache License 2.0");
      const expectedLabel =
        repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    // Picker metadata identifies source repo, license, maker, and family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe("Apache License 2.0");
    expect(meta.makerId).toBe("alibaba");
    expect(meta.familyId).toBe("qwen3.5");
  });

  it("configures Qwen3.5 BOS/stop/special tokens, sampling defaults, and no-thinking chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 248045,
      stop_tokens: [248044, 248045, 248046],
      specials: [
        "</tool_response>",
        "<tool_response>",
        "<|fim_middle|>",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|repo_name|>",
        "</tool_call>",
        "<|file_sep|>",
        "<|im_start|>",
        "<tool_call>",
        "<|fim_pad|>",
        "<|im_end|>",
        "</think>",
        "<think>",
      ],
    });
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
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // No-thinking template trims surrounding whitespace and pre-closes an empty <think> block.
    const rendered = filled(entry.template ?? "", `  ${entry.prompt}\n`);
    expect(rendered).toBe(
      `user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`,
    );
  });

  it("enforces download prompt, 1–2 GB int6 fallback/warning, 4 GB+ fit, and mobile WebGPU maxBufferSize guard", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 812 MB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded int8 footprint is 850 MB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 1 GB and 2 GB devices: 850 MB + 300 MB PAGE_MEMORY = 1,150 MB > 1 GiB half-budget -> warns & uses int6.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBeGreaterThan(1024 * 1024 * 1024);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("1,150 MB");
      expect(weightsFor(entry, null, memGb)).toBe("int6");
    }

    // 4 GB, 8 GB, and unknown memory: fits cleanly with worker default dtype.
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    // 850 MB exceeds iPhone Safari 683 MiB WebGPU maxBufferSize, but fits 1 GiB desktop/Android adapters.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(false);

    // Compatibility assessment: 1 GB exceeds, 2 GB heavy, 4 GB mobile Safari flags GPU buffer limit, 8 GB comfortable.
    const lowRam1gb = assessCompatibility(entry, {
      deviceMemory: 1,
      hasWebGpu: false,
    });
    expect(lowRam1gb.level).toBe("exceeds");

    const lowRam2gb = assessCompatibility(entry, {
      deviceMemory: 2,
      hasWebGpu: false,
    });
    expect(lowRam2gb.level).toBe("heavy");

    const mobileSafari = assessCompatibility(entry, {
      deviceMemory: 4,
      hasWebGpu: true,
      maxBufferSize: MOBILE_MAX_BUFFER_BYTES,
    });
    expect(mobileSafari.level).toBe("heavy");
    expect(mobileSafari.bufferWarning).toContain("maxBufferSize");
    expect(mobileSafari.alternativeId).toBeDefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");
  });
});
