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

const MODEL_ID = "hf-granite-4.2-3b";
const EXPECTED_WEIGHTS_REPO = "ibm-granite/granite-4.2-3b-GGUF";
const EXPECTED_WEIGHTS_REV = "c40945d71cd90f249a56985e8155551a9188dc30";
const EXPECTED_ORIGINAL_REPO = "ibm-granite/granite-4.2-3b";
const EXPECTED_VOCAB_REV = "e459acceac81e5fe67c07d9cfc72329a332e7eb1";
const EXPECTED_DOWNLOAD = 3_892_651_552;
const EXPECTED_CONVERTED = 4_100_000_000;
const EXPECTED_TEMPLATE =
  "system\n<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>";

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

describe("T2497: catalog model hf-granite-4.2-3b (IBM Granite 4.2 3B (no thinking)) audit", () => {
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
    expect(entry.name).toBe("IBM Granite 4.2 3B (no thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("granite");
    expect(entry.architecture).toBe("granite");
    expect(entry.params_b).toBe(3.0);
    expect(entry.context_length).toBe(131072);
    expect(entry.shares).toEqual(["hf-granite-4.2-3b-thinking", "hf-granite-4.2-3b"]);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, GGUF tag, non-thinking flag, and desktop-gpu class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(false);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.family).toBe("granite");
    expect(rawModel.architecture).toBe("granite");
    expect(rawModel.params_b).toBe(3.0);
    expect(rawModel.context_length).toBe(131072);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed GB sizes and desktop-only hint align with download (~3.9 GB GGUF) and int8 (4.1 GB).
    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("3.9");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("4.1");
    expect(entry.note).toContain("3.9 GB (GGUF)");
    expect(entry.note).toContain("int8 4.1 GB");
    expect(entry.note).toContain("desktop only");
  });

  it("uses pinned GGUF and vocabulary Hugging Face repos, 40-char commit SHAs, and valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: "granite-4.2-3b-Q8_0.gguf",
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

    // Safe relative filenames build valid HTTPS Hugging Face resolve URLs.
    const safeFilename = /^[A-Za-z0-9._-]+$/;
    expect(entry.hf.weights).toMatch(safeFilename);
    expect(entry.hf.vocabulary.tokenizer).toMatch(safeFilename);

    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/ibm-granite/granite-4.2-3b-GGUF/resolve/${EXPECTED_WEIGHTS_REV}/granite-4.2-3b-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/ibm-granite/granite-4.2-3b/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
    );
  });

  it("declares consistent Apache License 2.0 attribution for both repos and picker metadata", () => {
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

    // Picker metadata identifies source repo, license, IBM maker, and Granite family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe("Apache License 2.0");
    expect(meta.makerId).toBe("ibm");
    expect(meta.familyId).toBe("granite");
  });

  it("configures Granite BOS/stop/special tokens, sampling defaults, and no-thinking chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 100256,
      stop_tokens: [100256, 100257, 100283],
      specials: [
        "</tool_response>",
        "<tool_response>",
        "<|fim_middle|>",
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "</tool_call>",
        "<|filename|>",
        "<|im_start|>",
        "<|reponame|>",
        "<tool_call>",
        "<|fim_pad|>",
        "<|im_end|>",
        "</think>",
        "<think>",
      ],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // No-thinking template embeds prompt verbatim and pre-closes an empty <think></think> block.
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `system\n<|im_end|>\n<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>`,
    );
  });

  it("enforces download prompt, desktop-only 8 GB tier, 1–4 GB int6 fallback/warning, and 4 GiB WebGPU buffer tier", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 3.89 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded int8 footprint is 4.1 GB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 4,100 MB + 300 MB PAGE_MEMORY = 4,400 MB > 2 GiB half-budget on 4 GB -> warns & uses int6 on 1/2/4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(4_400_000_000);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("4,400 MB");
      expect(weightsFor(entry, null, memGb)).toBe("int6");
    }

    // 8 GB (cap) and unknown memory: fits cleanly (4.4 GB <= 8 GiB) with worker default dtype.
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 8)).toBe("int8");

    // Classified as desktop-only (8 GB tier); 4.1 GB stays under 4 GiB (4,294,967,296) so Chrome/Firefox tag is omitted.
    expect(devicesOf(entry)).toEqual(["desktop only"]);
    expect(requiredMemoryGb(entry)).toBe(8);

    // 4.1 GB exceeds mobile Safari (683 MiB) and 2 GiB maxBufferSize, but fits 4 GiB desktop adapters.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024)).toBe(false);

    // Compatibility assessment across device profiles (4.4 GB footprint exceeds 1/2/4 GB devices).
    for (const memGb of [1, 2, 4]) {
      const constrained = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(constrained.level).toBe("exceeds");
    }

    const desktop8gbLowBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8gbLowBuffer.level).toBe("heavy");
    expect(desktop8gbLowBuffer.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gbLowBuffer.alternativeId).toBeDefined();

    const desktop8gb = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");
  });
});
