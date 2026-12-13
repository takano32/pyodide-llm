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

const MODEL_ID = "hf-spark-x2.5-4b-thinking";
const EXPECTED_WEIGHTS_REPO = "XHToken/Spark-X2.5-4B-GGUF";
const EXPECTED_WEIGHTS_REV = "9826e0be84e6e6e8b9668abc91421109a1df1e2d";
const EXPECTED_ORIGINAL_REPO = "XHToken/Spark-X2.5-4B";
const EXPECTED_VOCAB_REV = "0bcb35678590218655dff3765b9e61c83b35e9c4";
const EXPECTED_DOWNLOAD = 4_375_021_152;
const EXPECTED_CONVERTED = 4_600_000_000;
const EXPECTED_TEMPLATE =
  "<|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>{prompt}<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>";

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

describe("T2507: catalog model hf-spark-x2.5-4b-thinking (Spark-X2.5 4B (thinking)) audit", () => {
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
    expect(entry.name).toBe("Spark-X2.5 4B (thinking)");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.thinks).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("spark-x2.5");
    expect(entry.architecture).toBe("qwen3");
    expect(entry.params_b).toBe(4.0);
    expect(entry.context_length).toBe(32768);
    expect(entry.shares).toEqual(["hf-spark-x2.5-4b-thinking", "hf-spark-x2.5-4b"]);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, thinking/gguf tags, and desktop-gpu class.
    expect(indexItem.name).toBe(entry.name);
    expect(indexItem.group).toBe("hf");
    expect(indexItem.japanese).toBe(true);
    expect(indexItem.thinking).toBe(true);
    expect(indexItem.vision).toBe(false);
    expect(indexItem.download).toBe(EXPECTED_DOWNLOAD);
    expect(indexItem.tags).toEqual(["japanese", "thinking", "gguf"]);
    expect(indexItem.deviceClass).toBe("desktop-gpu");
    expect(deviceClassOf(indexItem.download)).toBe("desktop-gpu");

    // Raw catalog matches generated recipe fields verbatim.
    expect(rawModel.name).toBe(entry.name);
    expect(rawModel.group).toBe("hf");
    expect(rawModel.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(rawModel.download).toBe(EXPECTED_DOWNLOAD);
    expect(rawModel.converted).toBe(recipe.converted);
    expect(rawModel.thinks).toBe(true);
    expect(rawModel.family).toBe("spark-x2.5");
    expect(rawModel.architecture).toBe("qwen3");
    expect(rawModel.params_b).toBe(4.0);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed GB sizes and desktop/64-bit browser hints align with download (~4.4 GB) and int8 (4.6 GB).
    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("4.4");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("4.6");
    expect(entry.note).toContain("4.4 GB (GGUF)");
    expect(entry.note).toContain("int8 4.6 GB");
    expect(entry.note).toContain("desktop only");
    expect(entry.note).toContain("Chrome and Firefox");
  });

  it("uses pinned GGUF and vocabulary Hugging Face repos, 40-char commit SHAs, and valid HTTPS resolve URLs", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: "Spark-X2.5-4B-Q8_0.gguf",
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
      `/XHToken/Spark-X2.5-4B-GGUF/resolve/${EXPECTED_WEIGHTS_REV}/Spark-X2.5-4B-Q8_0.gguf`,
    );

    const vocabUrl = new URL(
      `https://huggingface.co/${entry.hf.vocabulary.repo}/resolve/${entry.hf.vocabulary.revision}/${entry.hf.vocabulary.tokenizer}`,
    );
    expect(vocabUrl.protocol).toBe("https:");
    expect(vocabUrl.hostname).toBe("huggingface.co");
    expect(vocabUrl.pathname).toBe(
      `/XHToken/Spark-X2.5-4B/resolve/${EXPECTED_VOCAB_REV}/tokenizer.json`,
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

    // Picker metadata identifies source repo, license, iFLYTEK maker, and Spark-X2.5 family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe("Apache License 2.0");
    expect(meta.makerId).toBe("iflytek");
    expect(meta.familyId).toBe("spark-x2.5");
  });

  it("configures Spark-X2.5 BOS/stop/special tokens, thinking budget, and open-<think> chat template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 0,
      stop_tokens: [0, 1],
      specials: [
        "<｜start▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "</tool_response>",
        "<tool_response>",
        "<|Developer|>",
        "<｜fim▁begin｜>",
        "</arg_value>",
        "</tool_call>",
        "<｜fim▁hole｜>",
        "<arg_value>",
        "<tool_call>",
        "<｜fim▁end｜>",
        "</arg_key>",
        "<|System|>",
        "<arg_key>",
        "</think>",
        "<System>",
        "<|Tool|>",
        "<|User|>",
        "<think>",
        "<|Bot|>",
        "<User>",
        "<Bot>",
        "<unk>",
      ],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 1,
      topp: 0.95,
      repetition_penalty: 1,
      thinking: 3584,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // Thinking template opens <think> without pre-closing it so the model reasons before answering.
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toBe(
      `<|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>${entry.prompt}<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|><think>`,
    );
    expect(rendered.endsWith("<think>")).toBe(true);
    expect(rendered).not.toContain("</think>");
  });

  it("enforces download prompt, desktop-only + 64-bit browser requirement (>4 GiB), and 8 GB / >4 GiB WebGPU tier", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 4.38 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded int8 footprint is 4.6 GB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 4,600 MB + 300 MB PAGE_MEMORY = 4,900 MB > 2 GiB half-budget on 4 GB -> warns & uses int6 on 1/2/4 GB.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(4_900_000_000);
    for (const memGb of [1, 2, 4]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("4,900 MB");
      expect(weightsFor(entry, null, memGb)).toBe("int6");
    }

    // 8 GB (cap) and unknown memory: fits cleanly (4.9 GB <= 8 GiB) with worker default dtype.
    for (const memGb of [8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    expect(weightsFor(entry, "6", 8)).toBe("int6");
    expect(weightsFor(entry, "8", 8)).toBe("int8");

    // Exceeds 4 GiB (2**32 = 4,294,967,296) -> requires desktop + Chrome/Firefox (64-bit WASM memory).
    expect(EXPECTED_CONVERTED).toBeGreaterThan(2 ** 32);
    expect(devicesOf(entry)).toEqual(["desktop only", "Chrome and Firefox"]);
    expect(requiredMemoryGb(entry)).toBe(8);

    // 4.6 GB exceeds mobile Safari (683 MiB) and 4 GiB maxBufferSize, but fits 8 GiB desktop adapters.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 4 * 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 8 * 1024 * 1024 * 1024)).toBe(false);

    // Compatibility assessment across device profiles.
    for (const memGb of [1, 2, 4]) {
      const constrained = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(constrained.level).toBe("exceeds");
    }

    const desktop8gb4gBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 4 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb4gBuffer.level).toBe("heavy");
    expect(desktop8gb4gBuffer.bufferWarning).toContain("maxBufferSize");
    expect(desktop8gb4gBuffer.alternativeId).toBeDefined();

    const desktop8gb8gBuffer = assessCompatibility(entry, {
      deviceMemory: 8,
      hasWebGpu: true,
      maxBufferSize: 8 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb8gBuffer.level).toBe("comfortable");
  });
});
