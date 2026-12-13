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

const MODEL_ID = "hf-tinyswallow-1.5b-instruct";
const EXPECTED_WEIGHTS_REPO = "SakanaAI/TinySwallow-1.5B-Instruct-GGUF";
const EXPECTED_WEIGHTS_REV = "38c003aaf8be9d17af11dece1fbabeb873c567fa";
const EXPECTED_ORIGINAL_REPO = "SakanaAI/TinySwallow-1.5B-Instruct";
const EXPECTED_DOWNLOAD = 1_646_573_920;
const EXPECTED_CONVERTED = 1_700_000_000;
const EXPECTED_LICENSE =
  "Apache License 2.0 (derived from Qwen), and the Gemma Terms of Use and Prohibited Use Policy (trained on Gemma data)";
const EXPECTED_TEMPLATE =
  "<|im_start|>system\nあなたは、Sakana AI株式会社が開発したTinySwallowです。小型ながら、誠実で優秀なアシスタントです。<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";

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

describe("T2457: catalog model hf-tinyswallow-1.5b-instruct (Sakana AI TinySwallow 1.5B Instruct) audit", () => {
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
    expect(entry.name).toBe("Sakana AI TinySwallow 1.5B Instruct");
    expect(entry.group).toBe("hf");
    expect(entry.original).toBe(EXPECTED_ORIGINAL_REPO);
    expect(entry.japanese).toBe(true);
    expect(entry.download).toBe(EXPECTED_DOWNLOAD);
    expect(entry.converted).toBe(EXPECTED_CONVERTED);
    expect(entry.family).toBe("tinyswallow");
    expect(entry.architecture).toBe("qwen2");
    expect(entry.params_b).toBe(1.5);
    expect(entry.context_length).toBe(32768);
    expect(entry.checkpoint).toBeUndefined();
    expect(entry.url).toBeUndefined();

    // Index metadata mirrors source catalog, GGUF tag, and device class.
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
    expect(rawModel.family).toBe("tinyswallow");
    expect(rawModel.architecture).toBe("qwen2");
    expect(rawModel.params_b).toBe(1.5);
    expect(rawModel.context_length).toBe(32768);
    expect(rawModel.note).toBe(indexItem.note);

    // Displayed GB sizes in note align with download (~1.6 GB GGUF) and int8 converted (1.7 GB) bytes.
    expect((EXPECTED_DOWNLOAD / 1e9).toFixed(1)).toBe("1.6");
    expect((EXPECTED_CONVERTED / 1e9).toFixed(1)).toBe("1.7");
    expect(entry.note).toContain("1.6 GB (GGUF)");
    expect(entry.note).toContain("int8 1.7 GB");
  });

  it("uses pinned self-contained GGUF Hugging Face repo, 40-char commit SHA, and valid HTTPS resolve URL", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.hf).toEqual({
      repo: EXPECTED_WEIGHTS_REPO,
      revision: EXPECTED_WEIGHTS_REV,
      weights: "tinyswallow-1.5b-instruct-q8_0.gguf",
    });
    if (!entry.hf) return;

    // Self-contained GGUF embeds its tokenizer (no separate vocabulary/tokenizer override).
    expect(entry.hf.vocabulary).toBeUndefined();
    expect(entry.hf.tokenizer).toBeUndefined();

    // Repository identifiers and pinned 40-char commit SHA.
    expect(sourceOf(entry)).toBe(EXPECTED_WEIGHTS_REPO);
    expect(entry.hf.repo).toMatch(/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/);
    expect(entry.hf.revision).toMatch(/^[0-9a-f]{40}$/);

    // Safe relative GGUF filename builds valid HTTPS Hugging Face resolve URL.
    expect(entry.hf.weights).toMatch(/^[A-Za-z0-9._-]+\.gguf$/);
    const weightsUrl = new URL(
      `https://huggingface.co/${entry.hf.repo}/resolve/${entry.hf.revision}/${entry.hf.weights}`,
    );
    expect(weightsUrl.protocol).toBe("https:");
    expect(weightsUrl.hostname).toBe("huggingface.co");
    expect(weightsUrl.pathname).toBe(
      `/SakanaAI/TinySwallow-1.5B-Instruct-GGUF/resolve/${EXPECTED_WEIGHTS_REV}/tinyswallow-1.5b-instruct-q8_0.gguf`,
    );

    const originalUrl = new URL(`https://huggingface.co/${EXPECTED_ORIGINAL_REPO}`);
    expect(originalUrl.protocol).toBe("https:");
    expect(originalUrl.pathname).toBe("/SakanaAI/TinySwallow-1.5B-Instruct");
  });

  it("declares consistent Apache 2.0 + Gemma Terms license attribution for both repos and picker metadata", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    const allSources = sources();
    for (const repo of [EXPECTED_WEIGHTS_REPO, EXPECTED_ORIGINAL_REPO]) {
      expect(LICENSES[repo]).toBe(EXPECTED_LICENSE);
      expect(CATALOG_RECIPES.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(rawCatalog.licenses[repo]).toBe(EXPECTED_LICENSE);
      expect(NOTICES[repo]).toBeUndefined();
      expect(LICENSE_TEXTS[repo]).toBeUndefined();

      const credit = allSources.find((s) => s.repo === repo);
      expect(credit).toBeDefined();
      expect(credit?.license).toBe(EXPECTED_LICENSE);
      const expectedLabel =
        repo === EXPECTED_WEIGHTS_REPO ? `${entry.name} (GGUF)` : entry.name;
      expect(credit?.names).toContain(expectedLabel);
    }

    // Picker metadata identifies source repo, license, maker, and family accurately.
    const meta = normalizeModelMeta(entry);
    expect(meta.sourceRepo).toBe(EXPECTED_WEIGHTS_REPO);
    expect(meta.license).toBe(EXPECTED_LICENSE);
    expect(meta.makerId).toBe("sakana-ai");
    expect(meta.familyId).toBe("tinyswallow");
  });

  it("configures Qwen2 BOS/stop tokens, Japanese sampling defaults, and ChatML system instruct template", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    expect(entry.conversion).toEqual({});
    expect(entry.options).toEqual({
      bos: 151643,
      stop_tokens: [151643, 151645],
    });
    expect(entry.generation).toEqual({
      steps: 0,
      temperature: 0.7,
      topp: 0.9,
      repetition_penalty: 1.1,
    });
    expect(entry.prompt).toBe("これからの流行りを3つ挙げてください。");
    expect(entry.placeholder).toContain("日本の首都");
    expect(entry.template).toBe(EXPECTED_TEMPLATE);

    // ChatML instruct template wraps the prompt with Sakana AI Japanese system prompt.
    const rendered = filled(entry.template ?? "", entry.prompt);
    expect(rendered).toContain("<|im_start|>system\nあなたは、Sakana AI株式会社が開発したTinySwallowです。");
    expect(rendered).toContain(`<|im_start|>user\n${entry.prompt}<|im_end|>\n<|im_start|>assistant\n`);
  });

  it("enforces download prompt, 1–2 GB int6 fallback/warning, 4 GB+ fit, and WebGPU maxBufferSize thresholds", () => {
    expect(entry).toBeDefined();
    if (!entry) return;

    // 1.65 GB HF download exceeds 500 MB threshold, so the UI prompts before fetching.
    expect(EXPECTED_DOWNLOAD).toBeGreaterThan(UNASKED_BYTES);
    expect(asksBefore(entry)).toBe(true);

    // Loaded int8 footprint is 1.7 GB regardless of OPFS persistence.
    expect(modelBytes(entry, true)).toBe(EXPECTED_CONVERTED);
    expect(modelBytes(entry, false)).toBe(EXPECTED_CONVERTED);

    // 1 GB and 2 GB devices: 1,700 MB + 300 MB PAGE_MEMORY = 2,000 MB > 1 GiB half-budget -> warns & uses int6.
    expect(EXPECTED_CONVERTED + PAGE_MEMORY).toBe(2_000_000_000);
    for (const memGb of [1, 2]) {
      expect(fits(entry, memGb, true)).toBe(false);
      expect(memoryWarning(entry, memGb)).toContain("2,000 MB");
      expect(weightsFor(entry, null, memGb)).toBe("int6");
    }

    // 4 GB, 8 GB, and unknown memory: fits cleanly (2.0 GB <= 2 GiB half-budget on 4 GB).
    for (const memGb of [4, 8, undefined]) {
      expect(fits(entry, memGb, true)).toBe(true);
      expect(fits(entry, memGb, false)).toBe(true);
      expect(memoryWarning(entry, memGb)).toBe("");
      expect(weightsFor(entry, null, memGb)).toBeUndefined();
    }
    expect(weightsFor(entry, "6", 4)).toBe("int6");
    expect(weightsFor(entry, "8", 4)).toBe("int8");

    expect(devicesOf(entry)).toEqual([]);
    expect(requiredMemoryGb(entry)).toBe(4);

    // 1.7 GB exceeds both mobile Safari (683 MiB) and 1 GiB WebGPU maxBufferSize, but fits 2 GiB adapters.
    expect(exceedsMaxBuffer(entry, MOBILE_MAX_BUFFER_BYTES)).toBe(true);
    expect(exceedsMaxBuffer(entry, 1024 * 1024 * 1024)).toBe(true);
    expect(exceedsMaxBuffer(entry, 2 * 1024 * 1024 * 1024)).toBe(false);

    // Compatibility assessment across device profiles (2.0 GB footprint exceeds 1–2 GB devices).
    for (const memGb of [1, 2]) {
      const lowRam = assessCompatibility(entry, {
        deviceMemory: memGb,
        hasWebGpu: false,
      });
      expect(lowRam.level).toBe("exceeds");
    }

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
      maxBufferSize: 2 * 1024 * 1024 * 1024,
    });
    expect(desktop8gb.level).toBe("comfortable");
  });
});
