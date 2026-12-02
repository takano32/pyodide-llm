// src/models/picker-meta.ts (T800.1): normalized model picker metadata, family grouping,
// device compatibility assessment, and pure filtering/sorting helpers.
import type { Entry } from "./builders.ts";
import { LICENSES } from "./licenses.ts";
import { DEFAULT_MODEL, MODELS, sourceOf } from "./listed.ts";
import {
  DEVICE_MEMORY_CAP,
  PAGE_MEMORY,
  asksBefore,
  fits,
  memoryWarning,
  modelBytes,
} from "./memory.ts";

export type PickerTag = "japanese" | "thinking" | "vision" | "translation" | "judge" | "site";
export type SizeBand = "tiny" | "small" | "medium" | "large";
export type CompatibilityLevel = "comfortable" | "heavy" | "exceeds";
export type PickerSort = "recommended" | "size-asc" | "size-desc" | "name";
export type RecommendedKind =
  | "default"
  | "lightweight"
  | "japanese"
  | "thinking"
  | "translation"
  | "vision";

export interface DeviceEnv {
  readonly deviceMemory?: number;
  readonly hasWebGpu?: boolean;
  readonly keeps?: boolean;
}

export interface CompatibilityAssessment {
  readonly level: CompatibilityLevel;
  readonly label: string;
  readonly reason: string;
  readonly estimatedMemoryBytes: number;
  readonly backendHint: string;
}

export interface PickerModelMeta {
  readonly entry: Entry;
  readonly id: string;
  readonly name: string;
  readonly note: string;
  readonly group: "site" | "original" | "hf";
  readonly familyId: string;
  readonly familyLabel: string;
  readonly variantLabel: string;
  readonly tags: readonly PickerTag[];
  readonly downloadBytes: number;
  readonly modelMemoryBytes: number | undefined;
  readonly estimatedMemoryBytes: number;
  readonly sizeBand: SizeBand;
  readonly recommended: RecommendedKind | undefined;
  readonly license: string;
  readonly sourceRepo: string;
  readonly asksBefore: boolean;
  readonly searchText: string;
}

export interface ModelFamilyGroup {
  readonly familyId: string;
  readonly familyLabel: string;
  readonly models: readonly PickerModelMeta[];
  readonly tags: readonly PickerTag[];
  readonly minDownloadBytes: number;
  readonly maxDownloadBytes: number;
}

export interface PickerFilterOptions {
  readonly query?: string;
  readonly tags?: readonly PickerTag[];
  readonly sizeBands?: readonly SizeBand[];
  readonly worksOnly?: boolean;
  readonly keptOnly?: boolean;
  readonly keptIds?: ReadonlySet<string>;
  readonly sort?: PickerSort;
}

const RECOMMENDED_MAP: Readonly<Record<string, RecommendedKind>> = {
  [DEFAULT_MODEL.id]: "default",
  "tiny-lm": "lightweight",
  "hf-shisa-v2.1c-lfm2-350m-q4": "japanese",
  "hf-qwen3-0.6b-thinking": "thinking",
  "firefox-en-ja": "translation",
  "hf-plamo-3-translate-0.8b": "translation",
  "hf-gemma-4-e2b": "vision",
};

const FAMILY_RULES: readonly { readonly pattern: RegExp; readonly id: string; readonly label: string }[] = [
  { pattern: /\bTinyStories\b/i, id: "tinystories", label: "TinyStories" },
  { pattern: /\bFirefox Translations\b/i, id: "firefox-translations", label: "Mozilla Firefox Translations" },
  { pattern: /\btiny-lm\b/i, id: "tiny-lm", label: "SB Intuitions tiny-lm" },
  { pattern: /\bShisa V2\.1c LFM2\b/i, id: "shisa-v2.1c-lfm2", label: "Shisa V2.1c LFM2" },
  { pattern: /\bShisa\b/i, id: "shisa", label: "Shisa" },
  { pattern: /\bTernary Bonsai\b/i, id: "ternary-bonsai", label: "Prism ML Ternary Bonsai" },
  { pattern: /\bBonsai\b/i, id: "bonsai", label: "Prism ML Bonsai" },
  { pattern: /\bPLaMo 3 Translate\b/i, id: "plamo-3-translate", label: "PFN PLaMo 3 Translate" },
  { pattern: /\bPLaMo 3\b/i, id: "plamo-3", label: "PFN PLaMo 3" },
  { pattern: /\bPLaMo 2\b/i, id: "plamo-2", label: "PFN PLaMo 2" },
  { pattern: /\bPLaMo\b/i, id: "plamo", label: "PFN PLaMo" },
  { pattern: /\bLFM2\.5\b/i, id: "lfm2.5", label: "Liquid AI LFM2.5" },
  { pattern: /\bLFM2\b/i, id: "lfm2", label: "Liquid AI LFM2" },
  { pattern: /\bGemma 4\b/i, id: "gemma-4", label: "Google Gemma 4" },
  { pattern: /\bGemma 3n\b/i, id: "gemma-3n", label: "Google Gemma 3n" },
  { pattern: /\bGemma 3\b/i, id: "gemma-3", label: "Google Gemma 3" },
  { pattern: /\bGemma 2\b/i, id: "gemma-2", label: "Google Gemma 2" },
  { pattern: /\bTranslateGemma\b/i, id: "translategemma", label: "Google TranslateGemma" },
  { pattern: /\bDeepSeek\b/i, id: "deepseek", label: "DeepSeek" },
  { pattern: /\bQwen3\.5\b/i, id: "qwen3.5", label: "Alibaba Qwen3.5" },
  { pattern: /\bQwen3\b/i, id: "qwen3", label: "Alibaba Qwen3" },
  { pattern: /\bQwen2\.5\b/i, id: "qwen2.5", label: "Alibaba Qwen2.5" },
  { pattern: /\bQwen2\b/i, id: "qwen2", label: "Alibaba Qwen2" },
  { pattern: /\bllm-jp-4(?:\.\d+)?\b/i, id: "llm-jp-4", label: "llm-jp-4" },
  { pattern: /\bllm-jp-3(?:\.\d+)?\b/i, id: "llm-jp-3", label: "llm-jp-3" },
  { pattern: /\bLlama 3\.2\b/i, id: "llama-3.2", label: "Meta Llama 3.2" },
  { pattern: /\bLlama 3\.1\b/i, id: "llama-3.1", label: "Meta Llama 3.1" },
  { pattern: /\bLlama 3\b/i, id: "llama-3", label: "Meta Llama 3" },
  { pattern: /\bjapanese-gpt2\b/i, id: "rinna-japanese-gpt2", label: "rinna japanese-gpt2" },
  { pattern: /\bjapanese-gpt-neox\b/i, id: "rinna-japanese-gpt-neox", label: "rinna japanese-gpt-neox" },
  { pattern: /\bSarashina/i, id: "sarashina", label: "SB Intuitions Sarashina" },
  { pattern: /\bELYZA\b/i, id: "elyza", label: "ELYZA" },
  { pattern: /\bSwallow\b/i, id: "swallow", label: "Swallow" },
  { pattern: /\bSmolLM3\b/i, id: "smollm3", label: "Hugging Face SmolLM3" },
  { pattern: /\bSmolLM2\b/i, id: "smollm2", label: "Hugging Face SmolLM2" },
  { pattern: /\bSmolLM\b/i, id: "smollm", label: "Hugging Face SmolLM" },
  { pattern: /\bOpenAI GPT-2\b/i, id: "openai-gpt-2", label: "OpenAI GPT-2" },
  { pattern: /\bGranite\b/i, id: "granite", label: "IBM Granite" },
  { pattern: /\bPhi-4\b/i, id: "phi-4", label: "Microsoft Phi-4" },
  { pattern: /\bPhi-3\b/i, id: "phi-3", label: "Microsoft Phi-3" },
  { pattern: /\bMistral|Ministral\b/i, id: "mistral", label: "Mistral" },
  { pattern: /\bNemotron\b/i, id: "nemotron", label: "NVIDIA Nemotron" },
  { pattern: /\bOLMo\b/i, id: "olmo", label: "AllenAI OLMo" },
  { pattern: /\bgpt-oss\b/i, id: "gpt-oss", label: "OpenAI gpt-oss" },
];

const JUDGE_PATTERN = /\b(judge|reward|guard|shield|moderation|safety|eval)\b/i;
const TRANSLATION_PATTERN = /\b(translate|translation|enjp-mt)\b|→/i;

export function sizeBandOf(downloadBytes: number): SizeBand {
  if (downloadBytes < 100e6) return "tiny";
  if (downloadBytes < 500e6) return "small";
  if (downloadBytes < 2e9) return "medium";
  return "large";
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(bytes >= 10e9 ? 1 : 2)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6).toLocaleString("en")} MB`;
  if (bytes >= 1e3) return `${Math.round(bytes / 1e3).toLocaleString("en")} KB`;
  return `${bytes} B`;
}

function slugify(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "other";
}

function deriveFamily(entry: Entry): { readonly familyId: string; readonly familyLabel: string; readonly variantLabel: string } {
  for (const rule of FAMILY_RULES) {
    if (rule.pattern.test(entry.name)) {
      const escapedLabel = rule.label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&").replace(/\s+/g, "\\s*");
      const stripped = entry.name
        .replace(rule.pattern, "")
        .replace(new RegExp(escapedLabel, "i"), "")
        .replace(/^[\s\-–—:.]+/, "")
        .replace(/\s*-{2,}\s*/g, "-")
        .replace(/\s+-([A-Za-z0-9])/g, " $1")
        .replace(/\s{2,}/g, " ")
        .trim();
      return {
        familyId: rule.id,
        familyLabel: rule.label,
        variantLabel: stripped || entry.name,
      };
    }
  }
  const baseLabel = entry.name
    .replace(/\s*\([^)]*\)\s*/g, " ")
    .replace(/\b\d+(?:\.\d+)?[BMK]\b/gi, "")
    .replace(/\b(Instruct|IT|Base|Chat|GGUF|Q\d[_A-Z0-9]*)\b/gi, "")
    .replace(/\s+/g, " ")
    .trim();
  const familyLabel = baseLabel || entry.name;
  const variantLabel = entry.name.startsWith(familyLabel)
    ? entry.name.slice(familyLabel.length).replace(/^[\s\-–—:]+/, "").trim() || entry.name
    : entry.name;
  return {
    familyId: slugify(familyLabel),
    familyLabel,
    variantLabel,
  };
}

function deriveTags(entry: Entry): readonly PickerTag[] {
  const tags: PickerTag[] = [];
  if (entry.japanese) tags.push("japanese");
  if (entry.thinks) tags.push("thinking");
  if (("vision" in entry && entry.vision) || ("hf" in entry && entry.hf && "mmproj" in entry.hf && entry.hf.mmproj)) tags.push("vision");
  if (entry.translation || TRANSLATION_PATTERN.test(entry.name)) tags.push("translation");
  if (JUDGE_PATTERN.test(`${entry.id} ${entry.name} ${entry.note}`)) tags.push("judge");
  if ((entry.group ?? "site") === "site") tags.push("site");
  return tags;
}

export function normalizeModelMeta(entry: Entry): PickerModelMeta {
  const group = entry.group ?? "site";
  const { familyId, familyLabel, variantLabel } = deriveFamily(entry);
  const tags = deriveTags(entry);
  const downloadBytes = entry.download ?? entry.bytes ?? 0;
  const modelMemoryBytes = modelBytes(entry, true);
  const estimatedMemoryBytes = (modelMemoryBytes ?? downloadBytes) + PAGE_MEMORY;
  const sourceRepo = sourceOf(entry) ?? "";
  const license = sourceRepo ? (LICENSES[sourceRepo] ?? "") : "";
  const recommended = RECOMMENDED_MAP[entry.id];
  const sizeBand = sizeBandOf(downloadBytes);
  const aliases: string[] = [];
  if (tags.includes("japanese")) aliases.push("日本語", "ja", "jp");
  if (tags.includes("translation")) aliases.push("翻訳", "translate", "mt");
  if (tags.includes("thinking")) aliases.push("思考", "推論", "reasoning");
  if (tags.includes("vision")) aliases.push("画像", "マルチモーダル", "multimodal", "image");
  if (tags.includes("site")) aliases.push("built-in", "内蔵");
  if (sizeBand === "tiny" || sizeBand === "small") aliases.push("軽量", "高速", "lightweight", "fast", sizeBand);
  else aliases.push(sizeBand);
  const searchText = [entry.id, entry.name, familyLabel, variantLabel, entry.note, license, sourceRepo, ...tags, ...aliases]
    .join(" ")
    .normalize("NFKC")
    .toLowerCase();

  return {
    entry,
    id: entry.id,
    name: entry.name,
    note: entry.note,
    group,
    familyId,
    familyLabel,
    variantLabel,
    tags,
    downloadBytes,
    modelMemoryBytes,
    estimatedMemoryBytes,
    sizeBand: sizeBandOf(downloadBytes),
    recommended,
    license,
    sourceRepo,
    asksBefore: asksBefore(entry),
    searchText,
  };
}

export function assessCompatibility(entry: Entry, env: DeviceEnv = {}): CompatibilityAssessment {
  const keeps = env.keeps ?? true;
  const rawModelBytes = modelBytes(entry, keeps);
  const estimatedMemoryBytes = (rawModelBytes ?? entry.download ?? entry.bytes ?? 0) + PAGE_MEMORY;
  const backendHint = env.hasWebGpu ? "WebGPU + CPU" : "CPU (WASM SIMD)";
  const deviceMemory = env.deviceMemory;

  if (deviceMemory !== undefined && deviceMemory > 0) {
    const limitBytes = deviceMemory * 2 ** 30;
    const warning = memoryWarning(entry, deviceMemory, keeps);
    if (entry.needs !== undefined && deviceMemory < DEVICE_MEMORY_CAP && entry.needs > deviceMemory) {
      return {
        level: "exceeds",
        label: "Exceeds memory",
        reason: warning || `${entry.name} needs ${entry.needs} GB of memory, above this device's ${deviceMemory} GB.`,
        estimatedMemoryBytes,
        backendHint,
      };
    }
    if (deviceMemory < DEVICE_MEMORY_CAP && estimatedMemoryBytes > limitBytes * 0.85) {
      return {
        level: "exceeds",
        label: "Exceeds memory",
        reason: warning || `${entry.name} needs about ${formatBytes(estimatedMemoryBytes)} on a ${deviceMemory} GB device.`,
        estimatedMemoryBytes,
        backendHint,
      };
    }
    if (deviceMemory >= DEVICE_MEMORY_CAP && estimatedMemoryBytes > limitBytes * 1.5) {
      return {
        level: "exceeds",
        label: "Exceeds memory",
        reason: warning || `${entry.name} needs about ${formatBytes(estimatedMemoryBytes)} of memory.`,
        estimatedMemoryBytes,
        backendHint,
      };
    }
    if (!fits(entry, deviceMemory, keeps)) {
      return {
        level: "heavy",
        label: "Heavy",
        reason: warning,
        estimatedMemoryBytes,
        backendHint,
      };
    }
    return {
      level: "comfortable",
      label: "Comfortable",
      reason: `Estimated ${formatBytes(estimatedMemoryBytes)} fits within this device's memory.`,
      estimatedMemoryBytes,
      backendHint,
    };
  }

  // deviceMemory unknown (Firefox / Safari): warn on very large models without claiming hard exceeds
  if ((entry.needs !== undefined && entry.needs >= 8) || estimatedMemoryBytes > 4 * 2 ** 30) {
    return {
      level: "heavy",
      label: "Heavy",
      reason: `Desktop recommended (estimated ${formatBytes(estimatedMemoryBytes)}).`,
      estimatedMemoryBytes,
      backendHint,
    };
  }
  return {
    level: "comfortable",
    label: "Comfortable",
    reason: `Estimated ${formatBytes(estimatedMemoryBytes)}.`,
    estimatedMemoryBytes,
    backendHint,
  };
}

export const PICKER_MODELS: readonly PickerModelMeta[] = MODELS.map(normalizeModelMeta);

export function groupByFamily(items: readonly PickerModelMeta[], sort?: PickerSort): ModelFamilyGroup[] {
  const byFamily = new Map<string, { label: string; models: PickerModelMeta[]; tags: Set<PickerTag> }>();
  for (const item of items) {
    let bucket = byFamily.get(item.familyId);
    if (!bucket) {
      bucket = { label: item.familyLabel, models: [], tags: new Set() };
      byFamily.set(item.familyId, bucket);
    }
    bucket.models.push(item);
    for (const tag of item.tags) bucket.tags.add(tag);
  }
  const groups: ModelFamilyGroup[] = [];
  for (const [familyId, bucket] of byFamily) {
    let minDownload = Infinity;
    let maxDownload = 0;
    for (const m of bucket.models) {
      if (m.downloadBytes < minDownload) minDownload = m.downloadBytes;
      if (m.downloadBytes > maxDownload) maxDownload = m.downloadBytes;
    }
    groups.push({
      familyId,
      familyLabel: bucket.label,
      models: bucket.models,
      tags: [...bucket.tags],
      minDownloadBytes: Number.isFinite(minDownload) ? minDownload : 0,
      maxDownloadBytes: maxDownload,
    });
  }
  if (sort === "name") {
    groups.sort((a, b) => a.familyLabel.localeCompare(b.familyLabel));
  } else if (sort === "size-asc") {
    groups.sort((a, b) => a.minDownloadBytes - b.minDownloadBytes || a.familyLabel.localeCompare(b.familyLabel));
  } else if (sort === "size-desc") {
    groups.sort((a, b) => b.maxDownloadBytes - a.maxDownloadBytes || a.familyLabel.localeCompare(b.familyLabel));
  }
  return groups;
}

export function filterAndSortModels(
  items: readonly PickerModelMeta[],
  options: PickerFilterOptions = {},
  env: DeviceEnv = {},
): PickerModelMeta[] {
  const tokens = (options.query ?? "")
    .normalize("NFKC")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  const requiredTags = options.tags ?? [];
  const sizeBands = options.sizeBands ?? [];
  const worksOnly = options.worksOnly ?? true;
  const keptOnly = options.keptOnly ?? false;
  const keptIds = options.keptIds;
  const sort = options.sort ?? "recommended";

  const filtered = items.filter((item) => {
    if (keptOnly && !(keptIds && keptIds.has(item.id))) return false;
    if (worksOnly && assessCompatibility(item.entry, env).level === "exceeds") return false;
    if (requiredTags.length > 0 && !requiredTags.every((tag) => item.tags.includes(tag))) return false;
    if (sizeBands.length > 0 && !sizeBands.includes(item.sizeBand)) return false;
    if (tokens.length > 0 && !tokens.every((token) => item.searchText.includes(token))) return false;
    return true;
  });

  const sorted = [...filtered];
  if (sort === "size-asc") {
    sorted.sort((a, b) => a.downloadBytes - b.downloadBytes || a.name.localeCompare(b.name));
  } else if (sort === "size-desc") {
    sorted.sort((a, b) => b.downloadBytes - a.downloadBytes || a.name.localeCompare(b.name));
  } else if (sort === "name") {
    sorted.sort((a, b) => a.name.localeCompare(b.name));
  } else {
    sorted.sort((a, b) => {
      const aKept = keptIds?.has(a.id) ? 1 : 0;
      const bKept = keptIds?.has(b.id) ? 1 : 0;
      if (aKept !== bKept) return bKept - aKept;
      const aRec = a.recommended ? 1 : 0;
      const bRec = b.recommended ? 1 : 0;
      if (aRec !== bRec) return bRec - aRec;
      return 0;
    });
  }
  return sorted;
}
