// src/models/picker-meta.ts (T800.1): normalized model picker metadata, family grouping,
// device compatibility assessment, and pure filtering/sorting helpers.
import type { Entry } from "./builders.ts";
import { LICENSES } from "./licenses.ts";
import { DEFAULT_MODEL, MODELS, sourceOf } from "./listed.ts";
import {
  DEVICE_MEMORY_CAP,
  PAGE_MEMORY,
  asksBefore,
  exceedsMaxBuffer,
  fits,
  memoryWarning,
  modelBytes,
  requiredMemoryGb,
} from "./memory.ts";

export type PickerTag = "japanese" | "thinking" | "vision" | "translation" | "judge" | "site";
export type SizeBand = "tiny" | "small" | "medium" | "large";
export type DeviceClass = "iphone-se" | "android-8gb" | "desktop-gpu";
export const DEVICE_CLASS_LABELS: Record<DeviceClass, string> = {
  "iphone-se": "iPhone SE",
  "android-8gb": "Android 8GB",
  "desktop-gpu": "Desktop GPU",
};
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
  readonly maxBufferSize?: number;
}

export interface CompatibilityAssessment {
  readonly level: CompatibilityLevel;
  readonly label: string;
  readonly reason: string;
  readonly estimatedMemoryBytes: number;
  readonly backendHint: string;
  readonly opfsBytes?: number;
  readonly offload?: boolean;
  readonly requiredMemoryGb?: 4 | 8 | 16;
  readonly bufferWarning?: string;
  readonly alternativeId?: string;
  readonly alternativeName?: string;
}

export interface PickerModelMeta {
  readonly entry: Entry;
  readonly id: string;
  readonly name: string;
  readonly note: string;
  readonly group: "site" | "original" | "hf";
  readonly makerId: string;
  readonly makerLabel: string;
  readonly familyId: string;
  readonly familyLabel: string;
  readonly variantLabel: string;
  readonly architecture: string | undefined;
  readonly paramsB: number | undefined;
  readonly contextLength: number | undefined;
  readonly tags: readonly PickerTag[];
  readonly downloadBytes: number;
  readonly modelMemoryBytes: number | undefined;
  readonly estimatedMemoryBytes: number;
  readonly sizeBand: SizeBand;
  readonly deviceClass: DeviceClass;
  readonly deviceClassLabel: string;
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
  readonly maker?: string;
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
  { pattern: /\bQwen4\b/i, id: "qwen4", label: "Alibaba Qwen4" },
  { pattern: /\bQwen3\.5\b/i, id: "qwen3.5", label: "Alibaba Qwen3.5" },
  { pattern: /\bgpt-oss\b/i, id: "gpt-oss", label: "OpenAI gpt-oss" },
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
  { pattern: /\bjapanese-large-lm\b/i, id: "line-japanese-large-lm", label: "LINE japanese-large-lm" },
  { pattern: /\bSpark-X2\.6\b/i, id: "spark-x2.6", label: "Spark-X2.6" },
  { pattern: /\bSpark-X2\.5\b/i, id: "spark-x2.5", label: "Spark-X2.5" },
  { pattern: /\bRakutenAI\b/i, id: "rakutenai", label: "RakutenAI" },
  { pattern: /\bJapanese StableLM\b/i, id: "japanese-stablelm", label: "Stability AI Japanese StableLM" },
];


const MAKER_RULES: readonly { readonly pattern: RegExp; readonly id: string; readonly label: string }[] = [
  { pattern: /\bScience Tokyo\b|\bSwallow\b/i, id: "science-tokyo", label: "Science Tokyo" },
  { pattern: /\bAtemoya\b/i, id: "atemoya", label: "Atemoya" },
  { pattern: /\bSakana AI\b|\bTinySwallow\b|\bEvoLLM-JP\b/i, id: "sakana-ai", label: "Sakana AI" },
  { pattern: /\bShisa\b/i, id: "shisa-ai", label: "Shisa AI" },
  { pattern: /\bELYZA\b/i, id: "elyza", label: "ELYZA" },
  { pattern: /\bSB Intuitions\b|\bSarashina|\btiny-lm\b/i, id: "sb-intuitions", label: "SB Intuitions" },
  { pattern: /\bPFN\b|\bPLaMo\b/i, id: "pfn", label: "PFN" },
  { pattern: /\bllm-jp\b/i, id: "llm-jp", label: "LLM-jp" },
  { pattern: /\bCyberAgent\b/i, id: "cyberagent", label: "CyberAgent" },
  { pattern: /\brinna\b/i, id: "rinna", label: "rinna" },
  { pattern: /\bRakutenAI\b/i, id: "rakuten", label: "Rakuten" },
  { pattern: /\bLINE\b|\bjapanese-large-lm\b/i, id: "line", label: "LINE" },
  { pattern: /\bStockmark\b/i, id: "stockmark", label: "Stockmark" },
  { pattern: /\bMatsuo Lab\b/i, id: "matsuo-lab", label: "Matsuo Lab" },
  { pattern: /\bDataPilot\b/i, id: "datapilot", label: "DataPilot" },
  { pattern: /\bMozilla\b|\bFirefox Translations\b/i, id: "mozilla", label: "Mozilla" },
  { pattern: /\bPrism ML\b|\bBonsai\b/i, id: "prism-ml", label: "Prism ML" },
  { pattern: /\bLiquid AI\b|\bLFM2\b|\bLFM2\.5\b/i, id: "liquid-ai", label: "Liquid AI" },
  { pattern: /\bAlibaba\b|\bQwen\d/i, id: "alibaba", label: "Alibaba" },
  { pattern: /\bGoogle\b|\bGemma\b|\bTranslateGemma\b/i, id: "google", label: "Google" },
  { pattern: /\bMeta\b|\bLlama 3/i, id: "meta", label: "Meta" },
  { pattern: /\bDeepSeek\b/i, id: "deepseek", label: "DeepSeek" },
  { pattern: /\bMicrosoft\b|\bPhi-[34]\b|\bBitNet\b/i, id: "microsoft", label: "Microsoft" },
  { pattern: /\bOpenAI\b|\bgpt-oss\b/i, id: "openai", label: "OpenAI" },
  { pattern: /\bHugging Face\b|\bSmolLM|\bDistilGPT2\b|\bzephyr\b/i, id: "hugging-face", label: "Hugging Face" },
  { pattern: /\bIBM\b|\bGranite\b/i, id: "ibm", label: "IBM" },
  { pattern: /\bMistral\b|\bMinistral\b/i, id: "mistral", label: "Mistral" },
  { pattern: /\bEleutherAI\b|\bPythia\b/i, id: "eleutherai", label: "EleutherAI" },
  { pattern: /\bStability AI\b|\bJapanese StableLM\b/i, id: "stability-ai", label: "Stability AI" },
  { pattern: /\bSpark-X2/i, id: "iflytek", label: "iFLYTEK" },
  { pattern: /\bOpenBMB\b|\bMiniCPM/i, id: "openbmb", label: "OpenBMB" },
  { pattern: /\bTokenRhythm\b/i, id: "tokenrhythm", label: "TokenRhythm" },
  { pattern: /\bShanghai AI Lab\b/i, id: "shanghai-ai-lab", label: "Shanghai AI Lab" },
  { pattern: /\bUnderdog Saluki\b/i, id: "conway-research", label: "Conway Research" },
  { pattern: /\bAndrej Karpathy\b/i, id: "andrej-karpathy", label: "Andrej Karpathy" },
  { pattern: /\bEllis Hoag\b/i, id: "ellis-hoag", label: "Ellis Hoag" },
  { pattern: /\bEuroLLM\b/i, id: "eurollm", label: "EuroLLM" },
  { pattern: /\bTinyLlama\b/i, id: "tinyllama", label: "TinyLlama" },
  { pattern: /\bLocalNovelLLM-project\b/i, id: "localnovelllm-project", label: "LocalNovelLLM-project" },
  { pattern: /\bumiyuki\b/i, id: "umiyuki", label: "umiyuki" },
  { pattern: /\bnitky\b/i, id: "nitky", label: "nitky" },
  { pattern: /\bNVIDIA\b|\bNemotron\b/i, id: "nvidia", label: "NVIDIA" },
  { pattern: /\bAllenAI\b|\bOLMo\b/i, id: "allenai", label: "AllenAI" },
];

function deriveMaker(entry: Entry): { readonly makerId: string; readonly makerLabel: string } {
  for (const rule of MAKER_RULES) {
    if (rule.pattern.test(entry.name)) {
      return { makerId: rule.id, makerLabel: rule.label };
    }
  }
  const repoOrg = sourceOf(entry)?.split("/")[0]?.trim();
  const label = repoOrg || "Other";
  return { makerId: slugify(label), makerLabel: label };
}

const JUDGE_PATTERN = /\b(judge|reward|guard|shield|moderation|safety|eval)\b/i;
const TRANSLATION_PATTERN = /\b(translate|translation|enjp-mt)\b|→/i;

export function deviceClassOf(downloadBytes: number): DeviceClass {
  if (downloadBytes <= 700_000_000) return "iphone-se";
  if (downloadBytes <= 2_600_000_000) return "android-8gb";
  return "desktop-gpu";
}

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
        .replace(new RegExp(escapedLabel, "i"), "")
        .replace(rule.pattern, "")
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
    familyId: entry.family || slugify(familyLabel),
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
  const { makerId, makerLabel } = deriveMaker(entry);
  const { familyId, familyLabel, variantLabel } = deriveFamily(entry);
  const tags = deriveTags(entry);
  const downloadBytes = entry.download ?? entry.bytes ?? 0;
  const modelMemoryBytes = modelBytes(entry, true);
  const estimatedMemoryBytes = (modelMemoryBytes ?? downloadBytes) + PAGE_MEMORY;
  const sourceRepo = sourceOf(entry) ?? "";
  const license = sourceRepo ? (LICENSES[sourceRepo] ?? "") : "";
  const recommended = RECOMMENDED_MAP[entry.id];
  const sizeBand = sizeBandOf(downloadBytes);
  const deviceClass = deviceClassOf(downloadBytes);
  const deviceClassLabel = DEVICE_CLASS_LABELS[deviceClass];
  const aliases: string[] = [];
  if (tags.includes("japanese")) aliases.push("日本語", "ja", "jp");
  if (tags.includes("translation")) aliases.push("翻訳", "translate", "mt");
  if (tags.includes("thinking")) aliases.push("思考", "推論", "reasoning");
  if (tags.includes("vision")) aliases.push("画像", "マルチモーダル", "multimodal", "image");
  if (tags.includes("site")) aliases.push("built-in", "内蔵");
  if (sizeBand === "tiny" || sizeBand === "small") aliases.push("軽量", "高速", "lightweight", "fast", sizeBand);
  else aliases.push(sizeBand);
  aliases.push(deviceClass, deviceClassLabel);
  const searchText = [entry.id, entry.name, makerLabel, familyId, familyLabel, variantLabel, entry.architecture ?? "", entry.note, license, sourceRepo, ...tags, ...aliases]
    .join(" ")
    .normalize("NFKC")
    .toLowerCase();

  return {
    entry,
    id: entry.id,
    name: entry.name,
    note: entry.note,
    group,
    makerId,
    makerLabel,
    familyId,
    familyLabel,
    variantLabel,
    architecture: entry.architecture,
    paramsB: entry.params_b,
    contextLength: entry.context_length,
    tags,
    downloadBytes,
    modelMemoryBytes,
    estimatedMemoryBytes,
    sizeBand,
    deviceClass,
    deviceClassLabel,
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

  const reqGb = requiredMemoryGb(entry, keeps);
  const bufferExceeded = exceedsMaxBuffer(entry, env.maxBufferSize, keeps);
  const bufferWarning = bufferExceeded && env.maxBufferSize
    ? `Exceeds GPU maxBufferSize (${Math.round(env.maxBufferSize / (1024 * 1024))} MiB); CPU fallback or smaller model recommended.`
    : undefined;

  const findAlternative = (): { readonly id: string; readonly name: string } | undefined => {
    const candidates = ["hf-shisa-v2.1c-lfm2-350m-q4", "tiny-lm"];
    for (const cid of candidates) {
      if (cid === entry.id) continue;
      const alt = MODELS.find((m) => m.id === cid);
      if (alt && !exceedsMaxBuffer(alt, env.maxBufferSize, keeps) && fits(alt, deviceMemory, keeps)) {
        return { id: alt.id, name: alt.name };
      }
    }
    return undefined;
  };

  const result = (level: CompatibilityLevel, label: string, reason: string): CompatibilityAssessment => {
    const effLevel: CompatibilityLevel = level === "comfortable" && bufferExceeded ? "heavy" : level;
    const effLabel = level === "comfortable" && bufferExceeded ? "GPU buffer limit" : label;
    const effReason = bufferWarning && !reason.includes("maxBufferSize") ? `${reason} ${bufferWarning}` : reason;
    const alt = effLevel === "exceeds" || bufferExceeded ? findAlternative() : undefined;
    return {
      level: effLevel,
      label: effLabel,
      reason: effReason,
      estimatedMemoryBytes,
      backendHint,
      requiredMemoryGb: reqGb,
      bufferWarning,
      alternativeId: alt?.id,
      alternativeName: alt?.name,
    };
  };

  if (deviceMemory !== undefined && deviceMemory > 0) {
    const limitBytes = deviceMemory * 2 ** 30;
    const warning = memoryWarning(entry, deviceMemory, keeps);
    if (entry.needs !== undefined && deviceMemory < DEVICE_MEMORY_CAP && entry.needs > deviceMemory) {
      return result("exceeds", "Exceeds memory", warning || `${entry.name} needs ${entry.needs} GB of memory, above this device's ${deviceMemory} GB.`);
    }
    if (deviceMemory < DEVICE_MEMORY_CAP && estimatedMemoryBytes > limitBytes * 0.85) {
      return result("exceeds", "Exceeds memory", warning || `${entry.name} needs about ${formatBytes(estimatedMemoryBytes)} on a ${deviceMemory} GB device.`);
    }
    if (deviceMemory >= DEVICE_MEMORY_CAP && estimatedMemoryBytes > limitBytes * 1.5) {
      return result("exceeds", "Exceeds memory", warning || `${entry.name} needs about ${formatBytes(estimatedMemoryBytes)} of memory.`);
    }
    if (!fits(entry, deviceMemory, keeps)) {
      return result("heavy", "Heavy", warning);
    }
    return result("comfortable", "Comfortable", `Estimated ${formatBytes(estimatedMemoryBytes)} fits within this device's memory.`);
  }

  // deviceMemory unknown (Firefox / Safari): warn on very large models without claiming hard exceeds
  if ((entry.needs !== undefined && entry.needs >= 8) || estimatedMemoryBytes > 4 * 2 ** 30) {
    return result("heavy", "Heavy", `Desktop recommended (estimated ${formatBytes(estimatedMemoryBytes)}).`);
  }
  return result("comfortable", "Comfortable", `Estimated ${formatBytes(estimatedMemoryBytes)}.`);
}

/** T840.2: compatibility assessment for large Sparse MoE models that stream inactive experts from OPFS. */
export function assessOffloadCompatibility(
  entry: Entry,
  env: DeviceEnv,
  residentBytes: number,
  opfsBytes: number,
): CompatibilityAssessment {
  const estimatedMemoryBytes = residentBytes + PAGE_MEMORY;
  const backendHint = env.hasWebGpu ? "WebGPU + OPFS Streaming" : "CPU (WASM SIMD + OPFS Streaming)";
  const deviceMemory = env.deviceMemory;
  const diskText = `OPFS ${formatBytes(opfsBytes)}`;
  if (deviceMemory !== undefined && deviceMemory > 0) {
    const limitBytes = deviceMemory * 2 ** 30;
    if (deviceMemory < DEVICE_MEMORY_CAP && estimatedMemoryBytes > limitBytes * 0.85) {
      return {
        level: "exceeds",
        label: "Exceeds memory",
        reason: `${entry.name} needs ~${formatBytes(estimatedMemoryBytes)} RAM (+ ${diskText}), above ${deviceMemory} GB.`,
        estimatedMemoryBytes,
        backendHint,
        opfsBytes,
        offload: true,
      };
    }
    if (estimatedMemoryBytes > limitBytes * 0.6) {
      return {
        level: "heavy",
        label: "Heavy (OPFS)",
        reason: `Resident ~${formatBytes(estimatedMemoryBytes)} RAM + ${diskText} storage.`,
        estimatedMemoryBytes,
        backendHint,
        opfsBytes,
        offload: true,
      };
    }
    return {
      level: "comfortable",
      label: "OPFS Streaming",
      reason: `Resident ~${formatBytes(estimatedMemoryBytes)} RAM + ${diskText} storage.`,
      estimatedMemoryBytes,
      backendHint,
      opfsBytes,
      offload: true,
    };
  }
  return {
    level: estimatedMemoryBytes > 4 * 2 ** 30 ? "heavy" : "comfortable",
    label: estimatedMemoryBytes > 4 * 2 ** 30 ? "Heavy (OPFS)" : "OPFS Streaming",
    reason: `Resident ~${formatBytes(estimatedMemoryBytes)} RAM + ${diskText} storage.`,
    estimatedMemoryBytes,
    backendHint,
    opfsBytes,
    offload: true,
  };
}

export const PICKER_MODELS: readonly PickerModelMeta[] = MODELS.map(normalizeModelMeta);

export interface PickerMakerOption {
  readonly id: string;
  readonly label: string;
  readonly count: number;
}

export const PICKER_MAKERS: readonly PickerMakerOption[] = (() => {
  const counts = new Map<string, { label: string; count: number }>();
  for (const item of PICKER_MODELS) {
    const existing = counts.get(item.makerId);
    if (existing) existing.count += 1;
    else counts.set(item.makerId, { label: item.makerLabel, count: 1 });
  }
  return [...counts.entries()]
    .map(([id, info]) => ({ id, label: info.label, count: info.count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
})();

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
  const maker = options.maker ?? "";
  const worksOnly = options.worksOnly ?? true;
  const keptOnly = options.keptOnly ?? false;
  const keptIds = options.keptIds;
  const sort = options.sort ?? "recommended";

  const filtered = items.filter((item) => {
    if (keptOnly && !(keptIds && keptIds.has(item.id))) return false;
    if (worksOnly && assessCompatibility(item.entry, env).level === "exceeds") return false;
    if (requiredTags.length > 0 && !requiredTags.every((tag) => item.tags.includes(tag))) return false;
    if (sizeBands.length > 0 && !sizeBands.includes(item.sizeBand)) return false;
    if (maker && item.makerId !== maker) return false;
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
