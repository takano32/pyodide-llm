// src/page/opening.ts (T378.5, T2893): the model this visit opens with, plus bilingual
// empty-state 1-tap sample prompts for smooth first-time onboarding.
// What the URL names comes first (a model of no list, then one of the list, T669: or one
// the list had under another id), then the one chosen on an earlier visit, then the default
// (T511.6). It runs where index.astro imports it: before settings.ts, whose top level shows
// the model.
import { DEFAULT_INDEX_MODEL as DEFAULT_MODEL, indexEntryOf as entryOf } from "../models/catalog-index.ts";
import { fromUrl, requested } from "./address.ts";
import { recalled } from "./remembered.ts";
import { opensWith } from "./model.ts";

export type SampleLocale = "ja" | "en";
export type SampleCategory = "coding" | "summary" | "translation" | "reasoning";

export interface OpeningSample {
  readonly id: string;
  readonly locale: SampleLocale;
  readonly category: SampleCategory;
  readonly label: string;
  readonly prompt: string;
}

export interface OpeningSampleTapPayload {
  readonly id: string;
  readonly locale: SampleLocale;
  readonly category: SampleCategory;
  readonly prompt: string;
  readonly submitImmediately: true;
}

export const OPENING_SAMPLES: readonly OpeningSample[] = [
  {
    id: "ja-coding-palindrome",
    locale: "ja",
    category: "coding",
    label: "Python コード生成",
    prompt: "Python で文字列の回文判定関数を型ヒント付きで書いてください。",
  },
  {
    id: "ja-summary-webgpu",
    locale: "ja",
    category: "summary",
    label: "要点サマリー",
    prompt: "WebGPU を使ってブラウザ内で LLM を動かすメリットと制約を3点に要約してください。",
  },
  {
    id: "ja-translation-en2ja",
    locale: "ja",
    category: "translation",
    label: "英日翻訳",
    prompt:
      "次の英文を自然な日本語に翻訳してください: Local inference keeps private notes entirely on your device.",
  },
  {
    id: "ja-reasoning-distance",
    locale: "ja",
    category: "reasoning",
    label: "論理・算数推論",
    prompt:
      "時速60kmで2時間30分走ったあと、時速40kmで1時間走ると合計何km進みますか？手順も示してください。",
  },
  {
    id: "en-coding-palindrome",
    locale: "en",
    category: "coding",
    label: "Python Coding",
    prompt: "Write a typed Python function that checks whether a string is a palindrome.",
  },
  {
    id: "en-summary-webgpu",
    locale: "en",
    category: "summary",
    label: "Key Summary",
    prompt:
      "Summarize three advantages and trade-offs of running LLMs locally in the browser with WebGPU.",
  },
  {
    id: "en-translation-ja2en",
    locale: "en",
    category: "translation",
    label: "JA -> EN Translation",
    prompt:
      "Translate the following Japanese sentence into natural English: ローカル推論なら機密メモを端末外に出さずに要約できます。",
  },
  {
    id: "en-reasoning-distance",
    locale: "en",
    category: "reasoning",
    label: "Step-by-Step Reasoning",
    prompt:
      "A train travels at 60 km/h for 2.5 hours and then at 40 km/h for 1 hour. What is the total distance? Show your steps.",
  },
];

function normalizeSampleLocale(rawLocale: string): SampleLocale {
  return rawLocale.trim().toLowerCase().startsWith("ja") ? "ja" : "en";
}

export function getOpeningSamples(
  locale?: string | null,
  category?: SampleCategory,
): readonly OpeningSample[] {
  const targetLocale =
    locale !== undefined && locale !== null && locale.trim() !== ""
      ? normalizeSampleLocale(locale)
      : undefined;

  return OPENING_SAMPLES.filter((sample) => {
    if (targetLocale !== undefined && sample.locale !== targetLocale) return false;
    if (category !== undefined && sample.category !== category) return false;
    return true;
  });
}

export function pickOpeningSample(sampleId: string): OpeningSample {
  const found = OPENING_SAMPLES.find((sample) => sample.id === sampleId);
  if (!found) {
    throw new Error(`Unknown opening sample: ${sampleId}`);
  }
  return found;
}

export function formatOpeningSampleTap(sampleId: string): OpeningSampleTapPayload {
  const sample = pickOpeningSample(sampleId);
  return {
    id: sample.id,
    locale: sample.locale,
    category: sample.category,
    prompt: sample.prompt,
    submitImmediately: true,
  };
}

opensWith(fromUrl ?? entryOf(requested) ?? recalled ?? DEFAULT_MODEL);
