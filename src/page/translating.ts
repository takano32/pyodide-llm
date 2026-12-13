// src/page/translating.ts (T669): what the page asks a model that translates with PLaMo 3 Translate's request (an entry's
// pfml: engine/document.py's page_translation()), and what it does with what the translation tells as it goes. The
// languages are Python's (engine/pfml.py's LANGUAGES, easy Japanese last, the forms of a translation into Japanese),
// which scripts/python_facts.py writes for the page before any Python runs. Nothing of a page is read here (no element, no
// address, no storage): Node imports it as it is (tests/contracts/page-parts-check.ts); target.ts draws the two fields.
import { PYTHON_TRANSLATION } from "../runtime/built/facts/translation.ts";
import type { Translate } from "../runtime/contracts/messages.ts";

const { languages, forms, formed, automatic } = PYTHON_TRANSLATION;
const ENGLISH_CODE = languages.find(([, english]) => english === "English")?.[0] ?? "en";
type Form = (typeof forms)[number];

/** The languages the field offers, in its order, with their words (the owner, 2026-11-26: the English name and the
 * language's own, "Japanese — 日本語"; one name where the two are the same): first the page's default, Japanese into
 * English and any other into Japanese (engine/document.py's AUTOMATIC: the model tells the text's language) */
export const TARGETS: readonly { code: string; said: string }[] = [
  { code: automatic, said: "Japanese ⇄ English (automatic)" },
  ...languages.map(([code, english, own]) => ({ code, said: english === own ? english : `${english} — ${own}` })),
];
/** The forms of a translation into Japanese the field offers: none (the model's own), polite, plain */
export const FORMS: readonly { code: Form | ""; said: string }[] = [
  { code: "", said: "Any form" },
  { code: "polite", said: "です・ます (polite)" },
  { code: "plain", said: "だ・である (plain)" },
];
/** Whether a target may have a form: Japanese, or the automatic one (Japanese for a text that is not) */
export const formable = (target: string) => target === formed || target === automatic;
/** What is asked for the target and the form said (the field's, the address's or the ones kept): a target the field
 * has, else the automatic one, and a form only where the target may have one and it is one of FORMS */
export function translateAsked(target: string | null | undefined, form: string | null | undefined): Translate {
  const code = TARGETS.find((one) => one.code === target)?.code ?? automatic;
  return formable(code) && form && forms.some((f) => f === form) ? { target: code, form } : { target: code };
}
/** The text without its last `characters` characters, counted as Python counts them (code points: a Withdrawn's; a
 * character past U+FFFF is two units of a JavaScript string, a surrogate pair, taken back whole) */
export function withoutLast(text: string, characters: number) {
  let at = text.length;
  for (let left = characters; left > 0 && at > 0; left -= 1) {
    const last = text.charCodeAt(at - 1);
    at -= at >= 2 && last >= 0xdc00 && last <= 0xdfff && (text.charCodeAt(at - 2) & 0xfc00) === 0xd800 ? 2 : 1;
  }
  return text.slice(0, at);
}

/** T670: what separates a glossary's term from its translation on a line, as tanakh/plamo-translate-desktop's glossary
 * reads it: "=", a tab, "=>" and "→" (where two are on a line, the first; "=>" before "=" where they begin at the
 * same place) */
export const GLOSSARY_SEPARATORS = ["\t", "=>", "→", "="] as const;
/** T670: a glossary's text read (the field's, kept as it was typed): a line "term = its translation" a pair, the two
 * sides without the whitespace around them; an empty line, or one that begins with "#" (a comment), is none; a line
 * with no separator, or with nothing on a side of it, is not read (unread: its number, the first line 1), and the
 * translation goes on without it. The one place a glossary is read: Python takes the pairs as they are
 * (engine/document.py's page_translation(), engine/pfml.py's pfml_pieces()) */
export function glossaryOf(text: string) {
  const pairs: [string, string][] = [], unread: number[] = [];
  text.split(/\r\n|\r|\n/).forEach((line, index) => {
    const said = line.trim();
    if (!said || said.startsWith("#")) return;
    let at = -1, width = 0;
    for (const separator of GLOSSARY_SEPARATORS) {
      const found = said.indexOf(separator);
      if (found >= 0 && (at < 0 || found < at)) [at, width] = [found, separator.length];
    }
    const term = at < 0 ? "" : said.slice(0, at).trim(), translation = at < 0 ? "" : said.slice(at + width).trim();
    if (term && translation) pairs.push([term, translation]);
    else unread.push(index + 1);
  });
  return { pairs, unread };
}
/** T670: the words under the glossary's field for its lines not read (none: "") */
export function unreadSaid(unread: readonly number[]) {
  if (!unread.length) return "";
  const lines = unread.length === 1 ? `Line ${unread[0]} is` : `Lines ${unread.slice(0, -1).join(", ")} and ${unread.at(-1)} are`;
  return `${lines} not read: write a term, then = and its translation.`;
}
/** T670: the words of the fold that holds the context and the glossary, with what of them a translation is asked with */
export function moreSaid(context: string, terms: number) {
  const said = [context.trim() ? "context" : "", terms ? `${terms} ${terms === 1 ? "term" : "terms"}` : ""].filter(Boolean);
  return `Context and glossary${said.length ? ` (${said.join(", ")})` : ""}`;
}
/** T670: what a translation is asked with besides its target and form: the context where it has more than whitespace
 * (as typed; not kept), and the glossary's pairs where it has any (none of either: no key) */
export function extrasAsked(context: string, glossary: string): Pick<Translate, "context" | "glossary"> {
  const { pairs } = glossaryOf(glossary);
  return { ...(context.trim() ? { context } : {}), ...(pairs.length ? { glossary: pairs } : {}) };
}

/** T696: subtle non-blocking hint when a glossary is large enough to crowd each chunk's budget or slow chunks down */
const GLOSSARY_WARN_TERMS = 100;
const GLOSSARY_WARN_CHARS = 4000;
export function glossaryWarning(pairs: readonly [string, string][]) {
  const chars = pairs.reduce((sum, [term, trans]) => sum + term.length + trans.length, 0);
  if (pairs.length < GLOSSARY_WARN_TERMS && chars < GLOSSARY_WARN_CHARS) return "";
  return `A long glossary (${pairs.length} ${pairs.length === 1 ? "term" : "terms"}) leaves less room for each chunk and slows every chunk down.`;
}

export type TranslationDirection = "en-to-ja" | "ja-to-en";

export interface OneClickTranslationHandoff {
  direction: TranslationDirection;
  targetCode: string;
  preferredModelId: string;
  prompt: string;
  truncated: boolean;
  originalChars: number;
}

const MAX_ONE_CLICK_TRANSLATE_CHARS = 12_000;
const DEFAULT_SELECTION_TRANSLATE_MAX_CHARS = 4_000;
const JA_SCRIPT_RE = /[぀-ゟ゠-ヿ㐀-䶿一-鿿]/g;
const LATIN_SCRIPT_RE = /[A-Za-z]/g;
const CONTROL_AND_ZERO_WIDTH_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200d\ufeff]/g;

/** T1372: Infer whether an external document or assistant reply should be translated EN->JA or JA->EN. */
export function detectTranslationDirection(text: string): TranslationDirection {
  const jaCount = (text.match(JA_SCRIPT_RE) ?? []).length;
  const latinCount = (text.match(LATIN_SCRIPT_RE) ?? []).length;
  if (jaCount === 0 && latinCount === 0) return "en-to-ja";
  return jaCount >= latinCount * 0.25 ? "ja-to-en" : "en-to-ja";
}

/** T1372: Build a bounded, one-click JA<->EN translation handoff payload from a chat reply or document excerpt. */
export function buildOneClickTranslationHandoff(
  text: string,
  options?: { maxChars?: number; direction?: TranslationDirection },
): OneClickTranslationHandoff {
  const normalized = text.replace(/\r\n?/g, "\n").trim();
  const limit = Math.max(128, Math.floor(options?.maxChars ?? MAX_ONE_CLICK_TRANSLATE_CHARS));
  const direction = options?.direction ?? detectTranslationDirection(normalized);
  const truncated = normalized.length > limit;
  const prompt = truncated ? normalized.slice(0, limit).trimEnd() : normalized;
  return {
    direction,
    targetCode: direction === "en-to-ja" ? formed : "English",
    preferredModelId: direction === "en-to-ja" ? "firefox-en-ja" : "firefox-ja-en",
    prompt,
    truncated,
    originalChars: normalized.length,
  };
}

/** T1372: Accessible ja/en button text and aria-label for one-click chat translation controls. */
export function formatOneClickTranslateLabel(
  direction: TranslationDirection,
  locale: "ja" | "en",
): { label: string; ariaLabel: string } {
  if (direction === "en-to-ja") {
    return locale === "ja"
      ? { label: "日本語に翻訳", ariaLabel: "この英語テキストをオフラインで日本語に翻訳" }
      : { label: "Translate to Japanese", ariaLabel: "Translate this English text to Japanese offline" };
  }
  return locale === "ja"
    ? { label: "英語に翻訳", ariaLabel: "この日本語テキストをオフラインで英語に翻訳" }
    : { label: "Translate to English", ariaLabel: "Translate this Japanese text to English offline" };
}

export interface ExtractedSelectionText {
  text: string;
  truncated: boolean;
  originalChars: number;
  empty: boolean;
}

export interface SelectionTranslationShortcut {
  ok: boolean;
  text: string;
  truncated: boolean;
  originalChars: number;
  direction: TranslationDirection;
  request: Translate;
  preferredModelId: string;
  buttonLabel: string;
  buttonAriaLabel: string;
}

function sliceCodePoints(text: string, maxUnits: number): string {
  if (text.length <= maxUnits) return text;
  let end = maxUnits;
  if (end > 0) {
    const last = text.charCodeAt(end - 1);
    if (last >= 0xd800 && last <= 0xdbff) {
      end -= 1;
    }
  }
  return text.slice(0, end).trimEnd();
}

/** T2886: Sanitize and bound a partial text selection from chat output before translation. */
export function extractSelectedTextForTranslation(
  selectionText: string,
  maxChars: number = DEFAULT_SELECTION_TRANSLATE_MAX_CHARS,
): ExtractedSelectionText {
  if (!Number.isInteger(maxChars) || maxChars <= 0) {
    throw new Error(`maxChars must be a positive integer, got ${maxChars}`);
  }
  const cleaned = selectionText
    .replace(/\r\n?/g, "\n")
    .replace(CONTROL_AND_ZERO_WIDTH_RE, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
  if (!cleaned) {
    return { text: "", truncated: false, originalChars: 0, empty: true };
  }
  const truncated = cleaned.length > maxChars;
  const text = truncated ? sliceCodePoints(cleaned, maxChars) : cleaned;
  return {
    text,
    truncated,
    originalChars: cleaned.length,
    empty: text.length === 0,
  };
}

/** T2886: Build a partial-selection translation shortcut payload (direction, request, model, and accessible label). */
export function buildSelectionTranslationShortcut(
  selectionText: string,
  options?: {
    maxChars?: number;
    direction?: TranslationDirection;
    form?: string | null;
    locale?: "ja" | "en";
  },
): SelectionTranslationShortcut {
  const extracted = extractSelectedTextForTranslation(selectionText, options?.maxChars);
  const direction = options?.direction ?? detectTranslationDirection(extracted.text);
  const targetCode = direction === "en-to-ja" ? formed : ENGLISH_CODE;
  const request = translateAsked(targetCode, options?.form);
  const preferredModelId = direction === "en-to-ja" ? "firefox-en-ja" : "firefox-ja-en";
  const locale = options?.locale ?? "ja";
  const { label, ariaLabel } = formatOneClickTranslateLabel(direction, locale);
  return {
    ok: !extracted.empty,
    text: extracted.text,
    truncated: extracted.truncated,
    originalChars: extracted.originalChars,
    direction,
    request,
    preferredModelId,
    buttonLabel: label,
    buttonAriaLabel: ariaLabel,
  };
}
