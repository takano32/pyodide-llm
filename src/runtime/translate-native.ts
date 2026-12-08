// src/runtime/translate-native.ts (T889.1.1): Pure-TS translation & document-splitting pipeline
// matching src/python/engine/pfml.py, src/python/engine/document.py, and src/python/engine/translating.py:
// paragraph/sentence/clause/char splitting, PFML3 prompt assembly, streaming Withdrawn/Cut retry recovery,
// Japanese auto-target detection, and sentence-stretch streaming assembly (zero Pyodide).

// ---- PFML3 (engine/pfml.py) ----

export const PFML_LANGUAGES: Record<string, readonly [string, string]> = {
  ja: ["Japanese", "日本語"],
  en: ["English", "English"],
  "zh-hans": ["Chinese (Simplified)", "简体中文"],
  "zh-hant": ["Chinese (Traditional)", "繁體中文"],
  ko: ["Korean", "한국어"],
  ar: ["Arabic", "العربية"],
  az: ["Azerbaijani", "Azərbaycan dili"],
  be: ["Belarusian", "Беларуская"],
  bg: ["Bulgarian", "Български"],
  bn: ["Bengali", "বাংলা"],
  ca: ["Catalan", "Català"],
  ceb: ["Cebuano", "Cebuano"],
  de: ["German", "Deutsch"],
  es: ["Spanish", "Español"],
  et: ["Estonian", "Eesti"],
  eu: ["Basque", "Euskara"],
  fa: ["Persian", "فارسی"],
  fr: ["French", "Français"],
  gu: ["Gujarati", "ગુજરાતી"],
  he: ["Hebrew", "עברית"],
  hi: ["Hindi", "हिन्दी"],
  hr: ["Croatian", "Hrvatski"],
  hu: ["Hungarian", "Magyar"],
  hy: ["Armenian", "Հայերեն"],
  id: ["Indonesian", "Bahasa Indonesia"],
  it: ["Italian", "Italiano"],
  jv: ["Javanese", "Basa Jawa"],
  ka: ["Georgian", "ქართული"],
  kk: ["Kazakh", "Қазақ тілі"],
  km: ["Khmer", "ខ្មែរ"],
  lt: ["Lithuanian", "Lietuvių"],
  lv: ["Latvian", "Latviešu"],
  ml: ["Malayalam", "മലയാളം"],
  mr: ["Marathi", "मराठी"],
  ms: ["Malay", "Bahasa Melayu"],
  my: ["Burmese", "မြန်မာ"],
  ne: ["Nepali", "नेपाली"],
  nl: ["Dutch", "Nederlands"],
  pa: ["Punjabi", "ਪੰਜਾਬੀ"],
  pl: ["Polish", "Polski"],
  ru: ["Russian", "Русский"],
  si: ["Sinhala", "සිංහල"],
  sk: ["Slovak", "Slovenčina"],
  sl: ["Slovenian", "Slovenščina"],
  sr: ["Serbian", "Српски"],
  sw: ["Swahili", "Kiswahili"],
  ta: ["Tamil", "தமிழ்"],
  te: ["Telugu", "తెలుగు"],
  th: ["Thai", "ไทย"],
  tl: ["Tagalog", "Tagalog"],
  ur: ["Urdu", "اردو"],
  uz: ["Uzbek", "Oʻzbekcha"],
  vi: ["Vietnamese", "Tiếng Việt"],
};

export const PFML_EASY_JAPANESE = "ja-easy";
export const PFML_EASY_ALIAS = "ja(easy)";
export const PFML_FORMS = ["plain", "polite"] as const;
export const PFML_FORMED = "ja";

export type PfmlPiece = [marked: boolean, piece: string];

export type PfmlOptions = {
  source?: string | null;
  form?: string | null;
  context?: string | null;
  glossary?: ReadonlyArray<readonly [string, string]> | null;
  history?: ReadonlyArray<readonly [string, string]> | null;
};

export function pfmlMark(name: string): string {
  return `<|plamo:${name}|>`;
}

function assertWritten(value: unknown, said: string, allowEmpty = false): asserts value is string {
  const cap = said.charAt(0).toUpperCase() + said.slice(1);
  if (typeof value !== "string") {
    throw new Error(`${cap} is a text, not ${String(value)}.`);
  }
  if (!allowEmpty && value.trim().length === 0) {
    throw new Error(`${cap} is empty.`);
  }
}

/** Assemble PFML3 request pieces in the official template order (mirrors engine/pfml.py pfml_pieces). */
export function pfmlPieces(text: string, target: string | null | undefined, opts: PfmlOptions = {}): PfmlPiece[] {
  const history = opts.history ?? [];
  const glossary = opts.glossary ?? [];
  for (const pair of [...history, ...glossary]) {
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new Error("A pair of the history or of the glossary is two texts.");
    }
  }
  const saidTexts: Array<[unknown, string]> = [];
  for (let i = 0; i < history.length; i++) {
    saidTexts.push([history[i][0], `translated pair ${i + 1}`], [history[i][1], `translated pair ${i + 1}`]);
  }
  saidTexts.push([text, "the text"]);
  for (const [val, label] of saidTexts) assertWritten(val, label);

  if (target === null || target === undefined) {
    throw new Error("A translation needs the language to translate into.");
  }
  const normTarget = target === PFML_EASY_ALIAS ? PFML_EASY_JAPANESE : target;
  const normSource = opts.source === PFML_EASY_ALIAS ? PFML_EASY_JAPANESE : (opts.source ?? null);

  for (const [code, label] of [
    [normTarget, "target"],
    [normSource, "source"],
  ] as const) {
    if (code !== null && code !== PFML_EASY_JAPANESE && !Object.hasOwn(PFML_LANGUAGES, code)) {
      throw new Error(
        `The ${label} language ${JSON.stringify(code)} is not one PLaMo 3 Translate knows (${Object.keys(PFML_LANGUAGES).join(", ")} or ${PFML_EASY_JAPANESE}).`,
      );
    }
  }

  if (opts.context !== null && opts.context !== undefined) {
    assertWritten(opts.context, "the context", true);
  }
  if (opts.form !== null && opts.form !== undefined) {
    if ((opts.form !== "plain" && opts.form !== "polite") || normTarget !== PFML_FORMED) {
      throw new Error(`A form is one of ${PFML_FORMS.join(", ")}, and only a translation into ${PFML_FORMED} has one.`);
    }
  }
  for (let i = 0; i < glossary.length; i++) {
    assertWritten(glossary[i][0], `glossary pair ${i + 1}`);
    assertWritten(glossary[i][1], `glossary pair ${i + 1}`);
  }

  const tag = pfmlMark("tag");
  const msg = pfmlMark("msg");
  const key = pfmlMark("key");
  const val = pfmlMark("val");
  const idxMark = pfmlMark("index");
  const itemMark = pfmlMark("item");

  const element = (name: string, body: string | null = null, attrs: Record<string, string> = {}): PfmlPiece[] => {
    const out: PfmlPiece[] = [
      [true, tag],
      [false, name],
    ];
    for (const [ak, av] of Object.entries(attrs)) {
      out.push([true, key], [false, ak], [true, val], [false, av]);
    }
    out.push([true, msg]);
    if (body) out.push([false, body]);
    return out;
  };

  const sourceAttrs: Record<string, string> = normSource !== null ? { lang: normSource } : {};
  const pieces: PfmlPiece[] = element("dataset", "translation");
  if (opts.context) {
    pieces.push(...element("context", opts.context));
  }
  for (const [said, translation] of history) {
    pieces.push(...element("input", said, sourceAttrs), ...element("output", translation, { lang: normTarget }));
  }
  if (glossary.length > 0) {
    pieces.push([true, tag], [false, "glossary"]);
    for (const [term, translation] of glossary) {
      pieces.push([true, idxMark], [false, term], [true, itemMark], [false, translation]);
    }
  }
  pieces.push(...element("input", text, sourceAttrs));
  const outAttrs: Record<string, string> = { lang: normTarget };
  if (opts.form !== null && opts.form !== undefined) outAttrs.form = opts.form;
  pieces.push(...element("output", null, outAttrs));
  return pieces;
}

export type PfmlTokenizerLike = {
  specialTokenId: (mark: string) => number | undefined;
  encodeLiteral: (text: string) => number[];
};

/** Encode a PFML3 request into token IDs (mirrors engine/pfml.py pfml_tokens). */
export function pfmlTokens(tokenizer: PfmlTokenizerLike, text: string, target: string, opts: PfmlOptions = {}): number[] {
  const tokens: number[] = [];
  for (const [marked, piece] of pfmlPieces(text, target, opts)) {
    if (marked) {
      const id = tokenizer.specialTokenId(piece);
      if (id === undefined) {
        throw new Error(`This vocabulary has no ${piece}: not PLaMo's.`);
      }
      tokens.push(id);
    } else {
      const encoded = tokenizer.encodeLiteral(piece);
      for (let i = 0; i < encoded.length; i++) tokens.push(encoded[i]);
    }
  }
  return tokens;
}

// ---- Document splitting & recovery (engine/document.py) ----

export const DOC_CHUNK_TOKENS = 640;
export const DOC_HISTORY_TOKENS = 1280;
export const DOC_CHUNK_SHARE = 6;
export const DOC_HISTORY_SHARE = 3;
export const DOC_ROOM = 64;
export const DOC_LEAST = 384;
export const DOC_GLOSSARY_PAIR = 2;
export const DOC_HISTORY_PAIR = 16;
export const DOC_LONGER = 3;
export const DOC_MORE = 128;
export const DOC_RETRY_TOKENS = 256;
export const DOC_SHORT_SOURCE = 200;
export const DOC_SHORTER = 4;
export const DOC_AUTOMATIC = "auto";
export const DOC_JAPANESE_SHARE = 0.1;

export const DOC_PENALIZED = {
  dry_multiplier: 0.8,
  dry_base: 1.75,
  dry_allowed_length: 2,
  dry_penalty_last_n: -1,
  dry_sequence_breakers: ["\n", ":", '"', "*"] as const,
};

const TERMINALS = "。！？．";
const LATIN_TERMINALS = ".!?";
const CLOSINGS = "」』）)\"'”’";
const JAPANESE_QUOTES = "」』";
const CLAUSES = "、，,;；:：";
const BLANK_CHARS = " \t\r";
const ASCII_SPACE = " \t\n\x0c\r";
const WHITE_SPACE_CHARS = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
  0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

export function isBlankChar(ch: string): boolean {
  return ch.length > 0 && WHITE_SPACE_CHARS.has(ch.charCodeAt(0));
}

function trimmedEnd(text: string, start: number, end: number): number {
  let e = end;
  while (e > start && isBlankChar(text[e - 1])) e--;
  return e;
}

export type Span = [start: number, end: number, separated: number];

export function docParagraphs(text: string, start: number): Span[] {
  const found: Span[] = [];
  let s = start;
  let at = start;
  while (at < text.length) {
    if (text[at] === "\n") {
      let after = at + 1;
      while (after < text.length && BLANK_CHARS.includes(text[after])) after++;
      if (after < text.length && text[after] === "\n") {
        const end = trimmedEnd(text, s, at);
        let separated = after;
        while (separated < text.length && ASCII_SPACE.includes(text[separated])) separated++;
        if (end > s) found.push([s, end, separated]);
        s = at = separated;
        continue;
      }
    }
    at++;
  }
  if (s < text.length) {
    const end = trimmedEnd(text, s, text.length);
    if (end > s) found.push([s, end, text.length]);
  }
  return found;
}

export function docEndsSentence(text: string, start: number, end: number): boolean {
  let core = end;
  while (core > start && CLOSINGS.includes(text[core - 1])) core--;
  for (let i = core; i < end; i++) {
    if (JAPANESE_QUOTES.includes(text[i])) return true;
  }
  return core > start && (TERMINALS + LATIN_TERMINALS).includes(text[core - 1]);
}

export function docLinesAfterSentences(text: string, start: number, end: number, separated: number): Span[] {
  const parts: Span[] = [];
  let part = start;
  let at = start;
  while (at < end) {
    const nl = text.indexOf("\n", at);
    if (nl < 0 || nl >= end) break;
    const lineEnd = trimmedEnd(text, part, nl);
    let following = nl;
    while (following < end && isBlankChar(text[following])) following++;
    if (lineEnd > part && following < end && docEndsSentence(text, part, lineEnd)) {
      parts.push([part, lineEnd, following]);
      part = following;
    }
    at = Math.max(following, nl + 1);
  }
  parts.push([part, end, separated]);
  return parts;
}

export function docSentences(
  text: string,
  start: number,
  end: number,
  separated: number,
  atNewlines = false,
): Span[] {
  const parts: Span[] = [];
  let sentence = start;
  let at = start;
  while (at < end) {
    const ch = text[at++];
    const latin = LATIN_TERMINALS.includes(ch) && (at >= end || isBlankChar(text[at]));
    if (!(TERMINALS.includes(ch) || latin || (atNewlines && ch === "\n"))) continue;
    while (at < end && CLOSINGS.includes(text[at])) at++;
    const sentenceEnd = trimmedEnd(text, sentence, at);
    while (at < end && isBlankChar(text[at])) at++;
    if (at >= end) break;
    if (sentenceEnd > sentence) parts.push([sentence, sentenceEnd, at]);
    sentence = at;
  }
  if (sentence < end) {
    parts.push([sentence, end, separated]);
  } else if (parts.length > 0) {
    parts[parts.length - 1][2] = separated;
  }
  return parts;
}

export function docClauses(text: string, start: number, end: number, separated: number): Span[] {
  const parts: Span[] = [];
  let part = start;
  let at = start;
  while (at < end) {
    const ch = text[at];
    let partEnd: number;
    if (isBlankChar(ch)) {
      partEnd = at;
      at++;
    } else if (CLAUSES.includes(ch)) {
      at++;
      partEnd = at;
    } else {
      at++;
      continue;
    }
    while (at < end && isBlankChar(text[at])) at++;
    if (partEnd > part && at < end) {
      parts.push([part, partEnd, at]);
      part = at;
    }
  }
  parts.push([part, end, separated]);
  return parts;
}

export function docByCharacters(
  text: string,
  start: number,
  end: number,
  separated: number,
  most: number,
  count: (s: string) => number,
): Span[] {
  // Use Unicode code points so surrogate-pair slicing mirrors Python string slicing.
  const chars = Array.from(text.slice(start, end));
  const tokens = Math.max(count(text.slice(start, end)), 1);
  const each = Math.max(Math.floor((chars.length * most * 7) / 8 / tokens), 1);
  const cuts: number[] = [];
  let charPos = 0;
  let utf16Pos = start;
  for (let i = 0; i < chars.length; i++) {
    if (charPos > 0 && charPos % each === 0) cuts.push(utf16Pos);
    utf16Pos += chars[i].length;
    charPos++;
  }
  const out: Span[] = [];
  const starts = [start, ...cuts];
  for (let i = 0; i < cuts.length; i++) {
    out.push([starts[i], cuts[i], cuts[i]]);
  }
  out.push([cuts.length > 0 ? cuts[cuts.length - 1] : start, end, separated]);
  return out;
}

function docRefined(
  text: string,
  part: Span,
  most: number,
  count: (s: string) => number,
  way = 0,
): Span[] {
  const [start, end, separated] = part;
  if (count(text.slice(start, end)) <= most) return [part];
  if (way === 4) return docByCharacters(text, start, end, separated, most, count);
  const pieces =
    way === 0
      ? docLinesAfterSentences(text, start, end, separated)
      : way === 1
        ? docSentences(text, start, end, separated, false)
        : way === 2
          ? docSentences(text, start, end, separated, true)
          : docClauses(text, start, end, separated);
  const out: Span[] = [];
  for (const piece of pieces) {
    for (const sub of docRefined(text, piece, most, count, way + 1)) out.push(sub);
  }
  return out;
}

export function docSplit(
  text: string,
  most: number,
  count: (s: string) => number,
): [leading: string, chunks: Array<[chunk: string, separator: string]>] {
  let body = 0;
  while (body < text.length && isBlankChar(text[body])) body++;
  const parts: Span[] = [];
  for (const para of docParagraphs(text, body)) {
    for (const piece of docRefined(text, para, most, count)) parts.push(piece);
  }
  const counts = parts.map(([s, e]) => count(text.slice(s, e)));
  const chunks: Array<[string, string]> = [];
  let i = 0;
  while (i < parts.length) {
    const start = parts[i][0];
    let end = parts[i][1];
    let separated = parts[i][2];
    let estimate = counts[i];
    let j = i + 1;
    while (j < parts.length) {
      const [following, followingEnd, followingSeparated] = parts[j];
      let guess = estimate + count(text.slice(end, following)) + counts[j];
      if (guess > most - Math.floor(most / 16)) {
        const exact = count(text.slice(start, followingEnd));
        if (exact > most) break;
        guess = exact;
      }
      estimate = guess;
      end = followingEnd;
      separated = followingSeparated;
      j++;
    }
    chunks.push([text.slice(start, end), text.slice(end, separated)]);
    i = j;
  }
  return [text.slice(0, body), chunks];
}

export function docSentencesOf(text: string): [string, Array<[string, string]>] {
  let body = 0;
  while (body < text.length && isBlankChar(text[body])) body++;
  const out: Array<[string, string]> = [];
  for (const para of docParagraphs(text, body)) {
    for (const [s, e, sep] of docSentences(text, para[0], para[1], para[2])) {
      out.push([text.slice(s, e), text.slice(e, sep)]);
    }
  }
  return [text.slice(0, body), out];
}

export function docBudgets(
  count: (s: string) => number,
  contextLength: number,
  context?: string | null,
  glossary: ReadonlyArray<readonly [string, string]> = [],
  chunkTokens = DOC_CHUNK_TOKENS,
  historyTokens = DOC_HISTORY_TOKENS,
): [chunkMost: number, historyMost: number] {
  let fixed = (context ? count(context) : 0) + DOC_ROOM;
  for (const [term, said] of glossary) {
    fixed += count(term) + count(said) + DOC_GLOSSARY_PAIR;
  }
  const left = Math.max(contextLength - fixed, DOC_LEAST);
  return [
    Math.min(Math.floor(left / DOC_CHUNK_SHARE), chunkTokens),
    Math.min(Math.floor(left / DOC_HISTORY_SHARE), historyTokens),
  ];
}

export function docRecent<T>(pairs: readonly T[], costs: readonly number[], most: number): T[] {
  let used = 0;
  let first = pairs.length;
  for (let at = pairs.length - 1; at >= 0; at--) {
    used += costs[at];
    if (used > most) break;
    first = at;
  }
  return pairs.slice(first);
}

const KANA_RANGES: ReadonlyArray<readonly [number, number]> = [
  [0x3041, 0x30ff],
  [0x31f0, 0x31ff],
  [0xff66, 0xff9f],
];
const KANJI_RANGES: ReadonlyArray<readonly [number, number]> = [
  [0x3400, 0x4dbf],
  [0x4e00, 0x9fff],
  [0xf900, 0xfaff],
  [0x20000, 0x3ffff],
];

function isLetterCp(cp: number): boolean {
  if ((cp >= 0x41 && cp <= 0x5a) || (cp >= 0x61 && cp <= 0x7a)) return true;
  if (cp < 0x80) return false;
  const ch = String.fromCodePoint(cp);
  return !isBlankChar(ch) && cp !== 0x30fb && !(cp >= 0x2000 && cp <= 0x206f) && !(cp >= 0x3000 && cp <= 0x303f) && !(cp >= 0xff01 && cp <= 0xff0f) && !(cp >= 0xff1a && cp <= 0xff20) && !(cp >= 0xff3b && cp <= 0xff40) && !(cp >= 0xff5b && cp <= 0xff65);
}

/** Return true if text is Japanese (has kana and kana+kanji >= 10% of letters, matching engine/document.py). */
export function isJapaneseText(text: string): boolean {
  let kana = 0;
  let kanji = 0;
  let letters = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp === undefined || !isLetterCp(cp)) continue;
    letters++;
    if (KANA_RANGES.some(([lo, hi]) => cp >= lo && cp <= hi)) kana++;
    else if (KANJI_RANGES.some(([lo, hi]) => cp >= lo && cp <= hi)) kanji++;
  }
  return kana > 0 && kana + kanji >= DOC_JAPANESE_SHARE * letters;
}

export function automaticTarget(text: string): string {
  return isJapaneseText(text) ? "en" : PFML_FORMED;
}

export type DocEvent =
  | string
  | { type: "chunk"; index: number; count: number }
  | { type: "withdrawn"; characters: number }
  | { type: "cut"; index: number; reason: "loop" | "long" | "short"; source: string };

export type NativeDocRunStats = {
  tokens: number;
  sampled: number;
  prompt_tokens: number;
  seconds: number;
  prompt_seconds?: number;
  loop: number | null;
};

export type NativeDocModel = {
  seqLen: number;
  tokenizer: PfmlTokenizerLike;
  generate: (
    requestTokens: number[],
    opts: Record<string, unknown>,
  ) => { pieces: Iterable<string>; stats: () => NativeDocRunStats };
};

export type NativeDocTranslateOptions = {
  source?: string | null;
  form?: string | null;
  alone?: boolean;
  context?: string | null;
  glossary?: ReadonlyArray<readonly [string, string]>;
  chunkTokens?: number;
  historyTokens?: number;
  penalized?: Record<string, unknown> | null;
  sampling?: Record<string, unknown>;
};

export type NativeDocSummaryStats = {
  tokens: number;
  sampled: number;
  prompt_tokens: number;
  seconds: number;
  prompt_seconds: number;
  tokens_per_second: number;
  prompt_tokens_per_second: number;
  first_token_seconds: number;
  thought: null;
  thought_cut: false;
  chunks: number;
  retries: number;
  cut: number;
};

/** Apply a stream of DocEvents into final string (mirrors engine/document.py applied()). */
export function applyDocEvents(events: Iterable<DocEvent>, cutMark = ""): string {
  let out = "";
  for (const ev of events) {
    if (typeof ev === "string") {
      out += ev;
    } else if (ev.type === "withdrawn") {
      const cps = Array.from(out);
      out = cps.slice(0, Math.max(0, cps.length - ev.characters)).join("");
    } else if (ev.type === "cut") {
      out += cutMark;
    }
  }
  return out;
}

/**
 * Pure-TS PLaMo 3 document translator mirroring engine/document.py page_translation():
 * splits by paragraphs/sentences/clauses, runs chunks with rolling history, retries runaways
 * with finer splits + DRY penalty, and emits chunk/withdrawn/cut events.
 */
export function* pageTranslationNative(
  model: NativeDocModel,
  text: string,
  target = DOC_AUTOMATIC,
  opts: NativeDocTranslateOptions = {},
): Generator<DocEvent, NativeDocSummaryStats> {
  const count = (said: string) => model.tokenizer.encodeLiteral(said).length;
  const glossary = opts.glossary ?? [];
  let resolvedTarget = target;
  let resolvedForm = opts.form ?? null;
  if (resolvedTarget === DOC_AUTOMATIC) {
    resolvedTarget = automaticTarget(text);
    resolvedForm = resolvedTarget === PFML_FORMED ? resolvedForm : null;
  }

  const [chunkMost, historyMost] = docBudgets(
    count,
    model.seqLen,
    opts.context,
    glossary,
    opts.chunkTokens ?? DOC_CHUNK_TOKENS,
    opts.historyTokens ?? DOC_HISTORY_TOKENS,
  );
  const [leading, chunks] = docSplit(text, chunkMost, count);
  const pairs: Array<[string, string]> = [];
  const costs: number[] = [];
  const sums = { tokens: 0, sampled: 0, prompt_tokens: 0, seconds: 0, prompt_seconds: 0 };
  let retries = 0;
  let cut = 0;
  let writtenCps = 0;
  const began = performance.now();
  let firstAt: number | null = null;
  const penalized = opts.alone ? null : (opts.penalized === undefined ? DOC_PENALIZED : opts.penalized);

  function* emitText(s: string): Generator<DocEvent> {
    if (!s) return;
    writtenCps += Array.from(s).length;
    if (firstAt === null) firstAt = performance.now();
    yield s;
  }

  function* withdraw(startCp: number): Generator<DocEvent> {
    if (writtenCps > startCp) {
      yield { type: "withdrawn", characters: writtenCps - startCp };
      writtenCps = startCp;
    }
  }

  function* runOnce(
    source: string,
    extraPenalized: Record<string, unknown> | null = null,
  ): Generator<DocEvent, { text: string; reason: "loop" | "long" | "short" | null; keep: number | null }> {
    const request = pfmlTokens(model.tokenizer, source, resolvedTarget, {
      source: opts.source,
      form: resolvedForm,
      context: opts.context,
      glossary,
      history: docRecent(pairs, costs, historyMost),
    });
    const sourceTokens = count(source);
    const written: string[] = [];
    const run = model.generate(request, {
      steps: request.length + 1 + DOC_LONGER * sourceTokens + DOC_MORE,
      echo: false,
      loops: true,
      ...(opts.sampling ?? {}),
      ...(extraPenalized ?? {}),
    });
    for (const piece of run.pieces) {
      written.push(piece);
      yield* emitText(piece);
    }
    const st = run.stats();
    sums.tokens += st.tokens;
    sums.sampled += st.sampled;
    sums.prompt_tokens += st.prompt_tokens;
    sums.seconds += st.seconds;
    sums.prompt_seconds += st.prompt_seconds ?? 0;
    const tokCount = st.tokens - st.prompt_tokens;
    let reason: "loop" | "long" | "short" | null = null;
    if (st.loop !== null) reason = "loop";
    else if (st.sampled <= tokCount) reason = "long";
    else if (sourceTokens >= DOC_SHORT_SOURCE && tokCount * DOC_SHORTER < sourceTokens) reason = "short";
    return { text: written.join(""), reason, keep: st.loop };
  }

  function* translatePiece(index: number, chunkText: string, level = 0): Generator<DocEvent> {
    const startCp = writtenCps;
    let res = yield* runOnce(chunkText);
    if (res.reason === null) {
      const trimmed = res.text.trim();
      if (trimmed) {
        pairs.push([chunkText, trimmed]);
        costs.push(count(chunkText) + count(trimmed) + DOC_HISTORY_PAIR);
      }
      return;
    }
    retries++;
    let finerLeading = "";
    let finerPieces: Array<[string, string]> = [];
    let nextLevel = level;
    let foundFiner = false;
    for (let f = level; f < 2; f++) {
      const [ld, pcs] = f === 0 ? docSplit(chunkText, DOC_RETRY_TOKENS, count) : docSentencesOf(chunkText);
      if (pcs.length > 1) {
        finerLeading = ld;
        finerPieces = pcs;
        nextLevel = f + 1;
        foundFiner = true;
        break;
      }
    }
    if (!foundFiner) {
      if (penalized !== null) {
        yield* withdraw(startCp);
        res = yield* runOnce(chunkText, penalized);
        if (res.reason === null) {
          const trimmed = res.text.trim();
          if (trimmed) {
            pairs.push([chunkText, trimmed]);
            costs.push(count(chunkText) + count(trimmed) + DOC_HISTORY_PAIR);
          }
          return;
        }
      }
      if (res.reason === "loop" && res.keep !== null) {
        yield* withdraw(startCp + res.keep);
      }
      cut++;
      yield { type: "cut", index, reason: res.reason, source: chunkText };
      return;
    }
    yield* withdraw(startCp);
    yield* emitText(finerLeading);
    for (const [subPiece, sep] of finerPieces) {
      yield* translatePiece(index, subPiece, nextLevel);
      yield* emitText(sep);
    }
  }

  yield* emitText(leading);
  for (let idx = 0; idx < chunks.length; idx++) {
    yield { type: "chunk", index: idx, count: chunks.length };
    const [chunkText, sep] = chunks[idx];
    yield* translatePiece(idx, chunkText);
    yield* emitText(sep);
  }

  const drawing = sums.seconds - sums.prompt_seconds;
  return {
    ...sums,
    tokens_per_second: drawing > 0 ? sums.sampled / drawing : 0,
    prompt_tokens_per_second: sums.prompt_seconds > 0 ? sums.prompt_tokens / sums.prompt_seconds : 0,
    first_token_seconds: firstAt !== null ? (firstAt - began) / 1000 : 0,
    thought: null,
    thought_cut: false,
    chunks: chunks.length,
    retries,
    cut,
  };
}

// ---- Marian / Sentence-stretch streaming helpers (engine/translating.py) ----

export const TRANSLATION_PIECES = 127;
export const TRANSLATION_SPACES: Record<string, string> = { en: " ", ja: "" };

/** Split encoded source pieces into stretches of at most 127 tokens each ending with EOS (engine/translating.py). */
export function buildTranslationStretches(pieces: readonly number[], eosId: number): number[][] {
  const stretches: number[][] = [];
  for (let at = 0; at < pieces.length; at += TRANSLATION_PIECES) {
    const slice = pieces.slice(at, at + TRANSLATION_PIECES);
    stretches.push([...slice, eosId]);
  }
  return stretches;
}
