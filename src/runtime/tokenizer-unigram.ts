// src/runtime/tokenizer-unigram.ts (T889.2.1): Pure-TS SentencePiece Charsmap normalizer,
// Unigram / PLaMo Viterbi tokenizer, and Spark / Tekken / GPT-4o class pre-tokenizers
// matching src/python/engine/pretokenize.py and src/python/engine/tokenizer.py.
// Zero ambient DataView/TextEncoder/TextDecoder/RegExp constructor usage.
import { parseTokenizerBin } from "./tokenizer-bin.ts";
function unigramDecodeUtf8(bytes: Uint8Array): string {
  let out = "";
  let i = 0;
  while (i < bytes.length) {
    const b0 = bytes[i];
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
      i++;
    } else if ((b0 & 0xe0) === 0xc0 && i + 1 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (bytes[i + 1] & 0x3f));
      i += 2;
    } else if ((b0 & 0xf0) === 0xe0 && i + 2 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80) {
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f));
      i += 3;
    } else if ((b0 & 0xf8) === 0xf0 && i + 3 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80 && (bytes[i + 2] & 0xc0) === 0x80 && (bytes[i + 3] & 0xc0) === 0x80) {
      const cp = (((b0 & 0x07) << 18) | ((bytes[i + 1] & 0x3f) << 12) | ((bytes[i + 2] & 0x3f) << 6) | (bytes[i + 3] & 0x3f)) - 0x10000;
      out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
      i += 4;
    } else {
      out += "\uFFFD";
      i++;
    }
  }
  return out;
}

const UNIGRAM_UNMATCHABLE = -1e8;
const PLAMO_UNKNOWN = 10_000_000;

function unigramEncodeUtf8(text: string): Uint8Array {
  const out: number[] = [];
  for (let i = 0; i < text.length; i++) {
    let cp = text.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < text.length) {
      const lo = text.charCodeAt(i + 1);
      if (lo >= 0xdc00 && lo <= 0xdfff) {
        cp = ((cp - 0xd800) << 10) + (lo - 0xdc00) + 0x10000;
        i++;
      }
    }
    if (cp < 0x80) out.push(cp);
    else if (cp < 0x800) out.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
    else if (cp < 0x10000) out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    else out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
  }
  return Uint8Array.from(out);
}

function unigramReadU32LE(data: Uint8Array, offset: number): number {
  return (data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24)) >>> 0;
}

// ---- SentencePiece Darts-clone Charsmap (engine/pretokenize.py Charsmap) ----

export class Charsmap {
  private readonly units: Uint32Array;
  private readonly texts: Uint8Array;
  private readonly starts = new Uint8Array(256);
  private readonly found = new Map<number, Uint8Array>();

  constructor(blob: Uint8Array) {
    const size = unigramReadU32LE(blob, 0);
    const unitCount = size >>> 2;
    this.units = new Uint32Array(unitCount);
    for (let i = 0; i < unitCount; i++) {
      this.units[i] = unigramReadU32LE(blob, 4 + i * 4);
    }
    this.texts = blob.subarray(4 + size);
    const root = this.units.length > 0 ? Charsmap.offset(this.units[0]) : 0;
    for (let b = 0; b < 256; b++) {
      if (b >= 0x80 && b < 0xc0) continue;
      const idx = root ^ b;
      if (idx < unitCount && (this.units[idx] & 0x800000ff) === b) {
        this.starts[b] = 1;
      }
    }
  }

  private static offset(unit: number): number {
    return (unit >>> 10) << ((unit & 0x200) >>> 6);
  }

  replaced(text: string): string {
    if (!text || this.units.length === 0) return text;
    const data = unigramEncodeUtf8(text);
    const units = this.units;
    const size = units.length;
    const root = Charsmap.offset(units[0]);
    const out: number[] = [];
    let i = 0;

    while (i < data.length) {
      if (!this.starts[data[i]]) {
        out.push(data[i++]);
        continue;
      }
      let node = root;
      let longest = 0;
      let value = 0;
      for (let j = i; j < data.length; j++) {
        node ^= data[j];
        if (node >= size || (units[node] & 0x800000ff) !== data[j]) break;
        const unit = units[node];
        node ^= Charsmap.offset(unit);
        if ((unit & 0x100) !== 0) {
          longest = j + 1 - i;
          value = units[node] & 0x7fffffff;
        }
      }
      if (longest > 0) {
        let rep = this.found.get(value);
        if (!rep) {
          let nul = value;
          while (nul < this.texts.length && this.texts[nul] !== 0) nul++;
          rep = this.texts.subarray(value, nul);
          this.found.set(value, rep);
        }
        for (let k = 0; k < rep.length; k++) out.push(rep[k]);
        i += longest;
      } else {
        const b0 = data[i];
        const charLen = b0 < 0xc0 ? 1 : b0 < 0xe0 ? 2 : b0 < 0xf0 ? 3 : 4;
        const end = Math.min(data.length, i + charLen);
        for (let k = i; k < end; k++) out.push(data[k]);
        i = end;
      }
    }
    return unigramDecodeUtf8(Uint8Array.from(out));
  }
}

// ---- Extended Pre-tokenizers: SparkClasses, TekkenClasses, GptFourClasses ----

const WHITE_SPACE_CODES = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006,
  0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

const RE_LU = /^\p{Lu}$/u;
const RE_LT = /^\p{Lt}$/u;
const RE_LL = /^\p{Ll}$/u;
const RE_LM_LO = /^[\p{Lm}\p{Lo}]$/u;
const RE_LETTER = /^\p{L}$/u;
const RE_NUMBER = /^\p{N}$/u;
const RE_MARK = /^\p{M}$/u;
const RE_PUNCT_SYM = /^[\p{P}\p{S}]$/u;

function isOnigSpace(ch: string, cp: number): boolean {
  if (cp >= 0x1c && cp <= 0x1f) return false;
  return WHITE_SPACE_CODES.has(cp) || /^\s$/u.test(ch);
}

function isKanjiKana(cp: number): boolean {
  return (cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x309f) || (cp >= 0x30a0 && cp <= 0x30ff);
}

/** Classify a character per Python SparkClasses (engine/pretokenize.py). */
export function sparkClassOf(ch: string): string {
  const cp = ch.codePointAt(0) ?? 0;
  if (ch === " " || ch === "\r" || ch === "\n") return ch;
  if (isOnigSpace(ch, cp)) return "\t";
  if (RE_NUMBER.test(ch)) return "0";
  if (isKanjiKana(cp)) {
    if (RE_LETTER.test(ch)) return "k";
    if (RE_PUNCT_SYM.test(ch)) return "q";
    if (RE_MARK.test(ch)) return "m";
    return "z";
  }
  if (RE_LETTER.test(ch)) return cp < 0x80 ? "A" : "a";
  if (RE_PUNCT_SYM.test(ch)) return cp < 0x80 ? "!" : "p";
  return RE_MARK.test(ch) ? "~" : "x";
}

/** Classify a character per Python TekkenClasses (engine/pretokenize.py). */
export function tekkenClassOf(ch: string): string {
  const cp = ch.codePointAt(0) ?? 0;
  if (ch === " " || ch === "\r" || ch === "\n" || ch === "/") return ch;
  if (isOnigSpace(ch, cp)) return "\t";
  if (RE_LU.test(ch) || RE_LT.test(ch)) return "U";
  if (RE_LL.test(ch)) return "l";
  if (RE_LM_LO.test(ch)) return "o";
  if (RE_MARK.test(ch)) return "~";
  if (RE_NUMBER.test(ch)) return "0";
  return "!";
}

const GPT4O_LITERAL = new Set(Array.from("'STREVMLDstrevmld\u017f"));

/** Classify a character per Python GptFourClasses (engine/pretokenize.py). */
export function gpt4oClassOf(ch: string): string {
  if (GPT4O_LITERAL.has(ch)) return ch;
  const base = tekkenClassOf(ch);
  return base === "l" ? "w" : base;
}

const SPARK_STAGE_0 = /0|[^0]+/g;
const SPARK_STAGE_1 = /[kqmz]+|[^kqmz]+/g;
const SPARK_STAGE_2 = /!A+|[^\r\nAak!pq]?[Aak~m]+| ?[!pq]+|[\r\n]|[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]+/g;
const TEKKEN_STAGE_0 =
  /[^\r\nUlo0]?[Uo~]*[lo~]+|[^\r\nUlo0]?[Uo~]+[lo~]*|0| ?[^ \t\r\nUlo0]+[\r\n/]*|[ \t\r\n]*[\r\n]+|[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]+/g;
const GPT4O_STAGE_0 =
  /[^\r\nUwoSTREVMLDstrevmldſ0]?[Uo~STREVMLD]*[wo~strevmldſ]+(?:'[sSdDmMtT]|'[rR][eE]|'[vV][eE]|'[lL][lL])?|[^\r\nUwoSTREVMLDstrevmldſ0]?[Uo~STREVMLD]+[wo~strevmldſ]*(?:'[sSdDmMtT]|'[rR][eE]|'[vV][eE]|'[lL][lL])?|0{1,3}| ?[^ \t\r\nUwoSTREVMLDstrevmldſ0]+[\r\n/]*|[ \t\r\n]*[\r\n]+|[ \t\r\n]+(?![^ \t\r\n])|[ \t\r\n]+/g;

type UnigramSpan = [number, number];

function isolatedUnigramSpans(re: typeof SPARK_STAGE_0, classes: string, start: number, end: number): UnigramSpan[] {
  const out: UnigramSpan[] = [];
  const sub = classes.slice(start, end);
  re.lastIndex = 0;
  let at = 0;
  let m = re.exec(sub);
  while (m !== null) {
    if (m.index > at) out.push([start + at, start + m.index]);
    out.push([start + m.index, start + m.index + m[0].length]);
    at = m.index + m[0].length;
    if (m[0].length === 0) re.lastIndex++;
    m = re.exec(sub);
  }
  if (at < sub.length) out.push([start + at, end]);
  return out;
}

export type ExtendedPretokenizer = "spark2_5" | "tekken" | "gpt4o";

export function isExtendedPretokenizer(name: unknown): name is ExtendedPretokenizer {
  return name === "spark2_5" || name === "tekken" || name === "gpt4o";
}

/** Run Spark-X2.5 / Tekken / GPT-4o class-based pre-tokenization (matches engine/pretokenize.py). */
export function pretokenizeExtended(text: string, mode: ExtendedPretokenizer): string[] {
  if (!text) return [];
  const chars = Array.from(text);
  // Map code-point index -> UTF-16 offset so surrogate pairs slice identically to Python string indices
  const cpToUtf16 = new Int32Array(chars.length + 1);
  let u16 = 0;
  for (let i = 0; i < chars.length; i++) {
    cpToUtf16[i] = u16;
    u16 += chars[i].length;
  }
  cpToUtf16[chars.length] = u16;

  const classifier = mode === "spark2_5" ? sparkClassOf : mode === "tekken" ? tekkenClassOf : gpt4oClassOf;
  const classes = chars.map(classifier).join("");
  const stages = mode === "spark2_5" ? [SPARK_STAGE_0, SPARK_STAGE_1, SPARK_STAGE_2] : mode === "tekken" ? [TEKKEN_STAGE_0] : [GPT4O_STAGE_0];

  let spans: UnigramSpan[] = [[0, chars.length]];
  for (const stage of stages) {
    const next: UnigramSpan[] = [];
    for (const [s, e] of spans) {
      for (const sp of isolatedUnigramSpans(stage, classes, s, e)) next.push(sp);
    }
    spans = next;
  }
  return spans.map(([s, e]) => text.slice(cpToUtf16[s], cpToUtf16[e]));
}

// ---- Unigram / PLaMo Viterbi Tokenizer (engine/tokenizer.py) ----

export type UnigramKind = "unigram" | "plamo";

export type UnigramOptions = {
  kind?: UnigramKind;
  nfkc?: boolean;
  nfc?: boolean;
  collapse?: boolean;
  lowercase?: boolean;
  prefixed?: false | "every" | "wanting" | "never";
  spaced?: boolean;
  unknown?: number | null;
  spaces?: number | null;
  repeats?: number | null;
};

function isStrictUtf8(bytes: Uint8Array): string | null {
  let out = "";
  let i = 0;
  while (i < bytes.length) {
    const b0 = bytes[i];
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
      i++;
    } else if (b0 >= 0xc2 && b0 <= 0xdf && i + 1 < bytes.length && (bytes[i + 1] & 0xc0) === 0x80) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (bytes[i + 1] & 0x3f));
      i += 2;
    } else if (b0 >= 0xe0 && b0 <= 0xef && i + 2 < bytes.length) {
      const b1 = bytes[i + 1];
      const b2 = bytes[i + 2];
      const ok1 = b0 === 0xe0 ? b1 >= 0xa0 && b1 <= 0xbf : b0 === 0xed ? b1 >= 0x80 && b1 <= 0x9f : (b1 & 0xc0) === 0x80;
      if (!ok1 || (b2 & 0xc0) !== 0x80) return null;
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
      i += 3;
    } else if (b0 >= 0xf0 && b0 <= 0xf4 && i + 3 < bytes.length) {
      const b1 = bytes[i + 1];
      const b2 = bytes[i + 2];
      const b3 = bytes[i + 3];
      const ok1 = b0 === 0xf0 ? b1 >= 0x90 && b1 <= 0xbf : b0 === 0xf4 ? b1 >= 0x80 && b1 <= 0x8f : (b1 & 0xc0) === 0x80;
      if (!ok1 || (b2 & 0xc0) !== 0x80 || (b3 & 0xc0) !== 0x80) return null;
      const cp = (((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f)) - 0x10000;
      out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
      i += 4;
    } else {
      return null;
    }
  }
  return out;
}

function unigramBytesKey(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
  return out;
}

const PLAMO_SPECIAL_RE = /(<\|plamo:[^|\s]{0,64}\|>)/g;
const PLAMO_CONTROL_RE = /<\|plamo:|plamo\|>/;
const PLAMO_CUT = "\uee00";

export class UnigramTokenizer {
  readonly kind: UnigramKind;
  readonly vocab: Uint8Array[];
  readonly scores: Float32Array;
  readonly charsmap: Charsmap | null;
  private readonly byteTokens = new Int32Array(256);
  private readonly rawIndex = new Map<string, number>();
  private readonly pieces = new Map<string, number>();
  private readonly literalPieces = new Map<string, number>();
  private readonly reach = new Map<string, number>();
  private readonly points: Int32Array;
  private readonly unknownScore: number;
  private readonly opts: Required<Omit<UnigramOptions, "spaces" | "repeats">> & {
    spaces: number | null;
    repeats: number | null;
  };

  constructor(data: Uint8Array, vocabSize: number, opts: UnigramOptions = {}) {
    const parsed = parseTokenizerBin(data, vocabSize);
    this.kind = opts.kind ?? "unigram";
    this.vocab = parsed.pieces.map((p) => p.bytes);
    this.scores = Float32Array.from(parsed.pieces, (p) => p.score);
    this.charsmap = parsed.charsmap ? new Charsmap(parsed.charsmap) : null;
    this.opts = {
      kind: this.kind,
      nfkc: opts.nfkc ?? false,
      nfc: opts.nfc ?? false,
      collapse: opts.collapse ?? false,
      lowercase: opts.lowercase ?? false,
      prefixed: opts.prefixed ?? false,
      spaced: opts.spaced ?? false,
      unknown: opts.unknown ?? null,
      spaces: opts.spaces ?? null,
      repeats: opts.repeats ?? null,
    };

    let minMatchable = Number.POSITIVE_INFINITY;
    for (let i = 0; i < this.vocab.length; i++) {
      const piece = this.vocab[i];
      const key = unigramBytesKey(piece);
      if (!this.rawIndex.has(key)) this.rawIndex.set(key, i);
      const score = this.scores[i];
      if (score > UNIGRAM_UNMATCHABLE && score < minMatchable) minMatchable = score;
    }
    this.unknownScore = (Number.isFinite(minMatchable) ? minMatchable : 0) - 10.0;

    for (let b = 0; b < 256; b++) {
      const hex = b.toString(16).toUpperCase().padStart(2, "0");
      const tokenKey = `<0x${hex}>`;
      const found = this.rawIndex.get(tokenKey);
      this.byteTokens[b] = found !== undefined ? found : b + 3;
    }

    this.points = new Int32Array(this.scores.length);
    for (let i = 0; i < this.scores.length; i++) {
      this.points[i] = Math.round(this.scores[i] * 1e4);
    }

    for (const [key, id] of this.rawIndex.entries()) {
      const bytes = Uint8Array.from(key, (ch) => ch.charCodeAt(0));
      const text = isStrictUtf8(bytes);
      if (text === null) continue;
      if (this.scores[id] > UNIGRAM_UNMATCHABLE) {
        this.pieces.set(text, id);
        if (!PLAMO_CONTROL_RE.test(text)) {
          this.literalPieces.set(text, id);
        }
        const cps = Array.from(text);
        if (cps.length > 1) {
          const prefix2 = cps[0] + cps[1];
          const prevReach = this.reach.get(prefix2) ?? 0;
          if (cps.length > prevReach) this.reach.set(prefix2, cps.length);
        }
      }
    }
  }

  specialTokenId(mark: string): number | undefined {
    return this.rawIndex.get(unigramBytesKey(unigramEncodeUtf8(mark)));
  }

  private normalize(text: string): string {
    let out = text;
    if (this.opts.lowercase) out = out.toLowerCase();
    if (this.charsmap) out = this.charsmap.replaced(out);
    if (this.opts.nfkc) out = out.normalize("NFKC");
    if (this.opts.nfc) out = out.normalize("NFC");
    if (this.opts.collapse) {
      out = out.replace(/ {2,}/g, " ").replace(/^ +| +$/g, "");
    }
    if (this.kind === "unigram") {
      out = out.replaceAll("\u2581", " ");
    }
    return out;
  }

  private encodeBytesFallback(ch: string): number[] {
    const raw = unigramEncodeUtf8(ch);
    const out: number[] = [];
    for (let i = 0; i < raw.length; i++) out.push(this.byteTokens[raw[i]]);
    return out;
  }

  private viterbiUnigram(text: string): number[] {
    const chars = Array.from(text);
    const n = chars.length;
    const best = new Float64Array(n + 1).fill(Number.NEGATIVE_INFINITY);
    best[0] = 0;
    const back: Array<[number, number[]] | null> = new Array(n + 1).fill(null);

    for (let i = 0; i < n; i++) {
      const here = best[i];
      if (here === Number.NEGATIVE_INFINITY) continue;
      const prefix2 = i + 1 < n ? chars[i] + chars[i + 1] : chars[i];
      const maxLen = this.reach.get(prefix2) ?? 1;
      const limit = Math.min(n, i + maxLen);
      let sub = "";
      for (let j = i + 1; j <= limit; j++) {
        sub += chars[j - 1];
        const id = this.pieces.get(sub);
        if (id !== undefined && here + this.scores[id] > best[j]) {
          best[j] = here + this.scores[id];
          back[j] = [i, [id]];
        }
      }
      const prev = back[i + 1];
      if (prev === null || prev[0] !== i) {
        const score = here + this.unknownScore;
        if (score > best[i + 1]) {
          const spelled =
            this.opts.unknown !== null ? [this.opts.unknown] : this.encodeBytesFallback(chars[i]);
          best[i + 1] = score;
          back[i + 1] = [i, spelled];
        }
      }
    }

    const tokens: number[] = [];
    let j = n;
    while (j > 0) {
      const step = back[j];
      if (!step) break;
      const [i, ids] = step;
      if (
        this.opts.unknown !== null &&
        ids.length === 1 &&
        ids[0] === this.opts.unknown &&
        tokens[0] === this.opts.unknown
      ) {
        // Collapse consecutive unknown characters into one unknown token
      } else {
        for (let k = ids.length - 1; k >= 0; k--) tokens.unshift(ids[k]);
      }
      j = i;
    }
    return tokens;
  }

  private cutPlamoBreaks(text: string): string {
    let out = text.replace(PLAMO_SPECIAL_RE, `${PLAMO_CUT}$1${PLAMO_CUT}`);
    const repeats = this.opts.repeats;
    if (repeats !== null && repeats >= 2) {
      const chars = Array.from(out);
      const rebuilt: string[] = [];
      let i = 0;
      while (i < chars.length) {
        let j = i + 1;
        while (j < chars.length && chars[j] === chars[i]) j++;
        const run = chars.slice(i, j).join("");
        if (j - i >= repeats) rebuilt.push(PLAMO_CUT, run, PLAMO_CUT);
        else rebuilt.push(run);
        i = j;
      }
      out = rebuilt.join("");
    }
    const spaces = this.opts.spaces;
    if (spaces !== null && spaces >= 1) {
      const rebuilt: string[] = [];
      let i = 0;
      while (i < out.length) {
        if (out[i] === " ") {
          let j = i + 1;
          while (j < out.length && out[j] === " ") j++;
          const run = out.slice(i, j);
          if (j - i >= spaces) rebuilt.push(PLAMO_CUT, run, PLAMO_CUT);
          else rebuilt.push(run);
          i = j;
        } else {
          rebuilt.push(out[i]);
          i++;
        }
      }
      out = rebuilt.join("");
    }
    return out;
  }

  private plamoSearch(text: string, table: Map<string, number>): number[] {
    const chars = Array.from(text);
    const n = chars.length;
    const cost = new Float64Array(n + 1);
    const takenLen = new Int32Array(n);
    const takenId = new Int32Array(n).fill(-1);

    for (let i = n - 1; i >= 0; i--) {
      let best = Number.POSITIVE_INFINITY;
      let bestLen = 1;
      let bestId = -1;
      const prefix2 = i + 1 < n ? chars[i] + chars[i + 1] : chars[i];
      const maxLen = this.reach.get(prefix2) ?? 1;
      const limit = Math.min(n, i + maxLen);

      // Build substrings from i..limit then scan longest down
      const subs: string[] = new Array(limit - i);
      let cur = "";
      for (let k = 0; k < subs.length; k++) {
        cur += chars[i + k];
        subs[k] = cur;
      }
      for (let len = subs.length; len >= 1; len--) {
        const id = table.get(subs[len - 1]);
        if (id !== undefined) {
          const c = cost[i + len] - this.points[id];
          if (c < best) {
            best = c;
            bestLen = len;
            bestId = id;
          }
        }
      }
      const unkCost = cost[i + 1] + PLAMO_UNKNOWN;
      if (unkCost < best) {
        best = unkCost;
        bestLen = 1;
        bestId = -1;
      }
      cost[i] = best;
      takenLen[i] = bestLen;
      takenId[i] = bestId;
    }

    const tokens: number[] = [];
    for (let i = 0; i < n; i += takenLen[i]) {
      const id = takenId[i];
      if (id >= 0) {
        tokens.push(id);
      } else {
        for (const bt of this.encodeBytesFallback(chars[i])) tokens.push(bt);
      }
    }
    return tokens;
  }

  encode(text: string, opts: { literal?: boolean } = {}): number[] {
    if (!text) return [];
    let part = this.normalize(text);
    if (!part) return [];
    if (this.kind === "plamo") {
      const table = opts.literal ? this.literalPieces : this.pieces;
      const cut = this.cutPlamoBreaks(part);
      const out: number[] = [];
      for (const stretch of cut.split(PLAMO_CUT)) {
        if (!stretch) continue;
        for (const id of this.plamoSearch(stretch, table)) out.push(id);
      }
      return out;
    }
    if (opts.literal) {
      throw new Error("A unigram tokenizer reads no text literally");
    }
    if (this.opts.prefixed !== "never" && !(this.opts.spaced && part.startsWith(" "))) {
      part = ` ${part}`;
    }
    return this.viterbiUnigram(part);
  }

  decodeBytes(prevToken: number, token: number, bos = 1): Uint8Array {
    if (token === this.opts.unknown) return new Uint8Array(0);
    let piece = this.vocab[token];
    if (this.kind === "unigram" && prevToken === bos && piece.length > 0 && piece[0] === 0x20 && this.opts.prefixed !== "never") {
      piece = piece.subarray(1);
    }
    if (piece.length === 6 && piece[0] === 0x3c && piece[1] === 0x30 && piece[2] === 0x78 && piece[5] === 0x3e) {
      const val = Number.parseInt(String.fromCharCode(piece[3], piece[4]), 16);
      if (val >= 0 && val < 256) return new Uint8Array([val]);
    }
    return piece;
  }
}
