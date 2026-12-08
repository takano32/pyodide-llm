// src/runtime/tokenizer-bytebpe.ts (T883.2.1): Pure-TS byte-level BPE tokenizer
// (GPT-2 / Qwen2 / Qwen3 / Qwen3.5 / Llama 3 / SmolLM2) matching src/python/engine/tokenizer.py.
// Zero ambient DataView/TextEncoder/TextDecoder/RegExp usage (compatible with tests/types.ts AMBIENT).
import { parseTokenizerBin } from "./tokenizer-bin.ts";
import { isExtendedPretokenizer, pretokenizeExtended } from "./tokenizer-unigram.ts";

const UNMATCHABLE = -1e8;

export type ByteBpePretokenizer = "gpt2" | "gpt2-digits" | "qwen" | "qwen35" | "llama3" | "minicpm5" | "spark2_5" | "tekken" | "gpt4o";

export type ByteBpeOptions = {
  pretokenizer?: ByteBpePretokenizer;
  ignoreMerges?: boolean;
  nfc?: boolean;
  nfkc?: boolean;
  lowercase?: boolean;
};

// GPT-2 byte <-> printable Unicode character table (matching Python engine/pretokenize.py byte_chars())
const BYTE_TO_CHAR: string[] = new Array<string>(256);
const CHAR_TO_BYTE = new Map<string, number>();
{
  const direct = new Set<number>();
  for (let b = 0x21; b <= 0x7e; b++) direct.add(b);
  for (let b = 0xa1; b <= 0xac; b++) direct.add(b);
  for (let b = 0xae; b <= 0xff; b++) direct.add(b);
  let next = 256;
  for (let b = 0; b < 256; b++) {
    const code = direct.has(b) ? b : next++;
    const ch = String.fromCharCode(code);
    BYTE_TO_CHAR[b] = ch;
    CHAR_TO_BYTE.set(ch, b);
  }
}

function encodeUtf8Bytes(text: string): number[] {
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
  return out;
}

export function decodeUtf8Bytes(bytes: Uint8Array): string {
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
    } else if (
      (b0 & 0xf0) === 0xe0 &&
      i + 2 < bytes.length &&
      (bytes[i + 1] & 0xc0) === 0x80 &&
      (bytes[i + 2] & 0xc0) === 0x80
    ) {
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f));
      i += 3;
    } else if (
      (b0 & 0xf8) === 0xf0 &&
      i + 3 < bytes.length &&
      (bytes[i + 1] & 0xc0) === 0x80 &&
      (bytes[i + 2] & 0xc0) === 0x80 &&
      (bytes[i + 3] & 0xc0) === 0x80
    ) {
      const cp =
        (((b0 & 0x07) << 18) |
          ((bytes[i + 1] & 0x3f) << 12) |
          ((bytes[i + 2] & 0x3f) << 6) |
          (bytes[i + 3] & 0x3f)) -
        0x10000;
      out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
      i += 4;
    } else {
      out += "\uFFFD";
      i++;
    }
  }
  return out;
}

/** Incrementally decode UTF-8 bytes while holding back any trailing incomplete multi-byte sequence. */
export function decodeUtf8Streaming(pending: readonly number[], nextBytes: Uint8Array): { text: string; pending: number[] } {
  const buf = new Uint8Array(pending.length + nextBytes.length);
  for (let i = 0; i < pending.length; i++) buf[i] = pending[i];
  buf.set(nextBytes, pending.length);
  let cut = buf.length;
  const minCheck = Math.max(0, buf.length - 3);
  for (let idx = buf.length - 1; idx >= minCheck; idx--) {
    const b = buf[idx];
    if ((b & 0xc0) === 0x80) continue;
    let needed = 1;
    if ((b & 0xe0) === 0xc0) needed = 2;
    else if ((b & 0xf0) === 0xe0) needed = 3;
    else if ((b & 0xf8) === 0xf0) needed = 4;
    if (buf.length - idx < needed) cut = idx;
    break;
  }
  const nextPending: number[] = [];
  for (let i = cut; i < buf.length; i++) nextPending.push(buf[i]);
  return { text: cut > 0 ? decodeUtf8Bytes(buf.subarray(0, cut)) : "", pending: nextPending };
}

const GPT2_RE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const QWEN_RE = /'[sSdDmMtT]|'[rR][eE]|'[vV][eE]|'[lL][lL]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const QWEN35_RE = /'[sSdDmMtT]|'[rR][eE]|'[vV][eE]|'[lL][lL]|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const LLAMA3_RE = /'[sSdDmMtT]|'[rR][eE]|'[vV][eE]|'[lL][lL]|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;
const DIGIT_SPLIT_RE = /\p{N}|[^\p{N}]+/gu;
const MINICPM_DIGIT_RE = /\p{N}{1,3}|[^\p{N}]+/gu;

function matchAllStrings(text: string, re: typeof GPT2_RE): string[] {
  const out: string[] = [];
  re.lastIndex = 0;
  for (const m of text.matchAll(re)) out.push(m[0]);
  return out;
}

/** Pre-tokenize text according to GPT-2 / Qwen2 / Qwen3 / Qwen3.5 / Llama 3 / SmolLM2 rules. */
export function pretokenizeByteBpe(text: string, pattern: ByteBpePretokenizer = "gpt2"): string[] {
  if (!text) return [];
  if (isExtendedPretokenizer(pattern)) return pretokenizeExtended(text, pattern);
  if (pattern === "gpt2-digits") {
    const out: string[] = [];
    for (const chunk of matchAllStrings(text, DIGIT_SPLIT_RE)) {
      for (const piece of matchAllStrings(chunk, GPT2_RE)) out.push(piece);
    }
    return out;
  }
  if (pattern === "minicpm5") {
    const out: string[] = [];
    for (const chunk of matchAllStrings(text, MINICPM_DIGIT_RE)) {
      for (const piece of matchAllStrings(chunk, LLAMA3_RE)) out.push(piece);
    }
    return out;
  }
  if (pattern === "qwen") return matchAllStrings(text, QWEN_RE);
  if (pattern === "qwen35") return matchAllStrings(text, QWEN35_RE);
  if (pattern === "llama3") return matchAllStrings(text, LLAMA3_RE);
  return matchAllStrings(text, GPT2_RE);
}

function splitBySpecials(text: string, specials: readonly string[]): { parts: string[]; specialSet: Set<string> } {
  const sorted = [...new Set(specials)].filter((s) => s.length > 0).sort((a, b) => b.length - a.length);
  const specialSet = new Set<string>(sorted);
  if (sorted.length === 0) return { parts: [text], specialSet };
  const parts: string[] = [];
  let pos = 0;
  while (pos < text.length) {
    let bestIdx = -1;
    let bestSpecial = "";
    for (const sp of sorted) {
      const idx = text.indexOf(sp, pos);
      if (idx >= 0 && (bestIdx < 0 || idx < bestIdx)) {
        bestIdx = idx;
        bestSpecial = sp;
        if (idx === pos) break;
      }
    }
    if (bestIdx < 0) {
      parts.push(text.slice(pos));
      break;
    }
    if (bestIdx > pos) parts.push(text.slice(pos, bestIdx));
    parts.push(bestSpecial);
    pos = bestIdx + bestSpecial.length;
  }
  return { parts, specialSet };
}

export const SUPPORTED_BYTEBPE_PRETOKENIZERS: readonly ByteBpePretokenizer[] = [
  "gpt2",
  "gpt2-digits",
  "qwen",
  "qwen35",
  "llama3",
  "minicpm5",
  "spark2_5",
  "tekken",
  "gpt4o",
];

export function isSupportedByteBpePretokenizer(value: unknown): value is ByteBpePretokenizer {
  return typeof value === "string" && SUPPORTED_BYTEBPE_PRETOKENIZERS.some((p) => p === value);
}

/** Pure-TS byte-level BPE tokenizer matching Python engine/tokenizer.py kind="bytebpe". */
export class ByteBpeTokenizer {
  readonly vocabSize: number;
  readonly pretokenizer: ByteBpePretokenizer;
  readonly ignoreMerges: boolean;
  readonly nfc: boolean;
  readonly nfkc: boolean;
  readonly lowercase: boolean;
  private readonly vocabText: string[];
  private readonly scores: Float32Array;
  private readonly textIndex = new Map<string, number>();

  constructor(data: Uint8Array, vocabSize: number, opts: ByteBpeOptions = {}) {
    const parsed = parseTokenizerBin(data, vocabSize);
    this.vocabSize = vocabSize;
    this.pretokenizer = opts.pretokenizer ?? "gpt2";
    this.ignoreMerges = Boolean(opts.ignoreMerges);
    this.nfc = Boolean(opts.nfc);
    this.nfkc = Boolean(opts.nfkc);
    this.lowercase = Boolean(opts.lowercase);
    this.scores = new Float32Array(vocabSize);
    this.vocabText = new Array<string>(vocabSize);
    for (let i = 0; i < vocabSize; i++) {
      const piece = parsed.pieces[i];
      if (!piece) {
        this.vocabText[i] = "";
        this.scores[i] = UNMATCHABLE;
        continue;
      }
      this.scores[i] = piece.score;
      const pieceText = decodeUtf8Bytes(piece.bytes);
      this.vocabText[i] = pieceText;
      if (!this.textIndex.has(pieceText)) this.textIndex.set(pieceText, i);
    }
  }

  private normalize(text: string): string {
    let out = text;
    if (this.lowercase) out = out.toLowerCase();
    if (this.nfkc) out = out.normalize("NFKC");
    if (this.nfc) out = out.normalize("NFC");
    return out;
  }

  private mergeWord(symbols: string[]): number[] {
    const tokens: number[] = [];
    const pieces: string[] = [];
    for (const sym of symbols) {
      const id = this.textIndex.get(sym);
      if (id !== undefined) {
        tokens.push(id);
        pieces.push(sym);
      }
    }
    while (tokens.length >= 2) {
      let bestScore = UNMATCHABLE;
      let bestIdx = -1;
      let bestId = -1;
      let bestPiece = "";
      for (let i = 0; i < tokens.length - 1; i++) {
        const merged = pieces[i] + pieces[i + 1];
        const id = this.textIndex.get(merged);
        if (id !== undefined) {
          const score = this.scores[id];
          if (score > bestScore) {
            bestScore = score;
            bestIdx = i;
            bestId = id;
            bestPiece = merged;
          }
        }
      }
      if (bestIdx < 0) break;
      tokens[bestIdx] = bestId;
      pieces[bestIdx] = bestPiece;
      tokens.splice(bestIdx + 1, 1);
      pieces.splice(bestIdx + 1, 1);
    }
    return tokens;
  }

  encode(text: string, specials: readonly string[] = []): number[] {
    if (!text) return [];
    const { parts, specialSet } = splitBySpecials(text, specials);

    const out: number[] = [];
    for (const part of parts) {
      if (!part) continue;
      if (specialSet.has(part)) {
        const sid = this.textIndex.get(part);
        if (sid !== undefined) {
          out.push(sid);
          continue;
        }
      }
      const norm = this.normalize(part);
      if (!norm) continue;
      for (const chunk of pretokenizeByteBpe(norm, this.pretokenizer)) {
        const bytes = encodeUtf8Bytes(chunk);
        const symbols = new Array<string>(bytes.length);
        let word = "";
        for (let i = 0; i < bytes.length; i++) {
          const ch = BYTE_TO_CHAR[bytes[i]];
          symbols[i] = ch;
          word += ch;
        }
        if (this.ignoreMerges) {
          const whole = this.textIndex.get(word);
          if (whole !== undefined) {
            out.push(whole);
            continue;
          }
        }
        const merged = this.mergeWord(symbols);
        for (let i = 0; i < merged.length; i++) out.push(merged[i]);
      }
    }
    return out;
  }

  decodeBytes(token: number): Uint8Array {
    if (token < 0 || token >= this.vocabSize) return new Uint8Array(0);
    const piece = this.vocabText[token];
    const bytes: number[] = [];
    for (let i = 0; i < piece.length; i++) {
      const b = CHAR_TO_BYTE.get(piece[i]);
      if (b !== undefined) {
        bytes.push(b);
      } else {
        const utf8 = encodeUtf8Bytes(piece[i]);
        for (let j = 0; j < utf8.length; j++) bytes.push(utf8[j]);
      }
    }
    return Uint8Array.from(bytes);
  }

  decodeText(tokens: readonly number[]): string {
    const all: number[] = [];
    for (const tok of tokens) {
      const b = this.decodeBytes(tok);
      for (let i = 0; i < b.length; i++) all.push(b[i]);
    }
    return decodeUtf8Bytes(Uint8Array.from(all));
  }
}
