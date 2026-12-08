// src/runtime/tokenizer-bin.ts (T872.1.2): Zero-dependency pure-TS llama2.c tokenizer.bin
// parser and validator (mirrors src/python/engine/pretokenize.py and checkpoint.py).

const CHARSMAP_MAGIC = new Uint8Array([0x63, 0x68, 0x61, 0x72, 0x73, 0x6d, 0x61, 0x70]); // "charsmap"
const F32_BYTES = new Uint8Array(4);
const F32_VIEW = new Float32Array(F32_BYTES.buffer);

function readU32LE(data: Uint8Array, offset: number): number {
  return ((data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24)) >>> 0);
}

function readI32LE(data: Uint8Array, offset: number): number {
  return data[offset] | (data[offset + 1] << 8) | (data[offset + 2] << 16) | (data[offset + 3] << 24);
}

function readF32LE(data: Uint8Array, offset: number): number {
  F32_BYTES[0] = data[offset];
  F32_BYTES[1] = data[offset + 1];
  F32_BYTES[2] = data[offset + 2];
  F32_BYTES[3] = data[offset + 3];
  return F32_VIEW[0];
}

export type TokenizerPiece = {
  score: number;
  bytes: Uint8Array;
};

export type ParsedTokenizerBin = {
  maxTokenLength: number;
  pieces: TokenizerPiece[];
  charsmap: Uint8Array | null;
  endOffset: number;
};

function readCharsmapAfter(data: Uint8Array, offset: number): { blob: Uint8Array | null; end: number } {
  if (offset + CHARSMAP_MAGIC.length + 4 > data.byteLength) return { blob: null, end: offset };
  for (let i = 0; i < CHARSMAP_MAGIC.length; i++) {
    if (data[offset + i] !== CHARSMAP_MAGIC[i]) return { blob: null, end: offset };
  }
  const size = readU32LE(data, offset + CHARSMAP_MAGIC.length);
  const start = offset + CHARSMAP_MAGIC.length + 4;
  return { blob: data.subarray(start, start + size), end: start + size };
}

export function parseTokenizerBin(data: Uint8Array, vocabSize?: number): ParsedTokenizerBin {
  if (data.byteLength < 4) {
    return { maxTokenLength: 0, pieces: [], charsmap: null, endOffset: data.byteLength };
  }
  const maxTokenLength = readI32LE(data, 0);
  const pieces: TokenizerPiece[] = [];
  let offset = 4;
  while (offset + 8 <= data.byteLength) {
    if (vocabSize !== undefined && pieces.length === vocabSize && readCharsmapAfter(data, offset).blob !== null) {
      break;
    }
    const score = readF32LE(data, offset);
    const length = readI32LE(data, offset + 4);
    const end = offset + 8 + length;
    if (length < 0 || end > data.byteLength) break;
    pieces.push({ score, bytes: data.subarray(offset + 8, end) });
    offset = end;
  }
  let charsmap: Uint8Array | null = null;
  if (vocabSize !== undefined && pieces.length === vocabSize) {
    const after = readCharsmapAfter(data, offset);
    charsmap = after.blob;
    offset = after.end;
  }
  return { maxTokenLength, pieces, charsmap, endOffset: offset };
}

export function checkTokenizerBin(tokenizer: Uint8Array, header: readonly number[]): void {
  const vocabSize = Math.abs(Math.trunc(header[5]));
  const parsed = parseTokenizerBin(tokenizer, vocabSize);
  if (parsed.endOffset !== tokenizer.byteLength || parsed.pieces.length === 0) {
    throw new Error("The smaller file is not a llama2.c tokenizer.bin.");
  }
  if (parsed.pieces.length !== vocabSize) {
    throw new Error(
      `This tokenizer.bin holds ${parsed.pieces.length} pieces, but the checkpoint has a vocabulary of ${vocabSize}: they do not belong together.`,
    );
  }
}

// ---- T872.2.1: Zero-dependency pure-TS BPE Tokenizer (mirrors engine/tokenizer.py kind="bpe")

const UTF8_ENC = new TextEncoder();
function decodeUtf8(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length;) {
    const b0 = bytes[i];
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
      i += 1;
    } else if ((b0 & 0xe0) === 0xc0 && i + 1 < bytes.length) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (bytes[i + 1] & 0x3f));
      i += 2;
    } else if ((b0 & 0xf0) === 0xe0 && i + 2 < bytes.length) {
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((bytes[i + 1] & 0x3f) << 6) | (bytes[i + 2] & 0x3f));
      i += 3;
    } else if ((b0 & 0xf8) === 0xf0 && i + 3 < bytes.length) {
      const cp = ((b0 & 0x07) << 18) | ((bytes[i + 1] & 0x3f) << 12) | ((bytes[i + 2] & 0x3f) << 6) | (bytes[i + 3] & 0x3f);
      out += String.fromCodePoint(cp);
      i += 4;
    } else {
      out += "\ufffd";
      i += 1;
    }
  }
  return out;
}
const UNMERGED_FLOOR = -1e10;

function bytesKey(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i]);
  return out;
}

type MergeItem = { negScore: number; k: number; m: number; stampK: number; stampM: number; id: number };

function heapLess(a: MergeItem, b: MergeItem): boolean {
  if (a.negScore !== b.negScore) return a.negScore < b.negScore;
  return a.k < b.k;
}

function heapPush(heap: MergeItem[], item: MergeItem): void {
  heap.push(item);
  let i = heap.length - 1;
  while (i > 0) {
    const parent = (i - 1) >> 1;
    if (!heapLess(heap[i], heap[parent])) break;
    const tmp = heap[parent];
    heap[parent] = heap[i];
    heap[i] = tmp;
    i = parent;
  }
}

function heapPop(heap: MergeItem[]): MergeItem {
  const top = heap[0];
  const last = heap.pop();
  if (heap.length > 0 && last) {
    heap[0] = last;
    let i = 0;
    const n = heap.length;
    while (true) {
      let best = i;
      const l = 2 * i + 1, r = l + 1;
      if (l < n && heapLess(heap[l], heap[best])) best = l;
      if (r < n && heapLess(heap[r], heap[best])) best = r;
      if (best === i) break;
      const tmp = heap[i];
      heap[i] = heap[best];
      heap[best] = tmp;
      i = best;
    }
  }
  return top;
}

export class BpeTokenizer {
  readonly vocab: Uint8Array[];
  readonly scores: Float32Array;
  private readonly index = new Map<string, number>();
  private readonly byteTokens = new Int32Array(256).fill(-1);
  private readonly unknown: number | null;
  private readonly prefixed: string;

  constructor(data: Uint8Array, vocabSize: number, opts: { prefixed?: string; unknown?: number | null } = {}) {
    const parsed = parseTokenizerBin(data, vocabSize);
    this.vocab = parsed.pieces.map((p) => p.bytes);
    this.scores = Float32Array.from(parsed.pieces, (p) => p.score);
    this.prefixed = opts.prefixed ?? "start";
    this.unknown = opts.unknown ?? null;
    for (let i = 0; i < this.vocab.length; i++) {
      const piece = this.vocab[i];
      const key = bytesKey(piece);
      if (!this.index.has(key)) this.index.set(key, i);
      // Detect "<0xXX>" raw byte fallback tokens
      if (piece.length === 6 && piece[0] === 0x3c && piece[1] === 0x30 && piece[2] === 0x78 && piece[5] === 0x3e) {
        const hex = String.fromCharCode(piece[3], piece[4]);
        const val = Number.parseInt(hex, 16);
        if (val >= 0 && val < 256 && this.byteTokens[val] < 0) this.byteTokens[val] = i;
      }
    }
  }

  encode(text: string): number[] {
    if (!text) return [];
    let normalized = text.replaceAll("\u2581", " ");
    if (this.prefixed === "start" && !normalized.startsWith(" ")) {
      normalized = ` ${normalized}`;
    }
    const tokens: number[] = [];
    for (const ch of normalized) {
      const raw = UTF8_ENC.encode(ch);
      const id = this.index.get(bytesKey(raw));
      if (id !== undefined) {
        tokens.push(id);
      } else if (this.unknown !== null) {
        if (tokens[tokens.length - 1] !== this.unknown) tokens.push(this.unknown);
      } else {
        for (let i = 0; i < raw.length; i++) {
          const bt = this.byteTokens[raw[i]];
          if (bt >= 0) tokens.push(bt);
        }
      }
    }
    return this.merge(tokens);
  }

  private merge(tokens: number[]): number[] {
    const count = tokens.length;
    if (count < 2) return tokens;
    const pieces = tokens.map((id) => bytesKey(this.vocab[id]));
    const after = Int32Array.from({ length: count }, (_, i) => i + 1);
    const before = Int32Array.from({ length: count }, (_, i) => i - 1);
    const stamp = new Int32Array(count);
    const heap: MergeItem[] = [];

    const tryPair = (k: number, m: number): MergeItem | null => {
      const id = this.index.get(pieces[k] + pieces[m]);
      if (id !== undefined && this.scores[id] > UNMERGED_FLOOR) {
        return { negScore: -this.scores[id], k, m, stampK: stamp[k], stampM: stamp[m], id };
      }
      return null;
    };

    for (let k = 0; k < count - 1; k++) {
      const item = tryPair(k, k + 1);
      if (item) heapPush(heap, item);
    }

    while (heap.length > 0) {
      const { k, m, stampK, stampM, id } = heapPop(heap);
      if (stamp[k] !== stampK || stamp[m] !== stampM) continue;
      tokens[k] = id;
      pieces[k] += pieces[m];
      stamp[k] += 1;
      stamp[m] += 1;
      after[k] = after[m];
      if (after[k] < count) before[after[k]] = k;
      const left = before[k];
      if (left >= 0) {
        const p = tryPair(left, k);
        if (p) heapPush(heap, p);
      }
      const right = after[k];
      if (right < count) {
        const p = tryPair(k, right);
        if (p) heapPush(heap, p);
      }
    }

    const merged: number[] = [];
    for (let k = 0; k < count; k = after[k]) merged.push(tokens[k]);
    return merged;
  }

  decodeBytes(prevToken: number, token: number, bos = 1): Uint8Array {
    if (token === this.unknown) return new Uint8Array(0);
    let piece = this.vocab[token];
    if (prevToken === bos && piece.length > 0 && piece[0] === 0x20 && this.prefixed !== "never") {
      piece = piece.subarray(1);
    }
    if (piece.length === 6 && piece[0] === 0x3c && piece[1] === 0x30 && piece[2] === 0x78 && piece[5] === 0x3e) {
      const val = Number.parseInt(String.fromCharCode(piece[3], piece[4]), 16);
      if (val >= 0 && val < 256) return new Uint8Array([val]);
    }
    return piece;
  }

  decodeText(tokens: readonly number[], bos = 1): string {
    const chunks: Uint8Array[] = [];
    let total = 0;
    let prev = bos;
    for (const token of tokens) {
      const bytes = this.decodeBytes(prev, token, bos);
      chunks.push(bytes);
      total += bytes.length;
      prev = token;
    }
    const merged = new Uint8Array(total);
    let at = 0;
    for (const c of chunks) {
      merged.set(c, at);
      at += c.length;
    }
    return decodeUtf8(merged);
  }
}
