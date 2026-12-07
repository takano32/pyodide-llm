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
