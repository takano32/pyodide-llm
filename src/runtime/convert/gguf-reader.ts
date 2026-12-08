// src/runtime/convert/gguf-reader.ts (T888.1.1): Pure-TS GGUF v2/v3 binary header, KV metadata,
// tensor table parser, and split-shard merger matching src/python/convert/gguf.py (gguf_read)
// and src/python/convert/conduct.py (split_gguf_names, gguf_shards).

export const GGUF_VALUE_TYPE = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

export type GgufMetadataValue = number | bigint | boolean | string | GgufMetadataValue[];

export type GgufTensorInfo = {
  type: number;
  shape: number[];
  offset: number;
};

export type GgufReadResult = {
  version: 2 | 3;
  metadata: Record<string, GgufMetadataValue>;
  tensors: Record<string, GgufTensorInfo>;
  base: number;
  alignment: number;
};

export type GgufShardInput = {
  name: string;
  head: Uint8Array;
  fileSize: number;
};

export type GgufShardStream = {
  name: string;
  start: number;
  end: number;
};

export type GgufMergedResult = {
  version: 2 | 3;
  metadata: Record<string, GgufMetadataValue>;
  tensors: Record<string, GgufTensorInfo>;
  base0: number;
  ahead: Uint8Array;
  streams: GgufShardStream[];
  totalDataBytes: number;
  shards: Array<{ name: string; parsed: GgufReadResult; fileSize: number }>;
};

/** Thrown when the GGUF header extends past the bytes provided so the caller can fetch more and retry. */
export class GgufIncompleteError extends Error {
  readonly requiredOffset: number;
  constructor(requiredOffset: number) {
    super(`Incomplete GGUF header (need at least ${requiredOffset} bytes).`);
    this.name = "GgufIncompleteError";
    this.requiredOffset = requiredOffset;
  }
}

const MAX_SAFE_BIGINT = BigInt(Number.MAX_SAFE_INTEGER);
const MIN_SAFE_BIGINT = BigInt(Number.MIN_SAFE_INTEGER);

/** Decode UTF-8 bytes with U+FFFD replacement on invalid sequences (matches Python bytes.decode("utf-8", "replace")). */
function decodeUtf8Replace(bytes: Uint8Array, start: number, end: number): string {
  const parts: string[] = [];
  let chunk = "";
  const flush = () => {
    if (chunk.length > 0) {
      parts.push(chunk);
      chunk = "";
    }
  };
  const pushCodePoint = (cp: number) => {
    if (cp <= 0xffff) {
      chunk += String.fromCharCode(cp);
    } else {
      const v = cp - 0x10000;
      chunk += String.fromCharCode(0xd800 | (v >>> 10), 0xdc00 | (v & 0x3ff));
    }
    if (chunk.length >= 4096) flush();
  };

  let i = start;
  while (i < end) {
    const b0 = bytes[i];
    if (b0 < 0x80) {
      chunk += String.fromCharCode(b0);
      if (chunk.length >= 4096) flush();
      i++;
      continue;
    }
    if (b0 >= 0xc2 && b0 <= 0xdf) {
      if (i + 1 < end) {
        const b1 = bytes[i + 1];
        if ((b1 & 0xc0) === 0x80) {
          pushCodePoint(((b0 & 0x1f) << 6) | (b1 & 0x3f));
          i += 2;
          continue;
        }
      }
      pushCodePoint(0xfffd);
      i++;
      continue;
    }
    if (b0 >= 0xe0 && b0 <= 0xef) {
      if (i + 2 < end) {
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        const b1Ok =
          (b0 === 0xe0 ? b1 >= 0xa0 && b1 <= 0xbf : b0 === 0xed ? b1 >= 0x80 && b1 <= 0x9f : (b1 & 0xc0) === 0x80);
        if (b1Ok && (b2 & 0xc0) === 0x80) {
          pushCodePoint(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
          i += 3;
          continue;
        }
      }
      pushCodePoint(0xfffd);
      i++;
      continue;
    }
    if (b0 >= 0xf0 && b0 <= 0xf4) {
      if (i + 3 < end) {
        const b1 = bytes[i + 1];
        const b2 = bytes[i + 2];
        const b3 = bytes[i + 3];
        const b1Ok =
          (b0 === 0xf0 ? b1 >= 0x90 && b1 <= 0xbf : b0 === 0xf4 ? b1 >= 0x80 && b1 <= 0x8f : (b1 & 0xc0) === 0x80);
        if (b1Ok && (b2 & 0xc0) === 0x80 && (b3 & 0xc0) === 0x80) {
          pushCodePoint(((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f));
          i += 4;
          continue;
        }
      }
      pushCodePoint(0xfffd);
      i++;
      continue;
    }
    pushCodePoint(0xfffd);
    i++;
  }
  flush();
  return parts.join("");
}

/**
 * Parse a GGUF v2/v3 header, KV metadata table, tensor table, and aligned data offset.
 * Mirrors Python `convert.gguf.gguf_read(data)`.
 */
export function readGgufHeader(input: Uint8Array | ArrayBuffer): GgufReadResult {
  const data = input instanceof Uint8Array ? input : new Uint8Array(input);
  const len = data.byteLength;
  let at = 0;

  // Scratch 8-byte buffer for IEEE-754 float32/float64 and signed int64 without ambient DataView
  const scratchBuf = new ArrayBuffer(8);
  const scratchU8 = new Uint8Array(scratchBuf);
  const scratchF32 = new Float32Array(scratchBuf);
  const scratchF64 = new Float64Array(scratchBuf);
  const scratchI64 = new BigInt64Array(scratchBuf);

  const ensure = (n: number) => {
    if (at + n > len) throw new GgufIncompleteError(at + n);
  };

  const takeU8 = (): number => {
    ensure(1);
    return data[at++];
  };

  const takeI8 = (): number => {
    const v = takeU8();
    return v >= 0x80 ? v - 0x100 : v;
  };

  const takeU16 = (): number => {
    ensure(2);
    const v = data[at] | (data[at + 1] << 8);
    at += 2;
    return v;
  };

  const takeI16 = (): number => {
    const v = takeU16();
    return v >= 0x8000 ? v - 0x10000 : v;
  };

  const takeU32 = (): number => {
    ensure(4);
    const v = (data[at] | (data[at + 1] << 8) | (data[at + 2] << 16) | (data[at + 3] << 24)) >>> 0;
    at += 4;
    return v;
  };

  const takeI32 = (): number => {
    ensure(4);
    const v = data[at] | (data[at + 1] << 8) | (data[at + 2] << 16) | (data[at + 3] << 24);
    at += 4;
    return v;
  };

  const takeF32 = (): number => {
    ensure(4);
    scratchU8[0] = data[at];
    scratchU8[1] = data[at + 1];
    scratchU8[2] = data[at + 2];
    scratchU8[3] = data[at + 3];
    at += 4;
    return scratchF32[0];
  };

  const takeF64 = (): number => {
    ensure(8);
    for (let i = 0; i < 8; i++) scratchU8[i] = data[at + i];
    at += 8;
    return scratchF64[0];
  };

  const takeU64Big = (): bigint => {
    const lo = takeU32();
    const hi = takeU32();
    return BigInt(lo) + (BigInt(hi) << 32n);
  };

  const takeU64Value = (): number | bigint => {
    const v = takeU64Big();
    return v <= MAX_SAFE_BIGINT ? Number(v) : v;
  };

  const takeU64SafeNumber = (label: string): number => {
    const v = takeU64Big();
    if (v > MAX_SAFE_BIGINT) {
      throw new Error(`GGUF ${label} exceeds safe integer range: ${String(v)}`);
    }
    return Number(v);
  };

  const takeI64Value = (): number | bigint => {
    ensure(8);
    for (let i = 0; i < 8; i++) scratchU8[i] = data[at + i];
    at += 8;
    const v = scratchI64[0];
    return v >= MIN_SAFE_BIGINT && v <= MAX_SAFE_BIGINT ? Number(v) : v;
  };

  const takeString = (): string => {
    const size = takeU64SafeNumber("string length");
    ensure(size);
    const s = decodeUtf8Replace(data, at, at + size);
    at += size;
    return s;
  };

  const takeValue = (kind: number): GgufMetadataValue => {
    switch (kind) {
      case GGUF_VALUE_TYPE.UINT8:
        return takeU8();
      case GGUF_VALUE_TYPE.INT8:
        return takeI8();
      case GGUF_VALUE_TYPE.UINT16:
        return takeU16();
      case GGUF_VALUE_TYPE.INT16:
        return takeI16();
      case GGUF_VALUE_TYPE.UINT32:
        return takeU32();
      case GGUF_VALUE_TYPE.INT32:
        return takeI32();
      case GGUF_VALUE_TYPE.FLOAT32:
        return takeF32();
      case GGUF_VALUE_TYPE.BOOL:
        return takeU8() !== 0;
      case GGUF_VALUE_TYPE.STRING:
        return takeString();
      case GGUF_VALUE_TYPE.ARRAY: {
        const itemKind = takeU32();
        const count = takeU64SafeNumber("array length");
        const arr: GgufMetadataValue[] = [];
        for (let i = 0; i < count; i++) {
          arr.push(takeValue(itemKind));
        }
        return arr;
      }
      case GGUF_VALUE_TYPE.UINT64:
        return takeU64Value();
      case GGUF_VALUE_TYPE.INT64:
        return takeI64Value();
      case GGUF_VALUE_TYPE.FLOAT64:
        return takeF64();
      default:
        throw new Error(`This GGUF file has a value of type ${kind}, which is not in the format.`);
    }
  };

  if (len >= 4 && (data[0] !== 0x47 || data[1] !== 0x47 || data[2] !== 0x55 || data[3] !== 0x46)) {
    throw new Error("This is not a GGUF file.");
  }
  takeU32(); // magic "GGUF"
  const versionRaw = takeU32();
  if (versionRaw !== 2 && versionRaw !== 3) {
    throw new Error(`This GGUF file is of version ${versionRaw}; only 2 and 3 are supported.`);
  }
  const version: 2 | 3 = versionRaw;
  const tensorCount = takeU64SafeNumber("tensor count");
  const kvCount = takeU64SafeNumber("metadata entry count");

  const metadata: Record<string, GgufMetadataValue> = { _gguf_version: version };
  for (let i = 0; i < kvCount; i++) {
    const key = takeString();
    const kind = takeU32();
    metadata[key] = takeValue(kind);
  }

  const tensors: Record<string, GgufTensorInfo> = {};
  for (let i = 0; i < tensorCount; i++) {
    const name = takeString();
    const nDims = takeU32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) {
      dims.push(takeU64SafeNumber("tensor dim"));
    }
    dims.reverse();
    const type = takeU32();
    const offset = takeU64SafeNumber("tensor offset");
    tensors[name] = { type, shape: dims, offset };
  }

  const rawAlignment = Object.hasOwn(metadata, "general.alignment") ? metadata["general.alignment"] : 32;
  if (typeof rawAlignment !== "number" || !Number.isInteger(rawAlignment) || rawAlignment <= 0) {
    throw new Error(`invalid general.alignment: ${String(rawAlignment)}`);
  }
  const base = Math.floor((at + rawAlignment - 1) / rawAlignment) * rawAlignment;
  return { version, metadata, tensors, base, alignment: rawAlignment };
}

const SPLIT_GGUF_PATTERN = /^(.*)-(\d{5})-of-(\d{5})\.gguf$/;

/**
 * Return ordered shard filenames for an explicit list (`weights: [...]`) or a split filename
 * matching `*-00001-of-0000N.gguf` (N >= 2), or null for a single-file GGUF.
 * Mirrors Python `convert.conduct.split_gguf_names(name)`.
 */
export function parseSplitGgufNames(name: string | readonly string[]): string[] | null {
  if (Array.isArray(name)) {
    const items = name.map((item) => String(item));
    return items.length >= 2 ? items : null;
  }
  const str = String(name);
  const match = SPLIT_GGUF_PATTERN.exec(str);
  if (!match) return null;
  const prefix = match[1];
  const total = Number(match[3]);
  if (!Number.isInteger(total) || total < 2) return null;
  const out: string[] = [];
  for (let i = 1; i <= total; i++) {
    const partStr = String(i).padStart(5, "0");
    const totalStr = String(total).padStart(5, "0");
    out.push(`${prefix}-${partStr}-of-${totalStr}.gguf`);
  }
  return out;
}

/**
 * Parse and merge headers of split GGUF shards into a single unified tensor table with cumulative
 * data offsets and stream byte ranges. Mirrors Python `convert.conduct.gguf_shards()`.
 */
export function mergeGgufShards(shards: readonly GgufShardInput[]): GgufMergedResult {
  if (shards.length === 0) {
    throw new Error("Expected at least one GGUF shard.");
  }
  const parsedShards = shards.map((shard) => ({
    name: shard.name,
    parsed: readGgufHeader(shard.head),
    fileSize: shard.fileSize,
  }));

  const first = parsedShards[0];
  const mergedTensors: Record<string, GgufTensorInfo> = {};
  let cursor = 0;
  for (const { parsed, fileSize } of parsedShards) {
    for (const [tname, info] of Object.entries(parsed.tensors)) {
      if (Object.hasOwn(mergedTensors, tname)) {
        throw new Error(`${tname} is in two shards of this model.`);
      }
      mergedTensors[tname] = {
        type: info.type,
        shape: [...info.shape],
        offset: info.offset + cursor,
      };
    }
    cursor += Math.max(0, fileSize - parsed.base);
  }

  const head0 = shards[0].head;
  const base0 = first.parsed.base;
  const size0 = first.fileSize;
  const held0 = Math.min(head0.byteLength, size0);
  const at0 = Math.max(held0, base0);
  const ahead = head0.subarray(Math.min(base0, held0), held0);
  const streams: GgufShardStream[] = [{ name: first.name, start: at0, end: Math.max(at0, size0) }];
  for (let i = 1; i < parsedShards.length; i++) {
    const s = parsedShards[i];
    streams.push({ name: s.name, start: s.parsed.base, end: Math.max(s.parsed.base, s.fileSize) });
  }
  let totalDataBytes = ahead.byteLength;
  for (const st of streams) totalDataBytes += st.end - st.start;

  return {
    version: first.parsed.version,
    metadata: first.parsed.metadata,
    tensors: mergedTensors,
    base0,
    ahead,
    streams,
    totalDataBytes,
    shards: parsedShards,
  };
}
