// kept/place.ts (T641.7): what a place a converted model is kept in is (kept.ts chooses one): the origin private file
// system (kept/opfs.ts) and the Cache API (kept/cache.ts), one shape and two of it. And the types both write and read.

import type { Options } from "../contracts/python.ts";

export type Where = "opfs" | "cache";
// (T368.1, the types)
export type Kept = { name: string; where: Where; manifest: Manifest };
// what is written beside a kept model: what the worker says of the conversion (worker/convert.ts: the model's id and
// name, where it came from, the checkpoint's bytes, the options the engine gets, when), and kept.ts's two: the
// converter's version and, in the Cache API, the number of parts.
// T326: longest, the longest context the file may be read at with its header's seq_len set to it (the converter's
// Conversion.longest, kept.ts's contextRead()): none in what was kept before T326
// T321: auxiliary head weights stored beside model.bin in the same folder (not part of the legacy checkpoint)
export type KeptHead = { file: string; bytes: number; config?: Record<string, unknown> };
export type Conversion = {
  id: string;
  name: string;
  repo: string;
  revision: string;
  bytes: number;
  options: Options;
  saved: number;
  longest?: number;
  head?: KeptHead;
};
export type Manifest = Conversion & { converter?: number; parts?: number };
// T329.2.2: what reads bytes of a kept checkpoint at once (a sync access handle's read()), and lets go of it
export type Reader = { read(bytes: Uint8Array, at: number): number; close(): void };
// a kept model to read: parts() yields its bytes in order (T329.2.2, skip: a stretch nothing reads from the memory,
// whose parts are not read where the place can leave them out: zeros in their place)
export type Found = {
  manifest: Manifest;
  where: Where;
  name: string;
  parts(skip?: { range?: [number, number] }): AsyncGenerator<Uint8Array<ArrayBuffer>>;
  tokenizer(): Promise<Uint8Array<ArrayBuffer>>;
  head?(): Promise<Uint8Array<ArrayBuffer> | undefined>;
};
// slice(begin, end): the checkpoint's bytes (a copy)
export type Slice = (begin: number, end: number) => Uint8Array<ArrayBuffer>;
// keeps a model under the name: why nothing was kept, or undefined. Whatever was half written is removed again
export type Keep = (
  name: string,
  manifest: Manifest,
  slice: Slice,
  tokenizer: Uint8Array<ArrayBuffer>,
  signal?: AbortSignal,
  head?: Uint8Array<ArrayBuffer>,
) => Promise<string | undefined>;
export type Place = {
  where: Where;
  /** Every model kept here, with its manifest (a folder without one is rubbish from a write that did not finish) */
  list(): Promise<Kept[]>;
  /** The model kept here under the name, whole, or undefined */
  open(name: string): Promise<Found | undefined>;
  /** What keeps a model here, where this browser has the place now; undefined where it has not */
  keeping(): Promise<Keep | undefined>;
  /** Delete what is kept here under the name */
  forget(name: string): Promise<void>;
};

export const PART_BYTES = 8 * 1024 * 1024;
export const MAX_KEPT_NAME_LENGTH = 255;

// T137: resumable partial conversion journal written alongside model.bin in OPFS (removed on completion or after 30 days)
export type PartialProgress = {
  id: string;
  name: string;
  repo: string;
  revision: string;
  dtype: string;
  converter: number;
  max_seq_len: number;
  step: number;
  begin: number;
  done: number;
  total: number;
  bytes: number;
  saved: number;
};

const requireNonNegativeSafeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 0) {
    throw new Error(`${label} must be a non-negative safe integer, got ${String(value)}.`);
  }
  return value;
};

const requirePositiveSafeInt = (value: number, label: string): number => {
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1) {
    throw new Error(`${label} must be a positive safe integer, got ${String(value)}.`);
  }
  return value;
};

/** Runtime type guard for storage location identifiers. */
export function isWhere(value: unknown): value is Where {
  return value === "opfs" || value === "cache";
}

/** Validates a kept model folder/cache key against empty values, traversal, separators, and NUL bytes. */
export function validateKeptName(name: string): string {
  if (typeof name !== "string" || !name.trim()) {
    throw new Error("Kept model name must be a non-empty string.");
  }
  if (name.length > MAX_KEPT_NAME_LENGTH) {
    throw new Error(`Kept model name exceeds maximum length (${MAX_KEPT_NAME_LENGTH}).`);
  }
  if (name === "." || name === ".." || name.includes("..") || name.includes("/") || name.includes("\\") || name.includes("\0")) {
    throw new Error(`Kept model name contains unsafe path characters: ${JSON.stringify(name)}.`);
  }
  return name;
}

/** Computes the number of fixed-size parts needed to store `bytes` bytes (0 for 0 bytes). */
export function partCountForBytes(bytes: number, partBytes: number = PART_BYTES): number {
  const total = requireNonNegativeSafeInt(bytes, "bytes");
  const chunk = requirePositiveSafeInt(partBytes, "partBytes");
  if (total === 0) return 0;
  return Math.ceil(total / chunk);
}

/** Validates an optional [start, end) skip range against `totalBytes`. */
export function validateSkipRange(
  range: readonly [number, number] | undefined,
  totalBytes: number,
): [number, number] | null {
  const total = requireNonNegativeSafeInt(totalBytes, "totalBytes");
  if (range === undefined) return null;
  if (!Array.isArray(range) || range.length !== 2) {
    throw new Error("Skip range must be a [start, end] tuple.");
  }
  const start = requireNonNegativeSafeInt(range[0], "skip range start");
  const end = requireNonNegativeSafeInt(range[1], "skip range end");
  if (start > end) {
    throw new Error(`Skip range start (${start}) cannot exceed end (${end}).`);
  }
  if (end > total) {
    throw new Error(`Skip range end (${end}) exceeds totalBytes (${total}).`);
  }
  return [start, end];
}

/** Validates [begin, end) bounds for a checkpoint `Slice` call against `totalBytes`. */
export function validateSliceBounds(begin: number, end: number, totalBytes: number): [number, number] {
  const total = requireNonNegativeSafeInt(totalBytes, "totalBytes");
  const start = requireNonNegativeSafeInt(begin, "slice begin");
  const stop = requireNonNegativeSafeInt(end, "slice end");
  if (start > stop) {
    throw new Error(`Slice begin (${start}) cannot exceed end (${stop}).`);
  }
  if (stop > total) {
    throw new Error(`Slice end (${stop}) exceeds totalBytes (${total}).`);
  }
  return [start, stop];
}

/** Runs `fn` with a `Reader` and guarantees `reader.close()` runs in `finally` without masking primary errors. */
export async function withReader<T>(reader: Reader, fn: (reader: Reader) => T | Promise<T>): Promise<T> {
  if (!reader || typeof reader.read !== "function" || typeof reader.close !== "function") {
    throw new Error("withReader requires a valid Reader with read() and close().");
  }
  if (typeof fn !== "function") {
    throw new Error("withReader requires a callback function.");
  }
  let primaryFailed = false;
  try {
    return await fn(reader);
  } catch (error) {
    primaryFailed = true;
    throw error;
  } finally {
    let closeError: unknown = null;
    try {
      reader.close();
    } catch (error) {
      closeError = error;
    }
    if (!primaryFailed && closeError !== null) {
      throw closeError;
    }
  }
}
