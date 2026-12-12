// contracts/conduct.ts (T368.2): what the conduct of a conversion asks, and what answers it. Types alone: nothing of
// this file is in what a browser gets (it is read with `import type`).
//
// The conduct is Python's (src/python/convert/conduct.py: a generator that asks for a file, a part of one, a stream,
// and ends). The worker answers it (src/runtime/worker/conduct.ts: the loop, and an answerer for where the files are,
// huggingface.co or a folder of the visitor's disk); the tools answer it from a folder (tests/lib/conducting.ts).
// A request comes as a tuple, its kind first. tests/contracts/contracts-check.ts holds the kinds and their lengths here to
// the tuples conduct.py yields and to the answers of both answerers.

/** Repository role queried by conversion conduct: model weights or separate vocabulary repo (T136). */
export type Where = "weights" | "vocabulary";

/** Callback receiving a chunk of model weights (Python `Conversion.feed` proxy); returns conversion progress in `[0, 1]`. */
export type Feed = (part: Uint8Array) => number;

/** Discriminated request tuple yielded by `convert/conduct.py`; element 0 identifies the operation and invariants. */
export type Request =
  // a file as text, or as bytes: undefined where it is not there
  | ["text", where: Where, name: string]
  | ["bytes", where: Where, name: string]
  // the bytes [begin, end) of a file: [the bytes, the size of the whole file (undefined where the answer did not show it)]
  | ["range", where: Where, name: string, begin: number, end: number]
  // the size of a file
  | ["size", where: Where, name: string]
  // the bytes [begin, end) of the weights, in order, to feed; of total bytes, before were in when this stream began
  | ["stream", where: Where, name: string, begin: number, end: number, before: number, total: number, feed: Feed]
  // the end: the conversion (a proxy, the caller's to destroy), or a file the model needs that is not there
  | ["done", conversion: unknown]
  | ["missing", where: Where, name: string];

/** Discriminant tag (element 0) of a conversion conduct `Request`. */
export type RequestKind = Request[0];

/** Narrows `Request` to the tuple variant matching kind `K`. */
export type RequestOf<K extends RequestKind> = Extract<Request, [K, ...unknown[]]>;

/** Byte-range response tuple `[bytes, total]` where `total` is the full file size in bytes when known. */
export type RangeAnswer = [bytes: Uint8Array, total: number | undefined];

/** Handlers answering each `Request` kind; missing files must return `undefined` (mapped to Python `None`, never `null`). */
export type Answers = {
  text(where: Where, name: string): Promise<string | undefined> | string | undefined;
  bytes(where: Where, name: string): Promise<Uint8Array | undefined> | undefined;
  range(where: Where, name: string, begin: number, end: number): Promise<RangeAnswer | undefined> | undefined;
  size(where: Where, name: string): Promise<number> | number | undefined;
  stream(where: Where, name: string, begin: number, end: number, before: number, total: number, feed: Feed): Promise<undefined> | undefined;
};

/** Conversion source adapter pairing `answers` with an optional domain-specific `missing` error factory. */
export type Answerer = { answers: Answers; missing(where: Where, name: string): Error | undefined };

/** Streaming progress sink notified of total byte length, cumulative bytes arrived, and per-chunk conversion callbacks. */
export type Progress = { of(total: number): void; arriving(bytes: number): void; converting(feed: () => number): void };
