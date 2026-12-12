// tests/unit/runtime-contracts-conduct.test.ts (T1760):
// Unit and contract tests for src/runtime/contracts/conduct.ts (types-only conduct protocol).
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type {
  Answerer,
  Answers,
  Feed,
  Progress,
  RangeAnswer,
  Request,
  RequestKind,
  RequestOf,
  Where,
} from "../../src/runtime/contracts/conduct.ts";

const CONDUCT_CONTRACT_PATH = new URL("../../src/runtime/contracts/conduct.ts", import.meta.url);

function isWhere(value: unknown): value is Where {
  return value === "weights" || value === "vocabulary";
}

function isNonNegativeSafeInt(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function validateRequestShape(req: Request): void {
  switch (req[0]) {
    case "text":
    case "bytes":
    case "size":
    case "missing":
      if (!isWhere(req[1])) throw new Error(`invalid where: ${String(req[1])}`);
      if (req[2].trim().length === 0) throw new Error("empty file name");
      return;
    case "range":
      if (!isWhere(req[1])) throw new Error(`invalid where: ${String(req[1])}`);
      if (req[2].trim().length === 0) throw new Error("empty file name");
      if (!isNonNegativeSafeInt(req[3]) || !isNonNegativeSafeInt(req[4]) || req[3] > req[4]) {
        throw new Error(`invalid range [${req[3]}, ${req[4]})`);
      }
      return;
    case "stream":
      if (!isWhere(req[1])) throw new Error(`invalid where: ${String(req[1])}`);
      if (req[2].trim().length === 0) throw new Error("empty file name");
      if (!isNonNegativeSafeInt(req[3]) || !isNonNegativeSafeInt(req[4]) || req[3] > req[4]) {
        throw new Error(`invalid stream range [${req[3]}, ${req[4]})`);
      }
      if (!isNonNegativeSafeInt(req[5]) || !isNonNegativeSafeInt(req[6]) || req[5] > req[6]) {
        throw new Error(`invalid stream progress ${req[5]}/${req[6]}`);
      }
      if (typeof req[7] !== "function") throw new Error("stream feed must be a function");
      return;
    case "done":
      return;
  }
}

function makeInMemoryAnswerer(
  files: Record<Where, Record<string, Uint8Array>>,
  progress?: Progress,
): Answerer {
  const decoder = new TextDecoder();
  const lookup = (where: Where, name: string): Uint8Array | undefined => files[where][name];

  const answers: Answers = {
    text(where, name) {
      const data = lookup(where, name);
      return data ? decoder.decode(data) : undefined;
    },
    bytes(where, name) {
      const data = lookup(where, name);
      return data ? Promise.resolve(data) : undefined;
    },
    range(where, name, begin, end) {
      const data = lookup(where, name);
      if (!data) return undefined;
      if (begin < 0 || end < begin || end > data.byteLength) {
        throw new Error(`range out of bounds [${begin}, ${end}) for size ${data.byteLength}`);
      }
      const pair: RangeAnswer = [data.subarray(begin, end), data.byteLength];
      return Promise.resolve(pair);
    },
    size(where, name) {
      const data = lookup(where, name);
      return data ? data.byteLength : undefined;
    },
    async stream(where, name, begin, end, before, total, feed) {
      const data = lookup(where, name);
      if (!data) return undefined;
      if (begin < 0 || end < begin || end > data.byteLength) {
        throw new Error(`stream out of bounds [${begin}, ${end}) for size ${data.byteLength}`);
      }
      progress?.of(total);
      const slice = data.subarray(begin, end);
      progress?.arriving(before + slice.byteLength);
      progress?.converting(() => feed(slice));
      return undefined;
    },
  };

  return {
    answers,
    missing(where, name) {
      return where === "vocabulary" ? new Error(`Missing vocabulary file: ${name}`) : undefined;
    },
  };
}

describe("contracts/conduct.ts schema invariants", () => {
  it("remains strictly types-only with all expected exported contract types", () => {
    const source = readFileSync(CONDUCT_CONTRACT_PATH, "utf8");
    // Must not declare runtime values (enforced by tests/contracts/contracts-check.ts)
    expect(source).not.toMatch(/^\s*export\s+(const|let|var|function|class)\b/m);
    for (const typeName of [
      "Where",
      "Feed",
      "Request",
      "RequestKind",
      "RequestOf",
      "RangeAnswer",
      "Answers",
      "Answerer",
      "Progress",
    ]) {
      expect(source).toMatch(new RegExp(`export\\s+type\\s+${typeName}\\b`));
    }
  });

  it("validates all 7 Request tuple kinds and exact arities", () => {
    const feed: Feed = (part) => part.byteLength;
    const textReq: RequestOf<"text"> = ["text", "weights", "config.json"];
    const bytesReq: RequestOf<"bytes"> = ["bytes", "vocabulary", "tokenizer.model"];
    const rangeReq: RequestOf<"range"> = ["range", "weights", "model.safetensors", 0, 64];
    const sizeReq: RequestOf<"size"> = ["size", "weights", "model.safetensors"];
    const streamReq: RequestOf<"stream"> = ["stream", "weights", "model.safetensors", 0, 64, 0, 64, feed];
    const doneReq: RequestOf<"done"> = ["done", { converted: true }];
    const missingReq: RequestOf<"missing"> = ["missing", "vocabulary", "tokenizer.json"];

    const all: Request[] = [textReq, bytesReq, rangeReq, sizeReq, streamReq, doneReq, missingReq];
    const expectedArities: Record<RequestKind, number> = {
      text: 3,
      bytes: 3,
      range: 5,
      size: 3,
      stream: 8,
      done: 2,
      missing: 3,
    };

    for (const req of all) {
      expect(req.length).toBe(expectedArities[req[0]]);
      expect(() => validateRequestShape(req)).not.toThrow();
    }
  });

  it("rejects malformed request boundaries (empty names, inverted ranges, non-finite offsets)", () => {
    const feed: Feed = () => 0;
    const badRequests: Request[] = [
      ["text", "weights", "   "],
      ["range", "weights", "m.bin", 10, 5],
      ["range", "weights", "m.bin", -1, 5],
      ["range", "weights", "m.bin", Number.NaN, 5],
      ["stream", "weights", "m.bin", 0, 10, 20, 10, feed],
      ["stream", "weights", "m.bin", 0, Number.POSITIVE_INFINITY, 0, 10, feed],
    ];
    for (const req of badRequests) {
      expect(() => validateRequestShape(req)).toThrow(Error);
    }
  });
});

describe("Answerer / Answers / Progress contract behavior", () => {
  it("handles text, bytes, range, size, stream, and missing responses per contract", async () => {
    const encoder = new TextEncoder();
    const events: string[] = [];
    const progress: Progress = {
      of(total) {
        events.push(`of:${total}`);
      },
      arriving(bytes) {
        events.push(`arriving:${bytes}`);
      },
      converting(runFeed) {
        const share = runFeed();
        events.push(`converting:${share}`);
      },
    };

    const answerer = makeInMemoryAnswerer(
      {
        weights: {
          "config.json": encoder.encode('{"dim":64}'),
          "weights.bin": new Uint8Array([10, 20, 30, 40, 50, 60]),
        },
        vocabulary: {
          "tok.bin": new Uint8Array([1, 2, 3]),
        },
      },
      progress,
    );

    expect(answerer.answers.text("weights", "config.json")).toBe('{"dim":64}');
    expect(answerer.answers.text("weights", "absent.json")).toBeUndefined();

    expect(await answerer.answers.bytes("vocabulary", "tok.bin")).toEqual(new Uint8Array([1, 2, 3]));
    expect(answerer.answers.bytes("vocabulary", "absent.bin")).toBeUndefined();

    expect(answerer.answers.size("weights", "weights.bin")).toBe(6);
    expect(answerer.answers.size("weights", "absent.bin")).toBeUndefined();

    // Exact and zero-length ranges
    expect(await answerer.answers.range("weights", "weights.bin", 1, 4)).toEqual([new Uint8Array([20, 30, 40]), 6]);
    expect(await answerer.answers.range("weights", "weights.bin", 3, 3)).toEqual([new Uint8Array([]), 6]);
    expect(answerer.answers.range("weights", "absent.bin", 0, 2)).toBeUndefined();

    // Out-of-bounds range throws Error
    expect(() => answerer.answers.range("weights", "weights.bin", 0, 10)).toThrow(Error);
    expect(() => answerer.answers.range("weights", "weights.bin", 4, 2)).toThrow(Error);

    // Stream feeds slice and reports Progress callbacks
    const fedChunks: number[] = [];
    const feed: Feed = (part) => {
      fedChunks.push(part.byteLength);
      return part.byteLength / 6;
    };
    expect(await answerer.answers.stream("weights", "weights.bin", 0, 6, 0, 6, feed)).toBeUndefined();
    expect(fedChunks).toEqual([6]);
    expect(events).toEqual(["of:6", "arriving:6", "converting:1"]);

    // Missing returns custom Error for vocabulary, undefined fallback for weights
    expect(answerer.missing("vocabulary", "tok.json")?.message).toBe("Missing vocabulary file: tok.json");
    expect(answerer.missing("weights", "model.bin")).toBeUndefined();
  });
});
