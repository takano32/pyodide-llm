// tests/unit/runtime-kept-place.test.ts (T1775): Unit & contract tests for src/runtime/kept/place.ts.
import { describe, expect, it } from "vitest";
import {
  type Found,
  MAX_KEPT_NAME_LENGTH,
  type Manifest,
  PART_BYTES,
  type Place,
  type Reader,
  isWhere,
  partCountForBytes,
  validateKeptName,
  validateSkipRange,
  validateSliceBounds,
  withReader,
} from "../../src/runtime/kept/place.ts";

describe("T1775: runtime/kept/place.ts contract, boundary guards, and reader cleanup", () => {
  describe("constants and isWhere()", () => {
    it("exports 8 MiB PART_BYTES and 255-char MAX_KEPT_NAME_LENGTH", () => {
      expect(PART_BYTES).toBe(8 * 1024 * 1024);
      expect(MAX_KEPT_NAME_LENGTH).toBe(255);
    });

    it("recognizes valid Where values and rejects invalid values", () => {
      expect(isWhere("opfs")).toBe(true);
      expect(isWhere("cache")).toBe(true);
      for (const bad of ["", "OPFS", "indexeddb", "memory", null, undefined, 0, true, {}]) {
        expect(isWhere(bad)).toBe(false);
      }
    });
  });

  describe("validateKeptName()", () => {
    it("accepts valid model folder/cache keys up to MAX_KEPT_NAME_LENGTH", () => {
      expect(validateKeptName("qwen3-0.6b-q4_k")).toBe("qwen3-0.6b-q4_k");
      const maxLen = "a".repeat(MAX_KEPT_NAME_LENGTH);
      expect(validateKeptName(maxLen)).toBe(maxLen);
    });

    it("rejects empty, oversized, traversal, separator, and NUL-byte names", () => {
      expect(() => validateKeptName("")).toThrowError(/non-empty string/);
      expect(() => validateKeptName("   ")).toThrowError(/non-empty string/);
      expect(() => validateKeptName("a".repeat(MAX_KEPT_NAME_LENGTH + 1))).toThrowError(/exceeds maximum length/);
      for (const bad of [".", "..", "../secret", "foo..bar", "a/b", "a\\b", "bad\0name"]) {
        expect(() => validateKeptName(bad)).toThrowError(/unsafe path characters/);
      }
    });
  });

  describe("partCountForBytes()", () => {
    it("computes part counts accurately across 0, exact multiples, remainders, and >4 GiB sizes", () => {
      expect(partCountForBytes(0)).toBe(0);
      expect(partCountForBytes(1)).toBe(1);
      expect(partCountForBytes(PART_BYTES)).toBe(1);
      expect(partCountForBytes(PART_BYTES + 1)).toBe(2);
      expect(partCountForBytes(3 * PART_BYTES)).toBe(3);
      // 10 GiB (64-bit safe > 4 GiB)
      const tenGiB = 10 * 1024 * 1024 * 1024;
      expect(partCountForBytes(tenGiB)).toBe(1280);
      expect(partCountForBytes(100, 32)).toBe(4);
    });

    it("rejects negative, fractional, non-finite, or non-positive partBytes inputs", () => {
      for (const badBytes of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => partCountForBytes(badBytes)).toThrowError(/bytes must be a non-negative safe integer/);
      }
      for (const badPart of [0, -8, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
        expect(() => partCountForBytes(1024, badPart)).toThrowError(/partBytes must be a positive safe integer/);
      }
    });
  });

  describe("validateSkipRange() and validateSliceBounds()", () => {
    it("handles undefined and valid skip ranges, and rejects invalid or out-of-bounds ranges", () => {
      expect(validateSkipRange(undefined, 1024)).toBeNull();
      expect(validateSkipRange([0, 0], 0)).toEqual([0, 0]);
      expect(validateSkipRange([128, 512], 1024)).toEqual([128, 512]);
      expect(validateSkipRange([0, 1024], 1024)).toEqual([0, 1024]);

      expect(() => validateSkipRange([512, 128], 1024)).toThrowError(/cannot exceed end/);
      expect(() => validateSkipRange([0, 1025], 1024)).toThrowError(/exceeds totalBytes/);
      expect(() => validateSkipRange([-1, 10], 1024)).toThrowError(/non-negative safe integer/);
      expect(() => validateSkipRange([0, 10.5], 1024)).toThrowError(/non-negative safe integer/);
      expect(() => validateSkipRange(undefined, -1)).toThrowError(/totalBytes/);
    });

    it("validates slice bounds cleanly and rejects inverted or overflowing slices", () => {
      expect(validateSliceBounds(0, 0, 0)).toEqual([0, 0]);
      expect(validateSliceBounds(64, 256, 1024)).toEqual([64, 256]);
      expect(validateSliceBounds(1024, 1024, 1024)).toEqual([1024, 1024]);

      expect(() => validateSliceBounds(200, 100, 1024)).toThrowError(/cannot exceed end/);
      expect(() => validateSliceBounds(0, 2048, 1024)).toThrowError(/exceeds totalBytes/);
      expect(() => validateSliceBounds(-4, 10, 1024)).toThrowError(/slice begin/);
      expect(() => validateSliceBounds(0, Number.NaN, 1024)).toThrowError(/slice end/);
    });
  });

  describe("withReader() resource cleanup guarantees", () => {
    it("executes sync and async callbacks and always closes the reader once", async () => {
      const data = new Uint8Array([10, 20, 30, 40]);
      let closed = 0;
      const reader: Reader = {
        read(buf, at) {
          const slice = data.subarray(at, at + buf.byteLength);
          buf.set(slice);
          return slice.byteLength;
        },
        close() {
          closed++;
        },
      };

      const result = await withReader(reader, async (r) => {
        const out = new Uint8Array(2);
        const n = r.read(out, 1);
        return [n, Array.from(out)];
      });
      expect(result).toEqual([2, [20, 30]]);
      expect(closed).toBe(1);
    });

    it("closes the reader when callback throws and preserves the primary error even if close() also throws", async () => {
      let closed = 0;
      const reader1: Reader = {
        read: () => 0,
        close() {
          closed++;
        },
      };
      await expect(
        withReader(reader1, async () => {
          throw new Error("read failed");
        }),
      ).rejects.toThrowError("read failed");
      expect(closed).toBe(1);

      let closed2 = 0;
      const reader2: Reader = {
        read: () => 0,
        close() {
          closed2++;
          throw new Error("close failed");
        },
      };
      // When callback succeeds, close() failure surfaces
      await expect(withReader(reader2, () => "ok")).rejects.toThrowError("close failed");
      expect(closed2).toBe(1);

      // When callback fails AND close() fails, close() still runs and primary error is not masked
      await expect(
        withReader(reader2, () => {
          throw new Error("primary failure");
        }),
      ).rejects.toThrowError("primary failure");
      expect(closed2).toBe(2);
    });

    it("supports an in-memory Place contract implementation end-to-end", async () => {
      const store = new Map<string, { manifest: Manifest; data: Uint8Array<ArrayBuffer>; tok: Uint8Array<ArrayBuffer> }>();
      const place: Place = {
        where: "opfs",
        async list() {
          return Array.from(store.entries()).map(([name, entry]) => ({
            name,
            where: "opfs",
            manifest: entry.manifest,
          }));
        },
        async open(name): Promise<Found | undefined> {
          const valid = validateKeptName(name);
          const entry = store.get(valid);
          if (!entry) return undefined;
          return {
            name: valid,
            where: "opfs",
            manifest: entry.manifest,
            async *parts(skip) {
              const range = validateSkipRange(skip?.range, entry.data.byteLength);
              const out = new Uint8Array(entry.data);
              if (range) out.fill(0, range[0], range[1]);
              yield out;
            },
            async tokenizer() {
              return entry.tok;
            },
          };
        },
        async keeping() {
          return async (name, manifest, slice, tokenizer) => {
            const valid = validateKeptName(name);
            const [begin, end] = validateSliceBounds(0, manifest.bytes, manifest.bytes);
            store.set(valid, { manifest, data: slice(begin, end), tok: tokenizer });
            return undefined;
          };
        },
        async forget(name) {
          store.delete(validateKeptName(name));
        },
      };

      const keep = await place.keeping();
      expect(keep).toBeDefined();
      if (!keep) return;

      const payload = new Uint8Array([1, 2, 3, 4, 5, 6]);
      const manifest: Manifest = {
        id: "m1",
        name: "Test",
        repo: "org/repo",
        revision: "main",
        bytes: payload.byteLength,
        options: {},
        saved: 1700000000,
        converter: 1,
        parts: partCountForBytes(payload.byteLength),
      };
      await keep("test-model", manifest, (b, e) => payload.slice(b, e), new Uint8Array([9, 8]));
      expect(await place.list()).toHaveLength(1);

      const found = await place.open("test-model");
      expect(found).toBeDefined();
      if (!found) return;
      const chunks: number[][] = [];
      for await (const chunk of found.parts({ range: [2, 4] })) {
        chunks.push(Array.from(chunk));
      }
      expect(chunks).toEqual([[1, 2, 0, 0, 5, 6]]);
      expect(Array.from(await found.tokenizer())).toEqual([9, 8]);

      await place.forget("test-model");
      expect(await place.open("test-model")).toBeUndefined();
    });
  });
});
