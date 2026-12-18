// tests/unit/runtime-worker-convert-split-gguf.test.ts (T3137.2.1):
// Unit tests for multi-shard GGUF detection, ordering, and validation in src/runtime/worker/convert.ts.
import { describe, expect, it } from "vitest";

// worker/runtime.ts reads `self.navigator?.gpu` at module evaluation time.
if (typeof globalThis.self === "undefined") {
  Object.defineProperty(globalThis, "self", { value: globalThis, configurable: true, writable: true });
}

const {
  MAX_GGUF_SPLIT_COUNT,
  expectedSplitGgufShards,
  parseSplitGgufFilename,
  resolveSplitGgufWeights,
  validateSplitGgufShards,
} = await import("../../src/runtime/worker/convert.ts");

describe("parseSplitGgufFilename", () => {
  it("parses valid split GGUF filenames and ignores single-file names", () => {
    expect(parseSplitGgufFilename("model.gguf")).toBeUndefined();
    expect(parseSplitGgufFilename("model-Q4_K_M.gguf")).toBeUndefined();
    expect(parseSplitGgufFilename("model.safetensors")).toBeUndefined();

    expect(parseSplitGgufFilename("dir/Qwen3-30B-Q4_K_M-00002-of-00003.gguf")).toEqual({
      prefix: "dir/Qwen3-30B-Q4_K_M",
      shardNo: 2,
      splitCount: 3,
      filename: "dir/Qwen3-30B-Q4_K_M-00002-of-00003.gguf",
    });

    expect(parseSplitGgufFilename("model-00001-of-00002.GGUF")).toEqual({
      prefix: "model",
      shardNo: 1,
      splitCount: 2,
      filename: "model-00001-of-00002.GGUF",
    });
  });

  it("rejects out-of-range shard bounds and control characters", () => {
    expect(() => parseSplitGgufFilename("   -00001-of-00002.gguf")).toThrow("prefix is empty");
    expect(() => parseSplitGgufFilename("model-00001-of-00000.gguf")).toThrow("shard count 0");
    expect(() => parseSplitGgufFilename(`model-00001-of-${String(MAX_GGUF_SPLIT_COUNT + 1).padStart(5, "0")}.gguf`)).toThrow(
      "shard count",
    );
    expect(() => parseSplitGgufFilename("model-00000-of-00002.gguf")).toThrow("shard number 0");
    expect(() => parseSplitGgufFilename("model-00003-of-00002.gguf")).toThrow("shard number 3");
    expect(() => parseSplitGgufFilename("model-00001-of-00002.gguf\n")).toThrow("Invalid GGUF filename");
  });
});

describe("expectedSplitGgufShards and validateSplitGgufShards", () => {
  it("expands and validates ordered and unordered shard sequences", () => {
    const expected = [
      "m-00001-of-00003.gguf",
      "m-00002-of-00003.gguf",
      "m-00003-of-00003.gguf",
    ];
    expect(expectedSplitGgufShards("m.gguf")).toBeUndefined();
    expect(expectedSplitGgufShards("m-00001-of-00001.gguf")).toBeUndefined();
    expect(expectedSplitGgufShards("m-00002-of-00003.gguf")).toEqual(expected);

    expect(validateSplitGgufShards(expected, true)).toEqual(expected);
    expect(validateSplitGgufShards([expected[2], expected[0], expected[1]], false)).toEqual(expected);

    expect(() => validateSplitGgufShards([expected[1], expected[0], expected[2]], true)).toThrow("Out-of-order");
    expect(() => validateSplitGgufShards([expected[0], expected[2]])).toThrow("Missing split GGUF shard");
    expect(() => validateSplitGgufShards(["a-00001-of-00002.gguf", "b-00002-of-00002.gguf"])).toThrow("Mismatched split GGUF prefix");
    expect(() => validateSplitGgufShards(["a-00001-of-00002.gguf", "a-00002-of-00003.gguf"])).toThrow("Mismatched split GGUF shard count");
    expect(() => validateSplitGgufShards(["a-00001-of-00002.gguf", "a-00001-of-00002.gguf"])).toThrow("Duplicate split GGUF shard number");
  });
});

describe("resolveSplitGgufWeights", () => {
  it("normalizes remote split GGUF shard names to shard 1 and returns ordered shards", () => {
    const resolved = resolveSplitGgufWeights({
      repo: "org/model-GGUF",
      revision: "main",
      weights: "model-Q4_K_M-00002-of-00003.gguf",
    });
    expect(resolved.listed.weights).toBe("model-Q4_K_M-00001-of-00003.gguf");
    expect(resolved.shards).toEqual([
      "model-Q4_K_M-00001-of-00003.gguf",
      "model-Q4_K_M-00002-of-00003.gguf",
      "model-Q4_K_M-00003-of-00003.gguf",
    ]);
  });

  it("detects, validates, and orders local folder split GGUF shards", () => {
    const localFiles = [
      { name: "Model-Q8_0-00002-of-00002.GGUF" },
      { name: "Model-Q8_0-00001-of-00002.GGUF" },
      { name: "mmproj-model-F16.gguf" },
    ];
    const fromOmitted = resolveSplitGgufWeights({}, localFiles);
    expect(fromOmitted.listed.weights).toBe("Model-Q8_0-00001-of-00002.GGUF");
    expect(fromOmitted.shards).toEqual([
      "Model-Q8_0-00001-of-00002.GGUF",
      "Model-Q8_0-00002-of-00002.GGUF",
    ]);

    const fromShard2 = resolveSplitGgufWeights({ weights: "model-q8_0-00002-of-00002.gguf" }, localFiles);
    expect(fromShard2.listed.weights).toBe("Model-Q8_0-00001-of-00002.GGUF");
    expect(fromShard2.shards).toEqual([
      "Model-Q8_0-00001-of-00002.GGUF",
      "Model-Q8_0-00002-of-00002.GGUF",
    ]);
  });

  it("throws when a local folder is missing a split shard and passes single files through untouched", () => {
    expect(() =>
      resolveSplitGgufWeights({ weights: "m-00001-of-00003.gguf" }, [{ name: "m-00001-of-00003.gguf" }, { name: "m-00003-of-00003.gguf" }]),
    ).toThrow("Missing split GGUF shard(s): m-00002-of-00003.gguf.");

    const single = resolveSplitGgufWeights({ repo: "org/m", revision: "main", weights: "model.gguf" });
    expect(single).toEqual({ listed: { repo: "org/m", revision: "main", weights: "model.gguf" } });
  });
});
