/**
 * T1139: Local directory / drag-and-drop shard-gap and model.safetensors.index.json validation tests.
 */
import { describe, expect, it } from "vitest";
import {
  classifyLocalSelection,
  detectMissingShards,
  validateLocalIndexJson,
} from "../../src/page/local-loader.ts";

describe("T1139: local-loader shard-gap & index.json validation", () => {
  it("detects missing numbered safetensors shards in classifyLocalSelection", () => {
    expect(
      detectMissingShards([
        "qwen/model-00001-of-00003.safetensors",
        "qwen/model-00003-of-00003.safetensors",
      ]),
    ).toEqual(["model-00002-of-00003.safetensors"]);

    expect(() =>
      classifyLocalSelection([
        { name: "qwen/config.json", size: 512 },
        { name: "qwen/model-00001-of-00003.safetensors", size: 1024 },
        { name: "qwen/model-00003-of-00003.safetensors", size: 1024 },
      ]),
    ).toThrow(/model-00002-of-00003\.safetensors/);
  });

  it("accepts complete numbered shard sets", () => {
    const plan = classifyLocalSelection([
      { name: "qwen/config.json", size: 512 },
      { name: "qwen/model-00001-of-00002.safetensors", size: 1024 },
      { name: "qwen/model-00002-of-00002.safetensors", size: 2048 },
    ]);
    expect(plan.mode).toBe("hf_safetensors");
    expect(plan.primaryFiles).toHaveLength(2);
    expect(plan.totalBytes).toBe(3072);
  });

  it("validates model.safetensors.index.json weight_map against dropped files", () => {
    const idx = JSON.stringify({
      weight_map: {
        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "lm_head.weight": "model-00002-of-00002.safetensors",
      },
    });

    const ok = validateLocalIndexJson(idx, [
      "dir/model-00001-of-00002.safetensors",
      "dir/model-00002-of-00002.safetensors",
    ]);
    expect(ok).toEqual({
      ok: true,
      shards: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
    });

    const missing = validateLocalIndexJson(idx, ["dir/model-00001-of-00002.safetensors"]);
    expect(missing.ok).toBe(false);
    if (!missing.ok) {
      expect(missing.missingShards).toEqual(["model-00002-of-00002.safetensors"]);
      expect(missing.error).toMatch(/Missing safetensors shard/);
    }

    const badJson = validateLocalIndexJson("{broken", ["dir/model.safetensors"]);
    expect(badJson.ok).toBe(false);
  });
});
