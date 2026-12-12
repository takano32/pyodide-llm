// tests/unit/browser-compat-fsa-fallback.test.ts (T2786):
// Cross-browser compatibility tests for File System Access API fallback to <input webkitdirectory>.

import { describe, expect, it, vi } from "vitest";
import {
  classifyLocalSelection,
  pickDirectoryWithFallback,
  streamLocalToOpfs,
} from "../../src/page/local-loader.ts";

describe("Cross-browser File System Access API fallback (T2786)", () => {
  it("uses File System Access API when showDirectoryPicker is available (Chromium)", async () => {
    const fallbackTrigger = vi.fn();
    const res = await pickDirectoryWithFallback(
      async () => [{ name: "my-model.gguf", size: 1024 }],
      fallbackTrigger,
    );
    expect(res.method).toBe("fsa");
    expect(res.files).toHaveLength(1);
    expect(fallbackTrigger).not.toHaveBeenCalled();
  });

  it("falls back to <input webkitdirectory> when showDirectoryPicker is absent (Firefox / WebKit)", async () => {
    const fallbackTrigger = vi.fn();
    const res = await pickDirectoryWithFallback(undefined, fallbackTrigger);
    expect(res.method).toBe("webkitdirectory");
    expect(res.files).toEqual([]);
    expect(fallbackTrigger).toHaveBeenCalledTimes(1);
  });

  it("classifies GGUF and HF safetensors selections and streams chunks into OPFS", async () => {
    const plan = classifyLocalSelection([
      { name: "qwen/model.safetensors", size: 10, readChunk: () => new Uint8Array([1, 2, 3, 4, 5]) },
      { name: "qwen/config.json", size: 4, readChunk: () => new Uint8Array([123, 125, 10, 32]) },
    ]);
    expect(plan.mode).toBe("hf_safetensors");
    expect(plan.modelName).toBe("qwen");

    const written: Array<{ path: string; offset: number; len: number }> = [];
    const progressFractions: number[] = [];
    const out = await streamLocalToOpfs(
      plan,
      {
        writeChunk(relativePath, offset, chunk) {
          written.push({ path: relativePath, offset, len: chunk.byteLength });
        },
      },
      (p) => progressFractions.push(p.fraction),
      5,
    );
    expect(out.filesWritten).toEqual(["qwen/model.safetensors", "qwen/config.json"]);
    expect(out.totalBytes).toBe(14);
    expect(written.length).toBe(3);
    expect(progressFractions.at(-1)).toBe(1);
  });
});
