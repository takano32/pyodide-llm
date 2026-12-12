import { describe, expect, it } from "vitest";
import { loadLocaleCatalog } from "../../src/page/i18n.ts";
import { firstInferenceHintText } from "../../src/page/lines.ts";

describe("T1457 first-inference 1-line execution mode hint", () => {
  it("returns Japanese and English WebGPU active hints when GPU acceleration is on", async () => {
    await loadLocaleCatalog("ja");
    expect(firstInferenceHintText({ gpu: "WebGPU: prompts & tokens on the GPU", threads: 4 }, "ja")).toBe(
      "この端末では WebGPU が有効です",
    );
    expect(firstInferenceHintText({ backend: "webgpu", threads: 1 }, "en")).toBe(
      "WebGPU acceleration is active on this device",
    );
  });

  it("returns CPU parallel hint when WebGPU is unavailable or disabled and threads > 1", async () => {
    await loadLocaleCatalog("ja");
    expect(firstInferenceHintText({ gpu: "no WebGPU", threads: 4 }, "ja")).toBe(
      "CPU 並列（4 スレッド）で動作中です",
    );
    expect(firstInferenceHintText({ gpu: "fallback adapter", threads: 8 }, "en")).toBe(
      "Running in parallel on CPU (8 threads)",
    );
  });

  it("returns single-threaded CPU hint when threads <= 1 or missing", async () => {
    await loadLocaleCatalog("ja");
    expect(firstInferenceHintText({ threads: 1 }, "ja")).toBe("CPU シングルスレッドで動作中です");
    expect(firstInferenceHintText({}, "en")).toBe("Running on single-threaded CPU");
  });
});
