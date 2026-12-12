import { describe, expect, it } from "vitest";
import { computeContextMeterState } from "../../src/page/context-meter.ts";
import { hybridKvMemoryBytes, kvBytesForMode } from "../../src/runtime/forward/memory.ts";

describe("T1190: hybrid model KV cache memory & #context-meter accuracy", () => {
  it("excludes constant-memory layers (conv/linear/ssm/rnn) from per-token KV cache growth", () => {
    // 6 attention + 10 conv layers (LFM2-like)
    const kinds = [
      "conv", "conv", "attention", "conv", "conv", "attention",
      "conv", "conv", "attention", "conv", "conv", "attention",
      "conv", "attention", "conv", "attention",
    ];
    const breakdown = hybridKvMemoryBytes({
      layerKinds: kinds,
      nKvHeads: 8,
      headSize: 64,
      seqLen: 2048,
      mode: "fp16",
      recurrentStateBytes: 2 * 1024 * 1024,
    });
    const expectedKv = kvBytesForMode(6, 8, 64, 2048, "fp16");
    const naiveKv = kvBytesForMode(16, 8, 64, 2048, "fp16");
    expect(breakdown.attendingLayers).toBe(6);
    expect(breakdown.constantMemoryLayers).toBe(10);
    expect(breakdown.kvBytes).toBe(expectedKv);
    expect(breakdown.kvBytes).toBeLessThan(naiveKv);
    expect(breakdown.totalBytes).toBe(expectedKv + 2 * 1024 * 1024);
  });

  it("caps sliding-window attention layers at min(seqLen, window) and handles pure recurrent O(1) models", () => {
    const sw = hybridKvMemoryBytes({
      layerKinds: ["attention", "attention", "attention", "linear"],
      layerWindows: [512, 512, 0, 0],
      nKvHeads: 4,
      headSize: 64,
      seqLen: 2048,
      mode: "q8_0",
      recurrentStateBytes: 512 * 1024,
    });
    expect(sw.kvBytes).toBe(
      kvBytesForMode(2, 4, 64, 512, "q8_0") + kvBytesForMode(1, 4, 64, 2048, "q8_0"),
    );
    expect(sw.kvBytesPerToken).toBe(kvBytesForMode(1, 4, 64, 1, "q8_0"));

    const rwkv = hybridKvMemoryBytes({
      layerKinds: Array.from({ length: 24 }, () => "rwkv"),
      nKvHeads: 0,
      headSize: 64,
      seqLen: 32768,
      mode: "fp16",
      recurrentStateBytes: 12 * 1024 * 1024,
    });
    expect(rwkv.attendingLayers).toBe(0);
    expect(rwkv.kvBytes).toBe(0);
    expect(rwkv.totalBytes).toBe(12 * 1024 * 1024);
  });

  it("renders accurate hybrid and O(1) constant-memory states in computeContextMeterState", () => {
    const hybrid = computeContextMeterState(2048, 4096, {
      totalLayers: 16,
      attendingLayers: 6,
      kvBytes: 24 * 1024 * 1024,
      recurrentStateBytes: 2 * 1024 * 1024,
    });
    expect(hybrid.isHybrid).toBe(true);
    expect(hybrid.isConstantMemory).toBe(false);
    expect(hybrid.warning).toBe(false);
    expect(hybrid.label).toContain("KV 24.0 MiB");
    expect(hybrid.label).toContain("2.00 MiB state");
    expect(hybrid.tooltip).toContain("6/16 Attention");

    const pureRecurrent = computeContextMeterState(4000, 4096, {
      totalLayers: 24,
      attendingLayers: 0,
      kvBytes: 999999, // forced to 0 when attendingLayers === 0
      recurrentStateBytes: 12 * 1024 * 1024,
    });
    expect(pureRecurrent.isConstantMemory).toBe(true);
    expect(pureRecurrent.kvBytes).toBe(0);
    expect(pureRecurrent.warning).toBe(false);
    expect(pureRecurrent.label).toContain("O(1) state: 12.0 MiB");
  });

  it("rejects negative dimensions or mismatched window arrays", () => {
    expect(() =>
      hybridKvMemoryBytes({ layerKinds: ["attention"], nKvHeads: -1, headSize: 64, seqLen: 128, mode: "fp16" }),
    ).toThrow(/invalid nKvHeads/);
    expect(() =>
      hybridKvMemoryBytes({
        layerKinds: ["attention", "conv"],
        layerWindows: [0],
        nKvHeads: 4,
        headSize: 64,
        seqLen: 128,
        mode: "fp16",
      }),
    ).toThrow(/layerWindows length/);
  });
});
