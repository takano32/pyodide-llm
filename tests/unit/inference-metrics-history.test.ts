// tests/unit/inference-metrics-history.test.ts (T1345): Unit tests for structured
// per-turn inference metrics diagnostics history (TTFT, prefill/decode tok/s, peak RAM, kernel).
import { describe, expect, it } from "vitest";
import { InferenceMetricsHistory } from "../../src/page/diagnostics.ts";

describe("InferenceMetricsHistory (T1345)", () => {
  it("records structured per-turn telemetry and exports valid JSON with summary", () => {
    const history = new InferenceMetricsHistory(10);
    history.record({
      turn_id: "turn-1",
      recorded_at: "2026-12-12T10:00:00.000Z",
      model_id: "qwen2.5-0.5b",
      ttft_ms: 142.456,
      prefill_tokens: 128,
      prefill_tok_per_s: 890.123,
      decode_tokens: 64,
      decode_tok_per_s: 34.567,
      peak_memory_bytes: 512 * 1024 * 1024,
      kernel: "webgpu",
      threads: 4,
    });
    history.record({
      turn_id: "turn-2",
      recorded_at: "2026-12-12T10:01:00.000Z",
      model_id: "qwen2.5-0.5b",
      ttft_ms: 97.544,
      prefill_tokens: 64,
      prefill_tok_per_s: 910.0,
      decode_tokens: 128,
      decode_tok_per_s: 36.433,
      peak_memory_bytes: 600 * 1024 * 1024,
      kernel: "wasm-relaxed-simd",
      threads: 4,
    });

    const parsed = JSON.parse(history.toJson()) as {
      schema_version: number;
      summary: {
        count: number;
        avg_ttft_ms: number;
        avg_prefill_tok_per_s: number;
        avg_decode_tok_per_s: number;
        max_peak_memory_bytes: number;
      };
      turns: Array<{ turn_id: string; kernel: string }>;
    };
    expect(parsed.schema_version).toBe(1);
    expect(parsed.summary.count).toBe(2);
    expect(parsed.summary.avg_ttft_ms).toBe(120);
    expect(parsed.summary.avg_decode_tok_per_s).toBe(35.5);
    expect(parsed.summary.max_peak_memory_bytes).toBe(600 * 1024 * 1024);
    expect(parsed.turns.map((t) => t.kernel)).toEqual(["webgpu", "wasm-relaxed-simd"]);
  });

  it("clamps invalid/negative numbers and enforces bounded ring capacity", () => {
    const history = new InferenceMetricsHistory(2);
    const bad = history.record({
      turn_id: "t-bad",
      model_id: "m1",
      ttft_ms: Number.NaN,
      prefill_tokens: -5,
      prefill_tok_per_s: -10,
      decode_tokens: 10,
      decode_tok_per_s: Number.POSITIVE_INFINITY,
      peak_memory_bytes: -1,
      kernel: "",
    });
    expect(bad.ttft_ms).toBe(0);
    expect(bad.prefill_tokens).toBe(0);
    expect(bad.prefill_tok_per_s).toBe(0);
    expect(bad.decode_tok_per_s).toBe(0);
    expect(bad.peak_memory_bytes).toBe(0);
    expect(bad.kernel).toBe("unknown");

    history.record({
      turn_id: "t-2",
      model_id: "m1",
      ttft_ms: 50,
      prefill_tokens: 10,
      prefill_tok_per_s: 100,
      decode_tokens: 20,
      decode_tok_per_s: 25,
      peak_memory_bytes: 1024,
      kernel: "wasm-simd",
    });
    history.record({
      turn_id: "t-3",
      model_id: "m1",
      ttft_ms: 60,
      prefill_tokens: 10,
      prefill_tok_per_s: 100,
      decode_tokens: 20,
      decode_tok_per_s: 25,
      peak_memory_bytes: 2048,
      kernel: "wasm-simd",
    });
    expect(history.list().map((e) => e.turn_id)).toEqual(["t-2", "t-3"]);
    expect(history.latest()?.turn_id).toBe("t-3");
  });
});
