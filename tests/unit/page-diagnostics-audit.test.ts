import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildExpandedPromptPreview,
  collectEnvironmentDiagnostics,
  type DiagnosticErrorEvent,
  type DiagnosticsReport,
  ExpandedPromptPreviewStore,
  formatDiagnosticsJson,
  formatDiagnosticsMarkdown,
  formatEnvironmentDiagnostics,
  formatTokenInspector,
  InferenceMetricsHistory,
  mountDiagnosticsUI,
  probeRelaxedSimd,
  probeWasm64,
  renderExpandedPromptPreviewHtml,
  type TokenDiagEntry,
} from "../../src/page/diagnostics.ts";

const ROOT = resolve(import.meta.dirname, "../..");
const DIAGNOSTICS_PATH = resolve(ROOT, "src/page/diagnostics.ts");
const MAIN_PATH = resolve(ROOT, "src/page/main.ts");

function readSource(filePath: string): string {
  return readFileSync(filePath, "utf8");
}

function stripComments(source: string): string {
  return source.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
}

describe("src/page/diagnostics.ts audit (T2022)", () => {
  it("preserves lazy-load boundary and offline/privacy guarantees", () => {
    const src = readSource(DIAGNOSTICS_PATH);
    const mainSrc = readSource(MAIN_PATH);

    // Zero static imports keep the lazy chunk completely self-contained.
    expect(src).not.toMatch(/^\s*import\s/m);
    // Loaded lazily via dynamic import in src/page/main.ts, never statically imported.
    expect(mainSrc).not.toMatch(/^\s*import\s+[^\n]*diagnostics\.ts/m);
    expect(mainSrc).toContain('import("./diagnostics.ts")');
    // Zero outbound network APIs.
    expect(stripComments(src)).not.toMatch(/\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|EventSource)\b/);
  });

  it("satisfies strict TypeScript hygiene without casts or suppressions", () => {
    const src = readSource(DIAGNOSTICS_PATH);
    const code = stripComments(src);
    expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    expect(code).not.toMatch(/:\s*any\b|\bany\[\]|<any>/);
    expect(code).not.toMatch(/\bas\s+[A-Z]\w*/);
    expect(code).not.toMatch(/[a-zA-Z0-9_)\]]!\./);
  });

  it("enforces mobile 375px layout cleanliness, accessibility, and XSS safety", () => {
    const src = readSource(DIAGNOSTICS_PATH);
    // No hardcoded wide inline pixel widths or unsafe innerHTML writes.
    expect(src).not.toMatch(/\b(?:min-)?width\s*:\s*\d+px/i);
    expect(src).not.toMatch(/\.innerHTML\s*=/);
    // Native button controls, safe DOM replacement, and collapsible semantic preview.
    expect(src).toContain('btn.type = "button"');
    expect(src).toContain("replaceChildren()");
    expect(src).toContain('<details class="prompt-preview-box"');
    expect(src).toContain('<summary class="prompt-preview-summary"');

    // SSR / Node safe mount without DOM globals.
    const handle = mountDiagnosticsUI();
    expect(handle.isEnabled()).toBe(false);
    expect(() =>
      handle.renderReport({
        tokens: [],
        layers: { healthy: true, anomaly_layers: [], layers: [] },
      }),
    ).not.toThrow();
  });

  it("supports ja/en i18n, HTML escaping, control-char visualization, and store ring cap", () => {
    const rawPrompt = "<|im_start|>user\nHi\x00\x1f\x7f<script>alert(1)</script><|im_end|>";
    const preview = buildExpandedPromptPreview(rawPrompt, {
      modelId: 'test"model<1>',
      maxChars: 10, // clamped to minimum floor of 64
      now: 1700000000000,
    });
    expect(preview.specialTokenCount).toBe(2);
    expect(preview.previewText).toContain("\\x00\\x1f\\x7f");
    expect(preview.truncated).toBe(true);
    expect(preview.previewText.length).toBe(64);
    expect(preview.recordedAt).toBe(1700000000000);

    const htmlJa = renderExpandedPromptPreviewHtml(preview, "ja");
    expect(htmlJa).toContain("展開済みプロンプト");
    expect(htmlJa).toContain("表示上限のため先頭");
    expect(htmlJa).toContain('data-model-id="test&quot;model&lt;1&gt;"');
    expect(htmlJa).not.toContain("<script>");
    expect(htmlJa).toContain("&lt;script&gt;");

    const htmlEn = renderExpandedPromptPreviewHtml(preview, "en");
    expect(htmlEn).toContain("Expanded Prompt");
    expect(htmlEn).toContain("Showing first");

    const store = new ExpandedPromptPreviewStore(2);
    store.record("first", { modelId: "m1" });
    store.record("second", { modelId: "m2" });
    store.record("third", { modelId: "m3" });
    expect(store.list().map((p) => p.modelId)).toEqual(["m2", "m3"]);
    expect(store.latest()?.modelId).toBe("m3");
    store.clear();
    expect(store.list()).toHaveLength(0);
  });

  it("formats token inspector, Markdown/JSON reports, and environment diagnostics accurately", async () => {
    const token: TokenDiagEntry = {
      token_id: 42,
      text: "hello",
      prob: 0.825,
      logprob: -0.192,
      entropy: 0.45,
      step_ms: 12.34,
      top_k: [
        { token_id: 1, text: "a", prob: 0.5, logprob: -0.69 },
        { token_id: 2, text: "b", prob: 0.2, logprob: -1.61 },
        { token_id: 3, text: "c", prob: 0.1, logprob: -2.3 },
        { token_id: 4, text: "d", prob: 0.08, logprob: -2.53 },
        { token_id: 5, text: "e", prob: 0.05, logprob: -3.0 },
        { token_id: 6, text: "f", prob: 0.02, logprob: -3.91 },
      ],
    };
    const inspector = formatTokenInspector(token);
    expect(inspector).toContain("hello (p=82.5%, H=0.45, 12.3 ms)");
    expect(inspector).toContain("5. e 5.0%");
    expect(inspector).not.toContain("6. f");

    const report: DiagnosticsReport = {
      tokens: [token],
      layers: {
        healthy: false,
        anomaly_layers: ["layer.3"],
        layers: [
          {
            layer_name: "layer.3",
            min_val: -1.5,
            max_val: 2.5,
            l2_norm: 3.2,
            nan_count: 1,
            inf_count: 0,
            has_anomaly: true,
          },
        ],
      },
    };
    const md = formatDiagnosticsMarkdown(report);
    expect(md).toContain("## Model Diagnostics Report");
    expect(md).toContain("Layer health: ANOMALY");
    expect(md).toContain("Anomaly layers: layer.3");
    expect(JSON.parse(formatDiagnosticsJson(report))).toEqual(report);

    expect(typeof probeWasm64()).toBe("boolean");
    expect(typeof probeRelaxedSimd()).toBe("boolean");

    const errors: DiagnosticErrorEvent[] = Array.from({ length: 12 }, (_, i) => ({
      ts: `2026-01-01T00:00:${String(i).padStart(2, "0")}Z`,
      level: "error",
      source: "worker",
      detail: `err-${i}`,
    }));
    const envSummary = await collectEnvironmentDiagnostics({
      capturedAt: "2026-01-01T00:00:00Z",
      userAgent: "AuditAgent/1.0",
      crossOriginIsolated: true,
      sharedArrayBuffer: true,
      wasm64: true,
      relaxedSimd: false,
      gpu: null,
      storage: {
        estimate: async () => ({ usage: 10 * 1024 * 1024, quota: 100 * 1024 * 1024 }),
        getDirectory: async () => Promise.reject(new Error("unused")),
      },
      recentErrors: errors,
    });
    expect(envSummary.recentErrors).toHaveLength(10);
    expect(envSummary.recentErrors[0]?.detail).toBe("err-2");
    expect(envSummary.opfs).toEqual({
      available: true,
      usageMiB: 10,
      quotaMiB: 100,
      error: null,
    });

    const envMd = formatEnvironmentDiagnostics(envSummary);
    expect(envMd).toContain("crossOriginIsolated=yes");
    expect(envMd).toContain("WASM64=yes, Relaxed SIMD=no");
    expect(envMd).toContain("WebGPU: unavailable");
    expect(envMd).toContain("### Recent Errors (10)");
  });

  it("clamps invalid metrics and caps InferenceMetricsHistory cleanly", () => {
    const history = new InferenceMetricsHistory(2);
    expect(history.summarize()).toEqual({
      count: 0,
      avg_ttft_ms: 0,
      avg_prefill_tok_per_s: 0,
      avg_decode_tok_per_s: 0,
      max_peak_memory_bytes: 0,
    });

    const first = history.record({
      turn_id: "t1",
      recorded_at: "2026-01-01T00:00:00Z",
      model_id: "qwen",
      ttft_ms: Number.NaN,
      prefill_tokens: -5,
      prefill_tok_per_s: Number.POSITIVE_INFINITY,
      decode_tokens: 10.8,
      decode_tok_per_s: 20.126,
      peak_memory_bytes: 1024,
      kernel: "",
      threads: 0,
    });
    expect(first.ttft_ms).toBe(0);
    expect(first.prefill_tokens).toBe(0);
    expect(first.prefill_tok_per_s).toBe(0);
    expect(first.decode_tokens).toBe(10);
    expect(first.decode_tok_per_s).toBe(20.13);
    expect(first.kernel).toBe("unknown");
    expect(first.threads).toBeUndefined();

    history.record({
      turn_id: "t2",
      recorded_at: "2026-01-01T00:00:01Z",
      model_id: "qwen",
      ttft_ms: 100,
      prefill_tokens: 50,
      prefill_tok_per_s: 200,
      decode_tokens: 30,
      decode_tok_per_s: 40,
      peak_memory_bytes: 4096,
      kernel: "webgpu",
      threads: 4.9,
    });
    history.record({
      turn_id: "t3",
      recorded_at: "2026-01-01T00:00:02Z",
      model_id: "qwen",
      ttft_ms: 200,
      prefill_tokens: 60,
      prefill_tok_per_s: 300,
      decode_tokens: 40,
      decode_tok_per_s: 60,
      peak_memory_bytes: 2048,
      kernel: "wasm64",
      threads: 8,
    });

    expect(history.list().map((e) => e.turn_id)).toEqual(["t2", "t3"]);
    expect(history.latest()?.threads).toBe(8);
    expect(history.summarize()).toEqual({
      count: 2,
      avg_ttft_ms: 150,
      avg_prefill_tok_per_s: 250,
      avg_decode_tok_per_s: 50,
      max_peak_memory_bytes: 4096,
    });
    expect(JSON.parse(history.toJson()).schema_version).toBe(1);
    history.clear();
    expect(history.list()).toHaveLength(0);
  });
});
