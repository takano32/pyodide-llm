// src/page/diagnostics.ts (T925.2, T1439): Token probability inspector popover,
// layer diagnostics panel with anomaly highlight, JSON/Markdown copy UI, and
// one-click environment diagnostic summary (WebGPU features, WASM64/Relaxed SIMD,
// OPFS quota, COI status, and recent error history).

export interface DiagnosticErrorEvent {
  ts: string;
  level: string;
  source: string;
  detail: string;
}

const ERROR_RING_READER_KEY = Symbol.for("pyodide-llm.errorRingEntries");

function isDiagnosticErrorEvent(value: unknown): value is DiagnosticErrorEvent {
  if (typeof value !== "object" || value === null) return false;
  return (
    "ts" in value && typeof value.ts === "string"
    && "level" in value && typeof value.level === "string"
    && "source" in value && typeof value.source === "string"
    && "detail" in value && typeof value.detail === "string"
  );
}

function readGlobalErrorRing(): DiagnosticErrorEvent[] {
  const reader: unknown = Reflect.get(globalThis, ERROR_RING_READER_KEY);
  if (typeof reader !== "function") return [];
  const raw: unknown = reader();
  if (!Array.isArray(raw)) return [];
  return raw.filter(isDiagnosticErrorEvent);
}

export interface TopKCandidateEntry {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
}

export interface TokenDiagEntry {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
  entropy: number;
  step_ms: number;
  top_k: TopKCandidateEntry[];
}

export interface LayerDiagEntry {
  layer_name: string;
  min_val: number;
  max_val: number;
  l2_norm: number;
  nan_count: number;
  inf_count: number;
  has_anomaly: boolean;
}

export interface DiagnosticsReport {
  tokens: TokenDiagEntry[];
  layers: {
    healthy: boolean;
    anomaly_layers: string[];
    layers: LayerDiagEntry[];
  };
}

export interface EnvironmentDiagnosticsSummary {
  capturedAt: string;
  userAgent: string;
  coi: {
    crossOriginIsolated: boolean;
    sharedArrayBuffer: boolean;
  };
  wasm: {
    wasm64: boolean;
    relaxedSimd: boolean;
  };
  webgpu: {
    available: boolean;
    adapter: string | null;
    features: string[];
    maxBufferSizeMiB: number | null;
    error: string | null;
  };
  opfs: {
    available: boolean;
    usageMiB: number | null;
    quotaMiB: number | null;
    error: string | null;
  };
  recentErrors: Array<{
    timestamp: string;
    level: string;
    source: string;
    detail: string;
  }>;
}

// Minimal valid WebAssembly module containing a single f32x4.relaxed_madd instruction (0xfd 0x85 0x02).
const RELAXED_SIMD_PROBE = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x04, 0x01, 0x60, 0x00, 0x00,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x3b, 0x01, 0x39, 0x00,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x0c, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0xfd, 0x85, 0x02,
  0x1a, 0x0b,
]);

export function probeWasm64(): boolean {
  if (typeof WebAssembly === "undefined" || typeof WebAssembly.Memory !== "function") return false;
  try {
    const desc: WebAssembly.MemoryDescriptor & { index?: string } = { initial: 1, index: "i64" };
    const mem = new WebAssembly.Memory(desc);
    return mem.buffer.byteLength >= 65536;
  } catch (error) {
    return error instanceof Error ? false : false;
  }
}

export function probeRelaxedSimd(): boolean {
  if (typeof WebAssembly === "undefined" || typeof WebAssembly.validate !== "function") return false;
  try {
    return WebAssembly.validate(RELAXED_SIMD_PROBE);
  } catch (error) {
    return error instanceof Error ? false : false;
  }
}

export interface EnvironmentProbeOverrides {
  capturedAt?: string;
  userAgent?: string;
  crossOriginIsolated?: boolean;
  sharedArrayBuffer?: boolean;
  wasm64?: boolean;
  relaxedSimd?: boolean;
  gpu?: GPU | null;
  storage?: Pick<StorageManager, "estimate" | "getDirectory"> | null;
  recentErrors?: readonly DiagnosticErrorEvent[];
}

/** T1439: Collect WebGPU features, WASM64/Relaxed SIMD, OPFS quota, COI, and recent errors. */
export async function collectEnvironmentDiagnostics(
  overrides: EnvironmentProbeOverrides = {},
): Promise<EnvironmentDiagnosticsSummary> {
  const capturedAt = overrides.capturedAt ?? new Date().toISOString();
  const userAgent = overrides.userAgent ?? (typeof navigator !== "undefined" ? navigator.userAgent : "");
  const coi = overrides.crossOriginIsolated ?? Boolean(globalThis.crossOriginIsolated);
  const sab = overrides.sharedArrayBuffer ?? typeof SharedArrayBuffer === "function";
  const wasm64 = overrides.wasm64 ?? probeWasm64();
  const relaxedSimd = overrides.relaxedSimd ?? probeRelaxedSimd();

  const gpuApi = overrides.gpu !== undefined
    ? overrides.gpu
    : (typeof navigator !== "undefined" ? navigator.gpu ?? null : null);
  const webgpu: EnvironmentDiagnosticsSummary["webgpu"] = {
    available: Boolean(gpuApi),
    adapter: null,
    features: [],
    maxBufferSizeMiB: null,
    error: null,
  };
  if (gpuApi) {
    try {
      const adapter = await gpuApi.requestAdapter();
      if (!adapter) {
        webgpu.error = "No WebGPU adapter returned";
      } else {
        const info = adapter.info;
        const label = [info?.vendor, info?.architecture, info?.device]
          .filter((part): part is string => typeof part === "string" && part.length > 0)
          .join(" / ");
        webgpu.adapter = label || "WebGPU adapter";
        webgpu.features = [...adapter.features].sort();
        const maxBuf = adapter.limits?.maxBufferSize;
        webgpu.maxBufferSizeMiB = typeof maxBuf === "number" ? Math.round(maxBuf / (1024 * 1024)) : null;
      }
    } catch (error) {
      webgpu.error = error instanceof Error ? error.message : String(error);
    }
  }

  const storageApi = overrides.storage !== undefined
    ? overrides.storage
    : (typeof navigator !== "undefined" ? navigator.storage ?? null : null);
  const opfs: EnvironmentDiagnosticsSummary["opfs"] = {
    available: Boolean(storageApi && typeof storageApi.getDirectory === "function"),
    usageMiB: null,
    quotaMiB: null,
    error: null,
  };
  if (storageApi && typeof storageApi.estimate === "function") {
    try {
      const est = await storageApi.estimate();
      opfs.usageMiB = typeof est.usage === "number" ? Number((est.usage / (1024 * 1024)).toFixed(1)) : null;
      opfs.quotaMiB = typeof est.quota === "number" ? Number((est.quota / (1024 * 1024)).toFixed(1)) : null;
    } catch (error) {
      opfs.error = error instanceof Error ? error.message : String(error);
    }
  }

  const rawErrors = overrides.recentErrors ?? readGlobalErrorRing();
  const recentErrors = rawErrors.slice(-10).map((e) => ({
    timestamp: e.ts,
    level: e.level,
    source: e.source,
    detail: e.detail,
  }));

  return {
    capturedAt,
    userAgent,
    coi: { crossOriginIsolated: coi, sharedArrayBuffer: sab },
    wasm: { wasm64, relaxedSimd },
    webgpu,
    opfs,
    recentErrors,
  };
}

/** T1439: Format environment diagnostic summary as copy-ready Markdown for bug reports. */
export function formatEnvironmentDiagnostics(summary: EnvironmentDiagnosticsSummary): string {
  const lines = [
    "## pyodide-llm Environment Diagnostics",
    "",
    `- Captured: ${summary.capturedAt}`,
    `- User-Agent: ${summary.userAgent || "unknown"}`,
    `- COI / SharedArrayBuffer: crossOriginIsolated=${summary.coi.crossOriginIsolated ? "yes" : "no"}, SharedArrayBuffer=${summary.coi.sharedArrayBuffer ? "yes" : "no"}`,
    `- WASM64 / Relaxed SIMD: WASM64=${summary.wasm.wasm64 ? "yes" : "no"}, Relaxed SIMD=${summary.wasm.relaxedSimd ? "yes" : "no"}`,
    `- WebGPU: ${
      !summary.webgpu.available
        ? "unavailable"
        : summary.webgpu.error
          ? `error (${summary.webgpu.error})`
          : `${summary.webgpu.adapter ?? "adapter"} (maxBufferSize=${summary.webgpu.maxBufferSizeMiB ?? "?"} MiB, features=${summary.webgpu.features.length > 0 ? summary.webgpu.features.join(", ") : "none"})`
    }`,
    `- OPFS / Storage Quota: opfs=${summary.opfs.available ? "yes" : "no"}, usage=${summary.opfs.usageMiB ?? "?"} MiB / quota=${summary.opfs.quotaMiB ?? "?"} MiB${summary.opfs.error ? ` (error: ${summary.opfs.error})` : ""}`,
  ];
  lines.push("");
  lines.push(`### Recent Errors (${summary.recentErrors.length})`);
  if (summary.recentErrors.length === 0) {
    lines.push("- (none)");
  } else {
    for (const err of summary.recentErrors) {
      lines.push(`- [${err.timestamp}] (${err.level}) ${err.source}: ${err.detail}`);
    }
  }
  return lines.join("\n");
}

/** T925.2.1: Format Top-5 candidates, probability, entropy, and latency for hover/tap popover */
export function formatTokenInspector(entry: TokenDiagEntry): string {
  const header = `${entry.text} (p=${(entry.prob * 100).toFixed(1)}%, H=${entry.entropy.toFixed(2)}, ${entry.step_ms.toFixed(1)} ms)`;
  const cands = entry.top_k
    .slice(0, 5)
    .map((c, idx) => `${idx + 1}. ${c.text} ${(c.prob * 100).toFixed(1)}% (${c.logprob.toFixed(2)})`)
    .join("\n");
  return cands ? `${header}\n${cands}` : header;
}

/** T925.2.3: Export diagnostics report as Markdown */
export function formatDiagnosticsMarkdown(report: DiagnosticsReport): string {
  const lines = [
    "## Model Diagnostics Report",
    "",
    "| # | Token | Prob | Logprob | Entropy | Step (ms) |",
    "|---:|---|---:|---:|---:|---:|",
  ];
  report.tokens.forEach((t, idx) => {
    lines.push(
      `| ${idx + 1} | \`${t.text}\` | ${t.prob.toFixed(4)} | ${t.logprob.toFixed(4)} | ${t.entropy.toFixed(4)} | ${t.step_ms.toFixed(2)} |`,
    );
  });
  lines.push("");
  lines.push(`- Layer health: ${report.layers.healthy ? "OK" : "ANOMALY"}`);
  if (report.layers.anomaly_layers.length > 0) {
    lines.push(`- Anomaly layers: ${report.layers.anomaly_layers.join(", ")}`);
  }
  return lines.join("\n");
}

/** T925.2.3: Export diagnostics report as pretty JSON */
export function formatDiagnosticsJson(report: DiagnosticsReport): string {
  return JSON.stringify(report, null, 2);
}

/** Mount diagnostics mode toggle, layer summary, token inspector, and copy buttons */
export function mountDiagnosticsUI(): {
  isEnabled: () => boolean;
  renderReport: (report: DiagnosticsReport) => void;
} {
  let enabled = false;
  let lastReport: DiagnosticsReport | null = null;
  if (typeof document === "undefined") {
    return { isEnabled: () => enabled, renderReport: () => {} };
  }

  const toggle = document.getElementById("diagnostics-toggle");
  const panel = document.getElementById("diagnostics-panel");
  const tokensEl = document.getElementById("diagnostics-tokens");
  const popoverEl = document.getElementById("diagnostics-popover");
  const layersEl = document.getElementById("diagnostics-layers");
  const copyJsonBtn = document.getElementById("diagnostics-copy-json");
  const copyMdBtn = document.getElementById("diagnostics-copy-md");
  const copyEnvBtn = document.getElementById("diagnostics-copy-env");
  const envStatusEl = document.getElementById("diagnostics-env-status");

  const renderReport = (report: DiagnosticsReport): void => {
    lastReport = report;
    if (panel) panel.hidden = !enabled;
    if (tokensEl) {
      tokensEl.replaceChildren();
      for (const entry of report.tokens) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "diag-token-chip";
        btn.textContent = entry.text;
        btn.title = formatTokenInspector(entry);
        btn.addEventListener("click", () => {
          if (popoverEl) {
            popoverEl.textContent = formatTokenInspector(entry);
            popoverEl.hidden = false;
          }
        });
        tokensEl.appendChild(btn);
      }
    }
    if (layersEl) {
      layersEl.replaceChildren();
      for (const layer of report.layers.layers) {
        const row = document.createElement("div");
        row.className = layer.has_anomaly ? "diag-layer-row diag-layer-anomaly" : "diag-layer-row";
        row.textContent = `${layer.layer_name}: [${layer.min_val.toFixed(3)}, ${layer.max_val.toFixed(3)}] norm=${layer.l2_norm.toFixed(3)}${
          layer.has_anomaly ? ` (NaN=${layer.nan_count}, Inf=${layer.inf_count})` : ""
        }`;
        layersEl.appendChild(row);
      }
    }
  };

  if (toggle instanceof HTMLInputElement) {
    enabled = toggle.checked;
    toggle.addEventListener("change", () => {
      enabled = toggle.checked;
      if (panel) panel.hidden = !enabled;
    });
  }

  const copyText = async (text: string): Promise<boolean> => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (error) {
        console.warn(`[diagnostics] clipboard write failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    }
    return false;
  };

  if (copyJsonBtn instanceof HTMLButtonElement) {
    copyJsonBtn.addEventListener("click", () => {
      if (lastReport) void copyText(formatDiagnosticsJson(lastReport));
    });
  }
  if (copyMdBtn instanceof HTMLButtonElement) {
    copyMdBtn.addEventListener("click", () => {
      if (lastReport) void copyText(formatDiagnosticsMarkdown(lastReport));
    });
  }
  if (copyEnvBtn instanceof HTMLButtonElement) {
    copyEnvBtn.addEventListener("click", () => {
      void (async () => {
        const summary = await collectEnvironmentDiagnostics();
        const copied = await copyText(formatEnvironmentDiagnostics(summary));
        if (envStatusEl) {
          envStatusEl.textContent = copied ? "Copied" : "Copy unavailable";
          envStatusEl.hidden = false;
        }
      })();
    });
  }

  return { isEnabled: () => enabled, renderReport };
}

// T1345: Structured per-turn inference telemetry history (TTFT, prefill/decode tok/s, peak RAM, kernel).
export interface InferenceTurnMetrics {
  readonly schema_version: 1;
  readonly turn_id: string;
  readonly recorded_at: string;
  readonly model_id: string;
  readonly ttft_ms: number;
  readonly prefill_tokens: number;
  readonly prefill_tok_per_s: number;
  readonly decode_tokens: number;
  readonly decode_tok_per_s: number;
  readonly peak_memory_bytes: number;
  readonly kernel: string;
  readonly threads?: number;
}

export interface InferenceTurnMetricsInput {
  turn_id: string;
  recorded_at?: string;
  model_id: string;
  ttft_ms: number;
  prefill_tokens: number;
  prefill_tok_per_s: number;
  decode_tokens: number;
  decode_tok_per_s: number;
  peak_memory_bytes: number;
  kernel: string;
  threads?: number;
}

export interface InferenceMetricsSummary {
  count: number;
  avg_ttft_ms: number;
  avg_prefill_tok_per_s: number;
  avg_decode_tok_per_s: number;
  max_peak_memory_bytes: number;
}

function finiteNonNegative(value: number, decimals = 2): number {
  if (!Number.isFinite(value) || value < 0) return 0;
  const scale = 10 ** decimals;
  return Math.round(value * scale) / scale;
}

export class InferenceMetricsHistory {
  private readonly entries: InferenceTurnMetrics[] = [];
  private readonly maxEntries: number;

  constructor(maxEntries = 100) {
    this.maxEntries = Math.max(1, Math.floor(maxEntries));
  }

  record(input: InferenceTurnMetricsInput): InferenceTurnMetrics {
    const entry: InferenceTurnMetrics = {
      schema_version: 1,
      turn_id: input.turn_id,
      recorded_at: input.recorded_at ?? new Date().toISOString(),
      model_id: input.model_id,
      ttft_ms: finiteNonNegative(input.ttft_ms, 2),
      prefill_tokens: Math.max(0, Math.floor(Number.isFinite(input.prefill_tokens) ? input.prefill_tokens : 0)),
      prefill_tok_per_s: finiteNonNegative(input.prefill_tok_per_s, 2),
      decode_tokens: Math.max(0, Math.floor(Number.isFinite(input.decode_tokens) ? input.decode_tokens : 0)),
      decode_tok_per_s: finiteNonNegative(input.decode_tok_per_s, 2),
      peak_memory_bytes: Math.max(0, Math.floor(Number.isFinite(input.peak_memory_bytes) ? input.peak_memory_bytes : 0)),
      kernel: input.kernel || "unknown",
      ...(input.threads !== undefined && input.threads > 0 ? { threads: Math.floor(input.threads) } : {}),
    };
    this.entries.push(entry);
    if (this.entries.length > this.maxEntries) {
      this.entries.splice(0, this.entries.length - this.maxEntries);
    }
    return entry;
  }

  list(): readonly InferenceTurnMetrics[] {
    return this.entries;
  }

  latest(): InferenceTurnMetrics | undefined {
    return this.entries[this.entries.length - 1];
  }

  summarize(): InferenceMetricsSummary {
    const count = this.entries.length;
    if (count === 0) {
      return {
        count: 0,
        avg_ttft_ms: 0,
        avg_prefill_tok_per_s: 0,
        avg_decode_tok_per_s: 0,
        max_peak_memory_bytes: 0,
      };
    }
    let ttftSum = 0;
    let prefillSum = 0;
    let decodeSum = 0;
    let maxPeak = 0;
    for (const e of this.entries) {
      ttftSum += e.ttft_ms;
      prefillSum += e.prefill_tok_per_s;
      decodeSum += e.decode_tok_per_s;
      if (e.peak_memory_bytes > maxPeak) maxPeak = e.peak_memory_bytes;
    }
    return {
      count,
      avg_ttft_ms: finiteNonNegative(ttftSum / count, 2),
      avg_prefill_tok_per_s: finiteNonNegative(prefillSum / count, 2),
      avg_decode_tok_per_s: finiteNonNegative(decodeSum / count, 2),
      max_peak_memory_bytes: maxPeak,
    };
  }

  toJson(): string {
    return JSON.stringify(
      {
        schema_version: 1,
        summary: this.summarize(),
        turns: this.entries,
      },
      null,
      2,
    );
  }

  clear(): void {
    this.entries.length = 0;
  }
}

export const inferenceMetricsHistory = new InferenceMetricsHistory();

export function recordInferenceTurnMetrics(input: InferenceTurnMetricsInput): InferenceTurnMetrics {
  return inferenceMetricsHistory.record(input);
}

// T1377: Debug/diagnostics expanded-prompt preview (exact rendered prompt passed to model)
export interface ExpandedPromptPreview {
  modelId: string;
  recordedAt: number;
  previewText: string;
  charCount: number;
  lineCount: number;
  estimatedTokens: number;
  specialTokenCount: number;
  truncated: boolean;
}

const DEFAULT_PROMPT_PREVIEW_MAX_CHARS = 8_192;
const SPECIAL_MARKER_RE = /<\|[^|<>]{1,40}\|>|<\/?(?:s|bos|eos|start_of_turn|end_of_turn|turn\|?)>/g;

function visualizeControlChars(text: string): string {
  let out = "";
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if ((code < 0x20 && code !== 0x09 && code !== 0x0a && code !== 0x0d) || code === 0x7f) {
      out += `\\x${code.toString(16).padStart(2, "0")}`;
    } else {
      out += text[i];
    }
  }
  return out;
}

function escapePromptHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function buildExpandedPromptPreview(
  expandedPrompt: string,
  options?: { modelId?: string; maxChars?: number; estimatedTokens?: number; now?: number },
): ExpandedPromptPreview {
  const maxChars = Math.max(64, Math.floor(options?.maxChars ?? DEFAULT_PROMPT_PREVIEW_MAX_CHARS));
  const visualized = visualizeControlChars(expandedPrompt);
  const truncated = visualized.length > maxChars;
  const previewText = truncated ? visualized.slice(0, maxChars) : visualized;
  const lineCount = visualized.length === 0 ? 0 : visualized.split(/\r\n|\r|\n/).length;
  const specialTokenCount = (expandedPrompt.match(SPECIAL_MARKER_RE) ?? []).length;
  const estimatedTokens =
    options?.estimatedTokens ?? (expandedPrompt.length === 0 ? 0 : Math.max(1, Math.round(expandedPrompt.length / 4)));
  return {
    modelId: options?.modelId ?? "unknown",
    recordedAt: options?.now ?? Date.now(),
    previewText,
    charCount: expandedPrompt.length,
    lineCount,
    estimatedTokens,
    specialTokenCount,
    truncated,
  };
}

export function renderExpandedPromptPreviewHtml(
  preview: ExpandedPromptPreview,
  locale: "ja" | "en" = "ja",
): string {
  const heading =
    locale === "ja"
      ? `展開済みプロンプト (${preview.charCount.toLocaleString()}文字 / 約${preview.estimatedTokens.toLocaleString()}トークン / 特殊トークン ${preview.specialTokenCount})`
      : `Expanded Prompt (${preview.charCount.toLocaleString()} chars / ~${preview.estimatedTokens.toLocaleString()} tokens / ${preview.specialTokenCount} special tokens)`;
  const truncNote = preview.truncated
    ? locale === "ja"
      ? `<div class="prompt-preview-note">表示上限のため先頭 ${preview.previewText.length.toLocaleString()} 文字のみ表示しています。</div>`
      : `<div class="prompt-preview-note">Showing first ${preview.previewText.length.toLocaleString()} characters.</div>`
    : "";
  return (
    `<details class="prompt-preview-box" data-model-id="${escapePromptHtml(preview.modelId)}">` +
    `<summary class="prompt-preview-summary">${escapePromptHtml(heading)}</summary>` +
    truncNote +
    `<pre class="prompt-preview-code"><code>${escapePromptHtml(preview.previewText)}</code></pre>` +
    `</details>`
  );
}

export class ExpandedPromptPreviewStore {
  private readonly maxEntries: number;
  private readonly items: ExpandedPromptPreview[] = [];

  constructor(maxEntries = 10) {
    this.maxEntries = Math.max(1, Math.floor(maxEntries));
  }

  record(
    expandedPrompt: string,
    options?: { modelId?: string; maxChars?: number; estimatedTokens?: number; now?: number },
  ): ExpandedPromptPreview {
    const entry = buildExpandedPromptPreview(expandedPrompt, options);
    this.items.push(entry);
    if (this.items.length > this.maxEntries) {
      this.items.splice(0, this.items.length - this.maxEntries);
    }
    return entry;
  }

  latest(): ExpandedPromptPreview | undefined {
    return this.items[this.items.length - 1];
  }

  list(): readonly ExpandedPromptPreview[] {
    return this.items;
  }

  clear(): void {
    this.items.length = 0;
  }
}

export const expandedPromptHistory = new ExpandedPromptPreviewStore();
