// src/page/support-report.ts (T965.1.3, T965.2):
// Privacy-preserving 1-click diagnostic report ring buffer, anonymization filter,
// settings panel copy/download buttons, and preview modal.

export const SUPPORT_SCHEMA_VERSION = 1;
export const MAX_RING_EVENTS = 50;
export const MAX_EVENT_MESSAGE_CHARS = 512;
export const MAX_RING_BYTES = 64 * 1024;

const FORBIDDEN_KEYS = new Set([
  "prompt",
  "prompts",
  "message",
  "messages",
  "conversation",
  "history",
  "user_input",
  "assistant_reply",
  "system_prompt",
  "hf_token",
  "hftoken",
  "auth_token",
  "api_key",
  "apikey",
  "openai_api_key",
  "mcp_token",
  "mcp_secret",
  "access_token",
  "refresh_token",
  "token",
  "credential",
  "credentials",
  "authorization",
  "cookie",
  "password",
  "secret",
]);

const HF_TOKEN_RE = /\bhf_[A-Za-z0-9]{10,}\b/g;
const API_TOKEN_RE = /\b(?:Bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,})\b/g;
const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const UNIX_PATH_RE = /(?:file:\/\/)?\/(?:Users|home|var\/folders|tmp|mnt|private)\/[^\s"'`,;)]+/g;
const WIN_PATH_RE = /\b[A-Za-z]:\\(?:Users|Documents|Desktop|Downloads)\\[^\s"'`,;)]+/g;
const SENSITIVE_QUERY_RE = /([?&#](?:token|key|secret|prompt|auth|hf_token|hftoken|api_key|apikey|access_token|mcp_token|password)=)[^&#\s]+/gi;
const URL_BASIC_AUTH_RE = /(https?:\/\/)([^/@\s:]+:[^/@\s]+)@/gi;

export function redactSensitiveText(text: string, maxChars: number = MAX_EVENT_MESSAGE_CHARS): string {
  let out = String(text ?? "");
  out = out.replace(HF_TOKEN_RE, "[REDACTED_HF_TOKEN]");
  out = out.replace(API_TOKEN_RE, "[REDACTED_TOKEN]");
  out = out.replace(EMAIL_RE, "[REDACTED_EMAIL]");
  out = out.replace(UNIX_PATH_RE, "[REDACTED_PATH]");
  out = out.replace(WIN_PATH_RE, "[REDACTED_PATH]");
  out = out.replace(SENSITIVE_QUERY_RE, "$1[REDACTED]");
  out = out.replace(URL_BASIC_AUTH_RE, "$1[REDACTED_AUTH]@");
  if (out.length > maxChars) {
    out = `${out.slice(0, maxChars - 3)}...`;
  }
  return out;
}

export function sanitizeObject(value: unknown, depth: number = 0): unknown {
  if (depth > 8) return "[TRUNCATED]";
  if (value === null || value === undefined || typeof value === "boolean" || typeof value === "number") {
    return value;
  }
  if (typeof value === "string") return redactSensitiveText(value);
  if (Array.isArray(value)) {
    return value.slice(0, MAX_RING_EVENTS).map((item) => sanitizeObject(item, depth + 1));
  }
  if (typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      if (FORBIDDEN_KEYS.has(k.toLowerCase())) continue;
      out[k] = sanitizeObject(v, depth + 1);
    }
    return out;
  }
  return redactSensitiveText(String(value));
}

export type RingLevel = "info" | "warn" | "error" | "fatal";

export interface RingEvent {
  ts: string;
  source: string;
  level: RingLevel;
  detail: string;
  code?: string;
}

export class DiagnosticRingBuffer {
  readonly maxEvents: number;
  readonly maxBytes: number;
  private readonly items: Array<{ entry: RingEvent; bytes: number }> = [];
  private bytesUsed = 0;

  constructor(maxEvents: number = MAX_RING_EVENTS, maxBytes: number = MAX_RING_BYTES) {
    this.maxEvents = Math.max(1, maxEvents);
    this.maxBytes = Math.max(256, maxBytes);
  }

  push(source: string, detail: string, level: RingLevel = "error", code?: string, ts?: string): RingEvent {
    const entry: RingEvent = {
      ts: ts ?? new Date().toISOString(),
      source: redactSensitiveText(source, 64),
      level,
      detail: redactSensitiveText(detail),
      ...(code ? { code: redactSensitiveText(code, 64) } : {}),
    };
    const bytes = new TextEncoder().encode(JSON.stringify(entry)).byteLength;
    while (this.items.length > 0 && (this.items.length >= this.maxEvents || this.bytesUsed + bytes > this.maxBytes)) {
      const removed = this.items.shift();
      if (removed) this.bytesUsed -= removed.bytes;
    }
    this.items.push({ entry, bytes });
    this.bytesUsed += bytes;
    return entry;
  }

  entries(): RingEvent[] {
    return this.items.map((item) => ({ ...item.entry }));
  }

  get totalBytes(): number {
    return this.bytesUsed;
  }

  get length(): number {
    return this.items.length;
  }
}

export interface SupportReportInput {
  environment?: Record<string, unknown>;
  wasm?: Record<string, unknown>;
  webgpu?: Record<string, unknown>;
  opfs?: Record<string, unknown>;
  model?: Record<string, unknown>;
  timeline?: RingEvent[];
  recent_errors?: RingEvent[];
  generated_at?: string;
}

export interface SupportReport {
  schema_version: number;
  generated_at: string;
  privacy: {
    conversation_excluded: true;
    tokens_redacted: true;
    paths_redacted: true;
  };
  environment: Record<string, unknown>;
  wasm: Record<string, unknown>;
  webgpu: Record<string, unknown>;
  opfs: Record<string, unknown>;
  model: Record<string, unknown>;
  timeline: unknown;
  recent_errors: unknown;
}

export function buildSupportReport(input: SupportReportInput): SupportReport {
  const safeRecord = (val: Record<string, unknown> | undefined): Record<string, unknown> => {
    const cleaned = sanitizeObject(val ?? {});
    return typeof cleaned === "object" && cleaned !== null && !Array.isArray(cleaned)
      ? { ...cleaned }
      : {};
  };
  return {
    schema_version: SUPPORT_SCHEMA_VERSION,
    generated_at: input.generated_at ?? new Date().toISOString(),
    privacy: {
      conversation_excluded: true,
      tokens_redacted: true,
      paths_redacted: true,
    },
    environment: safeRecord(input.environment),
    wasm: safeRecord(input.wasm),
    webgpu: safeRecord(input.webgpu),
    opfs: safeRecord(input.opfs),
    model: safeRecord(input.model),
    timeline: sanitizeObject((input.timeline ?? []).slice(-MAX_RING_EVENTS)),
    recent_errors: sanitizeObject((input.recent_errors ?? []).slice(-MAX_RING_EVENTS)),
  };
}

export const errorRing = new DiagnosticRingBuffer(MAX_RING_EVENTS, MAX_RING_BYTES);
const SUPPORT_ERROR_RING_READER_KEY = Symbol.for("pyodide-llm.errorRingEntries");
Object.defineProperty(globalThis, SUPPORT_ERROR_RING_READER_KEY, { value: () => errorRing.entries(), configurable: true });
export const timelineRing = new DiagnosticRingBuffer(MAX_RING_EVENTS, MAX_RING_BYTES);

export function recordSupportError(source: string, detail: string, level: RingLevel = "error", code?: string): RingEvent {
  return errorRing.push(source, detail, level, code);
}

export function recordSupportTimeline(stage: string, detail: string): RingEvent {
  return timelineRing.push(stage, detail, "info");
}

async function collectBrowserReport(): Promise<SupportReport> {
  const nav = typeof navigator !== "undefined" ? navigator : undefined;
  const storage = nav?.storage;
  let usageBytes: number | null = null;
  let quotaBytes: number | null = null;
  if (storage && typeof storage.estimate === "function") {
    try {
      const est = await storage.estimate();
      usageBytes = typeof est.usage === "number" ? est.usage : null;
      quotaBytes = typeof est.quota === "number" ? est.quota : null;
    } catch (error) {
      console.warn(`support-report: browser storage estimate unavailable (${String(error)}): omitted from report`);
    }
  }
  const gpuAvailable = typeof nav !== "undefined" && "gpu" in nav;
  const selectEl = typeof document !== "undefined" ? document.getElementById("model") : null;
  const activeModelId = selectEl instanceof HTMLSelectElement ? selectEl.value : "";

  return buildSupportReport({
    environment: {
      user_agent: nav?.userAgent ?? "",
      platform: nav?.platform ?? "",
      cross_origin_isolated: typeof crossOriginIsolated === "boolean" ? crossOriginIsolated : false,
      hardware_concurrency: nav?.hardwareConcurrency ?? null,
    },
    wasm: {
      simd: typeof WebAssembly !== "undefined",
      threads: typeof SharedArrayBuffer !== "undefined",
      memory64: typeof WebAssembly !== "undefined",
    },
    webgpu: {
      available: gpuAvailable,
      adapter_info: {},
      limits: {},
    },
    opfs: {
      supported: Boolean(storage && typeof storage.getDirectory === "function"),
      usage_bytes: usageBytes,
      quota_bytes: quotaBytes,
    },
    model: {
      active_model_id: activeModelId,
      backend: gpuAvailable ? "webgpu-capable" : "wasm",
    },
    timeline: timelineRing.entries(),
    recent_errors: errorRing.entries(),
  });
}

export function mountSupportReportUI(): void {
  if (typeof document === "undefined") return;
  if (document.getElementById("support-report-section")) return;

  window.addEventListener("error", (ev) => {
    recordSupportError("window", ev.message || "Unhandled error", "error");
  });
  attachUnhandledRejectionRecovery();

  const settingsEl = document.getElementById("settings");
  if (!settingsEl) return;

  const section = document.createElement("div");
  section.id = "support-report-section";
  section.className = "support-report-section";

  const title = document.createElement("strong");
  title.textContent = "Diagnostic Report";

  const privacyNote = document.createElement("p");
  privacyNote.id = "support-privacy-note";
  privacyNote.className = "hint";
  privacyNote.textContent = "Privacy: chat messages, prompts, HF tokens, and local file paths are automatically excluded.";

  const actions = document.createElement("div");
  actions.className = "support-report-actions";

  const copyBtn = document.createElement("button");
  copyBtn.id = "support-copy-btn";
  copyBtn.type = "button";
  copyBtn.textContent = "Copy diagnostic report";

  const downloadBtn = document.createElement("button");
  downloadBtn.id = "support-download-btn";
  downloadBtn.type = "button";
  downloadBtn.textContent = "Download JSON";

  const previewBtn = document.createElement("button");
  previewBtn.id = "support-preview-btn";
  previewBtn.type = "button";
  previewBtn.textContent = "Preview";

  const statusEl = document.createElement("span");
  statusEl.id = "support-report-status";
  statusEl.className = "hint";
  statusEl.setAttribute("aria-live", "polite");

  actions.append(copyBtn, downloadBtn, previewBtn);
  section.append(title, privacyNote, actions, statusEl);
  settingsEl.appendChild(section);

  const dialog = document.createElement("dialog");
  dialog.id = "support-report-dialog";
  dialog.className = "support-report-dialog";
  dialog.setAttribute("aria-labelledby", "support-report-dialog-title");

  const dlgTitle = document.createElement("h3");
  dlgTitle.id = "support-report-dialog-title";
  dlgTitle.textContent = "Anonymized Diagnostic Report Preview";

  const dlgNote = document.createElement("p");
  dlgNote.className = "hint";
  dlgNote.textContent = "No chat text, prompts, HF tokens, or local file paths are included.";

  const pre = document.createElement("pre");
  pre.id = "support-report-preview-json";

  const dlgActions = document.createElement("div");
  dlgActions.className = "support-report-actions";
  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.textContent = "Close";
  closeBtn.addEventListener("click", () => dialog.close());
  dlgActions.appendChild(closeBtn);

  dialog.append(dlgTitle, dlgNote, pre, dlgActions);
  document.body.appendChild(dialog);

  copyBtn.addEventListener("click", async () => {
    const json = JSON.stringify(await collectBrowserReport(), null, 2);
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(json);
        statusEl.textContent = "Copied anonymized JSON to clipboard.";
        return;
      } catch (error) {
        console.warn(`support-report: clipboard write failed (${error instanceof Error ? error.message : String(error)})`);
        statusEl.textContent = "Clipboard access denied; use Download JSON instead.";
        return;
      }
    }
    statusEl.textContent = "Clipboard unavailable in this context; use Download JSON.";
  });

  downloadBtn.addEventListener("click", async () => {
    const json = JSON.stringify(await collectBrowserReport(), null, 2);
    const blob = new Blob([json], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pyodide-llm-diagnostics-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    statusEl.textContent = "Downloaded anonymized JSON.";
  });

  previewBtn.addEventListener("click", async () => {
    const json = JSON.stringify(await collectBrowserReport(), null, 2);
    pre.textContent = json;
    if (typeof dialog.showModal === "function") dialog.showModal();
  });

  recordSupportTimeline("ui-boot", "Diagnostic report collector mounted");
}

// T1346: Unhandled promise rejection classification and user-facing recovery guidance toast.
export type RejectionCategory = "memory" | "storage" | "network" | "gpu" | "unknown";

export interface RejectionRecoveryGuidance {
  readonly category: RejectionCategory;
  readonly message: string;
  readonly actionLabel: string;
  readonly reloadSuggested: boolean;
}

export function classifyUnhandledRejection(
  reason: unknown,
  locale: "ja" | "en" = "ja",
): RejectionRecoveryGuidance {
  const text = reason instanceof Error ? `${reason.name}: ${reason.message}` : String(reason ?? "");
  const lower = text.toLowerCase();

  if (lower.includes("quotaexceeded") || lower.includes("storage") || lower.includes("opfs")) {
    return {
      category: "storage",
      message:
        locale === "en"
          ? "Browser storage is full or unavailable. Clear cached models in Storage settings and retry."
          : "ストレージ容量不足またはアクセス制限が発生しました。不要なキャッシュを削除して再試行してください。",
      actionLabel: locale === "en" ? "Reload" : "再読み込み",
      reloadSuggested: false,
    };
  }
  if (lower.includes("out of memory") || lower.includes("oom") || lower.includes("wasm") || lower.includes("memory")) {
    return {
      category: "memory",
      message:
        locale === "en"
          ? "Memory limit reached. Reload the page or switch to a smaller model."
          : "メモリ上限に達しました。ページを再読み込みするか、より小型のモデルに切り替えてください。",
      actionLabel: locale === "en" ? "Reload" : "再読み込み",
      reloadSuggested: true,
    };
  }
  if (lower.includes("failed to fetch") || lower.includes("network") || lower.includes("offline")) {
    return {
      category: "network",
      message:
        locale === "en"
          ? "Network error interrupted a background request. Check your connection and retry."
          : "通信エラーにより処理が中断されました。ネットワーク接続を確認して再試行してください。",
      actionLabel: locale === "en" ? "Dismiss" : "閉じる",
      reloadSuggested: false,
    };
  }
  if (lower.includes("webgpu") || lower.includes("gpudevice") || lower.includes("device lost")) {
    return {
      category: "gpu",
      message:
        locale === "en"
          ? "WebGPU device was lost. Reloading will safely recover or fall back to CPU."
          : "WebGPU デバイスがリセットされました。再読み込みすると安全に復旧（または CPU フォールバック）します。",
      actionLabel: locale === "en" ? "Reload" : "再読み込み",
      reloadSuggested: true,
    };
  }
  return {
    category: "unknown",
    message:
      locale === "en"
        ? "An unexpected background error occurred. Reload if the page stops responding."
        : "予期しない非同期エラーが発生しました。動作が止まった場合は再読み込みしてください。",
    actionLabel: locale === "en" ? "Reload" : "再読み込み",
    reloadSuggested: true,
  };
}

let recoveryToastTimer: ReturnType<typeof setTimeout> | null = null;

export const DEFAULT_GITHUB_REPOSITORY = "takano32/pyodide-llm";
export const MAX_ISSUE_TITLE_CHARS = 120;
export const MAX_ISSUE_URL_CHARS = 3500;
export const MAX_ISSUE_CLIPBOARD_CHARS = 8000;

const REPO_SLUG_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

export interface ErrorIssueContext {
  category?: RejectionCategory | string;
  errorMessage: string;
  source?: string;
  code?: string;
  modelId?: string;
  backend?: string;
  locale?: "ja" | "en";
  report?: SupportReport;
  repository?: string;
}

export interface ErrorIssuePayload {
  title: string;
  markdownBody: string;
  url: string;
  truncated: boolean;
}

function isSupportPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function extractRecentErrors(report?: SupportReport): RingEvent[] {
  const raw = report ? report.recent_errors : errorRing.entries();
  if (!Array.isArray(raw)) return [];
  const out: RingEvent[] = [];
  for (const item of raw.slice(-5)) {
    if (!isSupportPlainRecord(item)) continue;
    const ts = typeof item.ts === "string" ? item.ts : "";
    const source = typeof item.source === "string" ? redactSensitiveText(item.source, 64) : "unknown";
    const levelRaw = item.level;
    const level: RingLevel =
      levelRaw === "info" || levelRaw === "warn" || levelRaw === "error" || levelRaw === "fatal"
        ? levelRaw
        : "error";
    const detail = typeof item.detail === "string" ? redactSensitiveText(item.detail, 240) : "";
    const code = typeof item.code === "string" ? redactSensitiveText(item.code, 64) : undefined;
    out.push({ ts, source, level, detail, ...(code ? { code } : {}) });
  }
  return out;
}

function clampMarkdown(text: string, maxChars: number): { text: string; truncated: boolean } {
  const limit = Math.max(64, Math.floor(maxChars));
  if (text.length <= limit) return { text, truncated: false };
  const suffix = "\n... [truncated]";
  const cut = Math.max(0, limit - suffix.length);
  return { text: `${text.slice(0, cut).trimEnd()}${suffix}`, truncated: true };
}

export function formatDiagnosticMarkdown(
  ctx: ErrorIssueContext,
  maxChars: number = MAX_ISSUE_CLIPBOARD_CHARS,
): string {
  const category = redactSensitiveText(ctx.category ?? "unknown", 32) || "unknown";
  const source = redactSensitiveText(ctx.source ?? "ui", 64) || "ui";
  const code = ctx.code ? redactSensitiveText(ctx.code, 64) : "";
  const message = redactSensitiveText(ctx.errorMessage || "Unknown error", 512);
  const modelId = redactSensitiveText(
    ctx.modelId ??
      (ctx.report && typeof ctx.report.model.active_model_id === "string"
        ? ctx.report.model.active_model_id
        : ""),
    128,
  );
  const backend = redactSensitiveText(
    ctx.backend ??
      (ctx.report && typeof ctx.report.model.backend === "string" ? ctx.report.model.backend : ""),
    64,
  );

  const lines: string[] = [
    "## Error Summary",
    `- Category: ${category}`,
    `- Source: ${source}`,
    ...(code ? [`- Code: ${code}`] : []),
    `- Message: ${message}`,
    "",
    "## Environment",
    `- Model: ${modelId || "(none)"}`,
    `- Backend: ${backend || "(unknown)"}`,
  ];

  if (ctx.report) {
    const envObj = sanitizeObject(ctx.report.environment);
    if (isSupportPlainRecord(envObj)) {
      if (typeof envObj.user_agent === "string" && envObj.user_agent) {
        lines.push(`- User-Agent: ${redactSensitiveText(envObj.user_agent, 160)}`);
      }
      if (typeof envObj.cross_origin_isolated === "boolean") {
        lines.push(`- Cross-Origin Isolated: ${String(envObj.cross_origin_isolated)}`);
      }
    }
  }

  const recent = extractRecentErrors(ctx.report);
  if (recent.length > 0) {
    lines.push("", "## Recent Errors");
    for (const ev of recent) {
      const codeTag = ev.code ? ` (${ev.code})` : "";
      lines.push(`- [${ev.level}] ${ev.source}${codeTag}: ${ev.detail}`);
    }
  }

  if (ctx.report) {
    const sanitizedReport = sanitizeObject(ctx.report);
    const jsonBlock = JSON.stringify(sanitizedReport, null, 2);
    if (jsonBlock) {
      lines.push("", "## Diagnostic JSON", "```json", jsonBlock, "```");
    }
  }

  return clampMarkdown(lines.join("\n"), maxChars).text;
}

export function buildErrorIssuePayload(ctx: ErrorIssueContext): ErrorIssuePayload {
  const rawRepo = (ctx.repository ?? "").trim();
  const repo = REPO_SLUG_RE.test(rawRepo) ? rawRepo : DEFAULT_GITHUB_REPOSITORY;
  const category = redactSensitiveText(ctx.category ?? "unknown", 24) || "unknown";
  const summary = redactSensitiveText(ctx.errorMessage || "Unexpected error", 80)
    .replace(/[\r\n]+/g, " ")
    .trim();
  const rawTitle = `[${category}] ${summary}`;
  const title =
    rawTitle.length > MAX_ISSUE_TITLE_CHARS
      ? `${rawTitle.slice(0, MAX_ISSUE_TITLE_CHARS - 3)}...`
      : rawTitle;

  const fullMarkdown = formatDiagnosticMarkdown(ctx, MAX_ISSUE_CLIPBOARD_CHARS);
  let truncated = fullMarkdown.endsWith("... [truncated]");

  const makeUrl = (bodyText: string): string => {
    const params = new URLSearchParams({
      title,
      body: bodyText,
    });
    return `https://github.com/${repo}/issues/new?${params.toString()}`;
  };

  let urlBody = fullMarkdown;
  let url = makeUrl(urlBody);
  while (url.length > MAX_ISSUE_URL_CHARS && urlBody.length > 120) {
    const nextMax = Math.max(80, Math.floor(urlBody.length * 0.7));
    const clamped = clampMarkdown(fullMarkdown, nextMax);
    urlBody = clamped.text;
    truncated = true;
    url = makeUrl(urlBody);
  }
  if (url.length > MAX_ISSUE_URL_CHARS) {
    const shortBody = clampMarkdown(urlBody, 80).text;
    url = makeUrl(shortBody);
    truncated = true;
  }

  return {
    title,
    markdownBody: fullMarkdown,
    url,
    truncated,
  };
}

export async function copyDiagnosticsAndBuildIssueUrl(
  ctx: ErrorIssueContext,
  writeClipboard?: (text: string) => Promise<void>,
): Promise<ErrorIssuePayload & { copied: boolean }> {
  const payload = buildErrorIssuePayload(ctx);
  let copied = false;
  const writer =
    writeClipboard ??
    (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function"
      ? (text: string) => navigator.clipboard.writeText(text)
      : null);
  if (writer) {
    try {
      await writer(payload.markdownBody);
      copied = true;
    } catch (error) {
      console.warn(
        `support-report: diagnostic clipboard copy failed (${error instanceof Error ? error.message : String(error)})`,
      );
    }
  }
  return { ...payload, copied };
}

export function showRecoveryToast(
  guidance: RejectionRecoveryGuidance,
  options: {
    autoHideMs?: number;
    onReload?: () => void;
    issueContext?: Omit<ErrorIssueContext, "category">;
    onOpenIssue?: (url: string) => void;
  } = {},
): HTMLElement | null {
  if (typeof document === "undefined" || !document.body) return null;
  const existing = document.getElementById("recovery-toast");
  if (existing) existing.remove();

  const toast = document.createElement("div");
  toast.id = "recovery-toast";
  toast.className = "recovery-toast";
  toast.setAttribute("role", "alert");
  toast.setAttribute("aria-live", "assertive");
  toast.dataset.category = guidance.category;

  const textEl = document.createElement("span");
  textEl.className = "recovery-toast-text";
  textEl.textContent = guidance.message;
  toast.append(textEl);

  const actions = document.createElement("div");
  actions.className = "recovery-toast-actions";

  if (guidance.reloadSuggested) {
    const reloadBtn = document.createElement("button");
    reloadBtn.type = "button";
    reloadBtn.className = "recovery-toast-btn";
    reloadBtn.textContent = guidance.actionLabel;
    reloadBtn.addEventListener("click", () => {
      if (options.onReload) options.onReload();
      else if (typeof location !== "undefined") location.reload();
    });
    actions.append(reloadBtn);
  }

  const issueBtn = document.createElement("button");
  issueBtn.type = "button";
  issueBtn.className = "recovery-toast-issue-btn";
  issueBtn.textContent =
    guidance.actionLabel === "Reload" || guidance.actionLabel === "Dismiss"
      ? "Copy & Report Issue"
      : "診断情報をコピーして Issue 作成";
  issueBtn.addEventListener("click", () => {
    const issueCtx: ErrorIssueContext = {
      category: guidance.category,
      errorMessage: options.issueContext?.errorMessage ?? guidance.message,
      source: options.issueContext?.source ?? "recovery-toast",
      code: options.issueContext?.code,
      modelId: options.issueContext?.modelId,
      backend: options.issueContext?.backend,
      report: options.issueContext?.report,
      repository: options.issueContext?.repository,
    };
    void copyDiagnosticsAndBuildIssueUrl(issueCtx).then((res) => {
      if (options.onOpenIssue) {
        options.onOpenIssue(res.url);
      } else if (typeof window !== "undefined" && typeof window.open === "function") {
        window.open(res.url, "_blank", "noopener,noreferrer");
      }
    });
  });
  actions.append(issueBtn);

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "recovery-toast-close";
  closeBtn.textContent = "×";
  closeBtn.setAttribute("aria-label", "閉じる");
  closeBtn.addEventListener("click", () => toast.remove());
  actions.append(closeBtn);

  toast.append(actions);
  document.body.append(toast);

  if (recoveryToastTimer !== null) clearTimeout(recoveryToastTimer);
  const autoHideMs = options.autoHideMs ?? 10_000;
  if (autoHideMs > 0) {
    recoveryToastTimer = setTimeout(() => {
      toast.remove();
      recoveryToastTimer = null;
    }, autoHideMs);
  }
  return toast;
}

export interface RejectionEventTargetLike {
  addEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void;
  removeEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void;
}

export function attachUnhandledRejectionRecovery(
  target?: RejectionEventTargetLike,
  options: {
    locale?: "ja" | "en";
    cooldownMs?: number;
    now?: () => number;
    onToast?: (guidance: RejectionRecoveryGuidance) => void;
  } = {},
): () => void {
  const hasWindow = typeof window !== "undefined";
  if (!target && !hasWindow) return () => {};
  const cooldownMs = Math.max(0, options.cooldownMs ?? 3000);
  const now = options.now ?? (() => Date.now());
  let lastCategory: RejectionCategory | null = null;
  let lastShownAt = 0;

  const handler = (ev: { reason?: unknown }) => {
    const msg = ev.reason instanceof Error ? ev.reason.message : String(ev.reason ?? "Unhandled rejection");
    recordSupportError("promise", msg, "error");
    const locale =
      options.locale ??
      (typeof document !== "undefined" && document.documentElement?.lang?.startsWith("en") ? "en" : "ja");
    const guidance = classifyUnhandledRejection(ev.reason, locale);
    const ts = now();
    if (lastCategory === guidance.category && ts - lastShownAt < cooldownMs) return;
    lastCategory = guidance.category;
    lastShownAt = ts;
    if (options.onToast) options.onToast(guidance);
    else showRecoveryToast(guidance);
  };

  if (target) {
    target.addEventListener("unhandledrejection", handler);
    return () => {
      target.removeEventListener("unhandledrejection", handler);
    };
  }
  const winHandler = (ev: PromiseRejectionEvent) => handler(ev);
  window.addEventListener("unhandledrejection", winHandler);
  return () => {
    window.removeEventListener("unhandledrejection", winHandler);
  };
}
