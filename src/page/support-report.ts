// src/page/support-report.ts (T965.1.3, T965.2, T1346, T2894, T3157.1.1):
// Thin DOM glue & synchronous TS parity wrappers for src/python/ui/support_report.py.
import { getDomElement } from "./dom-registry.ts";

export const SUPPORT_SCHEMA_VERSION = 1;
export const MAX_RING_EVENTS = 50;
export const MAX_EVENT_MESSAGE_CHARS = 512;
export const MAX_RING_BYTES = 64 * 1024;
export const DEFAULT_GITHUB_REPOSITORY = "takano32/pyodide-llm";
export const MAX_ISSUE_TITLE_CHARS = 120;
export const MAX_ISSUE_URL_CHARS = 3500;
export const MAX_ISSUE_CLIPBOARD_CHARS = 8000;

const FORBIDDEN_KEYS = new Set([
  "prompt", "prompts", "message", "messages", "conversation", "history",
  "user_input", "assistant_reply", "system_prompt", "hf_token", "hftoken",
  "auth_token", "api_key", "apikey", "openai_api_key", "mcp_token",
  "mcp_secret", "access_token", "refresh_token", "token", "credential",
  "credentials", "authorization", "cookie", "password", "secret",
]);

const HF_TOKEN_RE = /\bhf_[A-Za-z0-9]{10,}\b/g;
const API_TOKEN_RE = /\b(?:Bearer\s+[A-Za-z0-9._-]{8,}|sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{10,})\b/g;
const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const UNIX_PATH_RE = /(?:file:\/\/)?\/(?:Users|home|var\/folders|tmp|mnt|private)\/[^\s"'`,;)]+/g;
const WIN_PATH_RE = /\b[A-Za-z]:\\(?:Users|Documents|Desktop|Downloads)\\[^\s"'`,;)]+/g;
const SENSITIVE_QUERY_RE = /([?&#](?:token|key|secret|prompt|auth|hf_token|hftoken|api_key|apikey|access_token|mcp_token|password)=)[^&#\s]+/gi;
const URL_BASIC_AUTH_RE = /(https?:\/\/)([^/@\s:]+:[^/@\s]+)@/gi;
const REPO_SLUG_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;

export type RingLevel = "info" | "warn" | "error" | "fatal";
export type RejectionCategory = "memory" | "storage" | "network" | "gpu" | "unknown";

export interface RingEvent {
  ts: string;
  source: string;
  level: RingLevel;
  detail: string;
  code?: string;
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
  privacy: { conversation_excluded: true; tokens_redacted: true; paths_redacted: true };
  environment: Record<string, unknown>;
  wasm: Record<string, unknown>;
  webgpu: Record<string, unknown>;
  opfs: Record<string, unknown>;
  model: Record<string, unknown>;
  timeline: unknown;
  recent_errors: unknown;
}

export interface RejectionRecoveryGuidance {
  readonly category: RejectionCategory;
  readonly message: string;
  readonly actionLabel: string;
  readonly reloadSuggested: boolean;
}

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

export interface RejectionEventTargetLike {
  addEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void;
  removeEventListener(type: string, listener: (ev: { reason?: unknown }) => void): void;
}

export function redactSensitiveText(text: string, maxChars: number = MAX_EVENT_MESSAGE_CHARS): string {
  const out = String(text ?? "")
    .replace(HF_TOKEN_RE, "[REDACTED_HF_TOKEN]")
    .replace(API_TOKEN_RE, "[REDACTED_TOKEN]")
    .replace(EMAIL_RE, "[REDACTED_EMAIL]")
    .replace(UNIX_PATH_RE, "[REDACTED_PATH]")
    .replace(WIN_PATH_RE, "[REDACTED_PATH]")
    .replace(SENSITIVE_QUERY_RE, "$1[REDACTED]")
    .replace(URL_BASIC_AUTH_RE, "$1[REDACTED_AUTH]@");
  return out.length > maxChars ? `${out.slice(0, maxChars - 3)}...` : out;
}

export function sanitizeObject(value: unknown, depth: number = 0): unknown {
  if (depth > 8) return "[TRUNCATED]";
  if (value === null || value === undefined || typeof value === "boolean" || typeof value === "number") return value;
  if (typeof value === "string") return redactSensitiveText(value);
  if (Array.isArray(value)) return value.slice(0, MAX_RING_EVENTS).map((item) => sanitizeObject(item, depth + 1));
  if (typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value)) {
      if (!FORBIDDEN_KEYS.has(k.toLowerCase())) out[k] = sanitizeObject(v, depth + 1);
    }
    return out;
  }
  return redactSensitiveText(String(value));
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

  entries(): RingEvent[] { return this.items.map((item) => ({ ...item.entry })); }
  get totalBytes(): number { return this.bytesUsed; }
  get length(): number { return this.items.length; }
}

const isSupportReportRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const safeRecord = (val: Record<string, unknown> | undefined): Record<string, unknown> => {
  const cleaned = sanitizeObject(val ?? {});
  return isSupportReportRecord(cleaned) ? { ...cleaned } : {};
};

export function buildSupportReport(input: SupportReportInput): SupportReport {
  return {
    schema_version: SUPPORT_SCHEMA_VERSION,
    generated_at: input.generated_at ?? new Date().toISOString(),
    privacy: { conversation_excluded: true, tokens_redacted: true, paths_redacted: true },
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
  const selectEl = getDomElement("model");
  return buildSupportReport({
    environment: {
      user_agent: nav?.userAgent ?? "",
      platform: nav?.platform ?? "",
      cross_origin_isolated: typeof crossOriginIsolated === "boolean" ? crossOriginIsolated : false,
      hardware_concurrency: nav?.hardwareConcurrency ?? null,
    },
    wasm: { simd: typeof WebAssembly !== "undefined", threads: typeof SharedArrayBuffer !== "undefined", memory64: typeof WebAssembly !== "undefined" },
    webgpu: { available: gpuAvailable, adapter_info: {}, limits: {} },
    opfs: { supported: Boolean(storage && typeof storage.getDirectory === "function"), usage_bytes: usageBytes, quota_bytes: quotaBytes },
    model: { active_model_id: selectEl instanceof HTMLSelectElement ? selectEl.value : "", backend: gpuAvailable ? "webgpu-capable" : "wasm" },
    timeline: timelineRing.entries(),
    recent_errors: errorRing.entries(),
  });
}

function makeEl<K extends keyof HTMLElementTagNameMap>(tag: K, opts: { id?: string; cls?: string; text?: string } = {}): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (opts.id) el.id = opts.id;
  if (opts.cls) el.className = opts.cls;
  if (opts.text !== undefined) el.textContent = opts.text;
  return el;
}

export function mountSupportReportUI(): void {
  if (typeof document === "undefined" || getDomElement("support-report-section")) return;
  window.addEventListener("error", (ev) => { recordSupportError("window", ev.message || "Unhandled error", "error"); });
  attachUnhandledRejectionRecovery();
  const settingsEl = getDomElement("settings");
  if (!settingsEl) return;

  const section = makeEl("div", { id: "support-report-section", cls: "support-report-section" });
  const title = makeEl("strong", { text: "Diagnostic Report" });
  const privacyNote = makeEl("p", {
    id: "support-privacy-note",
    cls: "hint",
    text: "Privacy: chat messages, prompts, HF tokens, and local file paths are automatically excluded.",
  });
  const actions = makeEl("div", { cls: "support-report-actions" });
  const copyBtn = makeEl("button", { id: "support-copy-btn", text: "Copy diagnostic report" });
  const downloadBtn = makeEl("button", { id: "support-download-btn", text: "Download JSON" });
  const previewBtn = makeEl("button", { id: "support-preview-btn", text: "Preview" });
  copyBtn.type = downloadBtn.type = previewBtn.type = "button";
  const statusEl = makeEl("span", { id: "support-report-status", cls: "hint" });
  statusEl.setAttribute("aria-live", "polite");
  actions.append(copyBtn, downloadBtn, previewBtn);
  section.append(title, privacyNote, actions, statusEl);
  settingsEl.appendChild(section);

  const dialog = makeEl("dialog", { id: "support-report-dialog", cls: "support-report-dialog" });
  dialog.setAttribute("aria-labelledby", "support-report-dialog-title");
  const dlgTitle = makeEl("h3", { id: "support-report-dialog-title", text: "Anonymized Diagnostic Report Preview" });
  const dlgNote = makeEl("p", { cls: "hint", text: "No chat text, prompts, HF tokens, or local file paths are included." });
  const pre = makeEl("pre", { id: "support-report-preview-json" });
  const dlgActions = makeEl("div", { cls: "support-report-actions" });
  const closeBtn = makeEl("button", { text: "Close" });
  closeBtn.type = "button";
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
    const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    const a = makeEl("a");
    a.href = url;
    a.download = `pyodide-llm-diagnostics-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    statusEl.textContent = "Downloaded anonymized JSON.";
  });
  previewBtn.addEventListener("click", async () => {
    pre.textContent = JSON.stringify(await collectBrowserReport(), null, 2);
    if (typeof dialog.showModal === "function") dialog.showModal();
  });
  recordSupportTimeline("ui-boot", "Diagnostic report collector mounted");
}

const REJECTION_RULES: ReadonlyArray<readonly [readonly string[], RejectionCategory, string, string, string, string, boolean]> = [
  [["quotaexceeded", "storage", "opfs"], "storage", "Browser storage is full or unavailable. Clear cached models in Storage settings and retry.", "ストレージ容量不足またはアクセス制限が発生しました。不要なキャッシュを削除して再試行してください。", "Reload", "再読み込み", false],
  [["out of memory", "oom", "wasm", "memory"], "memory", "Memory limit reached. Reload the page or switch to a smaller model.", "メモリ上限に達しました。ページを再読み込みするか、より小型のモデルに切り替えてください。", "Reload", "再読み込み", true],
  [["failed to fetch", "network", "offline"], "network", "Network error interrupted a background request. Check your connection and retry.", "通信エラーにより処理が中断されました。ネットワーク接続を確認して再試行してください。", "Dismiss", "閉じる", false],
  [["webgpu", "gpudevice", "device lost"], "gpu", "WebGPU device was lost. Reloading will safely recover or fall back to CPU.", "WebGPU デバイスがリセットされました。再読み込みすると安全に復旧（または CPU フォールバック）します。", "Reload", "再読み込み", true],
];

export function classifyUnhandledRejection(reason: unknown, locale: "ja" | "en" = "ja"): RejectionRecoveryGuidance {
  const lower = (reason instanceof Error ? `${reason.name}: ${reason.message}` : String(reason ?? "")).toLowerCase();
  const isEn = locale === "en";
  for (const [keywords, category, enMsg, jaMsg, enLabel, jaLabel, reloadSuggested] of REJECTION_RULES) {
    if (keywords.some((kw) => lower.includes(kw))) {
      return { category, message: isEn ? enMsg : jaMsg, actionLabel: isEn ? enLabel : jaLabel, reloadSuggested };
    }
  }
  return {
    category: "unknown",
    message: isEn
      ? "An unexpected background error occurred. Reload if the page stops responding."
      : "予期しない非同期エラーが発生しました。動作が止まった場合は再読み込みしてください。",
    actionLabel: isEn ? "Reload" : "再読み込み",
    reloadSuggested: true,
  };
}

let recoveryToastTimer: ReturnType<typeof setTimeout> | null = null;

function extractRecentErrors(report?: SupportReport): RingEvent[] {
  const raw = report ? report.recent_errors : errorRing.entries();
  if (!Array.isArray(raw)) return [];
  const out: RingEvent[] = [];
  for (const item of raw.slice(-5)) {
    if (!isSupportReportRecord(item)) continue;
    const lv = item.level;
    const level: RingLevel = lv === "info" || lv === "warn" || lv === "error" || lv === "fatal" ? lv : "error";
    const code = typeof item.code === "string" ? redactSensitiveText(item.code, 64) : undefined;
    out.push({
      ts: typeof item.ts === "string" ? item.ts : "",
      source: typeof item.source === "string" ? redactSensitiveText(item.source, 64) : "unknown",
      level,
      detail: typeof item.detail === "string" ? redactSensitiveText(item.detail, 240) : "",
      ...(code ? { code } : {}),
    });
  }
  return out;
}

function clampMarkdown(text: string, maxChars: number): { text: string; truncated: boolean } {
  const limit = Math.max(64, Math.floor(maxChars));
  if (text.length <= limit) return { text, truncated: false };
  const suffix = "\n... [truncated]";
  return { text: `${text.slice(0, Math.max(0, limit - suffix.length)).trimEnd()}${suffix}`, truncated: true };
}

export function formatDiagnosticMarkdown(ctx: ErrorIssueContext, maxChars: number = MAX_ISSUE_CLIPBOARD_CHARS): string {
  const category = redactSensitiveText(ctx.category ?? "unknown", 32) || "unknown";
  const source = redactSensitiveText(ctx.source ?? "ui", 64) || "ui";
  const code = ctx.code ? redactSensitiveText(ctx.code, 64) : "";
  const message = redactSensitiveText(ctx.errorMessage || "Unknown error", 512);
  const modelId = redactSensitiveText(
    ctx.modelId ?? (ctx.report && typeof ctx.report.model.active_model_id === "string" ? ctx.report.model.active_model_id : ""),
    128,
  );
  const backend = redactSensitiveText(
    ctx.backend ?? (ctx.report && typeof ctx.report.model.backend === "string" ? ctx.report.model.backend : ""),
    64,
  );
  const lines = [
    "## Error Summary", `- Category: ${category}`, `- Source: ${source}`, ...(code ? [`- Code: ${code}`] : []),
    `- Message: ${message}`, "", "## Environment", `- Model: ${modelId || "(none)"}`, `- Backend: ${backend || "(unknown)"}`,
  ];
  if (ctx.report) {
    const envObj = sanitizeObject(ctx.report.environment);
    if (isSupportReportRecord(envObj)) {
      if (typeof envObj.user_agent === "string" && envObj.user_agent) lines.push(`- User-Agent: ${redactSensitiveText(envObj.user_agent, 160)}`);
      if (typeof envObj.cross_origin_isolated === "boolean") lines.push(`- Cross-Origin Isolated: ${String(envObj.cross_origin_isolated)}`);
    }
  }
  const recent = extractRecentErrors(ctx.report);
  if (recent.length > 0) {
    lines.push("", "## Recent Errors", ...recent.map((ev) => `- [${ev.level}] ${ev.source}${ev.code ? ` (${ev.code})` : ""}: ${ev.detail}`));
  }
  if (ctx.report) {
    const jsonBlock = JSON.stringify(sanitizeObject(ctx.report), null, 2);
    if (jsonBlock) lines.push("", "## Diagnostic JSON", "```json", jsonBlock, "```");
  }
  return clampMarkdown(lines.join("\n"), maxChars).text;
}

export function buildErrorIssuePayload(ctx: ErrorIssueContext): ErrorIssuePayload {
  const rawRepo = (ctx.repository ?? "").trim();
  const repo = REPO_SLUG_RE.test(rawRepo) ? rawRepo : DEFAULT_GITHUB_REPOSITORY;
  const category = redactSensitiveText(ctx.category ?? "unknown", 24) || "unknown";
  const summary = redactSensitiveText(ctx.errorMessage || "Unexpected error", 80).replace(/[\r\n]+/g, " ").trim();
  const rawTitle = `[${category}] ${summary}`;
  const title = rawTitle.length > MAX_ISSUE_TITLE_CHARS ? `${rawTitle.slice(0, MAX_ISSUE_TITLE_CHARS - 3)}...` : rawTitle;
  const markdownBody = formatDiagnosticMarkdown(ctx, MAX_ISSUE_CLIPBOARD_CHARS);
  let truncated = markdownBody.endsWith("... [truncated]");
  const makeUrl = (body: string) => `https://github.com/${repo}/issues/new?${new URLSearchParams({ title, body }).toString()}`;
  let urlBody = markdownBody;
  let url = makeUrl(urlBody);
  while (url.length > MAX_ISSUE_URL_CHARS && urlBody.length > 120) {
    urlBody = clampMarkdown(markdownBody, Math.max(80, Math.floor(urlBody.length * 0.7))).text;
    truncated = true;
    url = makeUrl(urlBody);
  }
  if (url.length > MAX_ISSUE_URL_CHARS) {
    url = makeUrl(clampMarkdown(urlBody, 80).text);
    truncated = true;
  }
  return { title, markdownBody, url, truncated };
}

export async function copyDiagnosticsAndBuildIssueUrl(
  ctx: ErrorIssueContext,
  writeClipboard?: (text: string) => Promise<void>,
): Promise<ErrorIssuePayload & { copied: boolean }> {
  const payload = buildErrorIssuePayload(ctx);
  let copied = false;
  const writer = writeClipboard ?? (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function" ? (t: string) => navigator.clipboard.writeText(t) : null);
  if (writer) {
    try {
      await writer(payload.markdownBody);
      copied = true;
    } catch (error) {
      console.warn(`support-report: diagnostic clipboard copy failed (${error instanceof Error ? error.message : String(error)})`);
    }
  }
  return { ...payload, copied };
}

export function showRecoveryToast(
  guidance: RejectionRecoveryGuidance,
  options: { autoHideMs?: number; onReload?: () => void; issueContext?: Omit<ErrorIssueContext, "category">; onOpenIssue?: (url: string) => void } = {},
): HTMLElement | null {
  if (typeof document === "undefined" || !document.body) return null;
  getDomElement("recovery-toast")?.remove();
  const toast = makeEl("div", { id: "recovery-toast", cls: "recovery-toast" });
  toast.setAttribute("role", "alert");
  toast.setAttribute("aria-live", "assertive");
  toast.dataset.category = guidance.category;
  toast.append(makeEl("span", { cls: "recovery-toast-text", text: guidance.message }));
  const actions = makeEl("div", { cls: "recovery-toast-actions" });
  if (guidance.reloadSuggested) {
    const reloadBtn = makeEl("button", { cls: "recovery-toast-btn", text: guidance.actionLabel });
    reloadBtn.type = "button";
    reloadBtn.addEventListener("click", () => {
      if (options.onReload) options.onReload();
      else if (typeof location !== "undefined") location.reload();
    });
    actions.append(reloadBtn);
  }
  const issueBtn = makeEl("button", {
    cls: "recovery-toast-issue-btn",
    text: guidance.actionLabel === "Reload" || guidance.actionLabel === "Dismiss" ? "Copy & Report Issue" : "診断情報をコピーして Issue 作成",
  });
  issueBtn.type = "button";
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
      if (options.onOpenIssue) options.onOpenIssue(res.url);
      else if (typeof window !== "undefined" && typeof window.open === "function") window.open(res.url, "_blank", "noopener,noreferrer");
    });
  });
  const closeBtn = makeEl("button", { cls: "recovery-toast-close", text: "×" });
  closeBtn.type = "button";
  closeBtn.setAttribute("aria-label", "閉じる");
  closeBtn.addEventListener("click", () => toast.remove());
  actions.append(issueBtn, closeBtn);
  toast.append(actions);
  document.body.append(toast);
  if (recoveryToastTimer !== null) clearTimeout(recoveryToastTimer);
  const autoHideMs = options.autoHideMs ?? 10_000;
  if (autoHideMs > 0) {
    recoveryToastTimer = setTimeout(() => { toast.remove(); recoveryToastTimer = null; }, autoHideMs);
  }
  return toast;
}

export function attachUnhandledRejectionRecovery(
  target?: RejectionEventTargetLike,
  options: { locale?: "ja" | "en"; cooldownMs?: number; now?: () => number; onToast?: (guidance: RejectionRecoveryGuidance) => void } = {},
): () => void {
  if (!target && typeof window === "undefined") return () => {};
  const cooldownMs = Math.max(0, options.cooldownMs ?? 3000);
  const now = options.now ?? (() => Date.now());
  let lastCategory: RejectionCategory | null = null;
  let lastShownAt = 0;
  const handler = (ev: { reason?: unknown }) => {
    recordSupportError("promise", ev.reason instanceof Error ? ev.reason.message : String(ev.reason ?? "Unhandled rejection"), "error");
    const locale = options.locale ?? (typeof document !== "undefined" && document.documentElement?.lang?.startsWith("en") ? "en" : "ja");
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
    return () => target.removeEventListener("unhandledrejection", handler);
  }
  const winHandler = (ev: PromiseRejectionEvent) => handler(ev);
  window.addEventListener("unhandledrejection", winHandler);
  return () => window.removeEventListener("unhandledrejection", winHandler);
}
