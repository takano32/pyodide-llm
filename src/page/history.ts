// src/page/history.ts (T915.1, T915.2, T3157.1.2): thin IndexedDB/localStorage store and
// synchronous browser glue matching Python SSOT src/python/ui/history_export.py & engine/history.py.
import { signal } from "@preact/signals";
import { told } from "../runtime/failure.ts";

export const HISTORY_SCHEMA_VERSION = 1;
export const HISTORY_DB_NAME = "pyodide-llm-history";
export const HISTORY_DB_VERSION = 1;
export const HISTORY_LS_KEY = "pyodide-llm:history-v1";
const DEFAULT_TITLE = "New chat";
const IDB_STORE = "bundles";
const IDB_KEY = "current";
const MAX_AUTO_TITLE_CHARS = 48;

export type PersistedRole = "user" | "assistant" | "system";

export interface PersistedMessage {
  readonly role: PersistedRole;
  readonly content: string;
  readonly timestamp: string;
  readonly model_id?: string;
  readonly meta?: Record<string, unknown>;
}

export interface PersistedThread {
  readonly id: string;
  readonly title: string;
  readonly created_at: string;
  readonly updated_at: string;
  readonly model_id?: string;
  readonly messages: readonly PersistedMessage[];
}

export interface PersistedHistoryBundle {
  readonly schema_version: number;
  readonly exported_at: string;
  readonly active_thread_id: string | null;
  readonly threads: readonly PersistedThread[];
}

export interface HistoryStorageBackend {
  read(): Promise<PersistedHistoryBundle | null>;
  write(bundle: PersistedHistoryBundle): Promise<void>;
}

export interface HistoryHighlightRange {
  readonly start: number;
  readonly end: number;
}

export interface HistoryHighlightSegment {
  readonly text: string;
  readonly matched: boolean;
}

export interface HistorySearchMatch {
  readonly thread: PersistedThread;
  readonly titleSegments: readonly HistoryHighlightSegment[];
  readonly matchedMessageCount: number;
}

export interface HistoryMergeResult {
  merged: PersistedThread[];
  addedCount: number;
  updatedCount: number;
  skippedCount: number;
}

const isPlainRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isValidRole = (v: unknown): v is PersistedRole => v === "user" || v === "assistant" || v === "system";
const nowIso = (): string => new Date().toISOString();
const newThreadId = (): string =>
  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? `t-${crypto.randomUUID()}`
    : `t-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;

function truncateAtCleanBoundary(text: string, maxChars: number): string {
  const limit = Math.max(8, Math.floor(maxChars));
  if (text.length <= limit) return text;
  let cut = limit;
  const prevCode = text.charCodeAt(cut - 1);
  if (prevCode >= 0xd800 && prevCode <= 0xdbff) cut -= 1;
  if (/[A-Za-z0-9_]/.test(text.charAt(cut - 1)) && /[A-Za-z0-9_]/.test(text.charAt(cut))) {
    const lastSpace = text.lastIndexOf(" ", cut);
    if (lastSpace >= Math.floor(limit * 0.4)) cut = lastSpace;
  }
  const trimmed = text.slice(0, cut).replace(/[\s,;:\-]+$/u, "").trim();
  return `${trimmed || text.slice(0, cut).trim()}…`;
}

/** T2888: Lightweight local conversation title summarizer for the first user prompt. */
export function titleFromPrompt(text: string, maxChars = MAX_AUTO_TITLE_CHARS): string {
  if (typeof text !== "string" || !text.trim()) return DEFAULT_TITLE;
  let codeLang = "";
  let hadFencedCode = false;
  const stripFence = (_m: string, lang: string): string => {
    hadFencedCode = true;
    if (!codeLang && lang) codeLang = lang.toLowerCase();
    return " ";
  };
  const cleaned = text
    .replace(/```([A-Za-z0-9_+-]*)[\s\S]*?```/g, stripFence)
    .replace(/~~~([A-Za-z0-9_+-]*)[\s\S]*?~~~/g, stripFence)
    .replace(/^(?:```|~~~)([A-Za-z0-9_+-]*)[\s\S]*$/gm, stripFence)
    .replace(/\[([^\]]+)\]\((?:https?:\/\/[^)\s]+)\)/gi, "$1")
    .replace(/https?:\/\/[^\s<>()]+/gi, " ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^\s{0,3}(?:#{1,6}\s+|>+\s*|[-*+]\s+|\d+\.\s+)/gm, "")
    .replace(/(\*\*|__|~~)/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return hadFencedCode ? (codeLang ? `Code (${codeLang})` : "Code snippet") : DEFAULT_TITLE;
  return truncateAtCleanBoundary(cleaned, maxChars);
}

const SMALL_KANA: Record<string, string> = {
  ぁ: "あ", ぃ: "い", ぅ: "う", ぇ: "え", ぉ: "お", っ: "つ", ゃ: "や", ゅ: "ゆ", ょ: "よ", ゎ: "わ", ゕ: "か", ゖ: "け",
};

/** T2889: Normalize text for Japanese/ASCII history search (NFKC, case-fold, kana fold). */
export function normalizeHistorySearchText(text: string): string {
  if (typeof text !== "string" || !text) return "";
  const folded = text.normalize("NFKC").toLowerCase();
  let out = "";
  for (let i = 0; i < folded.length; i += 1) {
    const code = folded.charCodeAt(i);
    const ch = code >= 0x30a1 && code <= 0x30f6 ? String.fromCharCode(code - 0x60) : folded.charAt(i);
    out += SMALL_KANA[ch] ?? ch;
  }
  return out;
}

function isCombining(ch: string): boolean {
  const c = ch.charCodeAt(0);
  return c === 0xff9e || c === 0xff9f || c === 0x3099 || c === 0x309a || (c >= 0x0300 && c <= 0x036f) || (c >= 0xfe00 && c <= 0xfe0f);
}

export function matchesHistoryQuery(text: string, query: string): boolean {
  const normQuery = normalizeHistorySearchText(query.trim());
  return Boolean(normQuery && normalizeHistorySearchText(text).includes(normQuery));
}

export function findHistoryHighlightRanges(text: string, query: string): readonly HistoryHighlightRange[] {
  if (typeof text !== "string" || !text) return [];
  const normQuery = normalizeHistorySearchText(query.trim());
  if (!normQuery) return [];
  let normalized = "";
  const origStarts: number[] = [];
  const origEnds: number[] = [];
  for (let i = 0; i < text.length; ) {
    const start = i;
    const cp = text.codePointAt(i);
    i += cp !== undefined && cp > 0xffff ? 2 : 1;
    while (i < text.length && isCombining(text.charAt(i))) i += 1;
    const chunk = normalizeHistorySearchText(text.slice(start, i));
    for (let j = 0; j < chunk.length; j += 1) {
      normalized += chunk.charAt(j);
      origStarts.push(start);
      origEnds.push(i);
    }
  }
  const raw: HistoryHighlightRange[] = [];
  for (let from = 0; from <= normalized.length - normQuery.length; ) {
    const idx = normalized.indexOf(normQuery, from);
    if (idx < 0) break;
    const endIdx = idx + normQuery.length;
    const origStart = origStarts[idx];
    const origEnd = origEnds[endIdx - 1];
    if (origStart !== undefined && origEnd !== undefined && origEnd > origStart) raw.push({ start: origStart, end: origEnd });
    from = endIdx;
  }
  const merged: HistoryHighlightRange[] = [];
  for (const r of raw) {
    const prev = merged[merged.length - 1];
    if (prev && r.start <= prev.end) merged[merged.length - 1] = { start: prev.start, end: Math.max(prev.end, r.end) };
    else merged.push(r);
  }
  return merged;
}

export function buildHistoryHighlightSegments(text: string, query: string): readonly HistoryHighlightSegment[] {
  if (typeof text !== "string" || !text) return [];
  const ranges = findHistoryHighlightRanges(text, query);
  if (ranges.length === 0) return [{ text, matched: false }];
  const out: HistoryHighlightSegment[] = [];
  let cursor = 0;
  for (const r of ranges) {
    if (r.start > cursor) out.push({ text: text.slice(cursor, r.start), matched: false });
    out.push({ text: text.slice(r.start, r.end), matched: true });
    cursor = r.end;
  }
  if (cursor < text.length) out.push({ text: text.slice(cursor), matched: false });
  return out;
}

export function serializeHistoryJson(threads: readonly PersistedThread[], activeThreadId: string | null, exportedAt = nowIso()): string {
  return JSON.stringify({ schema_version: HISTORY_SCHEMA_VERSION, exported_at: exportedAt, active_thread_id: activeThreadId, threads }, null, 2);
}

function reqNonEmpty(value: unknown, label: string): string {
  if (typeof value !== "string" || !value.trim()) throw new Error(`${label} must be non-empty`);
  return value;
}

export function parseHistoryJson(raw: string): PersistedHistoryBundle {
  if (typeof raw !== "string" || !raw.trim()) throw new Error("history JSON must be a non-empty string");
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    throw new Error(`invalid history JSON: ${told(error)}`);
  }
  if (!isPlainRecord(parsed)) throw new Error("history JSON root must be an object");
  const version = parsed.schema_version;
  if (typeof version !== "number" || !Number.isInteger(version) || version < 1 || version > HISTORY_SCHEMA_VERSION) {
    throw new Error(`unsupported schema_version: ${String(version)}`);
  }
  const exportedAt = reqNonEmpty(parsed.exported_at, "exported_at");
  if (!Array.isArray(parsed.threads)) throw new Error("threads must be an array");

  const seenIds = new Set<string>();
  const threads: PersistedThread[] = parsed.threads.map((item, i) => {
    if (!isPlainRecord(item)) throw new Error(`threads[${i}] must be an object`);
    const id = reqNonEmpty(item.id, `threads[${i}].id`);
    if (seenIds.has(id)) throw new Error(`duplicate thread id: ${id}`);
    seenIds.add(id);
    const title = reqNonEmpty(item.title, `threads[${i}].title`);
    const created_at = reqNonEmpty(item.created_at, `threads[${i}].created_at`);
    const updated_at = reqNonEmpty(item.updated_at, `threads[${i}].updated_at`);
    if (item.model_id !== undefined && item.model_id !== null && typeof item.model_id !== "string") throw new Error(`threads[${i}].model_id must be a string`);
    if (!Array.isArray(item.messages)) throw new Error(`threads[${i}].messages must be an array`);
    const messages: PersistedMessage[] = item.messages.map((m, j) => {
      if (!isPlainRecord(m)) throw new Error(`threads[${i}].messages[${j}] must be an object`);
      if (!isValidRole(m.role)) throw new Error(`threads[${i}].messages[${j}] has invalid role`);
      if (typeof m.content !== "string") throw new Error(`threads[${i}].messages[${j}].content must be a string`);
      const timestamp = reqNonEmpty(m.timestamp, `threads[${i}].messages[${j}].timestamp`);
      if (m.model_id !== undefined && m.model_id !== null && typeof m.model_id !== "string") throw new Error(`threads[${i}].messages[${j}].model_id must be a string`);
      if (m.meta !== undefined && m.meta !== null && !isPlainRecord(m.meta)) throw new Error(`threads[${i}].messages[${j}].meta must be an object`);
      return {
        role: m.role,
        content: m.content,
        timestamp,
        ...(typeof m.model_id === "string" ? { model_id: m.model_id } : {}),
        ...(isPlainRecord(m.meta) ? { meta: m.meta } : {}),
      };
    });
    return { id, title, created_at, updated_at, ...(typeof item.model_id === "string" ? { model_id: item.model_id } : {}), messages };
  });

  const rawActive = parsed.active_thread_id;
  let activeThreadId: string | null = null;
  if (rawActive !== undefined && rawActive !== null) {
    if (typeof rawActive !== "string") throw new Error("active_thread_id must be a string or null");
    if (!seenIds.has(rawActive)) throw new Error(`active_thread_id '${rawActive}' not found in threads`);
    activeThreadId = rawActive;
  }
  return { schema_version: version, exported_at: exportedAt, active_thread_id: activeThreadId, threads };
}

const ROLE_LABELS: Record<PersistedRole, string> = { user: "User", assistant: "Assistant", system: "System" };

export function formatThreadMarkdown(thread: PersistedThread): string {
  const lines = [`# ${thread.title}`, "", `- Created: \`${thread.created_at}\``, `- Updated: \`${thread.updated_at}\``];
  if (thread.model_id) lines.push(`- Model: \`${thread.model_id}\``);
  lines.push(`- Messages: ${thread.messages.length}`, "");
  for (const msg of thread.messages) {
    const label = ROLE_LABELS[msg.role];
    lines.push(msg.model_id && msg.role === "assistant" ? `## ${label} (${msg.model_id})` : `## ${label}`, `*${msg.timestamp}*`, "", msg.content, "");
  }
  return `${lines.join("\n").trimEnd()}\n`;
}

export const formatHistoryMarkdown = (threads: readonly PersistedThread[]): string =>
  threads.length === 0 ? "# Conversation History\n\n_No conversations recorded._\n" : `${threads.map((t) => formatThreadMarkdown(t).trimEnd()).join("\n\n")}\n`;

export function createMemoryHistoryBackend(): HistoryStorageBackend {
  let saved: string | null = null;
  return {
    async read() { return saved ? parseHistoryJson(saved) : null; },
    async write(bundle) { saved = serializeHistoryJson(bundle.threads, bundle.active_thread_id, bundle.exported_at); },
  };
}

function openHistoryDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(HISTORY_DB_NAME, HISTORY_DB_VERSION);
    req.onupgradeneeded = () => {
      if (!req.result.objectStoreNames.contains(IDB_STORE)) req.result.createObjectStore(IDB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
    req.onblocked = () => reject(new Error("IndexedDB upgrade blocked by another tab"));
  });
}

function idbRead(): Promise<string | null> {
  return openHistoryDb().then(
    (db) => new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
      req.onsuccess = () => { db.close(); resolve(typeof req.result === "string" ? req.result : null); };
      req.onerror = () => { db.close(); reject(req.error ?? new Error("IndexedDB read failed")); };
      tx.onabort = () => { db.close(); reject(tx.error ?? new Error("IndexedDB read aborted")); };
    }),
  );
}

function idbWrite(raw: string): Promise<void> {
  return openHistoryDb().then(
    (db) => new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      tx.objectStore(IDB_STORE).put(raw, IDB_KEY);
      tx.oncomplete = () => { db.close(); resolve(); };
      tx.onerror = () => { db.close(); reject(tx.error ?? new Error("IndexedDB write failed")); };
      tx.onabort = () => { db.close(); reject(tx.error ?? new Error("IndexedDB write aborted")); };
    }),
  );
}

export function createBrowserHistoryBackend(): HistoryStorageBackend {
  return {
    async read() {
      let raw: string | null = null;
      if (typeof indexedDB !== "undefined") {
        try { raw = await idbRead(); } catch (error) { console.warn(`history: IndexedDB read fallback to localStorage (${told(error)})`); }
      }
      if (!raw && typeof localStorage !== "undefined") {
        try { raw = localStorage.getItem(HISTORY_LS_KEY); } catch (error) { console.warn(`history: localStorage read failed (${told(error)})`); }
      }
      if (!raw) return null;
      try { return parseHistoryJson(raw); } catch (error) { console.warn(`history: stored data ignored (${told(error)})`); return null; }
    },
    async write(bundle) {
      const raw = serializeHistoryJson(bundle.threads, bundle.active_thread_id, bundle.exported_at);
      if (typeof localStorage !== "undefined") {
        try { localStorage.setItem(HISTORY_LS_KEY, raw); } catch (error) { console.warn(`history: localStorage write failed (${told(error)})`); }
      }
      if (typeof indexedDB !== "undefined") {
        try { await idbWrite(raw); } catch (error) { console.warn(`history: IndexedDB write failed (${told(error)})`); }
      }
    },
  };
}

export class ThreadStore {
  readonly threads = signal<readonly PersistedThread[]>([]);
  readonly activeThreadId = signal<string | null>(null);
  readonly loaded = signal<boolean>(false);
  private readonly backend: HistoryStorageBackend;
  private initPromise: Promise<void> | null = null;

  constructor(backend: HistoryStorageBackend = createBrowserHistoryBackend()) {
    this.backend = backend;
  }

  init(): Promise<void> {
    if (!this.initPromise) this.initPromise = this.loadInternal();
    return this.initPromise;
  }

  private async loadInternal(): Promise<void> {
    const bundle = await this.backend.read();
    if (bundle && bundle.threads.length > 0) {
      this.threads.value = bundle.threads;
      this.activeThreadId.value = bundle.active_thread_id ?? bundle.threads[0].id;
    } else {
      const fresh = this.makeThread(DEFAULT_TITLE);
      this.threads.value = [fresh];
      this.activeThreadId.value = fresh.id;
    }
    this.loaded.value = true;
  }

  private makeThread(title: string, modelId?: string): PersistedThread {
    const ts = nowIso();
    return { id: newThreadId(), title: title.trim() || DEFAULT_TITLE, created_at: ts, updated_at: ts, ...(modelId ? { model_id: modelId } : {}), messages: [] };
  }

  private async persist(): Promise<void> {
    await this.backend.write({ schema_version: HISTORY_SCHEMA_VERSION, exported_at: nowIso(), active_thread_id: this.activeThreadId.value, threads: this.threads.value });
  }

  activeThread(): PersistedThread | undefined {
    const id = this.activeThreadId.value;
    return this.threads.value.find((t) => t.id === id) ?? this.threads.value[0];
  }

  async createThread(title = DEFAULT_TITLE, modelId?: string): Promise<PersistedThread> {
    await this.init();
    const fresh = this.makeThread(title, modelId);
    this.threads.value = [fresh, ...this.threads.value];
    this.activeThreadId.value = fresh.id;
    await this.persist();
    return fresh;
  }

  async selectThread(id: string): Promise<PersistedThread | undefined> {
    await this.init();
    const found = this.threads.value.find((t) => t.id === id);
    if (!found) return undefined;
    this.activeThreadId.value = found.id;
    await this.persist();
    return found;
  }

  async renameThread(id: string, title: string): Promise<PersistedThread | undefined> {
    await this.init();
    const clean = title.trim();
    if (!clean) return undefined;
    let updated: PersistedThread | undefined;
    this.threads.value = this.threads.value.map((t) => (t.id !== id ? t : (updated = { ...t, title: clean, updated_at: nowIso() })));
    if (updated) await this.persist();
    return updated;
  }

  async deleteThread(id: string): Promise<void> {
    await this.init();
    const remaining = this.threads.value.filter((t) => t.id !== id);
    if (remaining.length === 0) {
      const fresh = this.makeThread(DEFAULT_TITLE);
      this.threads.value = [fresh];
      this.activeThreadId.value = fresh.id;
    } else {
      this.threads.value = remaining;
      if (this.activeThreadId.value === id) this.activeThreadId.value = remaining[0].id;
    }
    await this.persist();
  }

  async appendMessage(role: PersistedRole, content: string, modelId?: string, meta?: Record<string, unknown>): Promise<PersistedThread> {
    await this.init();
    const current = this.activeThread() ?? (await this.createThread(DEFAULT_TITLE, modelId));
    const ts = nowIso();
    const nextMsg: PersistedMessage = { role, content, timestamp: ts, ...(modelId ? { model_id: modelId } : {}), ...(meta ? { meta } : {}) };
    const nextTitle = current.title === DEFAULT_TITLE && role === "user" && current.messages.length === 0 ? titleFromPrompt(content) : current.title;
    const nextThread: PersistedThread = { ...current, title: nextTitle, updated_at: ts, ...(modelId ? { model_id: modelId } : {}), messages: [...current.messages, nextMsg] };
    this.threads.value = [nextThread, ...this.threads.value.filter((t) => t.id !== current.id)];
    this.activeThreadId.value = nextThread.id;
    await this.persist();
    return nextThread;
  }

  search(query: string): readonly PersistedThread[] {
    const q = normalizeHistorySearchText(query.trim());
    if (!q) return this.threads.value;
    return this.threads.value.filter((t) => normalizeHistorySearchText(t.title).includes(q) || t.messages.some((m) => normalizeHistorySearchText(m.content).includes(q)));
  }

  searchWithHighlights(query: string): readonly HistorySearchMatch[] {
    const q = query.trim();
    return this.search(q).map((thread) => ({
      thread,
      titleSegments: buildHistoryHighlightSegments(thread.title, q),
      matchedMessageCount: q ? thread.messages.filter((m) => matchesHistoryQuery(m.content, q)).length : 0,
    }));
  }

  exportJson(): string {
    return serializeHistoryJson(this.threads.value, this.activeThreadId.value);
  }

  exportMarkdown(threadId?: string): string {
    const found = threadId ? this.threads.value.find((t) => t.id === threadId) : undefined;
    return found ? formatThreadMarkdown(found) : formatHistoryMarkdown(this.threads.value);
  }

  async importJson(raw: string, options: { mode?: "replace" | "merge" } = {}): Promise<PersistedHistoryBundle> {
    await this.init();
    const bundle = parseHistoryJson(raw);
    if (bundle.threads.length === 0) throw new Error("imported history contains no threads");
    if (options.mode === "merge") {
      const merged = mergeHistoryThreads(this.threads.value, bundle.threads).merged;
      this.threads.value = merged;
      this.activeThreadId.value = this.activeThreadId.value && merged.some((t) => t.id === this.activeThreadId.value) ? this.activeThreadId.value : (bundle.active_thread_id ?? merged[0].id);
    } else {
      this.threads.value = bundle.threads;
      this.activeThreadId.value = bundle.active_thread_id ?? bundle.threads[0].id;
    }
    await this.persist();
    return bundle;
  }

  async mergeJson(raw: string): Promise<{ bundle: PersistedHistoryBundle; addedCount: number; updatedCount: number; skippedCount: number }> {
    await this.init();
    const bundle = parseHistoryJson(raw);
    if (bundle.threads.length === 0) throw new Error("imported history contains no threads");
    const result = mergeHistoryThreads(this.threads.value, bundle.threads);
    this.threads.value = result.merged;
    if (!this.activeThreadId.value || !result.merged.some((t) => t.id === this.activeThreadId.value)) {
      this.activeThreadId.value = bundle.active_thread_id ?? result.merged[0].id;
    }
    await this.persist();
    return { bundle, addedCount: result.addedCount, updatedCount: result.updatedCount, skippedCount: result.skippedCount };
  }
}

const msgSig = (m: PersistedMessage): string => `${m.role}\u0000${m.timestamp}\u0000${m.content}`;

/** Deduplicate and merge incoming threads into existing history (T1317). */
export function mergeHistoryThreads(existing: readonly PersistedThread[], incoming: readonly PersistedThread[]): HistoryMergeResult {
  const byId = new Map<string, PersistedThread>(existing.map((t) => [t.id, { ...t, messages: [...t.messages] }]));
  let addedCount = 0, updatedCount = 0, skippedCount = 0;
  for (const inc of incoming) {
    const prev = byId.get(inc.id);
    if (!prev) { byId.set(inc.id, { ...inc, messages: [...inc.messages] }); addedCount += 1; continue; }
    const seen = new Set(prev.messages.map(msgSig));
    const newMsgs = inc.messages.filter((m) => { const s = msgSig(m); if (seen.has(s)) return false; seen.add(s); return true; });
    const incomingIsNewer = inc.updated_at > prev.updated_at;
    if (newMsgs.length === 0 && !incomingIsNewer) { skippedCount += 1; continue; }
    const model_id = incomingIsNewer ? (inc.model_id ?? prev.model_id) : (prev.model_id ?? inc.model_id);
    byId.set(inc.id, {
      id: prev.id,
      title: incomingIsNewer ? inc.title : prev.title,
      created_at: prev.created_at <= inc.created_at ? prev.created_at : inc.created_at,
      updated_at: incomingIsNewer ? inc.updated_at : prev.updated_at,
      ...(model_id ? { model_id } : {}),
      messages: [...prev.messages, ...newMsgs].sort((a, b) => a.timestamp.localeCompare(b.timestamp)),
    });
    updatedCount += 1;
  }
  return { merged: Array.from(byId.values()).sort((a, b) => b.updated_at.localeCompare(a.updated_at)), addedCount, updatedCount, skippedCount };
}

export const historyStore = new ThreadStore();
