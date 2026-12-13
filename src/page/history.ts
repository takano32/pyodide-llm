// src/page/history.ts (T915.1, T915.2): Local multi-thread conversation persistence (IndexedDB with
// localStorage fallback), reload restoration, keyword search, and schema-versioned JSON / Markdown
// export-import matching src/python/engine/history.py 1-to-1.
import { signal } from "@preact/signals";
import { told } from "../runtime/failure.ts";

export const HISTORY_SCHEMA_VERSION = 1;
export const HISTORY_DB_NAME = "pyodide-llm-history";
export const HISTORY_DB_VERSION = 1;
export const HISTORY_LS_KEY = "pyodide-llm:history-v1";
const DEFAULT_TITLE = "New chat";
const IDB_STORE = "bundles";
const IDB_KEY = "current";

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

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isValidRole(value: unknown): value is PersistedRole {
  return value === "user" || value === "assistant" || value === "system";
}

function nowIso(): string {
  return new Date().toISOString();
}

function newThreadId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `t-${crypto.randomUUID()}`;
  }
  return `t-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

const MAX_AUTO_TITLE_CHARS = 48;

function truncateAtCleanBoundary(text: string, maxChars: number): string {
  const limit = Math.max(8, Math.floor(maxChars));
  if (text.length <= limit) return text;

  let cut = limit;
  // Avoid splitting a UTF-16 surrogate pair at the truncation boundary.
  const prevCode = text.charCodeAt(cut - 1);
  if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
    cut -= 1;
  }

  const nextChar = text.charAt(cut);
  const lastChar = text.charAt(cut - 1);
  const cutsAsciiWord = /[A-Za-z0-9_]/.test(lastChar) && /[A-Za-z0-9_]/.test(nextChar);
  if (cutsAsciiWord) {
    const lastSpace = text.lastIndexOf(" ", cut);
    if (lastSpace >= Math.floor(limit * 0.4)) {
      cut = lastSpace;
    }
  }

  const trimmed = text.slice(0, cut).replace(/[\s,;:\-]+$/u, "").trim();
  return `${trimmed || text.slice(0, cut).trim()}…`;
}

/** T2888: Lightweight local conversation title summarizer for the first user prompt. */
export function titleFromPrompt(text: string, maxChars = MAX_AUTO_TITLE_CHARS): string {
  if (typeof text !== "string" || !text.trim()) return DEFAULT_TITLE;

  let codeLang = "";
  let hadFencedCode = false;
  const withoutFences = text
    .replace(/```([A-Za-z0-9_+-]*)[\s\S]*?```/g, (_m, lang: string) => {
      hadFencedCode = true;
      if (!codeLang && lang) codeLang = lang.toLowerCase();
      return " ";
    })
    .replace(/~~~([A-Za-z0-9_+-]*)[\s\S]*?~~~/g, (_m, lang: string) => {
      hadFencedCode = true;
      if (!codeLang && lang) codeLang = lang.toLowerCase();
      return " ";
    })
    // Handle unclosed trailing fence if user pasted partial markdown
    .replace(/^(?:```|~~~)([A-Za-z0-9_+-]*)[\s\S]*$/gm, (_m, lang: string) => {
      hadFencedCode = true;
      if (!codeLang && lang) codeLang = lang.toLowerCase();
      return " ";
    });

  const cleaned = withoutFences
    // Keep Markdown link label, drop URL target
    .replace(/\[([^\]]+)\]\((?:https?:\/\/[^)\s]+)\)/gi, "$1")
    // Strip bare http(s) URLs
    .replace(/https?:\/\/[^\s<>()]+/gi, " ")
    // Unwrap inline code backticks
    .replace(/`([^`]+)`/g, "$1")
    // Strip common line-leading Markdown prefixes (headings, blockquotes, list markers)
    .replace(/^\s{0,3}(?:#{1,6}\s+|>+\s*|[-*+]\s+|\d+\.\s+)/gm, "")
    // Strip bold/strikethrough emphasis delimiters
    .replace(/(\*\*|__|~~)/g, "")
    .replace(/\s+/g, " ")
    .trim();

  if (!cleaned) {
    if (hadFencedCode) {
      return codeLang ? `Code (${codeLang})` : "Code snippet";
    }
    return DEFAULT_TITLE;
  }

  return truncateAtCleanBoundary(cleaned, maxChars);
}

const SMALL_KANA_TO_LARGE: Record<string, string> = {
  ぁ: "あ",
  ぃ: "い",
  ぅ: "う",
  ぇ: "え",
  ぉ: "お",
  っ: "つ",
  ゃ: "や",
  ゅ: "ゆ",
  ょ: "よ",
  ゎ: "わ",
  ゕ: "か",
  ゖ: "け",
};

/** T2889: Normalize text for Japanese/ASCII history search (NFKC, case-fold, katakana->hiragana, small-kana fold). */
export function normalizeHistorySearchText(text: string): string {
  if (typeof text !== "string" || !text) return "";
  const folded = text.normalize("NFKC").toLowerCase();
  let out = "";
  for (let i = 0; i < folded.length; i += 1) {
    const code = folded.charCodeAt(i);
    // Katakana U+30A1..U+30F6 -> Hiragana U+3041..U+3096
    const ch =
      code >= 0x30a1 && code <= 0x30f6
        ? String.fromCharCode(code - 0x60)
        : folded.charAt(i);
    out += SMALL_KANA_TO_LARGE[ch] ?? ch;
  }
  return out;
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

function isCombiningOrVariationChar(ch: string): boolean {
  if (!ch) return false;
  const code = ch.charCodeAt(0);
  // Halfwidth dakuten/handakuten (U+FF9E..U+FF9F), combining marks (U+0300..U+036F, U+3099..U+309A), variation selectors
  return (
    code === 0xff9e ||
    code === 0xff9f ||
    code === 0x3099 ||
    code === 0x309a ||
    (code >= 0x0300 && code <= 0x036f) ||
    (code >= 0xfe00 && code <= 0xfe0f)
  );
}

function buildNormalizedIndexMap(text: string): {
  normalized: string;
  origStarts: number[];
  origEnds: number[];
} {
  let normalized = "";
  const origStarts: number[] = [];
  const origEnds: number[] = [];

  let i = 0;
  while (i < text.length) {
    const start = i;
    const cp = text.codePointAt(i);
    i += cp !== undefined && cp > 0xffff ? 2 : 1;
    while (i < text.length && isCombiningOrVariationChar(text.charAt(i))) {
      i += 1;
    }
    const end = i;
    const normChunk = normalizeHistorySearchText(text.slice(start, end));
    for (let j = 0; j < normChunk.length; j += 1) {
      normalized += normChunk.charAt(j);
      origStarts.push(start);
      origEnds.push(end);
    }
  }

  return { normalized, origStarts, origEnds };
}

/** T2889: Return whether `text` matches `query` under NFKC/case/kana normalization. */
export function matchesHistoryQuery(text: string, query: string): boolean {
  const normQuery = normalizeHistorySearchText(query.trim());
  if (!normQuery) return false;
  return normalizeHistorySearchText(text).includes(normQuery);
}

/** T2889: Find original-string `[start, end)` ranges matching `query` under NFKC/case/kana normalization. */
export function findHistoryHighlightRanges(
  text: string,
  query: string,
): readonly HistoryHighlightRange[] {
  if (typeof text !== "string" || !text) return [];
  const normQuery = normalizeHistorySearchText(query.trim());
  if (!normQuery) return [];

  const { normalized, origStarts, origEnds } = buildNormalizedIndexMap(text);
  if (!normalized) return [];

  const rawRanges: HistoryHighlightRange[] = [];
  let searchFrom = 0;
  while (searchFrom <= normalized.length - normQuery.length) {
    const idx = normalized.indexOf(normQuery, searchFrom);
    if (idx < 0) break;
    const matchEnd = idx + normQuery.length;
    const origStart = origStarts[idx];
    const origEnd = origEnds[matchEnd - 1];
    if (origStart !== undefined && origEnd !== undefined && origEnd > origStart) {
      rawRanges.push({ start: origStart, end: origEnd });
    }
    searchFrom = matchEnd;
  }

  if (rawRanges.length <= 1) return rawRanges;

  const merged: HistoryHighlightRange[] = [];
  for (const r of rawRanges) {
    const prev = merged[merged.length - 1];
    if (prev && r.start <= prev.end) {
      merged[merged.length - 1] = {
        start: prev.start,
        end: Math.max(prev.end, r.end),
      };
    } else {
      merged.push(r);
    }
  }
  return merged;
}

/** T2889: Split `text` into safe non-HTML highlight segments `{ text, matched }` for UI rendering. */
export function buildHistoryHighlightSegments(
  text: string,
  query: string,
): readonly HistoryHighlightSegment[] {
  if (typeof text !== "string" || !text) return [];
  const ranges = findHistoryHighlightRanges(text, query);
  if (ranges.length === 0) {
    return [{ text, matched: false }];
  }

  const segments: HistoryHighlightSegment[] = [];
  let cursor = 0;
  for (const range of ranges) {
    if (range.start > cursor) {
      segments.push({ text: text.slice(cursor, range.start), matched: false });
    }
    segments.push({ text: text.slice(range.start, range.end), matched: true });
    cursor = range.end;
  }
  if (cursor < text.length) {
    segments.push({ text: text.slice(cursor), matched: false });
  }
  return segments;
}

/** Serialize threads into the shared v1 JSON schema (identical to src/python/engine/history.py). */
export function serializeHistoryJson(
  threads: readonly PersistedThread[],
  activeThreadId: string | null,
  exportedAt = nowIso(),
): string {
  const payload: PersistedHistoryBundle = {
    schema_version: HISTORY_SCHEMA_VERSION,
    exported_at: exportedAt,
    active_thread_id: activeThreadId,
    threads,
  };
  return JSON.stringify(payload, null, 2);
}

/** Validate, migrate, and parse a schema-versioned conversation history JSON string. */
export function parseHistoryJson(raw: string): PersistedHistoryBundle {
  if (typeof raw !== "string" || !raw.trim()) {
    throw new Error("history JSON must be a non-empty string");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (error) {
    throw new Error(`invalid history JSON: ${told(error)}`);
  }
  if (!isPlainRecord(parsed)) {
    throw new Error("history JSON root must be an object");
  }
  const version = parsed.schema_version;
  if (typeof version !== "number" || !Number.isInteger(version) || version < 1 || version > HISTORY_SCHEMA_VERSION) {
    throw new Error(`unsupported schema_version: ${String(version)}`);
  }
  const exportedAt = parsed.exported_at;
  if (typeof exportedAt !== "string" || !exportedAt.trim()) {
    throw new Error("exported_at must be a non-empty string");
  }
  if (!Array.isArray(parsed.threads)) {
    throw new Error("threads must be an array");
  }

  const seenIds = new Set<string>();
  const threads: PersistedThread[] = [];
  for (let i = 0; i < parsed.threads.length; i++) {
    const item = parsed.threads[i];
    if (!isPlainRecord(item)) throw new Error(`threads[${i}] must be an object`);
    if (typeof item.id !== "string" || !item.id.trim()) throw new Error(`threads[${i}].id must be non-empty`);
    if (seenIds.has(item.id)) throw new Error(`duplicate thread id: ${item.id}`);
    seenIds.add(item.id);
    if (typeof item.title !== "string" || !item.title.trim()) throw new Error(`threads[${i}].title must be non-empty`);
    if (typeof item.created_at !== "string" || !item.created_at.trim()) throw new Error(`threads[${i}].created_at invalid`);
    if (typeof item.updated_at !== "string" || !item.updated_at.trim()) throw new Error(`threads[${i}].updated_at invalid`);
    if (item.model_id !== undefined && item.model_id !== null && typeof item.model_id !== "string") {
      throw new Error(`threads[${i}].model_id must be a string`);
    }
    if (!Array.isArray(item.messages)) throw new Error(`threads[${i}].messages must be an array`);

    const messages: PersistedMessage[] = [];
    for (let j = 0; j < item.messages.length; j++) {
      const m = item.messages[j];
      if (!isPlainRecord(m)) throw new Error(`threads[${i}].messages[${j}] must be an object`);
      if (!isValidRole(m.role)) throw new Error(`threads[${i}].messages[${j}] has invalid role`);
      if (typeof m.content !== "string") throw new Error(`threads[${i}].messages[${j}].content must be a string`);
      if (typeof m.timestamp !== "string" || !m.timestamp.trim()) {
        throw new Error(`threads[${i}].messages[${j}].timestamp must be non-empty`);
      }
      if (m.model_id !== undefined && m.model_id !== null && typeof m.model_id !== "string") {
        throw new Error(`threads[${i}].messages[${j}].model_id must be a string`);
      }
      if (m.meta !== undefined && m.meta !== null && !isPlainRecord(m.meta)) {
        throw new Error(`threads[${i}].messages[${j}].meta must be an object`);
      }
      messages.push({
        role: m.role,
        content: m.content,
        timestamp: m.timestamp,
        ...(typeof m.model_id === "string" ? { model_id: m.model_id } : {}),
        ...(isPlainRecord(m.meta) ? { meta: m.meta } : {}),
      });
    }

    threads.push({
      id: item.id,
      title: item.title,
      created_at: item.created_at,
      updated_at: item.updated_at,
      ...(typeof item.model_id === "string" ? { model_id: item.model_id } : {}),
      messages,
    });
  }

  const rawActive = parsed.active_thread_id;
  let activeThreadId: string | null = null;
  if (rawActive !== undefined && rawActive !== null) {
    if (typeof rawActive !== "string") throw new Error("active_thread_id must be a string or null");
    if (!seenIds.has(rawActive)) throw new Error(`active_thread_id '${rawActive}' not found in threads`);
    activeThreadId = rawActive;
  }

  return {
    schema_version: version,
    exported_at: exportedAt,
    active_thread_id: activeThreadId,
    threads,
  };
}

const ROLE_LABELS: Record<PersistedRole, string> = {
  user: "User",
  assistant: "Assistant",
  system: "System",
};

/** Format a single thread as Markdown (matching src/python/engine/history.py). */
export function formatThreadMarkdown(thread: PersistedThread): string {
  const lines: string[] = [`# ${thread.title}`, ""];
  lines.push(`- Created: \`${thread.created_at}\``);
  lines.push(`- Updated: \`${thread.updated_at}\``);
  if (thread.model_id) lines.push(`- Model: \`${thread.model_id}\``);
  lines.push(`- Messages: ${thread.messages.length}`);
  lines.push("");

  for (const msg of thread.messages) {
    const label = ROLE_LABELS[msg.role];
    const heading = msg.model_id && msg.role === "assistant" ? `## ${label} (${msg.model_id})` : `## ${label}`;
    lines.push(heading);
    lines.push(`*${msg.timestamp}*`);
    lines.push("");
    lines.push(msg.content);
    lines.push("");
  }
  return `${lines.join("\n").trimEnd()}\n`;
}

/** Format multiple threads as Markdown. */
export function formatHistoryMarkdown(threads: readonly PersistedThread[]): string {
  if (threads.length === 0) return "# Conversation History\n\n_No conversations recorded._\n";
  return `${threads.map((t) => formatThreadMarkdown(t).trimEnd()).join("\n\n")}\n`;
}

/** In-memory storage backend for deterministic tests. */
export function createMemoryHistoryBackend(): HistoryStorageBackend {
  let saved: string | null = null;
  return {
    async read() {
      return saved ? parseHistoryJson(saved) : null;
    },
    async write(bundle) {
      saved = serializeHistoryJson(bundle.threads, bundle.active_thread_id, bundle.exported_at);
    },
  };
}

function openHistoryDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(HISTORY_DB_NAME, HISTORY_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
    req.onblocked = () => reject(new Error("IndexedDB upgrade blocked by another tab"));
  });
}

function idbRead(): Promise<string | null> {
  return openHistoryDb().then(
    (db) =>
      new Promise((resolve, reject) => {
        const tx = db.transaction(IDB_STORE, "readonly");
        const req = tx.objectStore(IDB_STORE).get(IDB_KEY);
        req.onsuccess = () => {
          db.close();
          resolve(typeof req.result === "string" ? req.result : null);
        };
        req.onerror = () => {
          db.close();
          reject(req.error ?? new Error("IndexedDB read failed"));
        };
        tx.onabort = () => {
          db.close();
          reject(tx.error ?? new Error("IndexedDB read aborted"));
        };
      }),
  );
}

function idbWrite(raw: string): Promise<void> {
  return openHistoryDb().then(
    (db) =>
      new Promise((resolve, reject) => {
        const tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).put(raw, IDB_KEY);
        tx.oncomplete = () => {
          db.close();
          resolve();
        };
        tx.onerror = () => {
          db.close();
          reject(tx.error ?? new Error("IndexedDB write failed"));
        };
        tx.onabort = () => {
          db.close();
          reject(tx.error ?? new Error("IndexedDB write aborted"));
        };
      }),
  );
}

/** Browser persistence backend: IndexedDB primary with localStorage fallback. */
export function createBrowserHistoryBackend(): HistoryStorageBackend {
  return {
    async read() {
      let raw: string | null = null;
      if (typeof indexedDB !== "undefined") {
        try {
          raw = await idbRead();
        } catch (error) {
          console.warn(`history: IndexedDB read fallback to localStorage (${told(error)})`);
        }
      }
      if (!raw && typeof localStorage !== "undefined") {
        try {
          raw = localStorage.getItem(HISTORY_LS_KEY);
        } catch (error) {
          console.warn(`history: localStorage read failed (${told(error)})`);
        }
      }
      if (!raw) return null;
      try {
        return parseHistoryJson(raw);
      } catch (error) {
        console.warn(`history: stored data ignored (${told(error)})`);
        return null;
      }
    },
    async write(bundle) {
      const raw = serializeHistoryJson(bundle.threads, bundle.active_thread_id, bundle.exported_at);
      if (typeof localStorage !== "undefined") {
        try {
          localStorage.setItem(HISTORY_LS_KEY, raw);
        } catch (error) {
          console.warn(`history: localStorage write failed (${told(error)})`);
        }
      }
      if (typeof indexedDB !== "undefined") {
        try {
          await idbWrite(raw);
        } catch (error) {
          console.warn(`history: IndexedDB write failed (${told(error)})`);
        }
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
    if (!this.initPromise) {
      this.initPromise = this.loadInternal();
    }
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
    return {
      id: newThreadId(),
      title: title.trim() || DEFAULT_TITLE,
      created_at: ts,
      updated_at: ts,
      ...(modelId ? { model_id: modelId } : {}),
      messages: [],
    };
  }

  private async persist(): Promise<void> {
    await this.backend.write({
      schema_version: HISTORY_SCHEMA_VERSION,
      exported_at: nowIso(),
      active_thread_id: this.activeThreadId.value,
      threads: this.threads.value,
    });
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
    this.threads.value = this.threads.value.map((t) => {
      if (t.id !== id) return t;
      updated = { ...t, title: clean, updated_at: nowIso() };
      return updated;
    });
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
      if (this.activeThreadId.value === id) {
        this.activeThreadId.value = remaining[0].id;
      }
    }
    await this.persist();
  }

  async appendMessage(
    role: PersistedRole,
    content: string,
    modelId?: string,
    meta?: Record<string, unknown>,
  ): Promise<PersistedThread> {
    await this.init();
    const current = this.activeThread() ?? (await this.createThread(DEFAULT_TITLE, modelId));
    const ts = nowIso();
    const nextMsg: PersistedMessage = {
      role,
      content,
      timestamp: ts,
      ...(modelId ? { model_id: modelId } : {}),
      ...(meta ? { meta } : {}),
    };
    const nextTitle =
      current.title === DEFAULT_TITLE && role === "user" && current.messages.length === 0
        ? titleFromPrompt(content)
        : current.title;
    const nextThread: PersistedThread = {
      ...current,
      title: nextTitle,
      updated_at: ts,
      ...(modelId ? { model_id: modelId } : {}),
      messages: [...current.messages, nextMsg],
    };
    const others = this.threads.value.filter((t) => t.id !== current.id);
    this.threads.value = [nextThread, ...others];
    this.activeThreadId.value = nextThread.id;
    await this.persist();
    return nextThread;
  }

  search(query: string): readonly PersistedThread[] {
    const q = normalizeHistorySearchText(query.trim());
    if (!q) return this.threads.value;
    return this.threads.value.filter(
      (t) =>
        normalizeHistorySearchText(t.title).includes(q) ||
        t.messages.some((m) => normalizeHistorySearchText(m.content).includes(q)),
    );
  }

  searchWithHighlights(query: string): readonly HistorySearchMatch[] {
    const q = query.trim();
    const threads = this.search(q);
    return threads.map((thread) => ({
      thread,
      titleSegments: buildHistoryHighlightSegments(thread.title, q),
      matchedMessageCount: q
        ? thread.messages.filter((m) => matchesHistoryQuery(m.content, q)).length
        : 0,
    }));
  }

  exportJson(): string {
    return serializeHistoryJson(this.threads.value, this.activeThreadId.value);
  }

  exportMarkdown(threadId?: string): string {
    if (threadId) {
      const found = this.threads.value.find((t) => t.id === threadId);
      if (found) return formatThreadMarkdown(found);
    }
    return formatHistoryMarkdown(this.threads.value);
  }

  async importJson(
    raw: string,
    options: { mode?: "replace" | "merge" } = {},
  ): Promise<PersistedHistoryBundle> {
    await this.init();
    const bundle = parseHistoryJson(raw);
    if (bundle.threads.length === 0) {
      throw new Error("imported history contains no threads");
    }
    if (options.mode === "merge") {
      const merged = mergeHistoryThreads(this.threads.value, bundle.threads);
      this.threads.value = merged.merged;
      this.activeThreadId.value =
        this.activeThreadId.value && merged.merged.some((t) => t.id === this.activeThreadId.value)
          ? this.activeThreadId.value
          : (bundle.active_thread_id ?? merged.merged[0].id);
    } else {
      this.threads.value = bundle.threads;
      this.activeThreadId.value = bundle.active_thread_id ?? bundle.threads[0].id;
    }
    await this.persist();
    return bundle;
  }

  async mergeJson(raw: string): Promise<{
    bundle: PersistedHistoryBundle;
    addedCount: number;
    updatedCount: number;
    skippedCount: number;
  }> {
    await this.init();
    const bundle = parseHistoryJson(raw);
    if (bundle.threads.length === 0) {
      throw new Error("imported history contains no threads");
    }
    const result = mergeHistoryThreads(this.threads.value, bundle.threads);
    this.threads.value = result.merged;
    if (!this.activeThreadId.value || !result.merged.some((t) => t.id === this.activeThreadId.value)) {
      this.activeThreadId.value = bundle.active_thread_id ?? result.merged[0].id;
    }
    await this.persist();
    return {
      bundle,
      addedCount: result.addedCount,
      updatedCount: result.updatedCount,
      skippedCount: result.skippedCount,
    };
  }
}

export interface HistoryMergeResult {
  merged: PersistedThread[];
  addedCount: number;
  updatedCount: number;
  skippedCount: number;
}

function messageSignature(msg: PersistedMessage): string {
  return `${msg.role} ${msg.timestamp} ${msg.content}`;
}

/**
 * Deduplicate and merge incoming threads into existing history (T1317).
 * - New thread IDs are added.
 * - Duplicate thread IDs merge unique messages by (role, timestamp, content)
 *   and keep the newer title/updated_at without duplicating identical entries.
 */
export function mergeHistoryThreads(
  existing: readonly PersistedThread[],
  incoming: readonly PersistedThread[],
): HistoryMergeResult {
  const byId = new Map<string, PersistedThread>();
  for (const thread of existing) {
    byId.set(thread.id, { ...thread, messages: [...thread.messages] });
  }

  let addedCount = 0;
  let updatedCount = 0;
  let skippedCount = 0;

  for (const inc of incoming) {
    const prev = byId.get(inc.id);
    if (!prev) {
      byId.set(inc.id, { ...inc, messages: [...inc.messages] });
      addedCount += 1;
      continue;
    }

    const seen = new Set(prev.messages.map(messageSignature));
    const newMsgs: PersistedMessage[] = [];
    for (const msg of inc.messages) {
      const sig = messageSignature(msg);
      if (!seen.has(sig)) {
        seen.add(sig);
        newMsgs.push(msg);
      }
    }

    const incomingIsNewer = inc.updated_at > prev.updated_at;
    if (newMsgs.length === 0 && !incomingIsNewer) {
      skippedCount += 1;
      continue;
    }

    const combinedMessages = [...prev.messages, ...newMsgs].sort((a, b) =>
      a.timestamp.localeCompare(b.timestamp),
    );
    byId.set(inc.id, {
      id: prev.id,
      title: incomingIsNewer ? inc.title : prev.title,
      created_at: prev.created_at <= inc.created_at ? prev.created_at : inc.created_at,
      updated_at: incomingIsNewer ? inc.updated_at : prev.updated_at,
      ...(incomingIsNewer
        ? (inc.model_id ?? prev.model_id)
          ? { model_id: inc.model_id ?? prev.model_id }
          : {}
        : (prev.model_id ?? inc.model_id)
          ? { model_id: prev.model_id ?? inc.model_id }
          : {}),
      messages: combinedMessages,
    });
    updatedCount += 1;
  }

  const merged = Array.from(byId.values()).sort((a, b) =>
    b.updated_at.localeCompare(a.updated_at),
  );
  return { merged, addedCount, updatedCount, skippedCount };
}

export const historyStore = new ThreadStore();
