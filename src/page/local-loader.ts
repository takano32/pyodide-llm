import { onLocaleChange, t } from "./i18n.ts";

// src/page/local-loader.ts (T948.1.1, T948.1.3):
// Local .gguf / HF model folder direct browser loading via File System Access API
// (showDirectoryPicker) with <input webkitdirectory> & drag-and-drop fallback,
// streaming directly into OPFS with progress reporting.

export interface LocalFileEntry {
  name: string;
  size: number;
  readChunk?: (offset: number, length: number) => Promise<Uint8Array> | Uint8Array;
}

export interface LocalSelectionPlan {
  mode: "gguf" | "hf_safetensors";
  modelName: string;
  primaryFiles: LocalFileEntry[];
  configFile: LocalFileEntry | null;
  tokenizerFile: LocalFileEntry | null;
  totalBytes: number;
}

export interface LocalStreamProgress {
  bytesDone: number;
  bytesTotal: number;
  fraction: number;
  currentFile: string;
}

export interface OpfsChunkWriter {
  writeChunk(relativePath: string, offset: number, chunk: Uint8Array): Promise<void> | void;
}

/** Classify dropped or picked local files into a single .gguf or HF safetensors folder plan */
export function classifyLocalSelection(files: ReadonlyArray<LocalFileEntry>): LocalSelectionPlan {
  const sorted = [...files].sort((a, b) => a.name.localeCompare(b.name));
  const gguf = sorted.filter((f) => f.name.toLowerCase().endsWith(".gguf"));
  if (gguf.length > 0) {
    const primary = gguf[0];
    const base = primary.name.split("/").pop() ?? primary.name;
    return {
      mode: "gguf",
      modelName: base.replace(/\.gguf$/i, ""),
      primaryFiles: [primary],
      configFile: null,
      tokenizerFile: null,
      totalBytes: primary.size,
    };
  }

  const stFiles = sorted.filter((f) => f.name.toLowerCase().endsWith(".safetensors"));
  if (stFiles.length > 0) {
    const configFile = sorted.find((f) => f.name.endsWith("config.json")) ?? null;
    if (!configFile) {
      throw new Error("HF model folder is missing config.json");
    }
    const missingShards = detectMissingShards(stFiles.map((f) => f.name));
    if (missingShards.length > 0) {
      throw new Error(`HF model folder is missing safetensors shard(s): ${missingShards.join(", ")}`);
    }
    const tokenizerFile = sorted.find((f) => f.name.endsWith("tokenizer.json")) ?? null;
    const firstDir = stFiles[0].name.includes("/") ? stFiles[0].name.split("/")[0] : "local-hf-model";
    const totalBytes = stFiles.reduce((acc, f) => acc + Math.max(0, f.size), 0);
    return {
      mode: "hf_safetensors",
      modelName: firstDir,
      primaryFiles: stFiles,
      configFile,
      tokenizerFile,
      totalBytes,
    };
  }

  throw new Error("Select a .gguf file or an HF model folder containing config.json and .safetensors");
}

/** T948.1.3: Stream local model files chunk-by-chunk into OPFS with progress updates */
export async function streamLocalToOpfs(
  plan: LocalSelectionPlan,
  writer: OpfsChunkWriter,
  onProgress?: (progress: LocalStreamProgress) => void,
  chunkSize = 4 * 1024 * 1024,
): Promise<{ filesWritten: string[]; totalBytes: number }> {
  const step = Math.max(1, chunkSize);
  const filesToWrite: LocalFileEntry[] = [...plan.primaryFiles];
  if (plan.configFile) filesToWrite.push(plan.configFile);
  if (plan.tokenizerFile) filesToWrite.push(plan.tokenizerFile);

  const bytesTotal = filesToWrite.reduce((sum, f) => sum + Math.max(0, f.size), 0);
  let bytesDone = 0;
  const filesWritten: string[] = [];

  for (const entry of filesToWrite) {
    let offset = 0;
    while (offset < entry.size) {
      const len = Math.min(step, entry.size - offset);
      const chunk = entry.readChunk
        ? await entry.readChunk(offset, len)
        : new Uint8Array(len);
      await writer.writeChunk(entry.name, offset, chunk);
      offset += chunk.byteLength;
      bytesDone += chunk.byteLength;
      onProgress?.({
        bytesDone,
        bytesTotal,
        fraction: bytesTotal > 0 ? Math.min(1, bytesDone / bytesTotal) : 1,
        currentFile: entry.name,
      });
      if (chunk.byteLength === 0) break;
    }
    filesWritten.push(entry.name);
  }

  return { filesWritten, totalBytes: bytesDone };
}


export interface LocalFolderSupportEnv {
  readonly hasShowDirectoryPicker?: boolean;
  readonly hasWebkitDirectory?: boolean;
  readonly isMobileUa?: boolean;
}

export interface LocalFolderSupport {
  readonly mode: "fsa" | "webkitdirectory" | "unsupported";
  readonly canPickDirectory: boolean;
}

/**
 * T1002: Detect whether the current browser supports local folder picking.
 * Mobile browsers (iOS Safari / Android Chrome) lack `showDirectoryPicker` and
 * ignore or mis-handle `webkitdirectory`, so we hide the folder button and show
 * single-file / catalog fallback guidance instead.
 */
export function detectLocalFolderSupport(env?: LocalFolderSupportEnv): LocalFolderSupport {
  const hasFsa =
    env?.hasShowDirectoryPicker ??
    (typeof window !== "undefined" && "showDirectoryPicker" in window && typeof Reflect.get(window, "showDirectoryPicker") === "function");
  if (hasFsa) {
    return { mode: "fsa", canPickDirectory: true };
  }
  const ua = typeof navigator !== "undefined" ? navigator.userAgent : "";
  const isMobile =
    env?.isMobileUa ?? /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  const hasWebkitDir =
    env?.hasWebkitDirectory ??
    (typeof document !== "undefined" && "webkitdirectory" in document.createElement("input"));
  if (hasWebkitDir && !isMobile) {
    return { mode: "webkitdirectory", canPickDirectory: true };
  }
  return { mode: "unsupported", canPickDirectory: false };
}

/** T948.1.1: Prefer File System Access API showDirectoryPicker; fall back to webkitdirectory input */
export async function pickDirectoryWithFallback(
  showPicker: (() => Promise<LocalFileEntry[]>) | undefined,
  triggerFallbackInput: () => void,
): Promise<{ method: "fsa" | "webkitdirectory"; files: LocalFileEntry[] }> {
  if (typeof showPicker === "function") {
    const files = await showPicker();
    return { method: "fsa", files };
  }
  triggerFallbackInput();
  return { method: "webkitdirectory", files: [] };
}

function fileToLocalEntry(file: File): LocalFileEntry {
  const rel = "webkitRelativePath" in file && typeof file.webkitRelativePath === "string" && file.webkitRelativePath
    ? file.webkitRelativePath
    : file.name;
  return {
    name: rel,
    size: file.size,
    async readChunk(offset: number, length: number): Promise<Uint8Array> {
      const buf = await file.slice(offset, offset + length).arrayBuffer();
      return new Uint8Array(buf);
    },
  };
}

/** Mount local folder picker, webkitdirectory fallback, and drop-zone progress UI */
export function mountLocalLoaderUI(
  onSelection?: (plan: LocalSelectionPlan) => Promise<void> | void,
): void {
  if (typeof document === "undefined") return;
  const folderBtn = document.getElementById("local-folder-btn");
  const folderInput = document.getElementById("local-folder-input");
  const progressEl = document.getElementById("local-convert-progress");

  const handleFiles = (rawFiles: FileList | File[]): void => {
    const entries = Array.from(rawFiles).map(fileToLocalEntry);
    if (entries.length === 0) return;
    try {
      const plan = classifyLocalSelection(entries);
      if (progressEl) {
        progressEl.textContent = `Local ${plan.mode}: ${plan.modelName} (${plan.primaryFiles.length} file(s))`;
        progressEl.hidden = false;
      }
      if (onSelection) void onSelection(plan);
    } catch (err) {
      if (progressEl) {
        progressEl.textContent = err instanceof Error ? err.message : String(err);
        progressEl.hidden = false;
      }
    }
  };

  if (folderInput instanceof HTMLInputElement) {
    folderInput.addEventListener("change", () => {
      if (folderInput.files) handleFiles(folderInput.files);
    });
  }

  const support = detectLocalFolderSupport();
  if (folderBtn instanceof HTMLButtonElement) {
    if (!support.canPickDirectory) {
      folderBtn.hidden = true;
      folderBtn.setAttribute("aria-hidden", "true");
      const openLabel = document.querySelector("header .models .open");
      const settingsPanel = document.getElementById("settings");
      let fallbackHint = document.getElementById("local-folder-unsupported-hint");
      if (!fallbackHint && settingsPanel) {
        fallbackHint = document.createElement("p");
        fallbackHint.id = "local-folder-unsupported-hint";
        fallbackHint.className = "hint";
        fallbackHint.setAttribute("role", "note");
        settingsPanel.appendChild(fallbackHint);
      }
      const syncHint = (): void => {
        const msg = t("localFolder.unsupportedHint");
        if (openLabel instanceof HTMLElement) openLabel.title = msg;
        if (fallbackHint) fallbackHint.textContent = msg;
      };
      syncHint();
      onLocaleChange(syncHint);
    } else {
      folderBtn.addEventListener("click", () => {
        if (folderInput instanceof HTMLInputElement) {
          folderInput.click();
        }
      });
    }
  }
}


const SHARD_NAME_RE = /^(.*)-(\d{5})-of-(\d{5})\.safetensors$/i;

/** T1139: Detect missing numbered safetensors shards (e.g. model-00002-of-00003.safetensors). */
export function detectMissingShards(fileNames: ReadonlyArray<string>): string[] {
  const groups = new Map<string, { prefix: string; total: number; present: Set<number> }>();
  for (const rawName of fileNames) {
    const base = rawName.split("/").pop() ?? rawName;
    const m = SHARD_NAME_RE.exec(base);
    if (!m) continue;
    const prefix = m[1];
    const index = Number(m[2]);
    const total = Number(m[3]);
    if (!Number.isInteger(index) || !Number.isInteger(total) || total <= 0 || index <= 0 || index > total) {
      return [base];
    }
    const key = `${prefix}::${total}`;
    const entry = groups.get(key) ?? { prefix, total, present: new Set<number>() };
    entry.present.add(index);
    groups.set(key, entry);
  }
  const missing: string[] = [];
  for (const { prefix, total, present } of groups.values()) {
    for (let i = 1; i <= total; i++) {
      if (!present.has(i)) {
        missing.push(`${prefix}-${String(i).padStart(5, "0")}-of-${String(total).padStart(5, "0")}.safetensors`);
      }
    }
  }
  return missing;
}

/** T1139: Validate model.safetensors.index.json weight_map against the local file selection. */
export function validateLocalIndexJson(
  indexJsonText: string,
  fileNames: ReadonlyArray<string>,
): { ok: true; shards: string[] } | { ok: false; error: string; missingShards: string[] } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(indexJsonText);
  } catch (err) {
    return {
      ok: false,
      error: `Invalid model.safetensors.index.json: ${err instanceof Error ? err.message : String(err)}`,
      missingShards: [],
    };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { ok: false, error: "Invalid model.safetensors.index.json: missing weight_map", missingShards: [] };
  }
  const wmPair = Object.entries(parsed).find(([k]) => k === "weight_map");
  const wm = wmPair?.[1];
  if (!wm || typeof wm !== "object" || Array.isArray(wm)) {
    return { ok: false, error: "Invalid model.safetensors.index.json: weight_map must be an object", missingShards: [] };
  }
  const entries = Object.entries(wm);
  if (entries.length === 0) {
    return { ok: false, error: "Invalid model.safetensors.index.json: weight_map is empty", missingShards: [] };
  }
  const presentBasenames = new Set(fileNames.map((n) => n.split("/").pop() ?? n));
  const referenced = new Set<string>();
  for (const [, target] of entries) {
    if (typeof target !== "string" || !target.trim()) {
      return { ok: false, error: "Invalid model.safetensors.index.json: non-string shard filename in weight_map", missingShards: [] };
    }
    referenced.add(target.split("/").pop() ?? target);
  }
  const shards = [...referenced].sort();
  const missingShards = shards.filter((s) => !presentBasenames.has(s));
  if (missingShards.length > 0) {
    return {
      ok: false,
      error: `Missing safetensors shard(s) referenced by model.safetensors.index.json: ${missingShards.join(", ")}`,
      missingShards,
    };
  }
  return { ok: true, shards };
}

export type DirectoryPermissionState = "granted" | "prompt" | "denied";

export interface PermissionedDirectoryHandle {
  readonly name: string;
  queryPermission?: (descriptor?: { mode?: "read" | "readwrite" }) => Promise<DirectoryPermissionState>;
  requestPermission?: (descriptor?: { mode?: "read" | "readwrite" }) => Promise<DirectoryPermissionState>;
}

export interface DirectoryPermissionResult {
  readonly ok: boolean;
  readonly state: DirectoryPermissionState;
  readonly requested: boolean;
  readonly needsUserGesture: boolean;
  readonly message: string;
}

function isPermissionRevokedError(err: unknown): boolean {
  if (!(err instanceof Error)) return false;
  return err.name === "NotAllowedError" || err.name === "SecurityError";
}

/**
 * T1314: Check and re-request read permission for a FileSystemDirectoryHandle whose
 * grant expired after a page reload, surfacing user-gesture requirements cleanly.
 */
export async function ensureDirectoryReadPermission(
  handle: PermissionedDirectoryHandle,
  options?: { readonly allowRequest?: boolean },
): Promise<DirectoryPermissionResult> {
  const allowRequest = options?.allowRequest ?? true;
  if (typeof handle.queryPermission !== "function") {
    return { ok: true, state: "granted", requested: false, needsUserGesture: false, message: "" };
  }

  let current: DirectoryPermissionState = "prompt";
  try {
    current = await handle.queryPermission({ mode: "read" });
  } catch (err) {
    console.warn(`local-loader: queryPermission failed for ${handle.name}:`, err);
    current = "prompt";
  }

  if (current === "granted") {
    return { ok: true, state: "granted", requested: false, needsUserGesture: false, message: "" };
  }

  if (!allowRequest || typeof handle.requestPermission !== "function") {
    return {
      ok: false,
      state: current,
      requested: false,
      needsUserGesture: true,
      message: `フォルダ「${handle.name}」の読取権限が失効しています。ボタンをクリックして再許可してください。`,
    };
  }

  try {
    const next = await handle.requestPermission({ mode: "read" });
    if (next === "granted") {
      return { ok: true, state: "granted", requested: true, needsUserGesture: false, message: "" };
    }
    return {
      ok: false,
      state: next,
      requested: true,
      needsUserGesture: false,
      message: `フォルダ「${handle.name}」の読取アクセスが拒否されました。フォルダを再選択してください。`,
    };
  } catch (err) {
    console.warn(`local-loader: requestPermission failed for ${handle.name}:`, err);
    const needsGesture = err instanceof Error && (err.name === "SecurityError" || err.name === "NotAllowedError");
    return {
      ok: false,
      state: current,
      requested: true,
      needsUserGesture: needsGesture,
      message: needsGesture
        ? `フォルダ「${handle.name}」の再許可にはユーザー操作が必要です。もう一度クリックしてください。`
        : err instanceof Error
          ? err.message
          : String(err),
    };
  }
}

/**
 * T1314: Execute a local folder read operation with automatic permission check and
 * one-shot re-authorization retry if browser permission is revoked mid-session.
 */
export async function readDirectoryWithReauth<T>(
  handle: PermissionedDirectoryHandle,
  reader: (dir: PermissionedDirectoryHandle) => Promise<T>,
  options?: { readonly onPermissionRequired?: (res: DirectoryPermissionResult) => void },
): Promise<{ readonly ok: true; readonly value: T } | { readonly ok: false; readonly permission: DirectoryPermissionResult }> {
  const initial = await ensureDirectoryReadPermission(handle);
  if (!initial.ok) {
    options?.onPermissionRequired?.(initial);
    return { ok: false, permission: initial };
  }
  try {
    return { ok: true, value: await reader(handle) };
  } catch (err) {
    if (!isPermissionRevokedError(err)) throw err;
    const retry = await ensureDirectoryReadPermission(handle, { allowRequest: true });
    if (!retry.ok) {
      options?.onPermissionRequired?.(retry);
      return { ok: false, permission: retry };
    }
    return { ok: true, value: await reader(handle) };
  }
}
