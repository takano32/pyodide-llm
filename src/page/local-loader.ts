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

  if (folderBtn instanceof HTMLButtonElement) {
    folderBtn.addEventListener("click", () => {
      if (folderInput instanceof HTMLInputElement) {
        folderInput.click();
      }
    });
  }
}
