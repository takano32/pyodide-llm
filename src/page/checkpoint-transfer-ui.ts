/**
 * Progress status formatting and DOM wiring for checkpoint export/import UI (T932.1 / T1294).
 */

import type { TransferProgress } from "./checkpoint-transfer-format.ts";
import {
  createOpfsAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
} from "./checkpoint-transfer-io.ts";

export function formatTransferStatus(p: TransferProgress): string {
  const pct = p.totalBytes > 0 ? Math.round((p.completedBytes / p.totalBytes) * 100) : 100;
  const fileLabel = p.currentFile ? ` (${p.currentFile})` : "";
  return `${p.phase}: ${pct}%${fileLabel}`;
}

export function mountCheckpointTransferUI(): void {
  const exportBtn = document.getElementById("opfs-export-btn");
  const importInput = document.getElementById("opfs-import-file");
  const progressEl = document.getElementById("opfs-transfer-progress");
  const cancelBtn = document.getElementById("opfs-transfer-cancel");
  const statusEl = document.getElementById("opfs-transfer-status");
  const modelSelect = document.getElementById("model");

  if (
    !(exportBtn instanceof HTMLButtonElement) ||
    !(importInput instanceof HTMLInputElement) ||
    !(progressEl instanceof HTMLProgressElement) ||
    !(cancelBtn instanceof HTMLButtonElement) ||
    !statusEl
  ) {
    return;
  }

  let activeController: AbortController | null = null;
  const adapter = createOpfsAdapter();

  const updateProgress = (p: TransferProgress): void => {
    progressEl.hidden = false;
    progressEl.max = Math.max(1, p.totalBytes);
    progressEl.value = p.completedBytes;
    statusEl.textContent = formatTransferStatus(p);
  };

  cancelBtn.addEventListener("click", () => {
    if (activeController) {
      activeController.abort();
      statusEl.textContent = "Transfer cancelled.";
    }
  });

  exportBtn.addEventListener("click", () => {
    const modelId = modelSelect instanceof HTMLSelectElement ? modelSelect.value : "";
    if (!modelId) {
      statusEl.textContent = "Select a model to export.";
      return;
    }
    const controller = new AbortController();
    activeController = controller;
    cancelBtn.hidden = false;
    statusEl.textContent = `Exporting ${modelId}...`;

    void exportCheckpointArchive(adapter, modelId, {
      signal: controller.signal,
      onProgress: updateProgress,
    })
      .then(({ bytes }) => {
        const copy = new Uint8Array(bytes.byteLength);
        copy.set(bytes);
        const blob = new Blob([copy.buffer], { type: "application/octet-stream" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${modelId}.pllmx`;
        a.click();
        URL.revokeObjectURL(url);
        statusEl.textContent = `Exported ${modelId}.pllmx (${bytes.byteLength} B).`;
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = `Export failed: ${msg}`;
      })
      .finally(() => {
        activeController = null;
        cancelBtn.hidden = true;
      });
  });

  importInput.addEventListener("change", () => {
    const file = importInput.files?.[0];
    if (!file) return;
    const controller = new AbortController();
    activeController = controller;
    cancelBtn.hidden = false;
    statusEl.textContent = `Importing ${file.name}...`;

    void file
      .arrayBuffer()
      .then((buf) =>
        importCheckpointArchive(new Uint8Array(buf), adapter, {
          signal: controller.signal,
          onProgress: updateProgress,
        }),
      )
      .then((res) => {
        statusEl.textContent = `Imported ${res.manifest.modelId} (${res.writtenFiles.length} files, ${res.totalBytes} B).`;
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = `Import rejected: ${msg}`;
      })
      .finally(() => {
        activeController = null;
        cancelBtn.hidden = true;
        importInput.value = "";
      });
  });
}
