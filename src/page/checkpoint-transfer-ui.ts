/**
 * Progress status formatting and DOM wiring for checkpoint export/import UI (T932.1 / T1294 / T2006).
 */

import type { TransferProgress } from "./checkpoint-transfer-format.ts";
import {
  createOpfsAdapter,
  exportCheckpointArchive,
  importCheckpointArchive,
} from "./checkpoint-transfer-io.ts";
import { t } from "./i18n.ts";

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

  if (!statusEl.getAttribute("role")) {
    statusEl.setAttribute("role", "status");
  }
  if (!statusEl.getAttribute("aria-live")) {
    statusEl.setAttribute("aria-live", "polite");
  }

  const importLabel = importInput.closest("label");
  let activeController: AbortController | null = null;
  let lastTriggerEl: HTMLElement | null = null;
  const adapter = createOpfsAdapter();

  const setTransferBusy = (busy: boolean, triggerEl: HTMLElement | null = null): void => {
    exportBtn.disabled = busy;
    importInput.disabled = busy;
    if (importLabel) {
      importLabel.setAttribute("aria-disabled", busy ? "true" : "false");
    }
    cancelBtn.hidden = !busy;
    progressEl.setAttribute("aria-busy", busy ? "true" : "false");
    if (busy) {
      lastTriggerEl = triggerEl;
      return;
    }
    const active = document.activeElement;
    if (lastTriggerEl && (active === cancelBtn || active === document.body || active === null)) {
      lastTriggerEl.focus();
    }
    lastTriggerEl = null;
  };

  const updateProgress = (p: TransferProgress): void => {
    progressEl.hidden = false;
    progressEl.max = Math.max(1, p.totalBytes);
    progressEl.value = p.completedBytes;
    statusEl.textContent = formatTransferStatus(p);
  };

  cancelBtn.addEventListener("click", () => {
    if (activeController) {
      activeController.abort();
      statusEl.textContent = t("transfer.cancelled");
    }
  });

  exportBtn.addEventListener("click", () => {
    if (activeController) {
      statusEl.textContent = t("transfer.busy");
      return;
    }
    const modelId = modelSelect instanceof HTMLSelectElement ? modelSelect.value : "";
    if (!modelId) {
      statusEl.textContent = t("transfer.selectModel");
      return;
    }
    const controller = new AbortController();
    activeController = controller;
    setTransferBusy(true, exportBtn);
    statusEl.textContent = t("transfer.exporting", { model: modelId });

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
        statusEl.textContent = t("transfer.exported", {
          model: modelId,
          bytes: bytes.byteLength,
        });
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = t("transfer.exportFailed", { error: msg });
      })
      .finally(() => {
        activeController = null;
        setTransferBusy(false);
      });
  });

  importInput.addEventListener("change", () => {
    if (activeController) {
      statusEl.textContent = t("transfer.busy");
      importInput.value = "";
      return;
    }
    const file = importInput.files?.[0];
    if (!file) return;
    const controller = new AbortController();
    activeController = controller;
    setTransferBusy(true, importInput);
    statusEl.textContent = t("transfer.importing", { file: file.name });

    void file
      .arrayBuffer()
      .then((buf) =>
        importCheckpointArchive(new Uint8Array(buf), adapter, {
          signal: controller.signal,
          onProgress: updateProgress,
        }),
      )
      .then((res) => {
        statusEl.textContent = t("transfer.imported", {
          model: res.manifest.modelId,
          files: res.writtenFiles.length,
          bytes: res.totalBytes,
        });
      })
      .catch((err: unknown) => {
        const msg = err instanceof Error ? err.message : String(err);
        statusEl.textContent = t("transfer.importRejected", { error: msg });
      })
      .finally(() => {
        activeController = null;
        importInput.value = "";
        setTransferBusy(false);
      });
  });
}
