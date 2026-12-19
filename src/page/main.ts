import "../styles/chat-critical.css";
import "./dom.ts";
import "./address.ts";
import "./remembered.ts";
import "./opening.ts";
import "./model.ts";
import { populateAllHfModelOptions } from "./list.ts";
import "./settings.ts";
import "./draw.ts";
import "./isolation.ts";
import "./receiver.ts";
import "./choose.ts";
import "./composer.ts";
import "./first.ts";

import { mountOfflineBanner } from "./components/OfflineBanner.tsx";
import { mountEphemeralStorageBanner } from "./persistence.ts";
import { mountStatusIndicator } from "./components/StatusIndicator.tsx";
import { mountLocaleToggle, t } from "./i18n.ts";
import { mountAudioInputUI } from "./audio.ts";
import { mountAttachSheetUI, mountChatScrollFollowUI, mountLoadStatsPopover, mountThemeColorSync, mountViewportKeyboardUI } from "./mobile-ui.ts";
import { select } from "./dom.ts";
import { getDomElement } from "./dom-registry.ts";

// T3164.2.1: Yield non-critical secondary panels & SWR catalog refresh until first user interaction or post-load settle.
const scheduleSecondaryPanels = (task: () => void): void => {
  let ran = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const runOnce = (): void => {
    if (ran) return;
    ran = true;
    if (timer !== undefined) {
      clearTimeout(timer);
      timer = undefined;
    }
    task();
  };
  const arm = (): void => {
    timer = setTimeout(runOnce, 4000);
    if (typeof window !== "undefined") {
      window.addEventListener("pointerdown", runOnce, { once: true, passive: true });
      window.addEventListener("keydown", runOnce, { once: true, passive: true });
      window.addEventListener("pagehide", () => { if (timer !== undefined) clearTimeout(timer); }, { once: true });
    }
  };
  if (typeof document !== "undefined" && document.readyState !== "complete" && typeof window !== "undefined") {
    window.addEventListener("load", arm, { once: true });
  } else {
    arm();
  }
};
scheduleSecondaryPanels(() => {
  populateAllHfModelOptions();
  void import("./components/ModelPicker.tsx").then(({ mountModelPicker }) => mountModelPicker(select));
});
mountStatusIndicator(document.getElementById("status"));
mountOfflineBanner(document.querySelector("header"));
void mountEphemeralStorageBanner(document.querySelector("header"));
mountLocaleToggle(document.querySelector("header"));
const clearBtn = getDomElement("clear");
if (clearBtn && !clearBtn.getAttribute("aria-label")) clearBtn.setAttribute("aria-label", t("chat.clear"));
mountAttachSheetUI();
mountLoadStatsPopover();
mountChatScrollFollowUI();
mountViewportKeyboardUI();
mountThemeColorSync();
mountAudioInputUI();

// T1011: Defer non-initial panels and drawers into lazy chunks to keep main.js within the 45 kB gzip budget.
const header = document.querySelector("header");
// T1018: Mount lightweight #history-toggle shell and lazy-load HistoryDrawer.tsx on first click.
if (header) {
  const historyHost = document.createElement("div");
  historyHost.className = "history-host";
  const historyToggle = document.createElement("button");
  historyToggle.id = "history-toggle";
  historyToggle.type = "button";
  historyToggle.className = "history-toggle";
  historyToggle.setAttribute("aria-expanded", "false");
  historyToggle.setAttribute("aria-controls", "history-drawer");
  historyToggle.textContent = "履歴";
  historyHost.append(historyToggle);
  header.append(historyHost);
  historyToggle.addEventListener(
    "click",
    () => {
      void import("./components/HistoryDrawer.tsx").then(({ mountHistoryDrawer }) =>
        mountHistoryDrawer(header, { initialOpen: true, existingHost: historyHost }),
      );
    },
    { once: true },
  );
}
scheduleSecondaryPanels(() => {
  void import("../styles/chat/panels.css");
  void import("./structured-doc.ts").then(({ mountStructuredDocUI }) => mountStructuredDocUI());
  void import("./multitab-sync.ts").then(({ mountMultiTabBannerUI }) => mountMultiTabBannerUI());
  void import("./voice.ts").then(({ mountVoiceUI }) => mountVoiceUI());
  void import("./context-meter.ts").then(({ mountContextMeterUI }) => mountContextMeterUI());
  void import("./shortcuts.ts").then(({ mountKeyboardShortcuts }) => mountKeyboardShortcuts());
  void import("./branches.ts").then(({ mountBranchesAndTemplatesUI }) => mountBranchesAndTemplatesUI());
  void import("./thermal-badge.ts").then(({ mountThermalBadgeUI }) => mountThermalBadgeUI());
});

// T1014: Load settings-only management modules on first #settings open / trigger click.
let managementPanelsLoaded = false;
const loadManagementPanels = (): void => {
  if (managementPanelsLoaded) return;
  managementPanelsLoaded = true;
  void import("./checkpoint-transfer.ts").then(({ mountCheckpointTransferUI }) => mountCheckpointTransferUI());
  void import("./opfs-repair.ts").then(({ mountOpfsRepairUI }) => mountOpfsRepairUI());
  void import("./compare.ts").then(({ mountCompareUI }) => mountCompareUI());
  void import("./lora.ts").then(({ mountLoraUI }) => mountLoraUI());
  void import("./code-interpreter.ts").then(({ mountCodeInterpreterUI }) => mountCodeInterpreterUI());
  void import("./diagnostics.ts").then(({ mountDiagnosticsUI }) => mountDiagnosticsUI());
  void import("./support-report.ts").then(({ mountSupportReportUI }) => mountSupportReportUI());
  void import("./local-loader.ts").then(({ mountLocalLoaderUI }) => mountLocalLoaderUI());
  void import("./hf-mirror.ts").then(({ mountHfMirrorUI }) => mountHfMirrorUI());
  void import("./presets.ts").then(({ mountPresetsUI }) => mountPresetsUI());
  void import("./sources-list.ts").then(({ mountSourcesListUI }) => mountSourcesListUI());
  void import("./json-schema-ui.ts").then(({ mountJsonSchemaUI }) => mountJsonSchemaUI());
  void import("./tool-card.ts").then(({ renderToolCallCard }) => {
    document.addEventListener("pyodide:tool-call", (ev: Event) => {
      if (!(ev instanceof CustomEvent) || !ev.detail || typeof ev.detail !== "object") return;
      const rec = ev.detail;
      if (typeof rec.call_id !== "string" || typeof rec.name !== "string" || typeof rec.ok !== "boolean") return;
      const args = rec.arguments && typeof rec.arguments === "object" ? rec.arguments : {};
      const host = getDomElement("chat");
      if (host) {
        host.append(
          renderToolCallCard(document, {
            call_id: rec.call_id,
            name: rec.name,
            arguments: args,
            ok: rec.ok,
            output: rec.output,
            error: typeof rec.error === "string" ? rec.error : null,
          }),
        );
      }
    });
  });
  void import("./public-api.ts").then(({ mountMarianTranslationUI }) => mountMarianTranslationUI());
};
const settingsEl = getDomElement("settings");
const settingsOpenBtn = getDomElement("settings-open");
if (settingsEl) {
  settingsEl.addEventListener("beforetoggle", loadManagementPanels, { once: true });
}
if (settingsOpenBtn) {
  settingsOpenBtn.addEventListener("click", loadManagementPanels, { once: true });
}
if (!settingsEl && !settingsOpenBtn) {
  loadManagementPanels();
}

// T1015: Load RAG attachment panel on demand when the user opens #attach-sheet or clicks #rag-file.
let attachmentPanelsLoaded = false;
const loadAttachmentPanels = (): void => {
  if (attachmentPanelsLoaded) return;
  attachmentPanelsLoaded = true;
  void import("./rag-panel.ts").then(({ mountRagPanelUI }) => mountRagPanelUI());
  void import("./asr-panel.ts").then(({ mountAsrPanelUI }) => {
    const host = getDomElement("attach-sheet") ?? getDomElement("settings");
    if (host) mountAsrPanelUI(host);
  });
};
const attachSheetEl = getDomElement("attach-sheet");
const attachOpenBtn = getDomElement("attach-open");
const ragFileEl = getDomElement("rag-file");
if (attachSheetEl) {
  attachSheetEl.addEventListener("beforetoggle", loadAttachmentPanels, { once: true });
}
if (attachOpenBtn) {
  attachOpenBtn.addEventListener("click", loadAttachmentPanels, { once: true });
}
if (ragFileEl) {
  ragFileEl.addEventListener("click", loadAttachmentPanels, { once: true });
}
if (!attachSheetEl && !attachOpenBtn && !ragFileEl) {
  loadAttachmentPanels();
}

// T3141.2.1 / T3164.2.1: Defer idle prewarm, SWR catalog refresh (764 kB index.json), and chat windowing past load + idle.
scheduleSecondaryPanels(() => {
void import("./prewarm.ts").then(({ readPrewarmEnv, scheduleWorkerPrewarm }) => {
  scheduleWorkerPrewarm(() => {
    document.documentElement.dataset.prewarmState = "ready";
  }, readPrewarmEnv());
});
void import("../models/catalog-cache.ts").then(({ fetchCatalogIndexSWR, scheduleNonBlockingCatalogRefresh }) => {
  if (typeof fetch === "function") {
    scheduleNonBlockingCatalogRefresh(() => {
      let storage: Storage | null = null;
      try {
        storage = typeof localStorage !== "undefined" ? localStorage : null;
      } catch (error) {
        console.warn(`catalog SWR cache skipped (${error instanceof Error ? error.message : String(error)}): localStorage unavailable`);
        storage = null;
      }
      // SWR refresh for "catalog/generated/index.json" via Vite-emitted asset URL
      const catalogIndexUrl = new URL("../../catalog/generated/index.json", import.meta.url).href;
      void fetchCatalogIndexSWR<{ models: unknown[] }>(catalogIndexUrl, {
        fallback: { models: [] },
        fetchImpl: fetch.bind(globalThis),
        storage,
        validate: (v): v is { models: unknown[] } =>
          typeof v === "object" && v !== null && Array.isArray(Reflect.get(v, "models")),
      });
    });
  }
});
void import("./chat-windowing.ts").then(({ computeChatWindow, DEFAULT_WINDOW_CONFIG, expandChatWindow }) => {
  const transcript = getDomElement("chat");
  if (!transcript) return;
  let expandedCount = 0;
  let updatingWindow = false;
  const updateWindow = () => {
    if (updatingWindow) return;
    updatingWindow = true;
    try {
      const turns = Array.from(transcript.children).filter(
        (el): el is HTMLElement => el instanceof HTMLElement && !el.hasAttribute("data-window-control"),
      );
      if (turns.length <= DEFAULT_WINDOW_CONFIG.foldThreshold) {
        expandedCount = 0;
      }
      const slice = computeChatWindow(turns.length, expandedCount, DEFAULT_WINDOW_CONFIG);
      transcript.dataset.windowStart = String(slice.visibleStart);
      transcript.dataset.windowTotal = String(slice.totalTurns);
      transcript.dataset.windowCollapsed = String(slice.collapsedCount);
      transcript.dataset.windowVisible = String(slice.visibleCount);
      for (let i = 0; i < turns.length; i += 1) {
        const collapsed = i < slice.visibleStart;
        const turn = turns[i];
        if (collapsed) {
          if (turn.dataset.windowCollapsed !== "true") {
            turn.dataset.windowCollapsed = "true";
            turn.hidden = true;
          }
        } else if (turn.dataset.windowCollapsed === "true") {
          delete turn.dataset.windowCollapsed;
          turn.hidden = false;
        }
      }
    } finally {
      updatingWindow = false;
    }
  };
  const expandWindow = () => {
    const turnCount = Array.from(transcript.children).filter(
      (el) => el instanceof HTMLElement && !el.hasAttribute("data-window-control"),
    ).length;
    expandedCount = expandChatWindow(expandedCount, turnCount, DEFAULT_WINDOW_CONFIG);
    updateWindow();
  };
  updateWindow();
  document.addEventListener("pyodide:chat-window", updateWindow);
  document.addEventListener("pyodide:chat-window-expand", expandWindow);
  if (typeof MutationObserver === "function") {
    const observer = new MutationObserver(() => updateWindow());
    observer.observe(transcript, { childList: true });
    window.addEventListener("pagehide", () => {
      observer.disconnect();
      document.removeEventListener("pyodide:chat-window", updateWindow);
      document.removeEventListener("pyodide:chat-window-expand", expandWindow);
    }, { once: true });
  }
});
});
