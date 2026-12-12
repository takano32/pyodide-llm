import "../styles/chat-critical.css";
import "./dom.ts";
import "./address.ts";
import "./remembered.ts";
import "./opening.ts";
import "./model.ts";
import "./list.ts";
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
import { mountLocaleToggle } from "./i18n.ts";
import { mountAudioInputUI } from "./audio.ts";
import { mountAttachSheetUI, mountChatScrollFollowUI, mountLoadStatsPopover, mountThemeColorSync, mountViewportKeyboardUI } from "./mobile-ui.ts";
import { select } from "./dom.ts";

void import("./components/ModelPicker.tsx").then(({ mountModelPicker }) => mountModelPicker(select));
mountStatusIndicator(document.getElementById("status"));
mountOfflineBanner(document.querySelector("header"));
void mountEphemeralStorageBanner(document.querySelector("header"));
mountLocaleToggle(document.querySelector("header"));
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
void import("../styles/chat/panels.css");
void import("./structured-doc.ts").then(({ mountStructuredDocUI }) => mountStructuredDocUI());
void import("./multitab-sync.ts").then(({ mountMultiTabBannerUI }) => mountMultiTabBannerUI());
void import("./voice.ts").then(({ mountVoiceUI }) => mountVoiceUI());
void import("./context-meter.ts").then(({ mountContextMeterUI }) => mountContextMeterUI());
void import("./shortcuts.ts").then(({ mountKeyboardShortcuts }) => mountKeyboardShortcuts());
void import("./branches.ts").then(({ mountBranchesAndTemplatesUI }) => mountBranchesAndTemplatesUI());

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
};
const settingsEl = document.getElementById("settings");
const settingsOpenBtn = document.getElementById("settings-open");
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
};
const attachSheetEl = document.getElementById("attach-sheet");
const attachOpenBtn = document.getElementById("attach-open");
const ragFileEl = document.getElementById("rag-file");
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
