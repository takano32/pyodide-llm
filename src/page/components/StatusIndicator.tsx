// T795.3: Lightweight Preact + Signals telemetry badge for streaming status.
import { render } from "preact";
import { t } from "../i18n.ts";
import { isGenerating, streamedTokens } from "../store.ts";

export function StatusIndicator() {
  if (!isGenerating.value && streamedTokens.value === 0) return null;
  return (
    <span class="signal-telemetry" aria-live="off" data-i18n-progress={t("status.progress", { done: streamedTokens.value, total: streamedTokens.value })} data-i18n-loading={t("status.loadingModel", { model: "" })}>
      {isGenerating.value ? `Streaming (${streamedTokens.value} tok)` : `${streamedTokens.value} tok`}
    </span>
  );
}

export function mountStatusIndicator(container: HTMLElement | null) {
  if (!container) return;
  const host = document.createElement("span");
  host.id = "signal-status-host";
  container.append(host);
  render(<StatusIndicator />, host);
}
