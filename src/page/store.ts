// T795.3/T800.2: Reactive @preact/signals store for the chat page.
import { computed, signal } from "@preact/signals";

export const activeModelId = signal<string>("");
export const activeModelName = signal<string>("");
export const statusMessage = signal<string>("Initializing...");
export const progressRatio = signal<number | null>(null);
export const isGenerating = signal<boolean>(false);
export const streamedTokens = signal<number>(0);
export const keptModelsCount = signal<number>(0);
export const keptModelIds = signal<ReadonlySet<string>>(new Set());

export const hasActiveProgress = computed(() => progressRatio.value !== null);

export function syncStatusFromDom(statusEl: HTMLElement | null, progressEl: HTMLProgressElement | null) {
  if (statusEl) {
    statusMessage.value = statusEl.textContent ?? "";
  }
  if (progressEl) {
    progressRatio.value = progressEl.hidden ? null : progressEl.value;
  }
}
