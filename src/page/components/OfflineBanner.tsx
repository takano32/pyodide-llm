// src/page/components/OfflineBanner.tsx (T914.2.1): Reactive offline status banner rendered when
// navigator.onLine is false, showing cached model count and a shortcut to open the model picker.
import { render } from "preact";
import { useEffect } from "preact/hooks";
import { OFFLINE_KEPT_FILTER_EVENT, attachOfflineListener } from "../offline.ts";
import { isOffline, keptModelIds } from "../store.ts";

export function OfflineBanner() {
  useEffect(() => attachOfflineListener(), []);

  if (!isOffline.value) return null;

  const keptCount = keptModelIds.value.size;
  const openSavedPicker = () => {
    window.dispatchEvent(new Event(OFFLINE_KEPT_FILTER_EVENT));
    const trigger = document.getElementById("model-picker-trigger");
    if (trigger instanceof HTMLButtonElement && !trigger.disabled) {
      trigger.click();
    }
  };

  return (
    <div
      id="offline-banner"
      class="offline-banner"
      role="status"
      aria-live="polite"
      data-offline="true"
    >
      <span class="offline-banner-dot" aria-hidden="true" />
      <span class="offline-banner-text">
        {keptCount > 0
          ? `オフラインモード — キャッシュ済みモデルのみ利用可能（保存済み: ${keptCount} 件）`
          : "オフラインモード — ローカルファイルを開くか、オンラインでモデルを保存してください"}
      </span>
      {keptCount > 0 && (
        <button
          type="button"
          class="offline-banner-action" data-offline-filter-btn="1"
          onClick={openSavedPicker}
        >
          保存済みモデルを選ぶ
        </button>
      )}
    </div>
  );
}

export function mountOfflineBanner(anchor: HTMLElement | null): void {
  if (!anchor) return;
  const host = document.createElement("div");
  host.className = "offline-banner-host";
  anchor.insertAdjacentElement("afterend", host);
  render(<OfflineBanner />, host);
}
