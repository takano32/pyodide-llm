// src/page/offline.ts (T914.2): Offline state detection, online/offline listener, and user guidance
// for uncached models when running in airplane mode.
import { isOffline } from "./store.ts";

export interface NavigatorOnlineLike {
  readonly onLine?: boolean;
}

export interface EventTargetLike {
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

/** Returns true when the browser explicitly reports offline (`navigator.onLine === false`). */
export function isBrowserOffline(nav?: NavigatorOnlineLike): boolean {
  const target = nav ?? (typeof navigator !== "undefined" ? navigator : undefined);
  return target?.onLine === false;
}

/**
 * Subscribe to browser `online` / `offline` events, keeping the reactive `isOffline` signal
 * synchronized. Returns a cleanup function.
 */
export function attachOfflineListener(
  target?: EventTargetLike,
  nav?: NavigatorOnlineLike,
  onChange?: (offline: boolean) => void,
): () => void {
  const sync = (offline: boolean) => {
    isOffline.value = offline;
    onChange?.(offline);
  };
  sync(isBrowserOffline(nav));

  const win = target ?? (typeof window !== "undefined" ? window : undefined);
  if (!win) return () => {};
  const handleOnline = () => sync(false);
  const handleOffline = () => sync(true);
  win.addEventListener("online", handleOnline);
  win.addEventListener("offline", handleOffline);
  return () => {
    win.removeEventListener("online", handleOnline);
    win.removeEventListener("offline", handleOffline);
  };
}

/**
 * Guidance message shown when the user selects an uncached remote model while offline (T914.2.3).
 */
export function offlineUncachedMessage(modelName: string, keptCount: number): string {
  if (keptCount > 0) {
    return (
      `オフライン中のため「${modelName}」を取得できません。` +
      `保存済みモデル（${keptCount} 件）から選ぶか、端末のローカルファイルを開いてください。` +
      `オンライン復帰後に再度選択すると自動で取得・保存されます。`
    );
  }
  return (
    `オフライン中のため「${modelName}」を取得できません。` +
    `まだブラウザに保存済みのモデルがないため、端末のローカルファイルを開くか、` +
    `一度オンラインでモデルを読み込んで保存してからオフラインで起動してください。`
  );
}

export const OFFLINE_KEPT_FILTER_EVENT = "pyodide-llm:filter-kept-only";

export interface OfflineFilterState {
  readonly keptOnly: boolean;
  readonly autoEnabledByOffline: boolean;
}

/**
 * T1311: Deterministic state transition for auto-enabling the "Saved only" model filter
 * when entering offline mode (`navigator.onLine === false`) without overriding manual user toggles.
 */
export function resolveOfflineKeptOnlyFilter(
  prev: OfflineFilterState,
  input: { readonly offline: boolean; readonly keptCount: number },
): OfflineFilterState {
  if (input.keptCount <= 0) {
    return { keptOnly: false, autoEnabledByOffline: false };
  }
  if (input.offline) {
    if (!prev.keptOnly && !prev.autoEnabledByOffline) {
      return { keptOnly: true, autoEnabledByOffline: true };
    }
    return prev;
  }
  if (prev.autoEnabledByOffline) {
    return { keptOnly: false, autoEnabledByOffline: false };
  }
  return prev;
}
