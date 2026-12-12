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

// T1342: Automatic download resume controller for `online` and device-wake (`visibilitychange`) events.
export interface NetworkConnectionLike {
  readonly saveData?: boolean;
}

export interface VisibilityTargetLike extends EventTargetLike {
  readonly visibilityState?: string;
}

export interface DownloadAutoResumeOptions {
  readonly maxAttempts?: number;
  readonly cooldownMs?: number;
  readonly maxInterruptAgeMs?: number;
  readonly now?: () => number;
  readonly nav?: NavigatorOnlineLike & { readonly connection?: NetworkConnectionLike };
  readonly onResume: (modelId: string, attempt: number) => Promise<boolean> | boolean;
  readonly onDeferredForSaveData?: (modelId: string) => void;
}

export interface PendingInterruptedDownload {
  readonly modelId: string;
  readonly interruptedAt: number;
  readonly attempts: number;
  readonly lastAttemptAt: number;
}

export class DownloadAutoResumeController {
  private pending: PendingInterruptedDownload | null = null;
  private inFlight = false;
  private readonly maxAttempts: number;
  private readonly cooldownMs: number;
  private readonly maxInterruptAgeMs: number;
  private readonly now: () => number;
  private readonly nav?: NavigatorOnlineLike & { readonly connection?: NetworkConnectionLike };
  private readonly onResume: (modelId: string, attempt: number) => Promise<boolean> | boolean;
  private readonly onDeferredForSaveData?: (modelId: string) => void;

  constructor(options: DownloadAutoResumeOptions) {
    this.maxAttempts = Math.max(1, options.maxAttempts ?? 3);
    this.cooldownMs = Math.max(0, options.cooldownMs ?? 1500);
    this.maxInterruptAgeMs = Math.max(1000, options.maxInterruptAgeMs ?? 30 * 60 * 1000);
    this.now = options.now ?? (() => Date.now());
    this.nav = options.nav;
    this.onResume = options.onResume;
    this.onDeferredForSaveData = options.onDeferredForSaveData;
  }

  /** Record a download interrupted by network loss or device sleep. */
  markInterrupted(modelId: string): void {
    const ts = this.now();
    if (this.pending && this.pending.modelId === modelId) {
      this.pending = { ...this.pending, interruptedAt: ts };
      return;
    }
    this.pending = { modelId, interruptedAt: ts, attempts: 0, lastAttemptAt: 0 };
  }

  /** Clear pending auto-resume when user explicitly cancels or download completes. */
  markCancelledOrCompleted(): void {
    this.pending = null;
  }

  getPending(): PendingInterruptedDownload | null {
    return this.pending;
  }

  /** Attempt to resume if eligible (online, not cancelled, within age/retry/cooldown & saveData limits). */
  async tryResume(): Promise<"resumed" | "failed" | "skipped"> {
    if (!this.pending || this.inFlight) return "skipped";
    if (isBrowserOffline(this.nav)) return "skipped";

    const ts = this.now();
    if (ts - this.pending.interruptedAt > this.maxInterruptAgeMs) {
      this.pending = null;
      return "skipped";
    }
    if (this.pending.attempts >= this.maxAttempts) {
      return "skipped";
    }
    if (this.pending.lastAttemptAt > 0 && ts - this.pending.lastAttemptAt < this.cooldownMs) {
      return "skipped";
    }
    if (this.nav?.connection?.saveData) {
      this.onDeferredForSaveData?.(this.pending.modelId);
      return "skipped";
    }

    const nextAttempt = this.pending.attempts + 1;
    const modelId = this.pending.modelId;
    this.pending = { ...this.pending, attempts: nextAttempt, lastAttemptAt: ts };
    this.inFlight = true;
    try {
      const ok = await this.onResume(modelId, nextAttempt);
      if (ok) {
        if (this.pending?.modelId === modelId) this.pending = null;
        return "resumed";
      }
      return "failed";
    } catch (error) {
      console.warn(`download auto-resume failed for ${modelId} (${String(error)})`);
      return "failed";
    } finally {
      this.inFlight = false;
    }
  }

  /** Bind to `window` online and `document` visibilitychange events; returns cleanup function. */
  attach(win?: EventTargetLike, doc?: VisibilityTargetLike): () => void {
    const targetWin = win ?? (typeof window !== "undefined" ? window : undefined);
    const targetDoc = doc ?? (typeof document !== "undefined" ? document : undefined);
    const onOnline = () => {
      void this.tryResume();
    };
    const onVisible = () => {
      if (!targetDoc || targetDoc.visibilityState === "visible") {
        void this.tryResume();
      }
    };
    targetWin?.addEventListener("online", onOnline);
    targetDoc?.addEventListener("visibilitychange", onVisible);
    return () => {
      targetWin?.removeEventListener("online", onOnline);
      targetDoc?.removeEventListener("visibilitychange", onVisible);
    };
  }
}
