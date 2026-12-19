// src/page/multitab-sync.ts (T943.2): BroadcastChannel real-time cross-tab synchronization,
import { getDomElement } from "./dom-registry.ts";
// active large-model inference warning banner, and safe unload-request / unload-ack handshake.

export const BROADCAST_CHANNEL_NAME = "pyodide-llm:tabs";

export type TabEventType =
  | "model-saved"
  | "model-deleted"
  | "history-updated"
  | "inference-active"
  | "inference-idle"
  | "unload-request"
  | "unload-ack";

export interface TabEvent {
  type: TabEventType;
  tabId: string;
  ts: number;
  modelId?: string;
  targetTabId?: string;
  requestId?: string;
  ok?: boolean;
  payload?: Record<string, unknown>;
}

export interface MinimalBroadcastChannel {
  postMessage(message: unknown): void;
  addEventListener(type: "message", listener: (ev: { data: unknown }) => void): void;
  removeEventListener(type: "message", listener: (ev: { data: unknown }) => void): void;
  close(): void;
}

export interface RemoteInferenceLease {
  tabId: string;
  modelId: string;
  ts: number;
}

const VALID_TYPES = new Set<string>([
  "model-saved",
  "model-deleted",
  "history-updated",
  "inference-active",
  "inference-idle",
  "unload-request",
  "unload-ack",
]);

function isPlainObject(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

export function parseTabEvent(raw: unknown): TabEvent | null {
  if (!isPlainObject(raw)) return null;
  const type = raw.type;
  const tabId = raw.tabId;
  const ts = raw.ts;
  if (typeof type !== "string" || !VALID_TYPES.has(type)) return null;
  if (typeof tabId !== "string" || !tabId.trim()) return null;
  if (typeof ts !== "number" || !Number.isFinite(ts)) return null;

  const event: TabEvent = {
    type: type === "model-saved"
      ? "model-saved"
      : type === "model-deleted"
        ? "model-deleted"
        : type === "history-updated"
          ? "history-updated"
          : type === "inference-active"
            ? "inference-active"
            : type === "inference-idle"
              ? "inference-idle"
              : type === "unload-request"
                ? "unload-request"
                : "unload-ack",
    tabId,
    ts,
  };
  if (typeof raw.modelId === "string") event.modelId = raw.modelId;
  if (typeof raw.targetTabId === "string") event.targetTabId = raw.targetTabId;
  if (typeof raw.requestId === "string") event.requestId = raw.requestId;
  if (typeof raw.ok === "boolean") event.ok = raw.ok;
  if (isPlainObject(raw.payload)) event.payload = raw.payload;
  return event;
}

function makeTabId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `tab_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

/** T943.2.1 - T943.2.3: Cross-tab event sync, active lease tracker, and unload handshake */
export class TabSyncClient {
  readonly tabId: string;
  private channel: MinimalBroadcastChannel | null;
  private degradedReason: string | null = null;
  private closed = false;
  private readonly onDegraded: ((reason: string) => void) | null;
  private readonly listeners = new Set<(event: TabEvent) => void>();
  private readonly remoteLeases = new Map<string, RemoteInferenceLease>();
  private readonly pendingUnloads = new Map<
    string,
    { resolve: (ok: boolean) => void; timer: ReturnType<typeof setTimeout> }
  >();
  private onUnloadRequested: (() => Promise<void> | void) | null = null;
  private readonly boundMessage: (ev: { data: unknown }) => void;

  constructor(options?: {
    tabId?: string;
    channel?: MinimalBroadcastChannel | null;
    channelFactory?: () => MinimalBroadcastChannel;
    onDegraded?: (reason: string) => void;
  }) {
    this.tabId = options?.tabId ?? makeTabId();
    this.onDegraded = options?.onDegraded ?? null;
    if (options && "channel" in options) {
      this.channel = options.channel ?? null;
      if (!this.channel) {
        this.degradedReason = "BroadcastChannel disabled";
      }
    } else if (options?.channelFactory) {
      try {
        this.channel = options.channelFactory();
      } catch (err) {
        this.channel = null;
        this.markDegraded(err);
      }
    } else if (typeof BroadcastChannel !== "undefined") {
      try {
        this.channel = new BroadcastChannel(BROADCAST_CHANNEL_NAME);
      } catch (err) {
        this.channel = null;
        this.markDegraded(err);
      }
    } else {
      this.channel = null;
      this.degradedReason = "BroadcastChannel unavailable";
    }

    this.boundMessage = (ev: { data: unknown }) => {
      const parsed = parseTabEvent(ev.data);
      if (!parsed || parsed.tabId === this.tabId) return;
      void this.handleRemoteEvent(parsed);
    };
    this.channel?.addEventListener("message", this.boundMessage);
  }

  private markDegraded(err: unknown): void {
    const msg = err instanceof Error ? `${err.name}: ${err.message}` : String(err);
    this.degradedReason = msg;
    this.onDegraded?.(msg);
  }

  isSyncAvailable(): boolean {
    return !this.closed && this.channel !== null;
  }

  getDegradedReason(): string | null {
    return this.degradedReason;
  }

  setUnloadHandler(handler: () => Promise<void> | void): void {
    this.onUnloadRequested = handler;
  }

  onEvent(listener: (event: TabEvent) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  getRemoteLeases(): RemoteInferenceLease[] {
    return [...this.remoteLeases.values()];
  }

  private emit(partial: Omit<TabEvent, "tabId" | "ts">): TabEvent {
    const event: TabEvent = {
      ...partial,
      tabId: this.tabId,
      ts: Date.now(),
    };
    if (this.closed || !this.channel) return event;
    try {
      this.channel.postMessage(event);
    } catch (err) {
      this.markDegraded(err);
      this.channel = null;
    }
    return event;
  }

  notifyModelSaved(modelId: string): TabEvent {
    return this.emit({ type: "model-saved", modelId });
  }

  notifyModelDeleted(modelId: string): TabEvent {
    return this.emit({ type: "model-deleted", modelId });
  }

  notifyHistoryUpdated(conversationId: string): TabEvent {
    return this.emit({ type: "history-updated", payload: { conversationId } });
  }

  announceInferenceActive(modelId: string): TabEvent {
    return this.emit({ type: "inference-active", modelId });
  }

  announceInferenceIdle(modelId: string): TabEvent {
    return this.emit({ type: "inference-idle", modelId });
  }

  /** T943.2.3: Ask a remote tab to unload its model and wait for unload-ack */
  requestRemoteUnload(targetTabId: string, timeoutMs = 3000): Promise<boolean> {
    if (!this.channel) return Promise.resolve(false);
    const requestId = `unload_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    return new Promise<boolean>((resolve) => {
      const timer = setTimeout(() => {
        this.pendingUnloads.delete(requestId);
        resolve(false);
      }, Math.max(10, timeoutMs));
      this.pendingUnloads.set(requestId, { resolve, timer });
      this.emit({ type: "unload-request", targetTabId, requestId });
    });
  }

  private async handleRemoteEvent(event: TabEvent): Promise<void> {
    if (event.type === "inference-active" && event.modelId) {
      this.remoteLeases.set(event.tabId, {
        tabId: event.tabId,
        modelId: event.modelId,
        ts: event.ts,
      });
    } else if (event.type === "inference-idle") {
      this.remoteLeases.delete(event.tabId);
    } else if (
      event.type === "unload-request" &&
      event.requestId &&
      (!event.targetTabId || event.targetTabId === this.tabId)
    ) {
      let ok = true;
      try {
        await this.onUnloadRequested?.();
      } catch (error) {
        console.warn(`multitab: remote unload handler failed (${String(error)}): reporting unload refusal`);
        ok = false;
      }
      this.emit({
        type: "unload-ack",
        targetTabId: event.tabId,
        requestId: event.requestId,
        ok,
      });
    } else if (event.type === "unload-ack" && event.requestId) {
      const pending = this.pendingUnloads.get(event.requestId);
      if (pending) {
        clearTimeout(pending.timer);
        this.pendingUnloads.delete(event.requestId);
        if (event.ok) this.remoteLeases.delete(event.tabId);
        pending.resolve(Boolean(event.ok));
      }
    }

    for (const listener of this.listeners) {
      listener(event);
    }
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    for (const pending of this.pendingUnloads.values()) {
      clearTimeout(pending.timer);
      pending.resolve(false);
    }
    this.pendingUnloads.clear();
    const ch = this.channel;
    this.channel = null;
    if (ch) {
      ch.removeEventListener("message", this.boundMessage);
      try {
        ch.close();
      } catch (err) {
        this.markDegraded(err);
      }
    }
  }
}

let sharedTabSync: TabSyncClient | null = null;
export function getTabSync(): TabSyncClient {
  if (!sharedTabSync) sharedTabSync = new TabSyncClient();
  return sharedTabSync;
}

/** T943.2.2: Mount active-inference multi-tab warning banner and unload handshake button */
export function mountMultiTabBannerUI(): void {
  const banner = getDomElement("multitab-banner");
  const textEl = getDomElement("multitab-banner-text");
  const unloadBtn = getDomElement("multitab-unload-btn");
  if (!banner || !textEl || !(unloadBtn instanceof HTMLButtonElement)) return;

  let activeTargetTabId: string | null = null;

  const refreshBanner = () => {
    const leases = getTabSync().getRemoteLeases();
    if (leases.length === 0) {
      activeTargetTabId = null;
      banner.hidden = true;
      return;
    }
    const primary = leases[0];
    activeTargetTabId = primary.tabId;
    textEl.textContent = `Another tab is actively running "${primary.modelId}". Unload it before loading a large model here to avoid OOM.`;
    banner.hidden = false;
    unloadBtn.disabled = false;
  };

  getTabSync().onEvent(() => {
    refreshBanner();
  });

  unloadBtn.addEventListener("click", async () => {
    if (!activeTargetTabId) return;
    unloadBtn.disabled = true;
    const ok = await getTabSync().requestRemoteUnload(activeTargetTabId, 3000);
    if (ok) {
      refreshBanner();
    } else {
      textEl.textContent = "Remote tab did not respond to unload request; close it manually if needed.";
      unloadBtn.disabled = false;
    }
  });
}

export interface MinimalLockManager {
  request(
    name: string,
    options: { mode?: "exclusive" | "shared"; ifAvailable?: boolean; signal?: AbortSignal },
    callback: (lock: { name: string } | null) => Promise<unknown> | unknown,
  ): Promise<unknown>;
}

/** T1310: Run an OPFS critical section under an exclusive browser Web Lock.
 *  Browser Web Locks are automatically released on tab crash or forced reload. */
export async function withOpfsWebLock<T>(
  resourceName: string,
  fn: () => Promise<T> | T,
  options?: {
    locks?: MinimalLockManager;
    ifAvailable?: boolean;
    signal?: AbortSignal;
  },
): Promise<{ acquired: boolean; value?: T }> {
  const manager: MinimalLockManager | undefined =
    options?.locks ?? (typeof navigator !== "undefined" ? navigator.locks : undefined);
  if (!manager || typeof manager.request !== "function") {
    return { acquired: true, value: await fn() };
  }
  const lockName = `pyodide-llm:opfs:${resourceName}`;
  let acquired = false;
  let value: T | undefined;
  await manager.request(
    lockName,
    { mode: "exclusive", ifAvailable: options?.ifAvailable, signal: options?.signal },
    async (lock) => {
      if (!lock) return;
      acquired = true;
      value = await fn();
    },
  );
  return acquired ? { acquired: true, value } : { acquired: false };
}

// T1349: Deterministic, fault-isolated pagehide cleanup coordinator for Worker, GPU, OPFS handles, and channels.
export interface PagehideCleanupDeps {
  readonly stopWorker?: () => void;
  readonly releaseGpu?: () => void;
  readonly closeOpfsHandles?: () => number | undefined;
  readonly closeChannel?: () => void;
}

export interface PagehideCleanupSummary {
  readonly ran: boolean;
  readonly workerStopped: boolean;
  readonly gpuReleased: boolean;
  readonly opfsClosedCount: number;
  readonly channelClosed: boolean;
  readonly errors: readonly string[];
}

export interface PagehideEventTargetLike {
  addEventListener(type: string, listener: () => void): void;
  removeEventListener(type: string, listener: () => void): void;
}

export function createPagehideCleanup(deps: PagehideCleanupDeps): {
  run: () => PagehideCleanupSummary;
  attach: (target?: PagehideEventTargetLike) => () => void;
} {
  let executed = false;
  let lastSummary: PagehideCleanupSummary = {
    ran: false,
    workerStopped: false,
    gpuReleased: false,
    opfsClosedCount: 0,
    channelClosed: false,
    errors: [],
  };

  const run = (): PagehideCleanupSummary => {
    if (executed) return lastSummary;
    executed = true;
    const errors: string[] = [];
    let gpuReleased = false;
    let opfsClosedCount = 0;
    let workerStopped = false;
    let channelClosed = false;

    if (deps.releaseGpu) {
      try {
        deps.releaseGpu();
        gpuReleased = true;
      } catch (error) {
        const msg = `gpu: ${String(error)}`;
        console.warn(`pagehide cleanup failed (${msg})`);
        errors.push(msg);
      }
    }
    if (deps.closeOpfsHandles) {
      try {
        const count = deps.closeOpfsHandles();
        opfsClosedCount = typeof count === "number" && Number.isFinite(count) ? count : 0;
      } catch (error) {
        const msg = `opfs: ${String(error)}`;
        console.warn(`pagehide cleanup failed (${msg})`);
        errors.push(msg);
      }
    }
    if (deps.stopWorker) {
      try {
        deps.stopWorker();
        workerStopped = true;
      } catch (error) {
        const msg = `worker: ${String(error)}`;
        console.warn(`pagehide cleanup failed (${msg})`);
        errors.push(msg);
      }
    }
    if (deps.closeChannel) {
      try {
        deps.closeChannel();
        channelClosed = true;
      } catch (error) {
        const msg = `channel: ${String(error)}`;
        console.warn(`pagehide cleanup failed (${msg})`);
        errors.push(msg);
      }
    }

    lastSummary = {
      ran: true,
      workerStopped,
      gpuReleased,
      opfsClosedCount,
      channelClosed,
      errors,
    };
    return lastSummary;
  };

  const attach = (target?: PagehideEventTargetLike): (() => void) => {
    const win = target ?? (typeof window !== "undefined" ? window : undefined);
    if (!win) return () => {};
    const onPagehide = () => {
      run();
    };
    win.addEventListener("pagehide", onPagehide);
    return () => {
      win.removeEventListener("pagehide", onPagehide);
    };
  };

  return { run, attach };
}
