// src/page/wake-guard.ts (T953.1.2, T953.1.3): Reference-counted Screen Wake Lock guard for chat model download,
// conversion, and long text generation with automatic visibilitychange re-acquisition and safe fallback.

export type WakeReason = "load" | "convert" | "generate";

export type WakeDocumentLike = {
  visibilityState: DocumentVisibilityState;
  addEventListener(type: "visibilitychange", listener: () => void): void;
  removeEventListener?(type: "visibilitychange", listener: () => void): void;
};

export type WakeLockSentinelLike = {
  release?(): Promise<void>;
  addEventListener?(type: "release", listener: () => void): void;
};

export type WakeNavigatorLike = {
  wakeLock?: {
    request(type: "screen"): Promise<WakeLockSentinelLike>;
  };
} | undefined;

export type ChatWakeGuard = {
  /** Hold the Screen Wake Lock for `reason` (e.g. "load", "convert", "generate"). */
  acquire(reason: WakeReason): void;
  /** Release `reason`; drops the underlying Wake Lock once no active reasons remain. */
  release(reason: WakeReason): void;
  /** Release all active reasons and drop the held Wake Lock immediately. */
  releaseAll(): void;
  /** Compatibility alias for `acquire("load")`. */
  start(): void;
  /** Compatibility alias for `release("load")`. */
  stop(): void;
  /** Active reasons currently requesting a wake lock. */
  activeReasons(): WakeReason[];
  /** True when at least one reason is active. */
  isActive(): boolean;
  /** True when an underlying WakeLockSentinel is currently held. */
  held(): boolean;
  /** True when the browser exposes `navigator.wakeLock.request`. */
  supported(): boolean;
  /** Remove visibilitychange listener and release the held lock. */
  dispose(): void;
};

/** Create a leak-free, multi-reason Screen Wake Lock guard for the chat page. */
export function createChatWakeGuard({
  document,
  navigator,
}: {
  document: WakeDocumentLike;
  navigator: WakeNavigatorLike;
}): ChatWakeGuard {
  const reasons = new Set<WakeReason>();
  let lock: WakeLockSentinelLike | undefined;
  let asking = false;
  let disposed = false;

  const supported = () => typeof navigator?.wakeLock?.request === "function";

  async function requestLock(): Promise<void> {
    if (disposed || reasons.size === 0 || asking || lock || document.visibilityState !== "visible") return;
    const wl = navigator?.wakeLock;
    if (!wl || typeof wl.request !== "function") return;
    asking = true;
    try {
      const got = await wl.request("screen");
      if (disposed || reasons.size === 0) {
        // Released while request was in flight: drop immediately to avoid leaking the sentinel.
        got.release?.().catch?.(() => {});
        return;
      }
      lock = got;
      got.addEventListener?.("release", () => {
        if (lock === got) lock = undefined;
      });
    } catch {
      // Refused by battery saver, policy, or background state: continue safely without wake lock.
    } finally {
      asking = false;
    }
  }

  function dropLock(): void {
    const heldLock = lock;
    lock = undefined;
    heldLock?.release?.().catch?.(() => {});
  }

  function onVisibilityChange(): void {
    if (disposed || reasons.size === 0) return;
    if (document.visibilityState === "hidden") {
      // Browser releases Screen Wake Lock automatically on hide.
      lock = undefined;
    } else if (document.visibilityState === "visible") {
      void requestLock();
    }
  }

  document.addEventListener("visibilitychange", onVisibilityChange);

  const acquire = (reason: WakeReason) => {
    if (disposed) return;
    reasons.add(reason);
    void requestLock();
  };

  const release = (reason: WakeReason) => {
    reasons.delete(reason);
    if (reasons.size === 0) dropLock();
  };

  const releaseAll = () => {
    reasons.clear();
    dropLock();
  };

  return {
    acquire,
    release,
    releaseAll,
    start: () => acquire("load"),
    stop: () => release("load"),
    activeReasons: () => [...reasons],
    isActive: () => reasons.size > 0,
    held: () => lock !== undefined,
    supported,
    dispose() {
      disposed = true;
      releaseAll();
      document.removeEventListener?.("visibilitychange", onVisibilityChange);
    },
  };
}
