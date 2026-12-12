// tests/unit/browser-compat-broadcast-channel.test.ts (T2776):
// Cross-browser compatibility tests for BroadcastChannel multi-tab sync & message ordering.

import { describe, expect, it } from "vitest";
import {
  type MinimalBroadcastChannel,
  parseTabEvent,
  type TabEvent,
  TabSyncClient,
} from "../../src/page/multitab-sync.ts";

function makeInMemoryBus(): () => MinimalBroadcastChannel {
  const listeners = new Set<(ev: { data: unknown }) => void>();
  return () => {
    const own = new Set<(ev: { data: unknown }) => void>();
    return {
      postMessage(message: unknown) {
        const snapshot = structuredClone(message);
        for (const fn of listeners) {
          if (!own.has(fn)) fn({ data: snapshot });
        }
      },
      addEventListener(_type, listener) {
        own.add(listener);
        listeners.add(listener);
      },
      removeEventListener(_type, listener) {
        own.delete(listener);
        listeners.delete(listener);
      },
      close() {
        for (const fn of own) listeners.delete(fn);
        own.clear();
      },
    };
  };
}

describe("Cross-browser BroadcastChannel multi-tab sync & ordering (T2776)", () => {
  it("preserves FIFO event ordering across tabs and ignores self-originated events", () => {
    const factory = makeInMemoryBus();
    const tabA = new TabSyncClient({ tabId: "tab-a", channelFactory: factory });
    const tabB = new TabSyncClient({ tabId: "tab-b", channelFactory: factory });
    const receivedByB: TabEvent[] = [];
    const receivedByA: TabEvent[] = [];
    tabB.onEvent((e) => receivedByB.push(e));
    tabA.onEvent((e) => receivedByA.push(e));

    tabA.announceInferenceActive("org/model-1");
    tabA.notifyHistoryUpdated("conv-1");
    tabA.announceInferenceIdle("org/model-1");

    expect(receivedByB.map((e) => e.type)).toEqual([
      "inference-active",
      "history-updated",
      "inference-idle",
    ]);
    expect(receivedByA).toEqual([]);
    tabA.close();
    tabB.close();
  });

  it("rejects malformed or unknown payloads in parseTabEvent", () => {
    expect(parseTabEvent(null)).toBeNull();
    expect(parseTabEvent({ type: "unknown-kind", tabId: "t1", ts: 1 })).toBeNull();
    expect(parseTabEvent({ type: "history-updated", tabId: "", ts: 1 })).toBeNull();
    expect(parseTabEvent({ type: "history-updated", tabId: "t1", ts: Number.NaN })).toBeNull();
  });

  it("degrades gracefully when BroadcastChannel constructor throws SecurityError", () => {
    const degraded: string[] = [];
    const client = new TabSyncClient({
      tabId: "tab-sec",
      channelFactory: () => {
        throw new DOMException("blocked", "SecurityError");
      },
      onDegraded: (reason) => degraded.push(reason),
    });
    expect(degraded.length).toBe(1);
    expect(() => client.notifyHistoryUpdated("conv-1")).not.toThrow();
    client.close();
  });
});
