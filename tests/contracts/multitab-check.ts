// tests/contracts/multitab-check.ts (T943.3.1 & T943.3.2): verify Web Locks contention/timeout,
// non-Web-Locks fallback queue, BroadcastChannel sync, active lease banner, and unload handshake.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  FallbackLockCoordinator,
  LockTimeoutError,
  OPFS_GC_LOCK,
  opfsWriteLockName,
  withExclusiveLock,
  withOpfsGcLock,
  withOpfsWriteLock,
} from "../../src/page/multitab-locks.ts";
import {
  type MinimalBroadcastChannel,
  type TabEvent,
  TabSyncClient,
} from "../../src/page/multitab-sync.ts";

// 1. Canonical lock names match Python contract
assert.equal(opfsWriteLockName("Qwen/Qwen2.5 0.5B"), "pyodide-llm:opfs-write:Qwen/Qwen2.5_0.5B");
assert.equal(OPFS_GC_LOCK, "pyodide-llm:opfs-gc");

// 2. FallbackLockCoordinator: serialization, waiting, and timeout when navigator.locks is absent
const fallback = new FallbackLockCoordinator();
const order: string[] = [];
let releaseFirst: (() => void) | null = null;
const firstReady = new Promise<void>((resolve) => {
  releaseFirst = resolve;
});

const p1 = withOpfsWriteLock(
  "gemma-3-1b",
  async () => {
    order.push("p1-start");
    await firstReady;
    order.push("p1-end");
    return "first";
  },
  { locksApi: null, fallbackCoordinator: fallback, timeoutMs: 1000 },
);

// Contending caller with short timeout rejects with LockTimeoutError
await assert.rejects(
  withOpfsWriteLock("gemma-3-1b", () => "never", {
    locksApi: null,
    fallbackCoordinator: fallback,
    timeoutMs: 25,
  }),
  LockTimeoutError,
);

// Waiting caller succeeds once p1 finishes
const p2 = withOpfsWriteLock(
  "gemma-3-1b",
  () => {
    order.push("p2-ran");
    return "second";
  },
  { locksApi: null, fallbackCoordinator: fallback, timeoutMs: 1000 },
);

const triggerRelease = releaseFirst as (() => void) | null;
if (triggerRelease) triggerRelease();
assert.equal(await p1, "first");
assert.equal(await p2, "second");
assert.deepEqual(order, ["p1-start", "p1-end", "p2-ran"]);

// 3. Mock Web Locks API path (including AbortSignal timeout)
const mockLocks = {
  async request<T>(
    name: string,
    options: { mode?: "exclusive" | "shared"; signal?: AbortSignal },
    cb: (lock: { name: string } | null) => Promise<T> | T,
  ): Promise<T> {
    if (name === OPFS_GC_LOCK) {
      return await cb({ name });
    }
    return await new Promise<T>((_resolve, reject) => {
      options.signal?.addEventListener("abort", () => reject(new Error("aborted")));
    });
  },
};

assert.equal(
  await withOpfsGcLock(() => "gc-ok", { locksApi: mockLocks, timeoutMs: 500 }),
  "gc-ok",
);
await assert.rejects(
  withExclusiveLock("pyodide-llm:active-inference", () => "nope", {
    locksApi: mockLocks,
    timeoutMs: 25,
  }),
  LockTimeoutError,
);

// 4. BroadcastChannel cross-tab sync & unload-request / unload-ack handshake
class InMemoryBus {
  private readonly peers = new Set<InMemoryChannel>();
  create(): InMemoryChannel {
    const ch = new InMemoryChannel(this);
    this.peers.add(ch);
    return ch;
  }
  broadcast(sender: InMemoryChannel, data: unknown): void {
    for (const peer of this.peers) {
      if (peer !== sender) peer.deliver(data);
    }
  }
  remove(ch: InMemoryChannel): void {
    this.peers.delete(ch);
  }
}

class InMemoryChannel implements MinimalBroadcastChannel {
  private readonly listeners = new Set<(ev: { data: unknown }) => void>();
  private readonly bus: InMemoryBus;
  constructor(bus: InMemoryBus) {
    this.bus = bus;
  }
  postMessage(message: unknown): void {
    this.bus.broadcast(this, message);
  }
  addEventListener(_type: "message", listener: (ev: { data: unknown }) => void): void {
    this.listeners.add(listener);
  }
  removeEventListener(_type: "message", listener: (ev: { data: unknown }) => void): void {
    this.listeners.delete(listener);
  }
  deliver(data: unknown): void {
    for (const fn of this.listeners) fn({ data });
  }
  close(): void {
    this.bus.remove(this);
    this.listeners.clear();
  }
}

const bus = new InMemoryBus();
const tabA = new TabSyncClient({ tabId: "tab-a", channel: bus.create() });
const tabB = new TabSyncClient({ tabId: "tab-b", channel: bus.create() });

const receivedByB: TabEvent[] = [];
tabB.onEvent((ev) => receivedByB.push(ev));

let unloadedA = false;
tabA.setUnloadHandler(() => {
  unloadedA = true;
});

tabA.notifyModelSaved("gemma-3-1b");
tabA.announceInferenceActive("gemma-3-27b");
assert.equal(receivedByB.length, 2);
assert.equal(tabB.getRemoteLeases().length, 1);
assert.equal(tabB.getRemoteLeases()[0].modelId, "gemma-3-27b");

const ack = await tabB.requestRemoteUnload("tab-a", 1000);
assert.equal(ack, true);
assert.equal(unloadedA, true);
assert.equal(tabB.getRemoteLeases().length, 0);

tabA.close();
tabB.close();

// 5. index.html contains multi-tab warning banner hooks
const html = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
for (const hook of [
  'id="multitab-banner"',
  'id="multitab-banner-text"',
  'id="multitab-unload-btn"',
]) {
  assert.ok(html.includes(hook), `index.html missing ${hook}`);
}

console.log("multitab-check OK");
