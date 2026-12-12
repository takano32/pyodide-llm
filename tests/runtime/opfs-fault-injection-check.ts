// tests/runtime/opfs-fault-injection-check.ts (T1308):
// Mock OPFS fault-injection unit suite covering corrupted files, permission errors,
// SyncAccessHandle lock contention, and quota-full rollback without needing a real browser.
import assert from "node:assert/strict";
import {
  ensureOpfsSpace,
  isQuotaExceededError,
  isSyncAccessLockContentionError,
  opfs,
  opfsOpens,
  rollbackOnQuotaExceeded,
  storageRefusedMessage,
  validatePartialProgress,
} from "../../src/runtime/kept/opfs.ts";
import type { EvictionCandidate } from "../../src/runtime/kept/opfs.ts";

class MockFileHandle {
  readonly kind = "file" as const;
  name: string;
  private content: Uint8Array;
  private fault: Error | null;

  constructor(name: string, content: Uint8Array | string, fault: Error | null = null) {
    this.name = name;
    this.content = typeof content === "string" ? new TextEncoder().encode(content) : content;
    this.fault = fault;
  }

  async getFile(): Promise<Blob & { name: string; size: number; text(): Promise<string> }> {
    if (this.fault) throw this.fault;
    const bytes = new Uint8Array(this.content);
    const blob = new Blob([bytes]);
    return Object.assign(blob, {
      name: this.name,
      size: bytes.byteLength,
      text: async () => new TextDecoder().decode(bytes),
    });
  }
}

class MockDirectoryHandle {
  readonly kind = "directory" as const;
  name: string;
  private entriesMap = new Map<string, MockDirectoryHandle | MockFileHandle>();
  private faultOnAccess: Error | null;

  constructor(name: string, faultOnAccess: Error | null = null) {
    this.name = name;
    this.faultOnAccess = faultOnAccess;
  }

  setEntry(entry: MockDirectoryHandle | MockFileHandle): void {
    this.entriesMap.set(entry.name, entry);
  }

  hasEntry(name: string): boolean {
    return this.entriesMap.has(name);
  }

  async getDirectoryHandle(name: string, opts?: { create?: boolean }): Promise<MockDirectoryHandle> {
    if (this.faultOnAccess) throw this.faultOnAccess;
    const existing = this.entriesMap.get(name);
    if (existing instanceof MockDirectoryHandle) return existing;
    if (opts?.create) {
      const created = new MockDirectoryHandle(name);
      this.entriesMap.set(name, created);
      return created;
    }
    throw Object.assign(new Error(`Directory not found: ${name}`), { name: "NotFoundError" });
  }

  async getFileHandle(name: string, opts?: { create?: boolean }): Promise<MockFileHandle> {
    if (this.faultOnAccess) throw this.faultOnAccess;
    const existing = this.entriesMap.get(name);
    if (existing instanceof MockFileHandle) return existing;
    if (opts?.create) {
      const created = new MockFileHandle(name, new Uint8Array(0));
      this.entriesMap.set(name, created);
      return created;
    }
    throw Object.assign(new Error(`File not found: ${name}`), { name: "NotFoundError" });
  }

  async removeEntry(name: string): Promise<void> {
    if (this.faultOnAccess) throw this.faultOnAccess;
    if (!this.entriesMap.delete(name)) {
      throw Object.assign(new Error(`Entry not found: ${name}`), { name: "NotFoundError" });
    }
  }

  async *entries(): AsyncGenerator<[string, MockDirectoryHandle | MockFileHandle]> {
    if (this.faultOnAccess) throw this.faultOnAccess;
    for (const pair of this.entriesMap.entries()) {
      yield pair;
    }
  }

  async *values(): AsyncGenerator<MockDirectoryHandle | MockFileHandle> {
    if (this.faultOnAccess) throw this.faultOnAccess;
    for (const val of this.entriesMap.values()) {
      yield val;
    }
  }
}

function installMockStorage(getDirectory: () => Promise<MockDirectoryHandle>): () => void {
  const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: { storage: { getDirectory } },
  });
  return () => {
    if (prevDesc) Object.defineProperty(globalThis, "navigator", prevDesc);
  };
}

// 1. Permission error (SecurityError / NotAllowedError) -> opfsOpens() is false, opfs.list() returns []
{
  const permErr = Object.assign(new Error("OPFS access denied in private mode"), { name: "SecurityError" });
  const restore = installMockStorage(async () => {
    throw permErr;
  });
  try {
    assert.equal(await opfsOpens(), false);
    assert.deepEqual(await opfs.list(), []);
    assert.equal(await opfs.open("any-model"), undefined);
  } finally {
    restore();
  }
}

// 2. Corrupted files (malformed JSON, unreadable blob, truncated partial progress)
{
  const root = new MockDirectoryHandle("root");
  const converted = new MockDirectoryHandle("converted-v1");
  root.setEntry(converted);

  // Corrupt JSON metadata entry
  const corruptDir = new MockDirectoryHandle("corrupt-model");
  corruptDir.setEntry(new MockFileHandle("meta.json", "{truncated-json"));
  corruptDir.setEntry(new MockFileHandle("model.bin", new Uint8Array(16)));
  converted.setEntry(corruptDir);

  // Unreadable file entry (NotReadableError)
  const unreadableDir = new MockDirectoryHandle("unreadable-model");
  const readErr = Object.assign(new Error("disk read failure"), { name: "NotReadableError" });
  unreadableDir.setEntry(new MockFileHandle("meta.json", "{}", readErr));
  converted.setEntry(unreadableDir);

  const restore = installMockStorage(async () => root);
  try {
    assert.equal(await opfsOpens(), true);
    const listed = await opfs.list();
    assert.deepEqual(listed, [], "corrupt and unreadable entries must be skipped cleanly");
    assert.equal(await opfs.open("corrupt-model"), undefined);
    assert.equal(await opfs.open("unreadable-model"), undefined);
  } finally {
    restore();
  }

  // Truncated partial progress detection
  const validPartial = validatePartialProgress(
    {
      repo: "org/model",
      revision: "a".repeat(40),
      dtype: "q4_k",
      converter: 1,
      writtenBytes: 4096,
      totalBytes: 8192,
      doneTensors: ["tok_embeddings.weight"],
      updatedAt: Date.now(),
    },
    1024, // actual file smaller than writtenBytes -> truncated
  );
  assert.equal(validPartial, false, "truncated model.bin must fail partial progress validation");
}

// 3. SyncAccessHandle lock contention detection
{
  const lockErr = Object.assign(new Error("Access Handles cannot be created if there is another open"), {
    name: "NoModificationAllowedError",
  });
  assert.equal(isSyncAccessLockContentionError(lockErr), true);
  assert.equal(isSyncAccessLockContentionError(new Error("unrelated")), false);
}

// 4. QuotaExceededError mid-write rollback + LRU eviction retry + exhausted-quota refusal message
{
  const quotaErr = Object.assign(new Error("Quota exceeded"), { name: "QuotaExceededError" });
  assert.equal(isQuotaExceededError(quotaErr), true);

  let removedName = "";
  const MiB = 1024 * 1024;
  const rb = await rollbackOnQuotaExceeded("half-written-model", 300 * MiB, quotaErr, {
    removePartial: async (name) => {
      removedName = name;
    },
    listKept: async () => [{ name: "stale", bytes: 300 * MiB, saved: 10 }],
  });
  assert.equal(rb.isQuota, true);
  assert.equal(rb.rolledBack, true);
  assert.equal(removedName, "half-written-model");
  assert.equal(rb.suggestedEvictions.length, 1);

  const cached = new Map<string, EvictionCandidate>([
    ["active", { name: "active", bytes: 400 * MiB, saved: 100 }],
    ["stale", { name: "stale", bytes: 300 * MiB, saved: 10 }],
  ]);
  const quota = 600 * MiB;
  const usage = () => [...cached.values()].reduce((s, c) => s + c.bytes, 0);

  const okRetry = await ensureOpfsSpace(150 * MiB, {
    protect: ["active"],
    headroomBytes: 0,
    estimate: async () => ({ quota, usage: usage() }),
    listKept: async () => [...cached.values()],
    removeEntry: async (name) => {
      cached.delete(name);
    },
  });
  assert.equal(okRetry.ok, true);
  assert.deepEqual(okRetry.evicted, ["stale"]);
  assert.equal(cached.has("active"), true);

  const msg = storageRefusedMessage(quotaErr, { candidates: [...cached.values()], neededBytes: 500 * MiB, protect: ["active"] });
  assert.ok(msg.length > 0, "quota refusal message must be non-empty");
}

console.log("opfs-fault-injection-check: ok (permission, corruption, lock contention, quota rollback)");
