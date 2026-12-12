// tests/unit/history-schema-merge.test.ts (T1317): Schema validation for exported
// conversation history JSON and duplicate-safe merge tests on import.
import { describe, expect, it } from "vitest";
import {
  type PersistedThread,
  ThreadStore,
  createMemoryHistoryBackend,
  mergeHistoryThreads,
  parseHistoryJson,
  serializeHistoryJson,
} from "../../src/page/history.ts";

function makeThread(
  id: string,
  title: string,
  updatedAt: string,
  messages: PersistedThread["messages"],
): PersistedThread {
  return {
    id,
    title,
    created_at: "2026-12-01T00:00:00.000Z",
    updated_at: updatedAt,
    model_id: "qwen2.5-0.5b",
    messages,
  };
}

describe("History export JSON schema validation (T1317)", () => {
  it("round-trips valid v1 history JSON preserving threads, metadata, and active_thread_id", () => {
    const t1 = makeThread("t-1", "First chat", "2026-12-10T10:00:00.000Z", [
      { role: "user", content: "Hello", timestamp: "2026-12-10T09:59:00.000Z" },
      {
        role: "assistant",
        content: "Hi there!",
        timestamp: "2026-12-10T10:00:00.000Z",
        model_id: "qwen2.5-0.5b",
        meta: { tokensPerSec: 18.4 },
      },
    ]);
    const raw = serializeHistoryJson([t1], "t-1", "2026-12-10T10:01:00.000Z");
    const parsed = parseHistoryJson(raw);
    expect(parsed.schema_version).toBe(1);
    expect(parsed.active_thread_id).toBe("t-1");
    expect(parsed.threads).toHaveLength(1);
    expect(parsed.threads[0].messages[1].meta).toEqual({ tokensPerSec: 18.4 });
  });

  it("rejects malformed JSON, unsupported schema versions, duplicate IDs, and dangling active_thread_id", () => {
    expect(() => parseHistoryJson("")).toThrow(/non-empty string/);
    expect(() => parseHistoryJson("{bad json")).toThrow(/invalid history JSON/);
    expect(() => parseHistoryJson("[]")).toThrow(/must be an object/);
    expect(() =>
      parseHistoryJson(JSON.stringify({ schema_version: 99, exported_at: "2026-12-10T00:00:00Z", threads: [] })),
    ).toThrow(/unsupported schema_version/);

    const t1 = makeThread("dup", "A", "2026-12-10T00:00:00Z", []);
    expect(() =>
      parseHistoryJson(
        JSON.stringify({ schema_version: 1, exported_at: "2026-12-10T00:00:00Z", threads: [t1, t1] }),
      ),
    ).toThrow(/duplicate thread id/);

    expect(() =>
      parseHistoryJson(
        JSON.stringify({
          schema_version: 1,
          exported_at: "2026-12-10T00:00:00Z",
          active_thread_id: "missing-id",
          threads: [t1],
        }),
      ),
    ).toThrow(/not found in threads/);

    expect(() =>
      parseHistoryJson(
        JSON.stringify({
          schema_version: 1,
          exported_at: "2026-12-10T00:00:00Z",
          threads: [
            {
              ...t1,
              messages: [{ role: "invalid_role", content: "x", timestamp: "2026-12-10T00:00:00Z" }],
            },
          ],
        }),
      ),
    ).toThrow(/invalid role/);
  });
});

describe("History import duplicate-safe merge (T1317)", () => {
  it("skips identical re-imported threads with zero message duplication", () => {
    const t1 = makeThread("t-1", "Chat 1", "2026-12-10T10:00:00.000Z", [
      { role: "user", content: "Q1", timestamp: "2026-12-10T09:59:00.000Z" },
      { role: "assistant", content: "A1", timestamp: "2026-12-10T10:00:00.000Z" },
    ]);
    const res = mergeHistoryThreads([t1], [t1]);
    expect(res.addedCount).toBe(0);
    expect(res.updatedCount).toBe(0);
    expect(res.skippedCount).toBe(1);
    expect(res.merged).toHaveLength(1);
    expect(res.merged[0].messages).toHaveLength(2);
  });

  it("merges overlapping threads without duplicating shared messages and adds new threads", async () => {
    const existingT1 = makeThread("t-1", "Old Title", "2026-12-10T10:00:00.000Z", [
      { role: "user", content: "Q1", timestamp: "2026-12-10T09:59:00.000Z" },
      { role: "assistant", content: "A1", timestamp: "2026-12-10T10:00:00.000Z" },
    ]);
    const existingOnly = makeThread("t-local", "Local Only", "2026-12-09T08:00:00.000Z", [
      { role: "user", content: "Local", timestamp: "2026-12-09T08:00:00.000Z" },
    ]);

    const store = new ThreadStore(createMemoryHistoryBackend());
    await store.importJson(serializeHistoryJson([existingT1, existingOnly], "t-1"));

    const incomingT1 = makeThread("t-1", "Updated Title", "2026-12-10T10:05:00.000Z", [
      { role: "user", content: "Q1", timestamp: "2026-12-10T09:59:00.000Z" },
      { role: "assistant", content: "A1", timestamp: "2026-12-10T10:00:00.000Z" },
      { role: "user", content: "Q2", timestamp: "2026-12-10T10:04:00.000Z" },
      { role: "assistant", content: "A2", timestamp: "2026-12-10T10:05:00.000Z" },
    ]);
    const incomingNew = makeThread("t-new", "New From Backup", "2026-12-11T12:00:00.000Z", [
      { role: "user", content: "Backup", timestamp: "2026-12-11T12:00:00.000Z" },
    ]);

    const merged = await store.mergeJson(serializeHistoryJson([incomingT1, incomingNew], "t-new"));
    expect(merged.addedCount).toBe(1);
    expect(merged.updatedCount).toBe(1);
    expect(merged.skippedCount).toBe(0);
    expect(store.threads.value.map((t) => t.id)).toEqual(["t-new", "t-1", "t-local"]);

    const mergedT1 = store.threads.value.find((t) => t.id === "t-1");
    expect(mergedT1?.title).toBe("Updated Title");
    expect(mergedT1?.messages.map((m) => m.content)).toEqual(["Q1", "A1", "Q2", "A2"]);
  });
});
