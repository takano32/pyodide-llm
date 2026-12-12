import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { BranchSession, DEFAULT_SYSTEM_TEMPLATES } from "../../src/page/branches.ts";
import {
  type CompareRunResult,
  formatComparisonMarkdown,
  formatSpeedBadge,
} from "../../src/page/compare.ts";
import {
  createMemoryHistoryBackend,
  parseHistoryJson,
  ThreadStore,
} from "../../src/page/history.ts";

describe("T2930: Python/TS boundary audit for branches.ts / history.ts / compare.ts", () => {
  it("supports deterministic branching and default templates in branches.ts", () => {
    expect(DEFAULT_SYSTEM_TEMPLATES.length).toBeGreaterThan(0);
    const session = new BranchSession();
    const u1 = session.addMessage(null, "user", "hello");
    const a1 = session.addMessage(u1.id, "assistant", "answer-1");
    const a2 = session.editOrRegenerate(a1.id, "answer-2");
    expect(a1.id).not.toBe(a2.id);
    expect(session.getSiblingInfo(a2.id)).toEqual({ index: 2, total: 2 });
  });

  it("round-trips ThreadStore history via memory backend and rejects invalid JSON", async () => {
    const store = new ThreadStore(createMemoryHistoryBackend());
    await store.createThread("Test chat");
    await store.appendMessage("user", "Hi");
    await store.appendMessage("assistant", "Hello!");

    const serialized = store.exportJson();
    const parsed = parseHistoryJson(serialized);
    expect(parsed.threads.length).toBeGreaterThanOrEqual(1);
    expect(parsed.threads[0]?.messages).toHaveLength(2);
    expect(() => parseHistoryJson("{bad")).toThrow();
  });

  it("formats speed badges and markdown comparison snapshots cleanly in compare.ts", () => {
    const a: CompareRunResult = {
      label: "Model A",
      status: "ok",
      output: "Answer A",
      metrics: { tokPerSec: 40, ttftMs: 50, memoryMb: 512, tokens: 20 },
    };
    const b: CompareRunResult = {
      label: "Model B",
      status: "ok",
      output: "Answer B",
      metrics: { tokPerSec: 20, ttftMs: 90, memoryMb: 640, tokens: 20 },
    };
    const badge = formatSpeedBadge(a, b);
    expect(badge.length).toBeGreaterThan(0);
    const md = formatComparisonMarkdown({ prompt: "Compare", a, b, badge });
    expect(md).toContain("Model A");
    expect(md).toContain("Model B");
  });

  it("verifies branches.ts / history.ts / compare.ts are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    for (const rel of ["src/page/branches.ts", "src/page/history.ts", "src/page/compare.ts"]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
