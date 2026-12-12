import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  buildDecideWorkerRequest,
  formatBatchCsv,
  formatBatchJson,
} from "../../src/page/decide-runtime.ts";

describe("T2935: Python/TS boundary audit for decide.tsx / decide-runtime.ts", () => {
  it("builds deterministic Worker RPC requests and formats CSV/JSON batch output", () => {
    const req = buildDecideWorkerRequest(
      "req-1",
      "qwen3-0.6b",
      {
        context: "Sample text",
        questions: [{ name: "ok", type: "boolean", prompt: "Is it valid?" }],
      },
      { headKind: "joint", temperature: 0.01, enforceSchema: true },
    );
    expect(req.type).toBe("decide");
    expect(req.headKind).toBe("joint");
    expect(req.temperature).toBe(0.05);
    expect(req.record.questions).toHaveLength(1);

    const summary = {
      totalLines: 1,
      evaluatedCount: 1,
      errorCount: 0,
      cancelled: false,
      avgConfidence: 0.95,
      avgLatencyMs: 12,
      totalLatencyMs: 12,
      choiceDistribution: { ok: { true: 1 } },
      results: [
        {
          line: 1,
          latencyMs: 12,
          confidence: 0.95,
          questions: [{ name: "ok", type: "boolean", answer: "true", confidence: 0.95, options: ["true", "false"], probabilities: [0.95, 0.05], valid: true }],
        },
      ],
      errors: [],
    };
    const csv = formatBatchCsv(summary);
    expect(csv).toContain("ok");
    const json = formatBatchJson(summary);
    expect(JSON.parse(json).evaluatedCount).toBe(1);
  });

  it("verifies decide.tsx has no valibot and both files are classified and free of any/ts-ignore", () => {
    const doc = readFileSync("docs/notes/python-ts-boundary.md", "utf-8");
    const decideTsx = readFileSync("src/page/decide.tsx", "utf-8");
    expect(decideTsx).not.toContain("valibot");

    for (const rel of ["src/page/decide.tsx", "src/page/decide-runtime.ts"]) {
      expect(doc).toContain(`\`${rel}\``);
      const src = readFileSync(rel, "utf-8");
      const code = src.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/[^\n]*/g, "");
      expect(code).not.toMatch(/(?::\s*any\b|\bas\s+any\b|<any>)/);
      expect(src).not.toMatch(/@ts-ignore|@ts-expect-error/);
    }
  });
});
