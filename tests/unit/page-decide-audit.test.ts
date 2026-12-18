// tests/unit/page-decide-audit.test.ts (T2021):
// Audit and contract tests for src/page/decide.tsx, src/page/decide-runtime.ts, and src/styles/decide.css
// covering mobile 375px layout, lazy-load boundary, a11y, i18n, strict TS cleanliness, and batch/local scoring.
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  buildDecideWorkerRequest,
  type DecideQuestionInput,
  evaluateDecisionLocal,
  evaluateJsonlBatchClient,
  formatBatchCsv,
  formatBatchJson,
} from "../../src/page/decide-runtime.ts";

const ROOT = process.cwd();
const DECIDE_TSX = fs.readFileSync(path.resolve(ROOT, "src/page/decide.tsx"), "utf8");
const DECIDE_RUNTIME_TS = fs.readFileSync(path.resolve(ROOT, "src/page/decide-runtime.ts"), "utf8");
const DECIDE_CSS = fs.readFileSync(path.resolve(ROOT, "src/styles/decide.css"), "utf8");

function stripComments(text: string): string {
  return text
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .split("\n")
    .map((line) => {
      const idx = line.indexOf("//");
      return idx >= 0 ? line.slice(0, idx) : line;
    })
    .join("\n");
}

describe("page/decide.tsx static audit (T2021)", () => {
  it("enforces lazy-load boundary, XSS safety, i18n mount, a11y semantics, and strict TS cleanliness", () => {
    for (const [name, raw] of [
      ["src/page/decide.tsx", DECIDE_TSX],
      ["src/page/decide-runtime.ts", DECIDE_RUNTIME_TS],
    ] as const) {
      const code = stripComments(raw);
      // Lazy-load boundary: no eager imports of heavy runtime worker/forward/gpu/pyodide modules
      expect(code, name).not.toMatch(/from\s+["'][^"']*runtime\/(?:worker|forward|gpu|pyodide)/);
      // XSS safety
      expect(code, name).not.toMatch(/\b(dangerouslySetInnerHTML|innerHTML|outerHTML|document\.write|eval)\b/);
      // Strict TS guardrails: zero any, zero @ts-ignore/@ts-expect-error, zero `as Type` casts
      expect(code, name).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(raw, name).not.toMatch(/@ts-(?:ignore|expect-error)/);
      expect(code, name).not.toMatch(/\bas\s+[A-Z]\w*/);
    }

    // i18n toggle mounted into header
    expect(DECIDE_TSX).toMatch(/import\s*\{[^}]*\bmountLocaleToggle\b[^}]*\bt\b[^}]*\}\s*from\s*"\.\/i18n\.ts";/);
    expect(DECIDE_TSX).toContain('mountLocaleToggle(document.querySelector("header"));');

    // Semantic a11y controls: form, labels, output, details/summary, explicit button types
    expect(DECIDE_TSX).toContain('<form\n        id="decide-form"');
    expect(DECIDE_TSX).toContain('<label class="toggle-row" for="enforce-schema">');
    expect(DECIDE_TSX).toContain('<output id="decide-temperature-value">');
    expect(DECIDE_TSX).toContain('<summary>{t("decide.compiledSchema")}</summary>');
    expect(DECIDE_TSX).toContain('type="submit"');
    expect(DECIDE_TSX).toContain('type="button"');
  });

  it("decide.css satisfies 375px mobile responsive and focus-visible a11y invariants", () => {
    expect(DECIDE_CSS).toContain("box-sizing: border-box");
    expect(DECIDE_CSS).toContain("max-width: 100%");
    expect(DECIDE_CSS).toContain("flex-wrap: wrap");
    expect(DECIDE_CSS).toContain("min-width: 0");
    expect(DECIDE_CSS).toContain("overflow-x: auto");
    expect(DECIDE_CSS).toContain("@media (max-width: 480px)");
    expect(DECIDE_CSS).toContain(":focus-visible");
  });
});

describe("page/decide-runtime.ts behavior & i18n scoring (T2021)", () => {
  const defaultQuestions: DecideQuestionInput[] = [
    {
      name: "action",
      type: "choice",
      prompt: "Next action?",
      options: ["Approve refund", "Request details", "Escalate"],
    },
  ];

  it("buildDecideWorkerRequest clamps temperature >= 0.05 and preserves contract fields", () => {
    const req = buildDecideWorkerRequest(
      "req-1",
      "clef-flash-4bit",
      { state: "refund", questions: defaultQuestions },
      { headKind: "joint", temperature: 0, enforceSchema: true },
    );
    expect(req.type).toBe("decide");
    expect(req.temperature).toBe(0.05);
    expect(req.enforceSchema).toBe(true);
    expect(req.headKind).toBe("joint");
  });

  it("evaluateDecisionLocal scores ASCII and Japanese/CJK states with normalized softmax probabilities", () => {
    const res = evaluateDecisionLocal(
      { state: { ticket: "Please escalate immediately" }, questions: defaultQuestions },
      { headKind: "pointer", temperature: 0.5 },
    );
    expect(res.source).toBe("local-scorer");
    expect(res.questions).toHaveLength(1);
    const q = res.questions[0];
    expect(q.topChoice).toBe("Escalate");
    const sum = q.probabilities.reduce((a, b) => a + b, 0);
    expect(sum).toBeCloseTo(1.0, 6);

    // Lower temperature sharpens confidence vs higher temperature
    const hot = evaluateDecisionLocal(
      { state: { ticket: "Please escalate immediately" }, questions: defaultQuestions },
      { headKind: "pointer", temperature: 2.0 },
    );
    expect(q.confidence).toBeGreaterThan(hot.questions[0].confidence);

    // Japanese/CJK tokenization support
    const jaRes = evaluateDecisionLocal(
      {
        state: "返金を承認してください",
        questions: [{ name: "ja", type: "choice", prompt: "対応", options: ["保留", "返金承認"] }],
      },
      { headKind: "joint", temperature: 0.5 },
    );
    expect(jaRes.questions[0].topChoice).toBe("返金承認");

    // Empty options default to yes/no for noul and 0/1 otherwise
    const fallback = evaluateDecisionLocal(
      {
        state: "",
        questions: [
          { name: "yn", type: "noul", prompt: "ok?", options: [] },
          { name: "bin", type: "score", prompt: "s?", options: [] },
        ],
      },
      { headKind: "grammar", temperature: 1.0 },
    );
    expect(fallback.questions[0].options).toEqual(["yes", "no"]);
    expect(fallback.questions[1].options).toEqual(["0", "1"]);
  });

  it("evaluateJsonlBatchClient handles malformed lines, cancellation, and RFC 4180 CSV/JSON export", async () => {
    const jsonl = [
      JSON.stringify({ state: "Approve refund now" }),
      "not-valid-json",
      JSON.stringify([1, 2, 3]),
      "",
      JSON.stringify({ state: "Escalate, urgent \"VIP\"" }),
    ].join("\n");

    const progress: [number, number][] = [];
    const summary = await evaluateJsonlBatchClient(jsonl, {
      headKind: "joint",
      temperature: 0.8,
      defaultQuestions,
      onProgress: (done, total) => progress.push([done, total]),
    });

    expect(summary.totalLines).toBe(4);
    expect(summary.evaluatedCount).toBe(2);
    expect(summary.errorCount).toBe(2);
    expect(summary.cancelled).toBe(false);
    expect(progress).toEqual([
      [1, 4],
      [2, 4],
      [3, 4],
      [4, 4],
    ]);

    const csv = formatBatchCsv(summary);
    expect(csv.startsWith("line,question,top_choice,confidence,latency_ms,probabilities_json\n")).toBe(true);
    expect(csv.trim().split("\n")).toHaveLength(3);

    const parsedJson: unknown = JSON.parse(formatBatchJson(summary));
    expect(typeof parsedJson).toBe("object");
    expect(parsedJson).not.toBeNull();

    // Cancellation stops before processing remaining lines
    let seen = 0;
    const cancelled = await evaluateJsonlBatchClient(jsonl, {
      headKind: "joint",
      temperature: 1.0,
      defaultQuestions,
      isCancelled: () => seen >= 1,
      onProgress: (done) => {
        seen = done;
      },
    });
    expect(cancelled.cancelled).toBe(true);
    expect(cancelled.evaluatedCount).toBe(1);
  });
});
