// tests/unit/code-block-run-ui.test.ts (T1286): mobile Run in Python toolbar, spinner, and cancel flow
import { describe, expect, it } from "vitest";
import {
  CodeBlockRunner,
  type CodeRunState,
  getCodeRunLabels,
  isPythonCodeElement,
  renderCodeRunToolbarHtml,
} from "../../src/page/code-interpreter.ts";

describe("T1286 code block Run in Python UI", () => {
  it("transitions idle -> running -> done and blocks duplicate runs", async () => {
    const runner = new CodeBlockRunner();
    const states: CodeRunState[] = [];
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });

    const p1 = runner.run(
      "print(1 + 1)",
      async (code, signal) => {
        expect(signal.aborted).toBe(false);
        await gate;
        return { code, ok: true, stdout: "2\n" };
      },
      (s) => states.push(s),
    );

    expect(runner.isRunning()).toBe(true);
    // Duplicate run while running returns null immediately
    const dup = await runner.run("print(2)", async (code) => ({ code, ok: true }));
    expect(dup).toBeNull();

    release();
    const res = await p1;
    expect(res?.ok).toBe(true);
    expect(res?.stdout).toBe("2\n");
    expect(states).toEqual(["running", "done"]);
    expect(runner.isRunning()).toBe(false);
  });

  it("cancels an in-flight execution via AbortController and resets cleanly", async () => {
    const runner = new CodeBlockRunner();
    const states: CodeRunState[] = [];
    let abortedObserved = false;

    const p = runner.run(
      "while True: pass",
      async (code, signal) =>
        new Promise((resolve) => {
          signal.addEventListener("abort", () => {
            abortedObserved = true;
            resolve({ code, ok: false, error: "aborted" });
          });
        }),
      (s) => states.push(s),
    );

    expect(runner.cancel()).toBe(true);
    expect(runner.cancel()).toBe(false);
    const res = await p;
    expect(abortedObserved).toBe(true);
    expect(res?.ok).toBe(false);
    expect(res?.error).toBe("Cancelled");
    expect(states).toEqual(["running", "cancelled"]);

    runner.reset();
    expect(runner.getState()).toBe("idle");
  });

  it("renders accessible mobile toolbar HTML in idle and running states (ja/en)", () => {
    const idleJa = renderCodeRunToolbarHtml("idle", "ja");
    expect(idleJa).toContain("Python で実行");
    expect(idleJa).toContain('role="status"');
    expect(idleJa).toContain("hidden");
    expect(idleJa).not.toContain('aria-busy="true"');

    const runningEn = renderCodeRunToolbarHtml("running", "en");
    expect(runningEn).toContain("Run in Python");
    expect(runningEn).toContain("Running...");
    expect(runningEn).toContain("Cancel");
    expect(runningEn).toContain('aria-busy="true" disabled');
    expect(getCodeRunLabels("ja").cancel).toBe("キャンセル");
  });

  it("identifies python/py code blocks accurately", () => {
    expect(isPythonCodeElement({ className: "language-python" } as Element)).toBe(true);
    expect(isPythonCodeElement({ className: "hljs language-py" } as Element)).toBe(true);
    expect(isPythonCodeElement({ className: "language-javascript" } as Element)).toBe(false);
  });
});
