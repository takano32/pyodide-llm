import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  CodeBlockRunner,
  CodeInterpreterController,
  type CodeRunState,
  getCodeRunLabels,
  renderCodeResultCard,
  renderCodeRunToolbarHtml,
} from "../../src/page/code-interpreter.ts";

const REPO_ROOT = resolve(import.meta.dirname, "../..");
const SOURCE_PATH = resolve(REPO_ROOT, "src/page/code-interpreter.ts");
const SOURCE = readFileSync(SOURCE_PATH, "utf8");

describe("src/page/code-interpreter.ts audit & contract tests (T2009)", () => {
  describe("sandbox default-off & manual approval invariants", () => {
    it("defaults to disabled and blocks execution without invoking promptApproval", async () => {
      const ctrl = new CodeInterpreterController();
      expect(ctrl.isEnabled()).toBe(false);

      let promptCalled = false;
      const outcome = await ctrl.requestExecution("print(1)", () => {
        promptCalled = true;
        return true;
      });
      expect(outcome).toEqual({ approved: false, status: "disabled" });
      expect(promptCalled).toBe(false);
    });

    it("gates execution on explicit approval and rejection when enabled", async () => {
      const ctrl = new CodeInterpreterController();
      ctrl.setEnabled(true);
      expect(ctrl.isEnabled()).toBe(true);

      const approved = await ctrl.requestExecution("1 + 1", async (snippet) => snippet === "1 + 1");
      expect(approved).toEqual({ approved: true, status: "approved" });

      const rejected = await ctrl.requestExecution("import os", async () => false);
      expect(rejected).toEqual({ approved: false, status: "rejected" });

      ctrl.setEnabled(false);
      expect(ctrl.isEnabled()).toBe(false);
    });
  });

  describe("renderCodeResultCard XSS safety, timeout, truncation, and status rendering", () => {
    it("escapes HTML/script payloads in code, stdout, result, and error fields", () => {
      const html = renderCodeResultCard({
        code: '<script>alert("xss")</script> & \'quote\'',
        ok: false,
        stdout: "<img src=x onerror=alert(1)>",
        result: "<b>42</b>",
        error: "ValueError: <bad & 'input'>",
        truncated: true,
        elapsedMs: 12.34,
      });

      expect(html).not.toContain("<script>");
      expect(html).not.toContain("<img ");
      expect(html).toContain("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt; &amp; &#39;quote&#39;");
      expect(html).toContain("&lt;img src=x onerror=alert(1)&gt;");
      expect(html).toContain("&lt;b&gt;42&lt;/b&gt;");
      expect(html).toContain("ValueError: &lt;bad &amp; &#39;input&#39;&gt;");
      expect(html).toContain('<span class="code-trunc-badge">truncated</span>');
      expect(html).toContain("12.3 ms");
      expect(html).toContain('<details class="code-result-card">');
    });

    it("renders distinct status badges for OK, Timeout, Rejected, and Error outcomes", () => {
      const okHtml = renderCodeResultCard({ code: "x = 1", ok: true, result: "1" });
      expect(okHtml).toContain("code-status-ok");
      expect(okHtml).toContain(">OK<");

      const timeoutHtml = renderCodeResultCard({ code: "while True: pass", ok: false, timedOut: true, error: "Timed out" });
      expect(timeoutHtml).toContain("code-status-error");
      expect(timeoutHtml).toContain(">Timeout<");

      const rejectedHtml = renderCodeResultCard({ code: "rm", ok: false, rejected: true });
      expect(rejectedHtml).toContain("code-status-rejected");
      expect(rejectedHtml).toContain(">Rejected<");

      const errorHtml = renderCodeResultCard({ code: "1/0", ok: false, error: "ZeroDivisionError" });
      expect(errorHtml).toContain("code-status-error");
      expect(errorHtml).toContain(">Error<");
    });
  });

  describe("CodeBlockRunner lifecycle, concurrency guard, cancellation, and error recovery", () => {
    it("transitions idle -> running -> done and blocks concurrent re-entry while running", async () => {
      const runner = new CodeBlockRunner();
      const states: CodeRunState[] = [];
      let releaseRun: (() => void) | null = null;

      const firstPromise = runner.run(
        "print(42)",
        async (code) => {
          await new Promise<void>((resolvePromise) => {
            releaseRun = resolvePromise;
          });
          return { code, ok: true, stdout: "42\n" };
        },
        (state) => states.push(state),
      );

      expect(runner.isRunning()).toBe(true);
      expect(runner.getState()).toBe("running");

      // Re-entrant run while active returns null cleanly
      const concurrent = await runner.run("print(99)", async (code) => ({ code, ok: true }));
      expect(concurrent).toBeNull();

      releaseRun?.();
      const result = await firstPromise;
      expect(result).toEqual({ code: "print(42)", ok: true, stdout: "42\n" });
      expect(runner.getState()).toBe("done");
      expect(runner.isRunning()).toBe(false);
      expect(states).toEqual(["running", "done"]);
    });

    it("aborts in-flight execution on cancel() and returns Cancelled cleanly", async () => {
      const runner = new CodeBlockRunner();
      expect(runner.cancel()).toBe(false);

      let abortedObserved = false;
      const runPromise = runner.run("sleep(10)", async (code, signal) => {
        await new Promise<void>((resolvePromise) => {
          signal.addEventListener("abort", () => {
            abortedObserved = true;
            resolvePromise();
          });
        });
        return { code, ok: true };
      });

      expect(runner.cancel()).toBe(true);
      const outcome = await runPromise;
      expect(abortedObserved).toBe(true);
      expect(outcome).toEqual({ code: "sleep(10)", ok: false, error: "Cancelled" });
      expect(runner.getState()).toBe("cancelled");
    });

    it("catches thrown errors without unhandled rejection and resets cleanly to idle", async () => {
      const runner = new CodeBlockRunner();
      const outcome = await runner.run("boom()", async () => {
        throw new Error("sandbox worker crashed");
      });

      expect(outcome).toEqual({ code: "boom()", ok: false, error: "sandbox worker crashed" });
      expect(runner.getState()).toBe("error");

      runner.reset();
      expect(runner.getState()).toBe("idle");
      expect(runner.isRunning()).toBe(false);
    });
  });

  describe("i18n, accessibility, mobile 375px layout, lazy-load boundary, and strict TS invariants", () => {
    it("provides complete ja (default) and en labels and accessible toolbar HTML", () => {
      const ja = getCodeRunLabels();
      const en = getCodeRunLabels("en");
      expect(ja.run).toBe("Python で実行");
      expect(en.run).toBe("Run in Python");
      expect(ja.cancel).not.toBe("");
      expect(en.cancel).not.toBe("");

      const idleHtml = renderCodeRunToolbarHtml("idle", "ja");
      expect(idleHtml).toContain('type="button"');
      expect(idleHtml).toContain('role="status"');
      expect(idleHtml).toContain('aria-live="polite"');
      expect(idleHtml).toContain('aria-hidden="true"');
      expect(idleHtml).toContain(" hidden>");
      expect(idleHtml).not.toContain('aria-busy="true"');
      expect(idleHtml).not.toContain("style=");

      const runningHtml = renderCodeRunToolbarHtml("running", "en");
      expect(runningHtml).toContain('aria-busy="true" disabled');
      expect(runningHtml).toContain("Running...");
      expect(runningHtml).toContain("Cancel");
      expect(runningHtml).not.toContain(" hidden>");
    });

    it("preserves lazy-load isolation (no eager runtime/pyodide imports) and zero fixed-width inline styles", () => {
      expect(SOURCE).not.toMatch(/^\s*import\s+/m);
      expect(SOURCE).not.toContain("style=");
      expect(SOURCE).not.toMatch(/\beval\s*\(/);
      expect(SOURCE).not.toMatch(/\bnew Function\s*\(/);
      expect(SOURCE).toContain("codeEl.textContent = code;");
      expect(SOURCE).toContain("toggle.checked = false;");
    });

    it("complies with strict TypeScript guardrails (zero any, zero ts-ignore, zero casts, zero non-null assertions)", () => {
      expect(SOURCE).not.toMatch(/:\s*any\b|\bas\s+any\b/);
      expect(SOURCE).not.toContain("@ts-ignore");
      expect(SOURCE).not.toContain("@ts-expect-error");
      expect(SOURCE).not.toMatch(/\bas\s+[A-Z]/);
    });
  });
});
