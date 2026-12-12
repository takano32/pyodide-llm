// src/page/code-interpreter.ts (T929.2): local Python Code Interpreter UI controls:
// - Default-off toggle (#code-interpreter-toggle)
// - Manual pre-execution approval/rejection dialog (#code-approval-dialog)
// - Collapsible XSS-safe result card renderer for executed code, stdout, and errors

export interface CodeExecutionDisplay {
  code: string;
  ok: boolean;
  stdout?: string;
  result?: string;
  error?: string;
  timedOut?: boolean;
  truncated?: boolean;
  rejected?: boolean;
  elapsedMs?: number;
}

export interface ApprovalOutcome {
  approved: boolean;
  status: "disabled" | "approved" | "rejected";
}

function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

/** T929.2.1 & T929.2.2: stateful controller for default-off Python execution and manual approval */
export class CodeInterpreterController {
  private enabled = false;

  isEnabled(): boolean {
    return this.enabled;
  }

  setEnabled(value: boolean): void {
    this.enabled = Boolean(value);
  }

  /** Ask approval before executing code; immediately blocks when disabled or rejected */
  async requestExecution(
    code: string,
    promptApproval: (snippet: string) => Promise<boolean> | boolean,
  ): Promise<ApprovalOutcome> {
    if (!this.enabled) {
      return { approved: false, status: "disabled" };
    }
    const allowed = await promptApproval(code);
    return allowed
      ? { approved: true, status: "approved" }
      : { approved: false, status: "rejected" };
  }
}

export const codeInterpreter = new CodeInterpreterController();

/** T929.2.3: render an XSS-safe collapsible card for Python code, stdout, result, and error */
export function renderCodeResultCard(item: CodeExecutionDisplay): string {
  const status = item.rejected
    ? "Rejected"
    : item.timedOut
      ? "Timeout"
      : item.ok
        ? "OK"
        : "Error";
  const badgeClass = item.rejected
    ? "code-status-rejected"
    : item.ok
      ? "code-status-ok"
      : "code-status-error";
  const elapsed =
    typeof item.elapsedMs === "number" ? ` · ${item.elapsedMs.toFixed(1)} ms` : "";
  const truncTag = item.truncated
    ? ' <span class="code-trunc-badge">truncated</span>'
    : "";

  const sections: string[] = [
    `<div class="code-card-section"><h4>Python code</h4><pre><code>${escapeHtml(item.code)}</code></pre></div>`,
  ];

  if (item.stdout) {
    sections.push(
      `<div class="code-card-section"><h4>stdout${truncTag}</h4><pre>${escapeHtml(item.stdout)}</pre></div>`,
    );
  }
  if (item.result) {
    sections.push(
      `<div class="code-card-section"><h4>Result</h4><pre>${escapeHtml(item.result)}</pre></div>`,
    );
  }
  if (item.error) {
    sections.push(
      `<div class="code-card-section code-card-error"><h4>Error</h4><pre>${escapeHtml(item.error)}</pre></div>`,
    );
  }

  return [
    '<details class="code-result-card">',
    `  <summary><span class="code-card-title">Python sandbox</span> <span class="code-status ${badgeClass}">${escapeHtml(status)}</span><span class="code-elapsed">${escapeHtml(elapsed)}</span></summary>`,
    `  <div class="code-card-body">${sections.join("")}</div>`,
    "</details>",
  ].join("\n");
}

/** Open the browser manual approval dialog for a Python snippet */
export function askCodeApprovalDialog(code: string): Promise<boolean> {
  const dialog = document.getElementById("code-approval-dialog");
  const codeEl = document.getElementById("code-approval-code");
  const allowBtn = document.getElementById("code-approval-allow");
  const denyBtn = document.getElementById("code-approval-deny");

  if (
    !(dialog instanceof HTMLDialogElement) ||
    !codeEl ||
    !(allowBtn instanceof HTMLButtonElement) ||
    !(denyBtn instanceof HTMLButtonElement)
  ) {
    return Promise.resolve(false);
  }

  codeEl.textContent = code;
  return new Promise<boolean>((resolve) => {
    const finish = (accepted: boolean) => {
      allowBtn.removeEventListener("click", onAllow);
      denyBtn.removeEventListener("click", onDeny);
      dialog.removeEventListener("cancel", onCancel);
      if (dialog.open) dialog.close();
      resolve(accepted);
    };
    const onAllow = () => finish(true);
    const onDeny = () => finish(false);
    const onCancel = (event: Event) => {
      event.preventDefault();
      finish(false);
    };
    allowBtn.addEventListener("click", onAllow);
    denyBtn.addEventListener("click", onDeny);
    dialog.addEventListener("cancel", onCancel);
    dialog.showModal();
  });
}

/** Mount the default-off Python Code Interpreter toggle inside #settings */
export function mountCodeInterpreterUI(): void {
  const toggle = document.getElementById("code-interpreter-toggle");
  if (!(toggle instanceof HTMLInputElement)) return;
  // T929.2.1: explicitly default OFF on page load
  toggle.checked = false;
  codeInterpreter.setEnabled(false);
  toggle.addEventListener("change", () => {
    codeInterpreter.setEnabled(toggle.checked);
  });
}

export type CodeRunState = "idle" | "running" | "cancelled" | "done" | "error";

export interface CodeRunLabels {
  run: string;
  running: string;
  cancel: string;
  cancelled: string;
}

export function getCodeRunLabels(lang: "ja" | "en" = "ja"): CodeRunLabels {
  if (lang === "en") {
    return {
      run: "Run in Python",
      running: "Running...",
      cancel: "Cancel",
      cancelled: "Cancelled",
    };
  }
  return {
    run: "Python で実行",
    running: "実行中…",
    cancel: "キャンセル",
    cancelled: "キャンセルしました",
  };
}

/** T1286: Stateful runner for a single Python code block with AbortController cancel support */
export class CodeBlockRunner {
  private state: CodeRunState = "idle";
  private activeAbort: AbortController | null = null;

  getState(): CodeRunState {
    return this.state;
  }

  isRunning(): boolean {
    return this.state === "running";
  }

  cancel(): boolean {
    if (!this.activeAbort || this.state !== "running") return false;
    this.state = "cancelled";
    this.activeAbort.abort();
    return true;
  }

  reset(): void {
    if (this.activeAbort) {
      this.activeAbort.abort();
      this.activeAbort = null;
    }
    this.state = "idle";
  }

  async run(
    code: string,
    executor: (code: string, signal: AbortSignal) => Promise<CodeExecutionDisplay>,
    onStateChange?: (state: CodeRunState) => void,
  ): Promise<CodeExecutionDisplay | null> {
    if (this.state === "running") return null;
    const controller = new AbortController();
    this.activeAbort = controller;
    this.state = "running";
    onStateChange?.(this.state);
    try {
      const outcome = await executor(code, controller.signal);
      if (controller.signal.aborted) {
        this.state = "cancelled";
        onStateChange?.(this.state);
        return { code, ok: false, error: "Cancelled" };
      }
      this.state = outcome.ok ? "done" : "error";
      onStateChange?.(this.state);
      return outcome;
    } catch (err) {
      if (controller.signal.aborted) {
        this.state = "cancelled";
        onStateChange?.(this.state);
        return { code, ok: false, error: "Cancelled" };
      }
      this.state = "error";
      onStateChange?.(this.state);
      const message = err instanceof Error ? err.message : String(err);
      return { code, ok: false, error: message };
    } finally {
      if (this.activeAbort === controller) {
        this.activeAbort = null;
      }
    }
  }
}

/** T1286: Render mobile-friendly Run in Python toolbar with spinner and cancel control */
export function renderCodeRunToolbarHtml(
  state: CodeRunState = "idle",
  lang: "ja" | "en" = "ja",
): string {
  const labels = getCodeRunLabels(lang);
  const running = state === "running";
  const busyAttr = running ? ' aria-busy="true" disabled' : "";
  const hiddenWhenIdle = running ? "" : " hidden";
  return [
    '<div class="code-run-toolbar" data-code-run-toolbar="1">',
    `  <button type="button" class="code-run-btn" data-code-run="1"${busyAttr}>${escapeHtml(labels.run)}</button>`,
    `  <span class="code-run-spinner" role="status" aria-live="polite"${hiddenWhenIdle}><span class="code-run-spinner-dot" aria-hidden="true"></span>${escapeHtml(labels.running)}</span>`,
    `  <button type="button" class="code-cancel-btn" data-code-cancel="1"${hiddenWhenIdle}>${escapeHtml(labels.cancel)}</button>`,
    "</div>",
  ].join("\n");
}

export function isPythonCodeElement(codeEl: Element): boolean {
  const cls = codeEl.className || "";
  return /\blanguage-(?:python|py)\b/i.test(cls);
}

/** T1286: Attach mobile-safe Run in Python + spinner + cancel toolbars to Python code blocks */
export function attachPythonRunButtons(
  root: ParentNode,
  executor: (code: string, signal: AbortSignal) => Promise<CodeExecutionDisplay>,
  options: { lang?: "ja" | "en" } = {},
): number {
  const lang = options.lang ?? "ja";
  const labels = getCodeRunLabels(lang);
  const blocks = root.querySelectorAll("pre > code");
  let attached = 0;

  for (const codeEl of blocks) {
    if (!isPythonCodeElement(codeEl)) continue;
    const pre = codeEl.parentElement;
    if (!pre || pre.getAttribute("data-py-run-attached") === "1") continue;
    pre.setAttribute("data-py-run-attached", "1");

    const runner = new CodeBlockRunner();
    const toolbar = document.createElement("div");
    toolbar.className = "code-run-toolbar";
    toolbar.setAttribute("data-code-run-toolbar", "1");

    const runBtn = document.createElement("button");
    runBtn.type = "button";
    runBtn.className = "code-run-btn";
    runBtn.setAttribute("data-code-run", "1");
    runBtn.textContent = labels.run;

    const spinner = document.createElement("span");
    spinner.className = "code-run-spinner";
    spinner.setAttribute("role", "status");
    spinner.setAttribute("aria-live", "polite");
    spinner.hidden = true;
    spinner.innerHTML = `<span class="code-run-spinner-dot" aria-hidden="true"></span>${escapeHtml(labels.running)}`;

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "code-cancel-btn";
    cancelBtn.setAttribute("data-code-cancel", "1");
    cancelBtn.textContent = labels.cancel;
    cancelBtn.hidden = true;

    const resultHost = document.createElement("div");
    resultHost.className = "code-run-result-host";

    toolbar.append(runBtn, spinner, cancelBtn);
    pre.insertAdjacentElement("afterend", toolbar);
    toolbar.insertAdjacentElement("afterend", resultHost);

    const syncUi = (state: CodeRunState) => {
      const running = state === "running";
      runBtn.disabled = running;
      runBtn.setAttribute("aria-busy", running ? "true" : "false");
      spinner.hidden = !running;
      cancelBtn.hidden = !running;
    };

    runBtn.addEventListener("click", async () => {
      const snippet = codeEl.textContent ?? "";
      const outcome = await runner.run(snippet, executor, syncUi);
      if (outcome) {
        resultHost.innerHTML = renderCodeResultCard(outcome);
      }
      syncUi(runner.getState());
    });

    cancelBtn.addEventListener("click", () => {
      if (runner.cancel()) {
        syncUi("cancelled");
        resultHost.innerHTML = renderCodeResultCard({
          code: codeEl.textContent ?? "",
          ok: false,
          error: labels.cancelled,
        });
      }
    });

    attached += 1;
  }
  return attached;
}
