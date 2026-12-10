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
