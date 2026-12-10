// tests/contracts/code-interpreter-check.ts (T929.3.3): verify default-off state,
// manual approval rejection safe stop, XSS-safe result card rendering, and DOM hooks.
import assert from "node:assert/strict";
import fs from "node:fs";
import { fileURLToPath } from "node:url";

import {
  CodeInterpreterController,
  renderCodeResultCard,
} from "../../src/page/code-interpreter.ts";

// 1. Default OFF: must not even call approval prompt when disabled
const ctrl = new CodeInterpreterController();
assert.equal(ctrl.isEnabled(), false, "Code Interpreter must default to OFF");

let promptCalled = false;
const disabledOutcome = await ctrl.requestExecution("print(1)", () => {
  promptCalled = true;
  return true;
});
assert.equal(disabledOutcome.approved, false);
assert.equal(disabledOutcome.status, "disabled");
assert.equal(promptCalled, false, "approval prompt must not run while disabled");

// 2. Enabled + user rejects -> safe stop without executing
ctrl.setEnabled(true);
assert.equal(ctrl.isEnabled(), true);
const rejectedOutcome = await ctrl.requestExecution("print(1 + 1)", () => false);
assert.equal(rejectedOutcome.approved, false);
assert.equal(rejectedOutcome.status, "rejected");

// 3. Enabled + user approves -> approved
const approvedOutcome = await ctrl.requestExecution("print(1 + 1)", () => true);
assert.equal(approvedOutcome.approved, true);
assert.equal(approvedOutcome.status, "approved");

// 4. XSS-safe collapsible result card rendering
const okCard = renderCodeResultCard({
  code: "print('<script>alert(1)</script>')",
  ok: true,
  stdout: "<img src=x onerror=alert(2)>",
  result: "42",
  elapsedMs: 3.45,
  truncated: true,
});
assert.ok(okCard.includes("<details class=\"code-result-card\">"));
assert.ok(!okCard.includes("<script>"));
assert.ok(!okCard.includes("<img"));
assert.ok(okCard.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
assert.ok(okCard.includes("truncated"));
assert.ok(okCard.includes("OK"));

const rejectedCard = renderCodeResultCard({
  code: "import os",
  ok: false,
  rejected: true,
  error: "Execution rejected by user",
});
assert.ok(rejectedCard.includes("Rejected"));
assert.ok(rejectedCard.includes("Execution rejected by user"));

// 5. index.html DOM hooks and default-unchecked toggle
const html = fs.readFileSync(fileURLToPath(new URL("../../index.html", import.meta.url)), "utf8");
for (const hook of [
  'id="code-interpreter-toggle"',
  'id="code-approval-dialog"',
  'id="code-approval-code"',
  'id="code-approval-allow"',
  'id="code-approval-deny"',
]) {
  assert.ok(html.includes(hook), `index.html missing ${hook}`);
}
assert.ok(
  !/id="code-interpreter-toggle"[^>]*\bchecked\b/.test(html),
  "code-interpreter-toggle must not be checked by default in index.html",
);

console.log("code-interpreter-check OK");
