// src/page/tool-card.ts (T944.2.3): Collapsible UI card renderer for tool call arguments and execution results.
// Pure DOM helper using textContent alone (zero innerHTML XSS surface).

export type ToolCallRecord = {
  call_id: string;
  name: string;
  arguments: Record<string, unknown>;
  ok: boolean;
  output?: unknown;
  error?: string | null;
};

/** Format an arbitrary tool value safely as pretty JSON or plain string. */
export function formatToolPayload(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, 2) ?? String(value);
  } catch {
    return String(value);
  }
}

/** Build a collapsible `<details class="tool-call-card">` element for a single tool invocation. */
export function renderToolCallCard(doc: Document, record: ToolCallRecord): HTMLDetailsElement {
  const details = doc.createElement("details");
  details.className = `tool-call-card ${record.ok ? "tool-ok" : "tool-error"}`;
  details.dataset.toolName = record.name;
  details.dataset.callId = record.call_id;

  const summary = doc.createElement("summary");
  summary.className = "tool-call-summary";
  const badge = doc.createElement("span");
  badge.className = "tool-call-status";
  badge.textContent = record.ok ? "OK" : "ERR";
  const title = doc.createElement("span");
  title.className = "tool-call-name";
  title.textContent = ` ${record.name}`;
  summary.appendChild(badge);
  summary.appendChild(title);
  details.appendChild(summary);

  const body = doc.createElement("div");
  body.className = "tool-call-body";

  const argsLabel = doc.createElement("div");
  argsLabel.className = "tool-call-label";
  argsLabel.textContent = "Arguments";
  const argsPre = doc.createElement("pre");
  argsPre.className = "tool-call-args";
  argsPre.textContent = formatToolPayload(record.arguments);
  body.appendChild(argsLabel);
  body.appendChild(argsPre);

  const resLabel = doc.createElement("div");
  resLabel.className = "tool-call-label";
  resLabel.textContent = record.ok ? "Result" : "Error";
  const resPre = doc.createElement("pre");
  resPre.className = "tool-call-result";
  resPre.textContent = record.ok ? formatToolPayload(record.output) : String(record.error ?? "Unknown error");
  body.appendChild(resLabel);
  body.appendChild(resPre);

  details.appendChild(body);
  return details;
}

/** Render a sequence of multi-turn tool call records into a container fragment. */
export function renderToolTrace(doc: Document, records: readonly ToolCallRecord[]): HTMLDivElement {
  const wrap = doc.createElement("div");
  wrap.className = "tool-call-trace";
  for (const record of records) {
    wrap.appendChild(renderToolCallCard(doc, record));
  }
  return wrap;
}
