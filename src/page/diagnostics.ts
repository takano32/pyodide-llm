// src/page/diagnostics.ts (T925.2): Token probability inspector popover,
// layer diagnostics panel with anomaly highlight, and JSON/Markdown copy UI.

export interface TopKCandidateEntry {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
}

export interface TokenDiagEntry {
  token_id: number;
  text: string;
  prob: number;
  logprob: number;
  entropy: number;
  step_ms: number;
  top_k: TopKCandidateEntry[];
}

export interface LayerDiagEntry {
  layer_name: string;
  min_val: number;
  max_val: number;
  l2_norm: number;
  nan_count: number;
  inf_count: number;
  has_anomaly: boolean;
}

export interface DiagnosticsReport {
  tokens: TokenDiagEntry[];
  layers: {
    healthy: boolean;
    anomaly_layers: string[];
    layers: LayerDiagEntry[];
  };
}

/** T925.2.1: Format Top-5 candidates, probability, entropy, and latency for hover/tap popover */
export function formatTokenInspector(entry: TokenDiagEntry): string {
  const header = `${entry.text} (p=${(entry.prob * 100).toFixed(1)}%, H=${entry.entropy.toFixed(2)}, ${entry.step_ms.toFixed(1)} ms)`;
  const cands = entry.top_k
    .slice(0, 5)
    .map((c, idx) => `${idx + 1}. ${c.text} ${(c.prob * 100).toFixed(1)}% (${c.logprob.toFixed(2)})`)
    .join("\n");
  return cands ? `${header}\n${cands}` : header;
}

/** T925.2.3: Export diagnostics report as Markdown */
export function formatDiagnosticsMarkdown(report: DiagnosticsReport): string {
  const lines = [
    "## Model Diagnostics Report",
    "",
    "| # | Token | Prob | Logprob | Entropy | Step (ms) |",
    "|---:|---|---:|---:|---:|---:|",
  ];
  report.tokens.forEach((t, idx) => {
    lines.push(
      `| ${idx + 1} | \`${t.text}\` | ${t.prob.toFixed(4)} | ${t.logprob.toFixed(4)} | ${t.entropy.toFixed(4)} | ${t.step_ms.toFixed(2)} |`,
    );
  });
  lines.push("");
  lines.push(`- Layer health: ${report.layers.healthy ? "OK" : "ANOMALY"}`);
  if (report.layers.anomaly_layers.length > 0) {
    lines.push(`- Anomaly layers: ${report.layers.anomaly_layers.join(", ")}`);
  }
  return lines.join("\n");
}

/** T925.2.3: Export diagnostics report as pretty JSON */
export function formatDiagnosticsJson(report: DiagnosticsReport): string {
  return JSON.stringify(report, null, 2);
}

/** Mount diagnostics mode toggle, layer summary, token inspector, and copy buttons */
export function mountDiagnosticsUI(): {
  isEnabled: () => boolean;
  renderReport: (report: DiagnosticsReport) => void;
} {
  let enabled = false;
  let lastReport: DiagnosticsReport | null = null;
  if (typeof document === "undefined") {
    return { isEnabled: () => enabled, renderReport: () => {} };
  }

  const toggle = document.getElementById("diagnostics-toggle");
  const panel = document.getElementById("diagnostics-panel");
  const tokensEl = document.getElementById("diagnostics-tokens");
  const popoverEl = document.getElementById("diagnostics-popover");
  const layersEl = document.getElementById("diagnostics-layers");
  const copyJsonBtn = document.getElementById("diagnostics-copy-json");
  const copyMdBtn = document.getElementById("diagnostics-copy-md");

  const renderReport = (report: DiagnosticsReport): void => {
    lastReport = report;
    if (panel) panel.hidden = !enabled;
    if (tokensEl) {
      tokensEl.replaceChildren();
      for (const entry of report.tokens) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "diag-token-chip";
        btn.textContent = entry.text;
        btn.title = formatTokenInspector(entry);
        btn.addEventListener("click", () => {
          if (popoverEl) {
            popoverEl.textContent = formatTokenInspector(entry);
            popoverEl.hidden = false;
          }
        });
        tokensEl.appendChild(btn);
      }
    }
    if (layersEl) {
      layersEl.replaceChildren();
      for (const layer of report.layers.layers) {
        const row = document.createElement("div");
        row.className = layer.has_anomaly ? "diag-layer-row diag-layer-anomaly" : "diag-layer-row";
        row.textContent = `${layer.layer_name}: [${layer.min_val.toFixed(3)}, ${layer.max_val.toFixed(3)}] norm=${layer.l2_norm.toFixed(3)}${
          layer.has_anomaly ? ` (NaN=${layer.nan_count}, Inf=${layer.inf_count})` : ""
        }`;
        layersEl.appendChild(row);
      }
    }
  };

  if (toggle instanceof HTMLInputElement) {
    enabled = toggle.checked;
    toggle.addEventListener("change", () => {
      enabled = toggle.checked;
      if (panel) panel.hidden = !enabled;
    });
  }

  const copyText = (text: string): void => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(text);
    }
  };

  if (copyJsonBtn instanceof HTMLButtonElement) {
    copyJsonBtn.addEventListener("click", () => {
      if (lastReport) copyText(formatDiagnosticsJson(lastReport));
    });
  }
  if (copyMdBtn instanceof HTMLButtonElement) {
    copyMdBtn.addEventListener("click", () => {
      if (lastReport) copyText(formatDiagnosticsMarkdown(lastReport));
    });
  }

  return { isEnabled: () => enabled, renderReport };
}
