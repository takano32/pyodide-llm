// tests/contracts/diagnostics-check.ts (T925.3.3):
// Verifies token inspector popover formatting, JSON/Markdown export output,
// layer anomaly summary formatting, and DOM hooks in index.html & chat.css.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  type DiagnosticsReport,
  formatDiagnosticsJson,
  formatDiagnosticsMarkdown,
  formatTokenInspector,
} from "../../src/page/diagnostics.ts";

function main(): void {
  const report: DiagnosticsReport = {
    tokens: [
      {
        token_id: 42,
        text: "東京",
        prob: 0.85,
        logprob: -0.1625,
        entropy: 0.42,
        step_ms: 12.3,
        top_k: [
          { token_id: 42, text: "東京", prob: 0.85, logprob: -0.1625 },
          { token_id: 43, text: "大阪", prob: 0.1, logprob: -2.3026 },
          { token_id: 44, text: "京都", prob: 0.03, logprob: -3.5066 },
          { token_id: 45, text: "名古屋", prob: 0.015, logprob: -4.1997 },
          { token_id: 46, text: "札幌", prob: 0.005, logprob: -5.2983 },
        ],
      },
    ],
    layers: {
      healthy: false,
      anomaly_layers: ["layer.2.mlp"],
      layers: [
        {
          layer_name: "layer.0.attn",
          min_val: -1.5,
          max_val: 1.5,
          l2_norm: 4.2,
          nan_count: 0,
          inf_count: 0,
          has_anomaly: false,
        },
        {
          layer_name: "layer.2.mlp",
          min_val: -2.0,
          max_val: 2.0,
          l2_norm: 3.1,
          nan_count: 1,
          inf_count: 0,
          has_anomaly: true,
        },
      ],
    },
  };

  const tooltip = formatTokenInspector(report.tokens[0]);
  assert.match(tooltip, /東京 \(p=85\.0%, H=0\.42, 12\.3 ms\)/);
  assert.match(tooltip, /1\. 東京 85\.0%/);
  assert.match(tooltip, /5\. 札幌 0\.5%/);

  const md = formatDiagnosticsMarkdown(report);
  assert.match(md, /## Model Diagnostics Report/);
  assert.match(md, /\| 1 \| `東京` \| 0\.8500 \| -0\.1625 \| 0\.4200 \| 12\.30 \|/);
  assert.match(md, /Anomaly layers: layer\.2\.mlp/);

  const json = formatDiagnosticsJson(report);
  const parsed = JSON.parse(json) as DiagnosticsReport;
  assert.equal(parsed.tokens[0].token_id, 42);
  assert.deepEqual(parsed.layers.anomaly_layers, ["layer.2.mlp"]);

  const html = readFileSync("index.html", "utf-8");
  for (const id of [
    "diagnostics-toggle",
    "diagnostics-panel",
    "diagnostics-tokens",
    "diagnostics-popover",
    "diagnostics-layers",
    "diagnostics-copy-json",
    "diagnostics-copy-md",
  ]) {
    assert.ok(html.includes(`id="${id}"`), `index.html missing #${id}`);
  }
  const css = readFileSync("src/styles/chat.css", "utf-8");
  assert.ok(css.includes(".diagnostics-panel"), "chat.css missing .diagnostics-panel");
  assert.ok(css.includes(".diag-layer-anomaly"), "chat.css missing .diag-layer-anomaly");

  console.log("diagnostics-check: OK (Top-5 inspector, JSON/MD export, layer anomaly, DOM hooks)");
}

main();
