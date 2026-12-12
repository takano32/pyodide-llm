// T1227: Integration contract test verifying Python engine.ui_panels state transitions
// and DOM binding projection against TypeScript DOM reflection semantics.

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

interface PanelDomBinding {
  panel_id: string;
  dom_id: string;
  toggle_id: string;
  hidden: boolean;
  aria_expanded: string;
  aria_busy: string;
  data_panel_state: "closed" | "open" | "busy" | "error";
  busy_label: string;
  error_html: string;
}

interface MockElement {
  id: string;
  hidden: boolean;
  attrs: Record<string, string>;
  setAttribute(name: string, value: string): void;
}

function makeMockElement(id: string): MockElement {
  const attrs: Record<string, string> = {};
  return {
    id,
    hidden: true,
    attrs,
    setAttribute(name: string, value: string) {
      attrs[name] = value;
    },
  };
}

function applyPanelDomBinding(panelEl: MockElement, toggleEl: MockElement | null, binding: PanelDomBinding): void {
  panelEl.hidden = binding.hidden;
  panelEl.setAttribute("aria-busy", binding.aria_busy);
  panelEl.setAttribute("data-panel-state", binding.data_panel_state);
  if (toggleEl) {
    toggleEl.setAttribute("aria-expanded", binding.aria_expanded);
  }
}

function runPythonPanelTrace(): Record<string, Record<string, PanelDomBinding>> {
  const script = `
import json, sys
sys.path.insert(0, "src/python")
from engine.ui_panels import PanelRegistry

reg = PanelRegistry()
trace = {}
trace["initial"] = reg.snapshot_dom_bindings()
reg.dispatch("compare", "open", exclusive_group=("compare", "diagnostics"))
trace["compare_open"] = reg.snapshot_dom_bindings()
reg.dispatch("compare", "start_busy", busy_label="Running A/B")
trace["compare_busy"] = reg.snapshot_dom_bindings()
reg.dispatch("diagnostics", "open", exclusive_group=("compare", "diagnostics"))
trace["diagnostics_open"] = reg.snapshot_dom_bindings()
reg.dispatch("diagnostics", "fail", error_message="<img src=x onerror=1>")
trace["diagnostics_error"] = reg.snapshot_dom_bindings()
print(json.dumps(trace))
`;
  const stdout = execFileSync("python3", ["-c", script], {
    cwd: process.cwd(),
    encoding: "utf-8",
  });
  return JSON.parse(stdout) as Record<string, Record<string, PanelDomBinding>>;
}

describe("ui_panels Python SSOT <-> TS DOM reflection contract (T1227)", () => {
  it("projects Python PanelRegistry state transitions cleanly onto DOM nodes", () => {
    const trace = runPythonPanelTrace();

    const comparePanel = makeMockElement("compare-panel");
    const compareToggle = makeMockElement("compare-toggle");
    const diagPanel = makeMockElement("diagnostics-panel");
    const diagToggle = makeMockElement("diagnostics-toggle");

    applyPanelDomBinding(comparePanel, compareToggle, trace.initial.compare);
    expect(comparePanel.hidden).toBe(true);
    expect(compareToggle.attrs["aria-expanded"]).toBe("false");
    expect(comparePanel.attrs["data-panel-state"]).toBe("closed");

    applyPanelDomBinding(comparePanel, compareToggle, trace.compare_busy.compare);
    expect(comparePanel.hidden).toBe(false);
    expect(comparePanel.attrs["aria-busy"]).toBe("true");
    expect(comparePanel.attrs["data-panel-state"]).toBe("busy");

    // Mutual exclusion: opening diagnostics closes compare
    applyPanelDomBinding(comparePanel, compareToggle, trace.diagnostics_open.compare);
    applyPanelDomBinding(diagPanel, diagToggle, trace.diagnostics_open.diagnostics);
    expect(comparePanel.hidden).toBe(true);
    expect(diagPanel.hidden).toBe(false);
    expect(diagToggle.attrs["aria-expanded"]).toBe("true");

    // Error state preserves visibility and escapes HTML payloads
    applyPanelDomBinding(diagPanel, diagToggle, trace.diagnostics_error.diagnostics);
    expect(diagPanel.hidden).toBe(false);
    expect(diagPanel.attrs["data-panel-state"]).toBe("error");
    expect(trace.diagnostics_error.diagnostics.error_html).toBe("&lt;img src=x onerror=1&gt;");
  });

  it("matches DOM IDs referenced by src/page/compare.ts and src/page/diagnostics.ts", () => {
    const trace = runPythonPanelTrace();
    const compareTs = readFileSync(resolve(process.cwd(), "src/page/compare.ts"), "utf-8");
    const diagTs = readFileSync(resolve(process.cwd(), "src/page/diagnostics.ts"), "utf-8");

    expect(compareTs).toContain(`"${trace.initial.compare.dom_id}"`);
    expect(compareTs).toContain(`"${trace.initial.compare.toggle_id}"`);
    expect(diagTs).toContain(`"${trace.initial.diagnostics.dom_id}"`);
    expect(diagTs).toContain(`"${trace.initial.diagnostics.toggle_id}"`);
  });
});
