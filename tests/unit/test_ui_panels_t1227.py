"""T1227: State-transition and Python/TS DOM binding contract tests for engine.ui_panels."""

from __future__ import annotations

from pathlib import Path

import pytest
from engine.ui_panels import (
    PANEL_DOM_IDS,
    PanelRegistry,
    PanelState,
    transition_panel_state,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_panel_state_lifecycle_and_dom_binding() -> None:
    s0 = PanelState(panel_id="diagnostics")
    b0 = s0.to_dom_binding()
    assert b0["dom_id"] == "diagnostics-panel"
    assert b0["toggle_id"] == "diagnostics-toggle"
    assert b0["hidden"] is True
    assert b0["aria_expanded"] == "false"
    assert b0["aria_busy"] == "false"
    assert b0["data_panel_state"] == "closed"

    s1 = transition_panel_state(s0, "toggle")
    assert s1.status == "open"
    assert s1.to_dom_binding()["hidden"] is False
    assert s1.to_dom_binding()["aria_expanded"] == "true"

    s2 = transition_panel_state(s1, "start_busy", busy_label="Analyzing <layer 0>")
    b2 = s2.to_dom_binding()
    assert s2.status == "busy"
    assert b2["aria_busy"] == "true"
    assert b2["busy_label"] == "Analyzing &lt;layer 0&gt;"

    s3 = transition_panel_state(s2, "fail", error_message="<script>alert(1)</script>")
    b3 = s3.to_dom_binding()
    assert s3.status == "error"
    assert b3["hidden"] is False
    assert b3["aria_busy"] == "false"
    assert b3["error_html"] == "&lt;script&gt;alert(1)&lt;/script&gt;"

    s4 = transition_panel_state(s3, "clear_error")
    assert s4.status == "open"
    assert s4.to_dom_binding()["error_html"] == ""

    s5 = transition_panel_state(s4, "close")
    assert s5.status == "closed"
    assert s5.to_dom_binding()["hidden"] is True

    # finish_busy on closed panel stays closed
    assert transition_panel_state(s5, "finish_busy").status == "closed"


def test_panel_registry_exclusive_group_and_errors() -> None:
    reg = PanelRegistry()
    reg.dispatch("compare", "open", exclusive_group=("compare", "diagnostics", "settings"))
    assert reg.get("compare").status == "open"
    assert reg.get("diagnostics").status == "closed"

    reg.dispatch("diagnostics", "open", exclusive_group=("compare", "diagnostics", "settings"))
    assert reg.get("compare").status == "closed"
    assert reg.get("diagnostics").status == "open"

    snap = reg.snapshot_dom_bindings()
    assert snap["compare"]["hidden"] is True
    assert snap["diagnostics"]["hidden"] is False

    with pytest.raises(KeyError):
        reg.get("nonexistent")
    with pytest.raises(ValueError):
        transition_panel_state(PanelState("compare"), "bogus")  # type: ignore[arg-type]


def test_panel_dom_ids_exist_in_ts_page_modules() -> None:
    file_map = {
        "compare": REPO_ROOT / "src" / "page" / "compare.ts",
        "diagnostics": REPO_ROOT / "src" / "page" / "diagnostics.ts",
        "settings": REPO_ROOT / "src" / "page" / "settings.ts",
        "rag": REPO_ROOT / "src" / "page" / "rag-panel.ts",
        "transfer": REPO_ROOT / "src" / "page" / "checkpoint-transfer-ui.ts",
    }
    for panel_key, ts_path in file_map.items():
        ts_src = ts_path.read_text(encoding="utf-8")
        for role, dom_id in PANEL_DOM_IDS[panel_key].items():
            assert f'"{dom_id}"' in ts_src, (
                f"PANEL_DOM_IDS[{panel_key!r}][{role!r}]={dom_id!r} not found in {ts_path.name}"
            )
