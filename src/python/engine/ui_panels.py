"""T974.2 / T1227: Canonical Python async panel logic, UI panel state transitions,
and XSS-safe I/O formatters.

Unifies business logic for async UI panels: support-report, checkpoint-transfer
manifests, OpenAI-compatible request/response shaping, presets/history/branches
serialization, panel visibility/busy/error state transitions, and strict HTML/XSS
escaping boundaries.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

_DANGEROUS_URI_RE = re.compile(r"^\s*(?:javascript\s*:|vbscript\s*:|data\s*:\s*text/html)", re.IGNORECASE)

PanelStatus = Literal["closed", "open", "busy", "error"]
PanelAction = Literal["open", "close", "toggle", "start_busy", "finish_busy", "fail", "clear_error"]

VALID_PANEL_STATUSES = frozenset({"closed", "open", "busy", "error"})
VALID_PANEL_ACTIONS = frozenset({"open", "close", "toggle", "start_busy", "finish_busy", "fail", "clear_error"})

# Canonical DOM element IDs shared between Python SSOT and src/page/*.ts panels.
PANEL_DOM_IDS: dict[str, dict[str, str]] = {
    "compare": {
        "panel": "compare-panel",
        "toggle": "compare-toggle",
        "cancel": "compare-cancel",
    },
    "diagnostics": {
        "panel": "diagnostics-panel",
        "toggle": "diagnostics-toggle",
    },
    "settings": {
        "panel": "settings",
        "toggle": "settings-open",
    },
    "rag": {
        "panel": "rag-bar",
        "progress": "rag-progress",
    },
    "transfer": {
        "panel": "opfs-transfer-status",
        "progress": "opfs-transfer-progress",
        "cancel": "opfs-transfer-cancel",
    },
}


@dataclass(frozen=True)
class PanelState:
    """Immutable UI panel state managed in Python and projected onto TS DOM nodes."""

    panel_id: str
    status: PanelStatus = "closed"
    error_message: str = ""
    busy_label: str = ""

    def to_dom_binding(self) -> dict[str, Any]:
        """Project panel state into deterministic DOM attributes for TS reflection."""
        is_visible = self.status != "closed"
        is_busy = self.status == "busy"
        dom_ids = PANEL_DOM_IDS.get(self.panel_id, {"panel": f"{self.panel_id}-panel"})
        return {
            "panel_id": self.panel_id,
            "dom_id": dom_ids["panel"],
            "toggle_id": dom_ids.get("toggle", ""),
            "hidden": not is_visible,
            "aria_expanded": "true" if is_visible else "false",
            "aria_busy": "true" if is_busy else "false",
            "data_panel_state": self.status,
            "busy_label": sanitize_display_text(self.busy_label) if is_busy else "",
            "error_html": sanitize_display_text(self.error_message) if self.status == "error" else "",
        }


def transition_panel_state(
    state: PanelState,
    action: PanelAction,
    *,
    error_message: str = "",
    busy_label: str = "",
) -> PanelState:
    """Apply a deterministic state transition to a PanelState."""
    if action not in VALID_PANEL_ACTIONS:
        raise ValueError(f"Unsupported panel action: {action!r}")

    if action == "open":
        return PanelState(panel_id=state.panel_id, status="open")
    if action == "close":
        return PanelState(panel_id=state.panel_id, status="closed")
    if action == "toggle":
        next_status: PanelStatus = "open" if state.status == "closed" else "closed"
        return PanelState(panel_id=state.panel_id, status=next_status)
    if action == "start_busy":
        return PanelState(
            panel_id=state.panel_id,
            status="busy",
            busy_label=str(busy_label),
        )
    if action == "finish_busy":
        if state.status == "closed":
            return state
        return PanelState(panel_id=state.panel_id, status="open")
    if action == "fail":
        return PanelState(
            panel_id=state.panel_id,
            status="error",
            error_message=str(error_message or "Unknown panel error"),
        )
    # action == "clear_error"
    if state.status == "error":
        return PanelState(panel_id=state.panel_id, status="open")
    return state


class PanelRegistry:
    """Tracks multiple UI panel states with optional mutual exclusion for drawers/popovers."""

    def __init__(self, panel_ids: Sequence[str] | None = None) -> None:
        ids = tuple(panel_ids) if panel_ids is not None else tuple(PANEL_DOM_IDS.keys())
        self._states: dict[str, PanelState] = {pid: PanelState(panel_id=pid) for pid in ids}

    def get(self, panel_id: str) -> PanelState:
        if panel_id not in self._states:
            raise KeyError(f"Unknown panel_id: {panel_id!r}")
        return self._states[panel_id]

    def dispatch(
        self,
        panel_id: str,
        action: PanelAction,
        *,
        error_message: str = "",
        busy_label: str = "",
        exclusive_group: Sequence[str] = (),
    ) -> PanelState:
        current = self.get(panel_id)
        updated = transition_panel_state(
            current,
            action,
            error_message=error_message,
            busy_label=busy_label,
        )
        self._states[panel_id] = updated
        if updated.status != "closed" and exclusive_group:
            for other_id in exclusive_group:
                if other_id != panel_id and other_id in self._states:
                    self._states[other_id] = transition_panel_state(self._states[other_id], "close")
        return updated

    def snapshot_dom_bindings(self) -> dict[str, dict[str, Any]]:
        return {pid: st.to_dom_binding() for pid, st in self._states.items()}


def sanitize_display_text(text: str) -> str:
    """Escape HTML special characters to prevent XSS in DOM handoff."""
    return html.escape(str(text), quote=True)


def sanitize_href(url: str) -> str:
    """Reject javascript:/vbscript:/data:text/html URIs; return safe URL or '#'."""
    s = str(url).strip()
    if not s or _DANGEROUS_URI_RE.match(s):
        return "#"
    return s


def build_support_report(
    *,
    model_id: str,
    backend: str,
    pyodide_version: str,
    user_agent: str = "",
    error: str = "",
    timings_ms: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Generate a redacted, structured support report payload."""
    return {
        "schema": "pyodide-llm.support-report.v1",
        "model_id": sanitize_display_text(model_id),
        "backend": sanitize_display_text(backend),
        "pyodide_version": sanitize_display_text(pyodide_version),
        "user_agent": sanitize_display_text(user_agent)[:256],
        "error": sanitize_display_text(error)[:1024],
        "timings_ms": {str(k): round(float(v), 2) for k, v in (timings_ms or {}).items()},
    }


def build_openai_chat_request(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    stream: bool = True,
) -> dict[str, Any]:
    """Build a normalized OpenAI-compatible /v1/chat/completions request body."""
    cleaned = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
    ]
    return {
        "model": str(model),
        "messages": cleaned,
        "temperature": max(0.0, min(2.0, float(temperature))),
        "max_tokens": max(1, int(max_tokens)),
        "stream": bool(stream),
    }


def export_history_json(
    conversations: Sequence[Mapping[str, Any]],
    *,
    presets: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Serialize conversation history, branches, and presets deterministically."""
    payload = {
        "version": 1,
        "conversations": [dict(c) for c in conversations],
        "presets": [dict(p) for p in presets],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def validate_checkpoint_transfer_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an exported/imported checkpoint transfer manifest."""
    required = ("model_id", "dtype", "total_bytes")
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError(f"Missing checkpoint transfer fields: {', '.join(missing)}")
    total_bytes = int(manifest["total_bytes"])
    if total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    return {
        "model_id": str(manifest["model_id"]),
        "dtype": str(manifest["dtype"]),
        "total_bytes": total_bytes,
        "shards": int(manifest.get("shards", 1)),
    }
