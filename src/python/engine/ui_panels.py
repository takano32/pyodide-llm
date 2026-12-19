"""T974.2 / T1227 / T1683: Canonical Python async panel logic, UI panel state transitions,
and XSS-safe I/O formatters.

Unifies business logic for async UI panels: support-report, checkpoint-transfer
manifests, OpenAI-compatible request/response shaping, presets/history/branches
serialization, panel visibility/busy/error state transitions, and strict HTML/XSS
escaping boundaries.
"""

from __future__ import annotations

import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, TypeGuard, cast

__all__ = [
    "MAX_CHAT_MESSAGES",
    "MAX_CHECKPOINT_BYTES",
    "MAX_CHECKPOINT_SHARDS",
    "MAX_EXPORT_ITEMS",
    "MAX_OPENAI_MAX_TOKENS",
    "MAX_PANELS",
    "MAX_PANEL_ID_CHARS",
    "MAX_TIMING_ENTRIES",
    "MAX_URL_CHARS",
    "PANEL_DOM_IDS",
    "PanelAction",
    "PanelRegistry",
    "PanelState",
    "PanelStatus",
    "VALID_PANEL_ACTIONS",
    "VALID_PANEL_STATUSES",
    "build_openai_chat_request",
    "build_support_report",
    "export_history_json",
    "sanitize_display_text",
    "sanitize_href",
    "transition_panel_state",
    "validate_checkpoint_transfer_manifest",
]

_CONTROL_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
_DANGEROUS_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:javascript|vbscript)\s*:|^data\s*:\s*(?:text/html|image/svg\+xml|application/xhtml\+xml)",
    re.IGNORECASE,
)

PanelStatus = Literal["closed", "open", "busy", "error"]
PanelAction = Literal["open", "close", "toggle", "start_busy", "finish_busy", "fail", "clear_error"]

VALID_PANEL_STATUSES: Final[frozenset[str]] = frozenset({"closed", "open", "busy", "error"})
VALID_PANEL_ACTIONS: Final[frozenset[str]] = frozenset(
    {"open", "close", "toggle", "start_busy", "finish_busy", "fail", "clear_error"}
)

# Resource / memory safety bounds (T1683).
MAX_PANEL_ID_CHARS: Final[int] = 128
MAX_PANELS: Final[int] = 256
MAX_URL_CHARS: Final[int] = 4_096
MAX_TIMING_ENTRIES: Final[int] = 256
MAX_CHAT_MESSAGES: Final[int] = 4_096
MAX_OPENAI_MAX_TOKENS: Final[int] = 1_000_000
MAX_EXPORT_ITEMS: Final[int] = 10_000
MAX_CHECKPOINT_BYTES: Final[int] = 1 << 50  # 1 PiB
MAX_CHECKPOINT_SHARDS: Final[int] = 100_000

# Canonical DOM element IDs shared between Python SSOT and src/page/*.ts panels.
PANEL_DOM_IDS: Final[dict[str, dict[str, str]]] = {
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


def _is_plain_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _validate_panel_id(panel_id: object) -> str:
    if not isinstance(panel_id, str) or not panel_id.strip():
        raise ValueError(f"panel_id must be a non-empty string, got {panel_id!r}")
    if len(panel_id) > MAX_PANEL_ID_CHARS:
        raise ValueError(f"panel_id exceeds maximum length of {MAX_PANEL_ID_CHARS} characters")
    if any(ch.isspace() for ch in panel_id) or _CONTROL_CHARS_RE.search(panel_id):
        raise ValueError(f"panel_id must not contain whitespace or control characters: {panel_id!r}")
    return panel_id


def _validate_sequence(value: object, name: str, max_items: int) -> Sequence[Any]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence")
    seq = cast(Sequence[Any], value)
    if len(seq) > max_items:
        raise ValueError(f"{name} exceeds maximum of {max_items} items")
    return seq


@dataclass(frozen=True)
class PanelState:
    """Immutable UI panel state managed in Python and projected onto TS DOM nodes."""

    panel_id: str
    status: PanelStatus = "closed"
    error_message: str = ""
    busy_label: str = ""

    def __post_init__(self) -> None:
        _validate_panel_id(self.panel_id)
        if not isinstance(cast(object, self.status), str) or self.status not in VALID_PANEL_STATUSES:
            raise ValueError(f"Unsupported panel status: {self.status!r}")
        if not isinstance(cast(object, self.error_message), str):
            raise ValueError(f"error_message must be a string, got {self.error_message!r}")
        if not isinstance(cast(object, self.busy_label), str):
            raise ValueError(f"busy_label must be a string, got {self.busy_label!r}")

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
    if not isinstance(cast(object, state), PanelState):
        raise ValueError(f"state must be a PanelState instance, got {state!r}")
    if not isinstance(cast(object, action), str) or action not in VALID_PANEL_ACTIONS:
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
            busy_label="" if cast(object, busy_label) is None else str(busy_label),
        )
    if action == "finish_busy":
        if state.status == "closed":
            return state
        return PanelState(panel_id=state.panel_id, status="open")
    if action == "fail":
        msg = str(error_message) if error_message else "Unknown panel error"
        return PanelState(
            panel_id=state.panel_id,
            status="error",
            error_message=msg,
        )
    # action == "clear_error"
    if state.status == "error":
        return PanelState(panel_id=state.panel_id, status="open")
    return state


class PanelRegistry:
    """Tracks multiple UI panel states with optional mutual exclusion for drawers/popovers."""

    def __init__(self, panel_ids: Sequence[str] | None = None) -> None:
        if panel_ids is None:
            ids: tuple[str, ...] = tuple(PANEL_DOM_IDS.keys())
        else:
            seq = _validate_sequence(panel_ids, "panel_ids", MAX_PANELS)
            ids = tuple(_validate_panel_id(pid) for pid in seq)
        self._states: dict[str, PanelState] = {pid: PanelState(panel_id=pid) for pid in ids}

    def get(self, panel_id: str) -> PanelState:
        if not isinstance(cast(object, panel_id), str) or panel_id not in self._states:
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
        group = _validate_sequence(exclusive_group, "exclusive_group", MAX_PANELS)
        current = self.get(panel_id)
        updated = transition_panel_state(
            current,
            action,
            error_message=error_message,
            busy_label=busy_label,
        )
        self._states[panel_id] = updated
        if updated.status != "closed" and group:
            for other_id in group:
                if isinstance(other_id, str) and other_id != panel_id and other_id in self._states:
                    self._states[other_id] = transition_panel_state(self._states[other_id], "close")
        return updated

    def snapshot_dom_bindings(self) -> dict[str, dict[str, Any]]:
        return {pid: st.to_dom_binding() for pid, st in self._states.items()}


def sanitize_display_text(text: object) -> str:
    """Escape HTML special characters to prevent XSS in DOM handoff."""
    if text is None:
        return ""
    raw = text if isinstance(text, str) else str(text)
    if "\x00" in raw:
        raw = raw.replace("\x00", "")
    return html.escape(raw, quote=True)


def sanitize_href(url: object) -> str:
    """Reject javascript:/vbscript:/data:text/html URIs and control chars; return safe URL or '#'."""
    if url is None or not isinstance(url, str):
        return "#"
    s = url.strip()
    if not s or len(s) > MAX_URL_CHARS or _CONTROL_CHARS_RE.search(s):
        return "#"
    compact = _CONTROL_CHARS_RE.sub("", s)
    if _DANGEROUS_URI_RE.match(compact):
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
    normalized_timings: dict[str, float] = {}
    if timings_ms is not None:
        if not isinstance(cast(object, timings_ms), Mapping):
            raise ValueError("timings_ms must be a mapping")
        if len(timings_ms) > MAX_TIMING_ENTRIES:
            raise ValueError(f"timings_ms exceeds maximum of {MAX_TIMING_ENTRIES} entries")
        for key, value in timings_ms.items():
            if not _is_finite_real(value) or float(value) < 0.0:
                raise ValueError(f"Invalid timing value for {key!r}: {value!r}")
            normalized_timings[sanitize_display_text(key)] = round(float(value), 2)

    return {
        "schema": "pyodide-llm.support-report.v1",
        "model_id": sanitize_display_text(model_id),
        "backend": sanitize_display_text(backend),
        "pyodide_version": sanitize_display_text(pyodide_version),
        "user_agent": sanitize_display_text(user_agent)[:256],
        "error": sanitize_display_text(error)[:1024],
        "timings_ms": normalized_timings,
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
    if not isinstance(cast(object, model), str) or not model.strip():
        raise ValueError(f"model must be a non-empty string, got {model!r}")
    msg_seq = _validate_sequence(messages, "messages", MAX_CHAT_MESSAGES)
    if not _is_finite_real(temperature):
        raise ValueError(f"temperature must be a finite number, got {temperature!r}")
    if not _is_finite_real(max_tokens):
        raise ValueError(f"max_tokens must be a finite number, got {max_tokens!r}")

    cleaned: list[dict[str, str]] = []
    for idx, msg in enumerate(msg_seq):
        if not isinstance(msg, Mapping):
            raise ValueError(f"messages[{idx}] must be a mapping, got {msg!r}")
        msg_map = cast(Mapping[str, Any], msg)
        role = msg_map.get("role", "user")
        content = msg_map.get("content", "")
        cleaned.append(
            {
                "role": "user" if role is None else str(role),
                "content": "" if content is None else str(content),
            }
        )

    clamped_temp = max(0.0, min(2.0, float(temperature)))
    clamped_max_tokens = max(1, min(MAX_OPENAI_MAX_TOKENS, int(max_tokens)))
    return {
        "model": model,
        "messages": cleaned,
        "temperature": clamped_temp,
        "max_tokens": clamped_max_tokens,
        "stream": bool(stream),
    }


def export_history_json(
    conversations: Sequence[Mapping[str, Any]],
    *,
    presets: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Serialize conversation history, branches, and presets deterministically."""
    conv_seq = _validate_sequence(conversations, "conversations", MAX_EXPORT_ITEMS)
    preset_seq = _validate_sequence(presets, "presets", MAX_EXPORT_ITEMS)

    conv_list: list[dict[str, Any]] = []
    for idx, conv in enumerate(conv_seq):
        if not isinstance(conv, Mapping):
            raise ValueError(f"conversations[{idx}] must be a mapping, got {conv!r}")
        conv_list.append(dict(cast(Mapping[str, Any], conv)))

    preset_list: list[dict[str, Any]] = []
    for idx, preset in enumerate(preset_seq):
        if not isinstance(preset, Mapping):
            raise ValueError(f"presets[{idx}] must be a mapping, got {preset!r}")
        preset_list.append(dict(cast(Mapping[str, Any], preset)))

    payload: dict[str, Any] = {
        "version": 1,
        "conversations": conv_list,
        "presets": preset_list,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def validate_checkpoint_transfer_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an exported/imported checkpoint transfer manifest."""
    if not isinstance(cast(object, manifest), Mapping):
        raise ValueError("manifest must be a mapping")
    required = ("model_id", "dtype", "total_bytes")
    missing = [k for k in required if k not in manifest]
    if missing:
        raise ValueError(f"Missing checkpoint transfer fields: {', '.join(missing)}")

    model_id = manifest["model_id"]
    dtype = manifest["dtype"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError(f"model_id must be a non-empty string, got {model_id!r}")
    if not isinstance(dtype, str) or not dtype.strip():
        raise ValueError(f"dtype must be a non-empty string, got {dtype!r}")

    raw_total_bytes = manifest["total_bytes"]
    if not _is_plain_int(raw_total_bytes):
        raise ValueError(f"total_bytes must be an integer, got {raw_total_bytes!r}")
    if raw_total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    if raw_total_bytes > MAX_CHECKPOINT_BYTES:
        raise ValueError(f"total_bytes exceeds maximum of {MAX_CHECKPOINT_BYTES}")

    raw_shards = manifest.get("shards", 1)
    if not _is_plain_int(raw_shards):
        raise ValueError(f"shards must be an integer, got {raw_shards!r}")
    if raw_shards <= 0:
        raise ValueError("shards must be positive")
    if raw_shards > MAX_CHECKPOINT_SHARDS:
        raise ValueError(f"shards exceeds maximum of {MAX_CHECKPOINT_SHARDS}")

    return {
        "model_id": model_id,
        "dtype": dtype,
        "total_bytes": raw_total_bytes,
        "shards": raw_shards,
    }
