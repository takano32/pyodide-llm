"""UI panel formatting and view-model helpers for ui.zip (T3136.2.2)."""

from __future__ import annotations

import html
import math
from collections.abc import Mapping, Sequence
from typing import Any, Final

__all__ = [
    "CONTEXT_CRITICAL_RATIO",
    "CONTEXT_WARN_RATIO",
    "build_panel_view_model",
    "format_branch_summary",
    "format_bytes",
    "format_context_meter",
    "format_diagnostics_badge",
    "format_duration_ms",
    "format_preset_card",
    "format_tok_per_sec",
]

CONTEXT_WARN_RATIO: Final[float] = 0.75
CONTEXT_CRITICAL_RATIO: Final[float] = 0.90
_BYTE_UNITS: Final[tuple[str, ...]] = ("B", "KiB", "MiB", "GiB", "TiB")


def format_bytes(num_bytes: int | float) -> str:
    """Format a non-negative byte count as a human-readable binary string."""
    if isinstance(num_bytes, bool) or not math.isfinite(float(num_bytes)) or num_bytes < 0:
        return "0 B"
    value = float(num_bytes)
    unit_idx = 0
    while value >= 1024.0 and unit_idx < len(_BYTE_UNITS) - 1:
        value /= 1024.0
        unit_idx += 1
    if unit_idx == 0:
        return f"{int(value)} B"
    return f"{value:.1f} {_BYTE_UNITS[unit_idx]}"


def format_duration_ms(elapsed_ms: int | float) -> str:
    """Format elapsed milliseconds concisely for UI badges and reports."""
    if isinstance(elapsed_ms, bool) or not math.isfinite(float(elapsed_ms)) or elapsed_ms < 0:
        return "0 ms"
    ms = float(elapsed_ms)
    if ms < 1000.0:
        return f"{ms:.0f} ms"
    sec = ms / 1000.0
    if sec < 60.0:
        return f"{sec:.2f} s"
    mins, rem = divmod(sec, 60.0)
    return f"{int(mins)}m {rem:.1f}s"


def format_tok_per_sec(tokens: int, elapsed_ms: int | float) -> str:
    """Format generation throughput in tokens/sec."""
    if isinstance(tokens, bool) or tokens <= 0 or isinstance(elapsed_ms, bool):
        return "0.0 tok/s"
    ms = float(elapsed_ms)
    if not math.isfinite(ms) or ms <= 0.0:
        return "0.0 tok/s"
    return f"{(tokens * 1000.0) / ms:.1f} tok/s"


def format_context_meter(used_tokens: int, max_tokens: int) -> dict[str, Any]:
    """Compute context-window utilization meter state for thin DOM rendering."""
    used = max(0, int(used_tokens))
    cap = max(1, int(max_tokens))
    ratio = min(1.0, used / cap)
    if ratio >= CONTEXT_CRITICAL_RATIO:
        level = "critical"
    elif ratio >= CONTEXT_WARN_RATIO:
        level = "warn"
    else:
        level = "ok"
    return {
        "used": used,
        "max": cap,
        "ratio": round(ratio, 4),
        "percent": round(ratio * 100.0, 1),
        "level": level,
        "label": f"{used:,} / {cap:,} ({ratio * 100.0:.0f}%)",
    }


def format_branch_summary(branches: Sequence[Mapping[str, Any]], *, active_id: str | None = None) -> list[dict[str, Any]]:
    """Build sanitized branch list view models for conversation branch panels."""
    out: list[dict[str, Any]] = []
    for idx, br in enumerate(branches):
        bid = str(br.get("id", f"branch-{idx}"))
        title = html.escape(str(br.get("title", bid)).strip() or bid, quote=True)
        turns = max(0, int(br.get("turns", 0)))
        out.append(
            {
                "id": bid,
                "title": title,
                "turns": turns,
                "active": active_id is not None and bid == active_id,
            }
        )
    return out


def format_preset_card(preset: Mapping[str, Any]) -> dict[str, Any]:
    """Format a sampling/prompt preset card with clamped numeric fields."""
    name = html.escape(str(preset.get("name", "Default")).strip() or "Default", quote=True)
    temp = float(preset.get("temperature", 0.7))
    top_p = float(preset.get("top_p", 0.95))
    max_tokens = max(1, int(preset.get("max_tokens", 512)))
    return {
        "name": name,
        "temperature": round(min(max(temp if math.isfinite(temp) else 0.7, 0.0), 2.0), 2),
        "top_p": round(min(max(top_p if math.isfinite(top_p) else 0.95, 0.0), 1.0), 2),
        "max_tokens": max_tokens,
    }


def format_diagnostics_badge(backend: str, memory_bytes: int, *, throttled: bool = False) -> dict[str, Any]:
    """Build a compact diagnostics/thermal badge view model."""
    clean_backend = html.escape(backend.strip() or "cpu", quote=True)
    return {
        "backend": clean_backend,
        "memory_label": format_bytes(memory_bytes),
        "throttled": bool(throttled),
        "severity": "warn" if throttled else "ok",
    }


def build_panel_view_model(
    panel_id: str,
    *,
    status: str = "closed",
    items: Sequence[Mapping[str, Any]] = (),
    error: str | None = None,
) -> dict[str, Any]:
    """Assemble a JSON-serializable view model consumed by thin DOM panel bindings."""
    clean_err = html.escape(error.strip(), quote=True) if isinstance(error, str) and error.strip() else None
    return {
        "panel_id": panel_id.strip(),
        "status": status,
        "visible": status != "closed",
        "busy": status == "busy",
        "item_count": len(items),
        "items": [dict(item) for item in items],
        "error": clean_err,
    }
