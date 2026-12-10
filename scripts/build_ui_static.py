#!/usr/bin/env python3
"""T974.1: Build-time Python generator for synchronous main-thread UI static tables."""
from __future__ import annotations

import json
from pathlib import Path

SYNC_UI_MODULES = (
    "fields",
    "parameters",
    "i18n",
    "recovery",
    "choosing",
    "lines",
    "folder",
    "thought",
    "remaining",
    "repository",
    "picker-state",
)

PARAMETER_BOUNDS = {
    "temperature": {"min": 0.0, "max": 2.0, "default": 0.7, "step": 0.05},
    "topp": {"min": 0.0, "max": 1.0, "default": 0.9, "step": 0.05},
    "top_k": {"min": 0, "max": 200, "default": 40, "step": 1},
    "min_p": {"min": 0.0, "max": 1.0, "default": 0.0, "step": 0.01},
    "repetition_penalty": {"min": 1.0, "max": 2.0, "default": 1.1, "step": 0.05},
    "max_tokens": {"min": 1, "max": 32768, "default": 512, "step": 1},
}

THOUGHT_TAG_PAIRS = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|channel|>thought", "<|channel|>final"),
)


def build_ui_static_payload(repo_root: Path) -> dict[str, object]:
    page_dir = repo_root / "src/page"
    present = [m for m in SYNC_UI_MODULES if (page_dir / f"{m}.ts").exists()]
    return {
        "version": 1,
        "sync_modules": present,
        "parameter_bounds": PARAMETER_BOUNDS,
        "thought_tags": [list(pair) for pair in THOUGHT_TAG_PAIRS],
        "reasoning_efforts": ["off", "low", "medium", "high"],
    }


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    print(json.dumps(build_ui_static_payload(repo_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
