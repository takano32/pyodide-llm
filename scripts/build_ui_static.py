#!/usr/bin/env python3
"""T974.1: Build-time Python generator for synchronous main-thread UI static tables."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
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
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository root directory does not exist: {repo_root}")
    page_dir = repo_root / "src/page"
    if not page_dir.is_dir():
        raise FileNotFoundError(f"UI page directory does not exist: {page_dir}")
    present = [m for m in SYNC_UI_MODULES if (page_dir / f"{m}.ts").is_file()]
    return {
        "version": 1,
        "sync_modules": present,
        "parameter_bounds": PARAMETER_BOUNDS,
        "thought_tags": [list(pair) for pair in THOUGHT_TAG_PAIRS],
        "reasoning_efforts": ["off", "low", "medium", "high"],
    }


def render_ui_static_json(repo_root: Path) -> str:
    payload = build_ui_static_payload(repo_root)
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic static UI tables JSON for main-thread modules.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory containing src/page (default: project root).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output file path. Prints JSON to stdout when omitted.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --output already exists and matches generated output byte-for-byte.",
    )
    args = parser.parse_args(argv)
    if args.check and args.output is None:
        parser.error("--check requires --output")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rendered = render_ui_static_json(args.repo_root)
    except (FileNotFoundError, OSError) as exc:
        print(f"build_ui_static: {exc}", file=sys.stderr)
        return 1

    if args.output is None:
        sys.stdout.write(rendered)
        return 0

    output_path: Path = args.output
    if output_path.is_dir():
        print(f"build_ui_static: output path is a directory: {output_path}", file=sys.stderr)
        return 1

    if args.check:
        if not output_path.is_file():
            print(f"build_ui_static: output file missing: {output_path}", file=sys.stderr)
            return 1
        try:
            existing = output_path.read_text(encoding="utf-8")
        except OSError as exc:
            print(f"build_ui_static: failed to read {output_path}: {exc}", file=sys.stderr)
            return 1
        if existing != rendered:
            print(f"build_ui_static: output file is out of date: {output_path}", file=sys.stderr)
            return 1
        return 0

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not output_path.is_file() or output_path.read_text(encoding="utf-8") != rendered:
            output_path.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        print(f"build_ui_static: failed to write {output_path}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
