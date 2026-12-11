"""Catalog CLI subcommand handler: list and inspect models.json entries (T1481)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import IO, Any

from pyodide_llm.commands import EXIT_OK
from pyodide_llm.commands import emit_json as _emit_json


def _default_catalog_path() -> Path:
    return Path(__file__).resolve().parents[3] / "models.json"


def _cmd_catalog(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdout: IO[str],
) -> int:
    catalog_path = Path(args.catalog) if args.catalog else _default_catalog_path()
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    models = raw.get("models", []) if isinstance(raw, dict) else []
    query = (args.filter or "").strip().lower()
    matched = [
        m for m in models
        if isinstance(m, dict)
        and (
            not query
            or query in str(m.get("id", "")).lower()
            or query in str(m.get("name", "")).lower()
            or query in str(m.get("arch", "")).lower()
        )
    ]
    if args.as_json:
        _emit_json(
            {
                "ok": True,
                "command": "catalog",
                "backend": kernel_info["backend"],
                "count": len(matched),
                "models": [
                    {"id": m.get("id"), "name": m.get("name"), "arch": m.get("arch")}
                    for m in matched
                ],
            },
            stdout,
        )
    else:
        for m in matched:
            stdout.write(f"{m.get('id', '?')}\t{m.get('name', '')}\n")
    return EXIT_OK
