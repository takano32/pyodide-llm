"""Catalog CLI subcommand handler: list and search models.json entries (T1481, T1491)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import IO, Any, cast

from pyodide_llm.commands import EXIT_OK
from pyodide_llm.commands import emit_json as _emit_json

__all__ = ["_cmd_catalog", "cmd_catalog", "filter_catalog_models"]


def _default_catalog_path() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    catalog_candidate = repo_root / "catalog" / "models.json"
    if catalog_candidate.is_file():
        return catalog_candidate
    return repo_root / "models.json"


def filter_catalog_models(models: list[Any], query: str | None) -> list[dict[str, Any]]:
    """Filter catalog model entries case-insensitively by id, family, name, or arch."""
    needle = (query or "").strip().lower()
    matched: list[dict[str, Any]] = []
    for entry in models:
        if not isinstance(entry, dict):
            continue
        entry_dict = cast(dict[str, Any], entry)
        if not needle:
            matched.append(entry_dict)
            continue
        fields = (
            str(entry_dict.get("id", "")),
            str(entry_dict.get("family", "")),
            str(entry_dict.get("name", "")),
            str(entry_dict.get("arch", "")),
            str(entry_dict.get("architecture", "")),
        )
        if any(needle in field.lower() for field in fields):
            matched.append(entry_dict)
    return matched


def cmd_catalog(
    args: argparse.Namespace,
    kernel_info: dict[str, Any],
    *,
    stdout: IO[str],
) -> int:
    catalog_path = Path(args.catalog) if args.catalog else _default_catalog_path()
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")
    try:
        raw: Any = json.loads(catalog_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid catalog JSON in {catalog_path}: {exc}") from exc

    models: Any
    if isinstance(raw, dict):
        raw_dict = cast(dict[str, Any], raw)
        models = raw_dict.get("models", [])
    elif isinstance(raw, list):
        models = cast(list[Any], raw)
    else:
        raise ValueError(f"Unexpected catalog format in {catalog_path}: expected object or list")

    raw_query = getattr(args, "search", None) or getattr(args, "filter", None) or ""
    query = raw_query.strip()
    models_list: list[Any] = cast(list[Any], models) if isinstance(models, list) else []
    matched = filter_catalog_models(models_list, query)

    if args.as_json:
        _emit_json(
            {
                "ok": True,
                "command": "catalog",
                "backend": kernel_info["backend"],
                "query": query or None,
                "count": len(matched),
                "models": [
                    {
                        "id": m.get("id"),
                        "name": m.get("name"),
                        "family": m.get("family"),
                        "arch": m.get("arch") or m.get("architecture"),
                    }
                    for m in matched
                ],
            },
            stdout,
        )
    else:
        for m in matched:
            family = m.get("family") or ""
            family_col = f"\t{family}" if family else ""
            stdout.write(f"{m.get('id', '?')}{family_col}\t{m.get('name', '')}\n")
    return EXIT_OK


_cmd_catalog = cmd_catalog
