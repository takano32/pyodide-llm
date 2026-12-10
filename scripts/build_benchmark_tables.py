#!/usr/bin/env python3
"""T973.2: Build-time Python generator for static benchmark table definitions."""
from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "src/benchmark/tables"


def collect_table_manifest(tables_dir: Path = TABLES_DIR) -> dict[str, object]:
    modules = sorted(p.stem for p in tables_dir.glob("*.ts"))
    return {
        "count": len(modules),
        "modules": modules,
        "modes": ["quick", "everything", "gpu"],
    }


def main() -> int:
    print(json.dumps(collect_table_manifest(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
