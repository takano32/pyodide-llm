"""T1454: Drift-prevention contract tests syncing src/runtime/benchmark/madeup.ts
with src/python/engine/ fact tables (layout.LAYOUTS, plan.forward_plan, python_facts.py)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

import engine.layout as layout_mod
import python_facts


def _extract_ts_const_json(ts_path: Path, const_name: str) -> object:
    text = ts_path.read_text(encoding="utf-8")
    m = re.search(rf"export const {const_name}\s*=\s*(.+?)\s+as const;", text, re.DOTALL)
    assert m is not None, f"Could not find `export const {const_name} = ... as const;` in {ts_path}"
    return json.loads(m.group(1))


def test_t1454_madeup_fact_matches_live_python_plan():
    """Built facts/madeup.ts matches live python_facts.madeup() with zero drift."""
    built = _extract_ts_const_json(ROOT / "src/runtime/built/facts/madeup.ts", "PYTHON_MADEUP")
    live = python_facts.madeup()
    assert built == live, (
        "src/runtime/built/facts/madeup.ts drifted from src/python/engine/plan.py; "
        "run `python3 scripts/python_facts.py` to resync."
    )
    assert built["plan"]["arch"] in layout_mod.LAYOUTS
    assert built["size"] > 0
    assert len(built["header"]) == 7


def test_t1454_architectures_fact_covers_all_engine_layouts():
    """Built facts/architectures.ts stays in 1:1 sync with engine/layout.py LAYOUTS."""
    built_arch = _extract_ts_const_json(ROOT / "src/runtime/built/facts/architectures.ts", "PYTHON_ARCHITECTURES")
    assert isinstance(built_arch, dict)
    expected_keys = {str(k) for k in layout_mod.LAYOUTS}
    actual_keys = set(built_arch.keys())
    assert actual_keys == expected_keys, (
        f"Architecture fact table drift: missing={sorted(expected_keys - actual_keys)}, "
        f"extra={sorted(actual_keys - expected_keys)}"
    )
