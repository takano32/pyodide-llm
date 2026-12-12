"""Unit tests verifying T1409 smoke checks for Q4_K, ternary, binary, and RWKV-7 dummy."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "python"))


def _extract_formats_smoke_py() -> str:
    text = (REPO_ROOT / "tests" / "smoke" / "formats.ts").read_text(encoding="utf-8")
    m = re.search(r"export const FORMATS_SMOKE_PY = `(.+)`;", text, re.DOTALL)
    assert m is not None, "FORMATS_SMOKE_PY template literal not found"
    return m.group(1)


def test_formats_smoke_py_executes_cleanly() -> None:
    code = _extract_formats_smoke_py()
    ns: dict[str, object] = {}
    exec(compile(code, "tests/smoke/formats.ts", "exec"), ns)
    assert "_logits" in ns


def test_smoke_ts_wires_formats_smoke_py() -> None:
    smoke_ts = (REPO_ROOT / "tests" / "smoke.ts").read_text(encoding="utf-8")
    assert 'from "./smoke/formats.ts"' in smoke_ts
    assert "FORMATS_SMOKE_PY" in smoke_ts
