"""Python-first / TypeScript 3-layer boundary gate (T966.2, T966.3)."""

from __future__ import annotations

from pathlib import Path
import re
import pytest

from engine.decide import validate_questions_payload

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_DOC = ROOT / "docs" / "notes" / "python-ts-boundary.md"


def _documented_ts_paths() -> set[str]:
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    return set(re.findall(r"^\|\s*`([^`]+\.tsx?)`\s*\|", text, re.MULTILINE))


def test_boundary_doc_exists_with_three_layers_and_zero_pyodide_gate() -> None:
    assert BOUNDARY_DOC.is_file()
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    assert "Layer 1" in text
    assert "Layer 2" in text
    assert "Layer 3" in text
    assert "T967" in text
    assert "pyodide-optional.ts" in text


def test_no_undocumented_ts_files_in_guarded_directories() -> None:
    """Prevent silent addition of new pure-logic TS files without boundary classification."""
    documented = _documented_ts_paths()
    guarded_roots = [
        ROOT / "src" / "runtime",
        ROOT / "src" / "models",
        ROOT / "src" / "page",
        ROOT / "scripts",
    ]
    undocumented: list[str] = []
    for base in guarded_roots:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in (".ts", ".tsx"):
                continue
            if "built" in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel not in documented:
                undocumented.append(rel)
    assert undocumented == [], (
        "New TS/TSX files must be justified and classified in docs/notes/python-ts-boundary.md: "
        f"{undocumented}"
    )


def test_decide_tsx_no_longer_imports_valibot() -> None:
    text = (ROOT / "src" / "page" / "decide.tsx").read_text(encoding="utf-8")
    assert "valibot" not in text


def test_validate_questions_payload_ssot() -> None:
    parsed = validate_questions_payload(
        [
            {"name": "q1", "type": "boolean", "prompt": "ok?"},
            {"name": "q2", "type": "select", "prompt": "pick", "options": ["a", "b"], "nullable": True},
        ]
    )
    assert len(parsed) == 2
    assert parsed[0]["nullable"] is False
    assert parsed[1]["options"] == ["a", "b"]

    with pytest.raises(ValueError):
        validate_questions_payload({"not": "a list"})

    with pytest.raises(ValueError):
        validate_questions_payload([{"name": 123}])
