"""Python-first / TypeScript 3-layer boundary gate (T966.2, T966.3, T1406)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from engine.decide import validate_questions_payload

ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_DOC = ROOT / "docs" / "notes" / "python-ts-boundary.md"


def _documented_ts_paths() -> set[str]:
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    return set(re.findall(r"^\|\s*`([^`]+\.tsx?)`\s*\|", text, re.MULTILINE))


def recommend_layer(rel_path: str) -> tuple[str, str]:
    """Recommend a Python-first boundary Layer and rationale for a TS/TSX file path (T1406)."""
    norm = rel_path.replace("\\", "/")
    if norm.startswith(("scripts/", "src/models/")):
        return ("Layer 1: ビルド時 Python 生成", "カタログ・ビルド補助（Python 正本・静的生成優先）")
    if norm.startswith("src/page/") and norm.endswith(".tsx"):
        return ("Layer 3: TS/AS/WGSL 残留", "Preact/DOM 描画コンポーネント")
    if norm.startswith(("src/runtime/gpu/", "src/runtime/sw")):
        return ("Layer 3: TS/AS/WGSL 残留", "WebGPU / Service Worker ブラウザ固有ランタイム")
    if norm.startswith("src/runtime/worker/"):
        return ("Layer 2: Worker Pyodide", "Worker 制御・Pyodide ブリッジ（純ロジックは Python 移行検討）")
    if norm.startswith("src/page/"):
        return ("Layer 2: Worker Pyodide", "ページ制御・UI 接着（純ロジックは Python 移行検討）")
    return ("Layer 2: Worker Pyodide", "要レビュー（ホットパス/DOM 接着なら Layer 3、純ロジックなら Python 移行）")


def format_undocumented_error(undocumented: list[str]) -> str:
    """Build an actionable boundary-gate error message with per-file Layer recommendations."""
    lines = [
        "Undocumented TS/TSX files detected. Classify each file in docs/notes/python-ts-boundary.md "
        "(and update the **合計** row):",
    ]
    for rel in undocumented:
        layer, reason = recommend_layer(rel)
        lines.append(f"  - `{rel}` -> 推奨候補: {layer} ({reason})")
        lines.append(f"    | `{rel}` | {layer} | {reason} |")
    return "\n".join(lines)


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
    assert undocumented == [], format_undocumented_error(undocumented)


def test_recommend_layer_and_error_formatting() -> None:
    assert recommend_layer("scripts/new-tool.ts")[0].startswith("Layer 1")
    assert recommend_layer("src/models/new-cat.ts")[0].startswith("Layer 1")
    assert recommend_layer("src/runtime/worker/new-helper.ts")[0].startswith("Layer 2")
    assert recommend_layer("src/page/new-helper.ts")[0].startswith("Layer 2")
    assert recommend_layer("src/page/new-widget.tsx")[0].startswith("Layer 3")
    assert recommend_layer("src/runtime/gpu/new-pass.ts")[0].startswith("Layer 3")

    msg = format_undocumented_error(["src/page/foo.tsx", "scripts/bar.ts"])
    assert "docs/notes/python-ts-boundary.md" in msg
    assert "`src/page/foo.tsx`" in msg and "Layer 3" in msg
    assert "`scripts/bar.ts`" in msg and "Layer 1" in msg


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


def test_no_stale_documented_ts_paths() -> None:
    """Every TS/TSX file recorded in python-ts-boundary.md must exist on disk (T1415)."""
    stale = sorted(rel for rel in _documented_ts_paths() if not (ROOT / rel).is_file())
    assert stale == [], f"Stale (deleted) TS/TSX paths remain in python-ts-boundary.md: {stale}"


def test_layer2_migration_priority_roadmap_and_summary_totals() -> None:
    """Boundary doc must include T1415 Layer 2 priority order and accurate summary count."""
    text = BOUNDARY_DOC.read_text(encoding="utf-8")
    assert "T1415" in text
    for tier in ("P1（最優先）", "P2（高）", "P3（中）", "P4（低・薄接着維持）"):
        assert tier in text, f"Missing Layer 2 migration priority tier: {tier}"

    m = re.search(r"^\|\s*\*\*合計\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|", text, re.MULTILINE)
    assert m is not None, "Summary total row not found in python-ts-boundary.md"
    documented_count = len(_documented_ts_paths())
    assert int(m.group(1)) == documented_count, (
        f"Summary total ({m.group(1)}) != documented table rows ({documented_count})"
    )
