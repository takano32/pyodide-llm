"""Unit tests for T3154.1.2 scripts/sync_python_ts_boundary.py."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import scripts.sync_python_ts_boundary as sync_boundary

REPO_ROOT = Path(__file__).resolve().parents[2]
BOUNDARY_DOC = REPO_ROOT / "docs" / "notes" / "python-ts-boundary.md"


def test_check_passes_on_in_sync_boundary_doc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src_file = tmp_path / "src" / "demo.ts"
    test_file = tmp_path / "tests" / "demo.test.ts"
    src_file.parent.mkdir(parents=True)
    test_file.parent.mkdir(parents=True)
    src_file.write_text("export const a = 1;\nexport const b = 2;\n", encoding="utf-8")
    test_file.write_text("import { a } from '../src/demo';\nconsole.log(a);\n// ok\n", encoding="utf-8")

    doc = tmp_path / "python-ts-boundary.md"
    doc.write_text(
        "## 分類サマリ\n\n"
        "| 層 | ファイル数 | 行数 |\n"
        "|---|---:|---:|\n"
        "| Layer 2: Python テスト統一 | 1 | 3 |\n"
        "| Layer 3: TS/AS/WGSL 残留 | 1 | 2 |\n"
        "| **合計** | **2** | **5** |\n\n"
        "## 全ファイル分類表\n\n"
        "| パス | 行数 | 分類 | 根拠・担当タスク |\n"
        "|---|---:|---|---|\n"
        "| `src/demo.ts` | 2 | Layer 3: TS/AS/WGSL 残留 | demo |\n"
        "| `tests/demo.test.ts` | 3 | Layer 2: Python テスト統一 | test |\n",
        encoding="utf-8",
    )

    rc = sync_boundary.main(["--check", "--doc", str(doc), "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "OK" in out


def test_check_and_write_on_stale_temporary_copy(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    original = BOUNDARY_DOC.read_text(encoding="utf-8")

    # Introduce intentionally stale line counts on both src/... and tests/... rows
    # as well as stale summary total counts.
    src_match = re.search(r"^\|\s*`(src/[^`]+\.tsx?)`\s*\|\s*(\d+)\s*\|", original, re.MULTILINE)
    test_match = re.search(r"^\|\s*`(tests/[^`]+\.tsx?)`\s*\|\s*(\d+)\s*\|", original, re.MULTILINE)
    assert src_match is not None and test_match is not None

    src_path, src_lines = src_match.group(1), int(src_match.group(2))
    test_path, test_lines = test_match.group(1), int(test_match.group(2))

    stale = original.replace(
        f"| `{src_path}` | {src_lines} |",
        f"| `{src_path}` | {src_lines + 17} |",
        1,
    )
    stale = stale.replace(
        f"| `{test_path}` | {test_lines} |",
        f"| `{test_path}` | {max(1, test_lines - 5)} |",
        1,
    )
    stale = re.sub(
        r"(\|\s*\*\*合計\*\*\s*\|\s*\*\*)(\d+)(\*\*\s*\|\s*\*\*)([\d,]+)(\*\*)",
        r"\g<1>999\g<3>999,999\g<5>",
        stale,
        count=1,
    )

    tmp_doc = tmp_path / "python-ts-boundary.md"
    tmp_doc.write_text(stale, encoding="utf-8")

    # --check must fail with a clear diff summary
    rc_check = sync_boundary.main(["--check", "--doc", str(tmp_doc), "--root", str(REPO_ROOT)])
    captured = capsys.readouterr()
    assert rc_check == 1
    assert "OUT OF SYNC" in captured.out
    assert src_path in captured.out
    assert test_path in captured.out
    assert "合計" in captured.out

    # --write must fix the temporary copy in place
    rc_write = sync_boundary.main(["--write", "--doc", str(tmp_doc), "--root", str(REPO_ROOT)])
    write_out = capsys.readouterr().out
    assert rc_write == 0
    assert "UPDATED" in write_out

    # Subsequent --check must exit 0 and every summary total must match detail rows
    rc_recheck = sync_boundary.main(["--check", "--doc", str(tmp_doc), "--root", str(REPO_ROOT)])
    recheck_out = capsys.readouterr().out
    assert rc_recheck == 0
    assert "OK" in recheck_out

    synced = tmp_doc.read_text(encoding="utf-8")
    detail_rows = re.findall(
        r"^\|\s*`([^`]+\.tsx?)`\s*\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|",
        synced,
        re.MULTILINE,
    )
    by_layer: dict[str, tuple[int, int]] = {}
    for _, lines_s, layer in detail_rows:
        fc, lc = by_layer.get(layer, (0, 0))
        by_layer[layer] = (fc + 1, lc + int(lines_s))

    tot_match = re.search(
        r"^\|\s*\*\*合計\*\*\s*\|\s*\*\*(\d+)\*\*\s*\|\s*\*\*([\d,]+)\*\*\s*\|",
        synced,
        re.MULTILINE,
    )
    assert tot_match is not None
    assert int(tot_match.group(1)) == len(detail_rows)
    assert int(tot_match.group(2).replace(",", "")) == sum(int(n) for _, n, _ in detail_rows)

    for layer, (expected_fc, expected_lc) in by_layer.items():
        assert f"| {layer} | {expected_fc} | {expected_lc:,} |" in synced


def test_sync_reports_missing_file_without_corrupting_doc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    doc = tmp_path / "boundary.md"
    content = (
        "## 分類サマリ\n\n"
        "| 層 | ファイル数 | 行数 |\n"
        "|---|---:|---:|\n"
        "| Layer 3: TS/AS/WGSL 残留 | 1 | 10 |\n"
        "| **合計** | **1** | **10** |\n\n"
        "## 全ファイル分類表\n\n"
        "| パス | 行数 | 分類 | 根拠・担当タスク |\n"
        "|---|---:|---|---|\n"
        "| `src/nonexistent_phantom.ts` | 10 | Layer 3: TS/AS/WGSL 残留 | phantom |\n"
    )
    doc.write_text(content, encoding="utf-8")

    rc_check = sync_boundary.main(["--check", "--doc", str(doc), "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc_check == 1
    assert "src/nonexistent_phantom.ts" in out

    rc_write = sync_boundary.main(["--write", "--doc", str(doc), "--root", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc_write == 1
    assert "src/nonexistent_phantom.ts" in err
    assert doc.read_text(encoding="utf-8") == content
