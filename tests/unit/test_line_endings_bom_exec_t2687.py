"""tests/unit/test_line_endings_bom_exec_t2687.py (T2687):
Lightweight lint test verifying LF line endings, zero UTF-8 BOM contamination,
and executable permission bit hygiene across tracked text/script files.
"""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

UTF8_BOM = b"\xef\xbb\xbf"
SCOPE_PREFIXES = ("src/", "scripts/", "tests/", ".github/", "docs/")
TEXT_EXTENSIONS = frozenset(
    {
        ".ts",
        ".tsx",
        ".js",
        ".mjs",
        ".cjs",
        ".py",
        ".sh",
        ".css",
        ".html",
        ".json",
        ".yml",
        ".yaml",
        ".md",
        ".wgsl",
        ".toml",
        ".txt",
        ".astro",
        ".svg",
    }
)
TEXT_FILENAMES = frozenset({"Makefile", ".gitignore", ".editorconfig"})
NON_EXEC_EXTENSIONS = frozenset({".ts", ".tsx", ".css", ".json", ".yml", ".yaml", ".md", ".wgsl"})


def _is_in_scope(rel_path: str) -> bool:
    if "/" not in rel_path:
        return True
    return rel_path.startswith(SCOPE_PREFIXES)


def _is_text_file(path: Path) -> bool:
    return path.suffix.lower() in TEXT_EXTENSIONS or path.name in TEXT_FILENAMES


def _tracked_text_files(root: Path = ROOT) -> list[tuple[str, Path]]:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    results: list[tuple[str, Path]] = []
    for rel in tracked:
        if not _is_in_scope(rel):
            continue
        full = root / rel
        if not full.is_file() or full.is_symlink():
            continue
        if _is_text_file(full):
            results.append((rel, full))
    return results


def _audit_files(files: list[tuple[str, Path]]) -> dict[str, list[str]]:
    crlf: list[str] = []
    bom: list[str] = []
    bad_exec: list[str] = []
    missing_shebang: list[str] = []

    for rel, full in files:
        raw = full.read_bytes()
        if raw.startswith(UTF8_BOM):
            bom.append(rel)
        if b"\r\n" in raw:
            crlf.append(rel)

        is_exec = bool(full.stat().st_mode & stat.S_IXUSR)
        if full.suffix.lower() in NON_EXEC_EXTENSIONS and is_exec:
            bad_exec.append(rel)
        if rel.startswith("scripts/") and is_exec and not raw.startswith(b"#!"):
            missing_shebang.append(rel)

    return {
        "crlf": crlf,
        "bom": bom,
        "bad_exec": bad_exec,
        "missing_shebang": missing_shebang,
    }


def test_tracked_text_files_have_lf_no_bom_and_clean_exec_bits() -> None:
    files = _tracked_text_files(ROOT)
    assert len(files) > 100, "Expected substantial number of tracked text files in repository"

    report = _audit_files(files)
    assert report["crlf"] == [], f"Tracked text files with CRLF line endings: {report['crlf'][:20]}"
    assert report["bom"] == [], f"Tracked text files with UTF-8 BOM: {report['bom'][:20]}"
    assert report["bad_exec"] == [], (
        f"Non-script data/source files with executable bit (0o100): {report['bad_exec'][:20]}"
    )
    assert report["missing_shebang"] == [], (
        f"Executable files in scripts/ missing '#!' shebang: {report['missing_shebang'][:20]}"
    )


def test_audit_helper_detects_crlf_bom_exec_and_missing_shebang(tmp_path: Path) -> None:
    # 1. Clean LF file
    clean_ts = tmp_path / "src" / "clean.ts"
    clean_ts.parent.mkdir(parents=True)
    clean_ts.write_bytes(b"export const x = 1;\n")

    # 2. CRLF file
    crlf_md = tmp_path / "docs" / "bad.md"
    crlf_md.parent.mkdir(parents=True)
    crlf_md.write_bytes(b"# Title\r\nbody\r\n")

    # 3. UTF-8 BOM file
    bom_json = tmp_path / "src" / "bom.json"
    bom_json.write_bytes(UTF8_BOM + b'{"ok": true}\n')

    # 4. Non-script file with executable bit
    exec_ts = tmp_path / "src" / "exec.ts"
    exec_ts.write_bytes(b"export const y = 2;\n")
    exec_ts.chmod(0o755)

    # 5. Executable script without shebang vs with shebang
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True)
    bad_script = scripts_dir / "no_shebang.py"
    bad_script.write_bytes(b"print('hi')\n")
    bad_script.chmod(0o755)

    good_script = scripts_dir / "with_shebang.py"
    good_script.write_bytes(b"#!/usr/bin/env python3\nprint('ok')\n")
    good_script.chmod(0o755)

    report = _audit_files(
        [
            ("src/clean.ts", clean_ts),
            ("docs/bad.md", crlf_md),
            ("src/bom.json", bom_json),
            ("src/exec.ts", exec_ts),
            ("scripts/no_shebang.py", bad_script),
            ("scripts/with_shebang.py", good_script),
        ]
    )

    assert report["crlf"] == ["docs/bad.md"]
    assert report["bom"] == ["src/bom.json"]
    assert report["bad_exec"] == ["src/exec.ts"]
    assert report["missing_shebang"] == ["scripts/no_shebang.py"]
