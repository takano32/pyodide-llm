"""T2688: Audit & regression tests for `tests/make/` build/fixture generators —
verifies cache-pollution resilience, deterministic seeded synthesis, isolated
caller-provided output paths, zero writes to tracked source directories, and
byte-identical overwrite immunity against stale prior build leftovers.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAKE_DIR = ROOT / "tests" / "make"

EXPECTED_LIBRARIES = {
    "made_up.py",
    "made_up_blocks.py",
    "made_up_pack.py",
    "made_up_tokenizers.py",
}

EXPECTED_CLI_GENERATORS = {
    "make_gemma2.py",
    "make_gemma3.py",
    "make_gemma4.py",
    "make_hf_fixture.py",
    "make_lfm2.py",
    "make_ptq1_0.py",
    "make_qwen35.py",
    "make_smollm3.py",
    "make_spark.py",
    "make_ternary.py",
}

# Patterns that would indicate hidden dependence on stale build leftovers or
# unisolated writes into tracked repository directories.
_FORBIDDEN_CACHE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dist/ path literal", re.compile(r"""["'](?:\./)?dist/""")),
    ("src/runtime/built/ path literal", re.compile(r"""["'](?:\./)?src/runtime/built/""")),
    (".tmp/ cache path literal", re.compile(r"""["'](?:\./)?\.tmp/""")),
    ("unseeded numpy global RNG", re.compile(r"\bnp\.random\.(?:rand|randn|randint|normal|uniform|choice)\(")),
    ("unseeded stdlib random", re.compile(r"\brandom\.(?:random|randint|uniform|choice)\(")),
)


def _iter_make_python_files() -> list[Path]:
    assert MAKE_DIR.is_dir(), f"Expected directory {MAKE_DIR} to exist"
    return sorted(p for p in MAKE_DIR.iterdir() if p.is_file() and p.suffix == ".py")


def test_make_directory_inventory_and_valid_python_ast() -> None:
    files = _iter_make_python_files()
    names = {p.name for p in files}
    assert EXPECTED_LIBRARIES.issubset(names)
    assert EXPECTED_CLI_GENERATORS.issubset(names)

    for path in files:
        source = path.read_text(encoding="utf-8")
        # Every script/module must parse cleanly as valid Python syntax.
        ast.parse(source, filename=str(path))


def test_make_scripts_have_no_hidden_cache_or_tracked_output_dependencies() -> None:
    for path in _iter_make_python_files():
        source = path.read_text(encoding="utf-8")
        for label, pattern in _FORBIDDEN_CACHE_PATTERNS:
            match = pattern.search(source)
            assert match is None, f"{path.name} contains forbidden {label}: {match.group(0)!r}"


def test_cli_generators_require_explicit_output_argument_and_never_hardcode_targets() -> None:
    for name in sorted(EXPECTED_CLI_GENERATORS):
        path = MAKE_DIR / name
        source = path.read_text(encoding="utf-8")
        assert "sys.argv[" in source, f"{name} must accept explicit caller output path via sys.argv"
        # CLI entrypoints must be guarded so importing helpers never triggers side effects.
        assert 'if __name__ == "__main__":' in source, f"{name} must guard CLI execution"


def test_make_smollm3_is_deterministic_and_immune_to_stale_leftovers(tmp_path: Path) -> None:
    script = MAKE_DIR / "make_smollm3.py"
    clean_prefix = tmp_path / "clean" / "smollm3"
    dirty_prefix = tmp_path / "dirty" / "smollm3"
    clean_prefix.parent.mkdir(parents=True)
    dirty_prefix.parent.mkdir(parents=True)

    # Pre-populate stale corrupted leftovers in the dirty output directory.
    for ext in (".bin", ".tokenizer.bin", ".json"):
        Path(f"{dirty_prefix}{ext}").write_bytes(b"STALE_POLLUTED_CACHE_BYTES_1234567890")

    before_make_files = sorted(p.name for p in MAKE_DIR.iterdir() if p.is_file())

    proc_clean = subprocess.run(
        [sys.executable, str(script), str(clean_prefix), "int8"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0, proc_clean.stderr

    proc_dirty = subprocess.run(
        [sys.executable, str(script), str(dirty_prefix), "int8"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dirty.returncode == 0, proc_dirty.stderr

    # Clean and pre-polluted runs must produce byte-identical artifacts.
    for ext in (".bin", ".tokenizer.bin", ".json"):
        clean_file = Path(f"{clean_prefix}{ext}")
        dirty_file = Path(f"{dirty_prefix}{ext}")
        assert clean_file.is_file() and clean_file.stat().st_size > 0
        assert dirty_file.is_file()
        assert dirty_file.read_bytes() == clean_file.read_bytes(), (
            f"Stale leftover polluted output for {ext}"
        )

    # Running generators must not drop any untracked artifacts inside tests/make/.
    after_make_files = sorted(p.name for p in MAKE_DIR.iterdir() if p.is_file())
    assert after_make_files == before_make_files
