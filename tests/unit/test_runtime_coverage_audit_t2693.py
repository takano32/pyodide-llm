"""T2693: Automated audit of tests/runtime/ against src/runtime/ —
verifies naming consistency, non-empty & non-duplicate test files, zero orphaned
relative imports, and active test coverage across core runtime subsystems."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_RUNTIME_DIR = REPO_ROOT / "tests/runtime"
SRC_RUNTIME_DIR = REPO_ROOT / "src/runtime"

VALID_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*\.(ts|py)$")
TS_IMPORT_RE = re.compile(
    r"""(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["'](\.[^"']+)["']"""
    r"""|import\(\s*["'](\.[^"']+)["']\s*\)"""
)

CORE_RUNTIME_SUBSYSTEMS = ("forward", "gpu", "kept", "shaders", "worker", "contracts")


def _runtime_test_files() -> list[Path]:
    return sorted(
        p
        for p in TESTS_RUNTIME_DIR.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in {".ts", ".py"}
    )


def _extract_relative_imports(ts_file: Path) -> list[str]:
    text = ts_file.read_text(encoding="utf-8")
    found: list[str] = []
    for match in TS_IMPORT_RE.finditer(text):
        spec = match.group(1) or match.group(2)
        if spec:
            found.append(spec)
    return found


def _resolve_ts_import(origin: Path, specifier: str) -> Path | None:
    candidate = (origin.parent / specifier).resolve()
    if candidate.is_file():
        return candidate
    if candidate.with_suffix(".ts").is_file():
        return candidate.with_suffix(".ts")
    if candidate.is_dir() and (candidate / "index.ts").is_file():
        return candidate / "index.ts"
    return None


def test_runtime_test_files_are_non_empty_unique_and_consistently_named() -> None:
    files = _runtime_test_files()
    assert len(files) >= 50, f"Expected substantial tests/runtime suite, found {len(files)}"

    seen_hashes: dict[str, Path] = {}
    for path in files:
        assert VALID_NAME_RE.match(path.name), f"Inconsistent filename in tests/runtime: {path.name}"
        raw = path.read_bytes()
        assert len(raw.strip()) > 0, f"Empty file in tests/runtime: {path.relative_to(REPO_ROOT)}"
        digest = hashlib.sha256(raw).hexdigest()
        assert digest not in seen_hashes, (
            f"Duplicate test file content: {path.relative_to(REPO_ROOT)} "
            f"matches {seen_hashes[digest].relative_to(REPO_ROOT)}"
        )
        seen_hashes[digest] = path


def test_runtime_tests_have_zero_orphaned_relative_imports() -> None:
    ts_files = [p for p in _runtime_test_files() if p.suffix == ".ts"]
    assert len(ts_files) > 0

    orphaned = [
        (ts_file.relative_to(REPO_ROOT).as_posix(), spec)
        for ts_file in ts_files
        for spec in _extract_relative_imports(ts_file)
        if _resolve_ts_import(ts_file, spec) is None
    ]

    assert orphaned == [], f"Orphaned relative imports in tests/runtime: {orphaned}"


def test_core_runtime_subsystems_have_direct_tests_runtime_coverage() -> None:
    for sub in CORE_RUNTIME_SUBSYSTEMS:
        assert (SRC_RUNTIME_DIR / sub).is_dir(), f"Expected src/runtime/{sub}/ directory"

    covered_subsystems: set[str] = set()
    covered_modules: set[str] = set()
    ts_files = [p for p in _runtime_test_files() if p.suffix == ".ts"]
    src_runtime_resolved = SRC_RUNTIME_DIR.resolve()

    for ts_file in ts_files:
        for spec in _extract_relative_imports(ts_file):
            resolved = _resolve_ts_import(ts_file, spec)
            if resolved is None:
                continue
            try:
                rel = resolved.relative_to(src_runtime_resolved)
            except ValueError:
                continue
            covered_modules.add(rel.as_posix())
            if len(rel.parts) > 1:
                covered_subsystems.add(rel.parts[0])

    missing_subsystems = [sub for sub in CORE_RUNTIME_SUBSYSTEMS if sub not in covered_subsystems]
    assert missing_subsystems == [], (
        f"Core src/runtime subsystems lacking direct tests/runtime coverage: {missing_subsystems}"
    )
    assert len(covered_modules) >= 20, (
        f"Expected >= 20 distinct src/runtime modules exercised, got {len(covered_modules)}"
    )


def test_runtime_check_files_and_python_verifiers_coexist_without_stem_collision_within_language() -> None:
    ts_stems: set[str] = set()
    py_stems: set[str] = set()
    for path in _runtime_test_files():
        normalized = path.stem.replace("_", "-")
        if path.suffix == ".ts":
            assert normalized not in ts_stems, f"Normalized TS stem collision: {path.name}"
            ts_stems.add(normalized)
        else:
            assert normalized not in py_stems, f"Normalized Python stem collision: {path.name}"
            py_stems.add(normalized)
