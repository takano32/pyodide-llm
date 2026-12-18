#!/usr/bin/env python3
"""python_archive.py (T367.2): the site's Python as two archives, which the worker fetches whole and unpacks in Pyodide
(src/runtime/worker/pyodide.ts): one request where there were fifteen, and nineteen for a conversion.

    python3 python_archive.py [<the folder of the sources> [<the folder to write into>]]     (src/python, src/runtime/built)

    engine.zip      llm.py and every .py of engine/       what every visit imports
    converter.zip   llama2_convert.py and every .py of convert/    fetched when a model is first converted

What goes in is found by walking: a module's window and every .py under its package's folder. No list is kept (the
worker had one, public/python.js, and a test to hold it to the folder: a part that was not listed was not fetched).
tests/contracts/python-archive-check.ts holds the archives to what the tools walk (tests/tree.ts) and to every .py there is.

The same sources give the same bytes, on any day and whatever the files' dates and modes are: the names in order, every
date 1980-01-01, every mode 644, deflate at level 9. So an archive's bytes change when the Python does and not
otherwise (another version of zlib may deflate to other bytes: a deployment is built in one place).

No binary is committed: the archives are built before every build and every `npm run dev` (package.json), and by
`make python`. Only the standard library is used."""
from __future__ import annotations

import ast
import io
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

# an archive's name -> its module's window and its package's folder
ARCHIVES = {"engine.zip": ("llm.py", "engine"), "converter.zip": ("llama2_convert.py", "convert")}
DATE = (1980, 1, 1, 0, 0, 0)  # the first date a zip can say


def _resolve_dir(raw: str | Path) -> Path:
    here = Path(__file__).resolve().parent.parent
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (here / path).resolve()


def _write_if_changed(target: Path, data: bytes) -> None:
    if not target.is_file() or target.read_bytes() != data:
        target.write_bytes(data)


def names(sources, window, package):
    """The files of one archive, as their paths from the sources' folder with "/" between, in order."""
    sources = Path(sources)
    if not sources.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {sources}")
    window_path = sources / window
    if not window_path.is_file():
        raise FileNotFoundError(f"Entry module does not exist: {window_path}")
    package_dir = sources / package
    if not package_dir.is_dir():
        raise FileNotFoundError(f"Package directory does not exist: {package_dir}")
    parts = [
        path.relative_to(sources).as_posix()
        for path in package_dir.rglob("*.py")
        if "__pycache__" not in path.parts and path.is_file()
    ]
    return sorted([window, *parts])


def archive(sources, window, package):
    """One archive's bytes."""
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as file:
        for name in names(sources, window, package):
            entry = zipfile.ZipInfo(name, date_time=DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3  # (Unix, whatever machine builds: the field is in the bytes)
            entry.external_attr = 0o100644 << 16
            file.writestr(entry, (Path(sources) / name).read_bytes(), compresslevel=9)
    return held.getvalue()


def main(sources="src/python", out="src/runtime/built"):
    sources, out = _resolve_dir(sources), _resolve_dir(out)
    if not sources.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {sources}")
    if out.exists() and not out.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {out}")
    built: list[tuple[str, int, bytes]] = []
    for name, (window, package) in ARCHIVES.items():
        file_list = names(sources, window, package)
        made = archive(sources, window, package)
        built.append((name, len(file_list), made))
    out.mkdir(parents=True, exist_ok=True)
    for name, count, made in built:
        _write_if_changed(out / name, made)
        print(f"{name}: {count} files, {len(made):,} bytes")
    # (T628.1: and the facts of the Python the TypeScript reads, beside the archives: a build's and the development
    # server's start make them so, as `make kernels` does)
    import python_facts

    print(f"facts: {python_facts.write(out)}")


# T967.1: 5-way functional reproducible ZIP split (core / converter / gpu / benchmark / ui)
# for on-demand Pyodide unpacking without bloating mobile cold start.
FEATURE_BUCKETS: tuple[str, ...] = ("core", "converter", "gpu", "benchmark", "ui")

_GPU_STEMS = {"gpu_layouts", "gpu_placement", "mmproj", "vit_preprocess"}
_BENCHMARK_STEMS = {"benchmark", "benchmark_tables", "bench", "metrics", "calibration", "perplexity"}
_UI_STEMS = {
    "asr",
    "decide",
    "rag_hybrid",
    "rag",
    "structured_doc",
    "ui_opfs_plan",
    "structured_doc_types",
    "structured_doc_glossary",
    "structured_doc_parsers",
    "structured_doc_tables",
    "pfml",
    "translate",
    "markdown",
    "support_report",
}


def classify_feature_bucket(rel_path: str) -> str:
    """Assign each `src/python/**/*.py` file to one of the 5 functional archives."""
    if rel_path == "llama2_convert.py" or rel_path.startswith("convert/"):
        return "converter"
    if rel_path.startswith("gpu/"):
        return "gpu"
    if rel_path.startswith("benchmark/"):
        return "benchmark"
    if rel_path.startswith("ui/"):
        return "ui"
    stem = Path(rel_path).stem
    if stem in _GPU_STEMS or "gpu" in stem or "wgsl" in stem:
        return "gpu"
    if stem in _BENCHMARK_STEMS or "bench" in stem:
        return "benchmark"
    if stem in _UI_STEMS or "panel" in stem:
        return "ui"
    return "core"


def feature_names(sources: str | Path) -> dict[str, list[str]]:
    """Partition all `.py` files under `sources` into the 5 functional buckets deterministically."""
    root = Path(sources)
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    buckets: dict[str, list[str]] = {b: [] for b in FEATURE_BUCKETS}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        buckets[classify_feature_bucket(rel)].append(rel)
    return {b: sorted(files) for b, files in buckets.items()}


def archive_files(sources: str | Path, rel_paths: list[str]) -> bytes:
    """Build a reproducible deflate-9 ZIP containing `rel_paths` from `sources`."""
    root = Path(sources)
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as zf:
        for name in sorted(rel_paths):
            entry = zipfile.ZipInfo(name, date_time=DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            zf.writestr(entry, (root / name).read_bytes(), compresslevel=9)
    return held.getvalue()


def build_feature_archives(
    sources: str | Path = "src/python",
    out: str | Path = "src/runtime/built/features",
) -> dict[str, bytes]:
    """Write reproducible 5-way functional ZIPs (`core.zip`..`ui.zip`) into `out`."""
    src_dir = _resolve_dir(sources)
    out_dir = _resolve_dir(out)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")
    if out_dir.exists() and not out_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {out_dir}")
    buckets = feature_names(src_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, bytes] = {}
    for bucket, files in buckets.items():
        data = archive_files(src_dir, files)
        _write_if_changed(out_dir / f"{bucket}.zip", data)
        result[f"{bucket}.zip"] = data
    return result


# T1023 / T3135.1.2: Explicit byte budgets & purity/compression audit gates for main and 5-way Python ZIPs.
# Recalibrated after T3056-T3134 model-family expansion (+30 modules across engine/ and convert/) with ~11-12% headroom.
ARCHIVE_BUDGET_BYTES: dict[str, int] = {
    "engine.zip": 600_000,     # actual 538,553 B (~11.4% headroom)
    "converter.zip": 430_000,  # actual 384,863 B (~11.7% headroom)
}

FEATURE_BUDGET_BYTES: dict[str, int] = {
    "core.zip": 500_000,       # actual 446,548 B (~12.0% headroom)
    "converter.zip": 430_000,  # actual 384,863 B (~11.7% headroom)
    "gpu.zip": 32_000,         # actual 23,298 B (~37.3% headroom)
    "benchmark.zip": 16_000,   # actual 5,057 B
    "ui.zip": 72_000,          # actual 63,716 B (~13.0% headroom)
}


def _is_forbidden_archive_member(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    name = Path(rel_path).name
    if "__pycache__" in parts or "tests" in parts:
        return True
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"


def _estimate_docstring_bytes(source_text: str) -> int:
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return 0
    total = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                total += len(doc.encode("utf-8"))
    return total


def audit_archives(
    sources: str | Path = "src/python",
    archive_budgets: dict[str, int] | None = None,
    feature_budgets: dict[str, int] | None = None,
) -> dict[str, object]:
    """Audit main & 5-way feature ZIPs for byte budgets, deflate-9 ratio, docstring share, and test leakage."""
    src_dir = _resolve_dir(sources)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")
    a_budgets = archive_budgets if archive_budgets is not None else ARCHIVE_BUDGET_BYTES
    f_budgets = feature_budgets if feature_budgets is not None else FEATURE_BUDGET_BYTES

    def inspect_zip(label: str, files: list[str], data: bytes, budget: int) -> dict[str, object]:
        raw_bytes = 0
        doc_bytes = 0
        forbidden: list[str] = []
        for rel in files:
            if _is_forbidden_archive_member(rel):
                forbidden.append(rel)
            content = (src_dir / rel).read_bytes()
            raw_bytes += len(content)
            doc_bytes += _estimate_docstring_bytes(content.decode("utf-8", errors="ignore"))
        compressed = len(data)
        ratio = round(compressed / raw_bytes, 4) if raw_bytes else 0.0
        doc_share = round(doc_bytes / raw_bytes, 4) if raw_bytes else 0.0
        return {
            "name": label,
            "file_count": len(files),
            "raw_bytes": raw_bytes,
            "compressed_bytes": compressed,
            "budget_bytes": budget,
            "within_budget": compressed <= budget,
            "compression_ratio": ratio,
            "docstring_bytes": doc_bytes,
            "docstring_share": doc_share,
            "forbidden_files": forbidden,
        }

    main_reports: list[dict[str, object]] = []
    for name, (window, package) in ARCHIVES.items():
        files = names(src_dir, window, package)
        data = archive(src_dir, window, package)
        main_reports.append(inspect_zip(name, files, data, a_budgets.get(name, 10**9)))

    feature_reports: list[dict[str, object]] = []
    for bucket, files in feature_names(src_dir).items():
        label = f"{bucket}.zip"
        data = archive_files(src_dir, files)
        feature_reports.append(inspect_zip(label, files, data, f_budgets.get(label, 10**9)))

    violations: list[str] = []
    for rep in [*main_reports, *feature_reports]:
        if not rep["within_budget"]:
            violations.append(
                f"{rep['name']} exceeds budget ({rep['compressed_bytes']} > {rep['budget_bytes']})"
            )
        if rep["forbidden_files"]:
            violations.append(f"{rep['name']} contains forbidden files: {rep['forbidden_files']}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "main": main_reports,
        "features": feature_reports,
    }


def cli(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    if args and args[0] == "--audit":
        if len(args) > 2:
            print("ERROR: --audit accepts at most one sources directory argument", file=sys.stderr)
            return 2
        src_arg = args[1] if len(args) == 2 else "src/python"
        try:
            report = audit_archives(src_arg)
        except (FileNotFoundError, NotADirectoryError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        for group in ("main", "features"):
            rows = report[group]
            if isinstance(rows, list):
                for row in rows:
                    print(
                        f"[{group}] {row['name']}: {row['compressed_bytes']:,} / {row['budget_bytes']:,} B "
                        f"(raw {row['raw_bytes']:,} B, ratio {row['compression_ratio']:.2f}, "
                        f"docs {row['docstring_share'] * 100:.1f}%, files {row['file_count']})"
                    )
        if not report["ok"]:
            violations = report["violations"]
            if isinstance(violations, list):
                for v in violations:
                    print(f"ERROR: {v}", file=sys.stderr)
            return 1
        return 0

    if any(arg.startswith("-") for arg in args):
        bad = next(arg for arg in args if arg.startswith("-"))
        print(f"ERROR: unknown option: {bad}", file=sys.stderr)
        return 2

    if len(args) > 2:
        print("ERROR: expected at most 2 positional arguments: [sources [out]]", file=sys.stderr)
        return 2

    try:
        main(*args)
    except (FileNotFoundError, NotADirectoryError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
