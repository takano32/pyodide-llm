#!/usr/bin/env python3
"""python_archive.py (T367.2): the site's Python as two archives, which the worker fetches whole and unpacks in Pyodide
(src/runtime/worker/pyodide.ts): one request where there were fifteen, and nineteen for a conversion.

    python3 python_archive.py [<the folder of the sources> [<the folder to write into>]]     (src/python, src/runtime/built)

    engine.zip      llm.py and wired .py files of engine/          what every visit imports
    converter.zip   llama2_convert.py and wired .py of convert/    fetched when a model is first converted

What goes in is found by walking: a module's window and every .py under its package's folder (excluding unwired
offline/on-demand modules listed in ARCHIVE_EXCLUDED_MODULES, T3155.1.1). AST-based docstring stripping (T3155.1.2)
and token-safe comment/blank-line stripping (T3155.1.3) are applied in-memory when writing `.py` archive members
while keeping `src/python/` untouched on disk.

The same sources give the same bytes, on any day and whatever the files' dates and modes are: the names in order, every
date 1980-01-01, every mode 644, deflate at level 9. So an archive's bytes change when the Python does and not
otherwise (another version of zlib may deflate to other bytes: a deployment is built in one place).

No binary is committed: the archives are built before every build and every `npm run dev` (package.json), and by
`make python`. Only the standard library is used."""
from __future__ import annotations

import ast
import io
import sys
import tokenize
import zipfile
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Literal, TypedDict

# an archive's name -> its module's window and its package's folder
ARCHIVES = {"engine.zip": ("llm.py", "engine"), "converter.zip": ("llama2_convert.py", "convert")}
DATE = (1980, 1, 1, 0, 0, 0)  # the first date a zip can say

# T3155.1.1: Classification of the 14 unwired modules (13 in engine/, 1 in convert/) that have zero runtime
# imports from src/python/, src/runtime/, src/page/, src/models/, src/pyodide_llm/, or scripts/.
# - "excluded": CPU reference, WGSL/benchmark verifier, or TS-mirrored helper used only by offline/unit tests.
# - "on_demand": Optional feature planner/adapter not needed in cold-start engine.zip (retained in 5-way feature ZIPs).
UNWIRED_MODULE_CLASSIFICATION: dict[str, str] = {
    # Excluded (reference / verification / TS-mirrored offline-test-only)
    "engine/ergo_ops.py": "excluded",
    "engine/arch_setup.py": "excluded",
    "engine/benchmark_check.py": "excluded",
    "engine/gpu_shaders.py": "excluded",
    "convert/hf_mirror.py": "excluded",
    # On-demand (optional feature modules excluded from cold-start engine.zip, kept in 5-way feature buckets)
    "engine/gpu_tape.py": "on_demand",
    "engine/ui_panels.py": "on_demand",
    "engine/expert_index.py": "on_demand",
    "engine/moe_offload.py": "on_demand",
    "engine/openai_compat.py": "on_demand",
    "engine/cache_health.py": "on_demand",
    "engine/storage_plan.py": "on_demand",
    "engine/sentence_stream.py": "on_demand",
    "engine/context_window.py": "on_demand",
}

ARCHIVE_EXCLUDED_MODULES: frozenset[str] = frozenset(UNWIRED_MODULE_CLASSIFICATION)


def strip_docstrings(source: str) -> str:
    """Strip module, class, and function docstrings using AST node spans without altering runtime semantics.

    Only removes `ast.Expr` statements whose value is a string `ast.Constant` appearing as the first statement
    of an `ast.Module`, `ast.ClassDef`, `ast.FunctionDef`, or `ast.AsyncFunctionDef` body.
    Replaces sole-statement class/function docstrings with `pass` to preserve valid Python syntax.
    Never modifies assigned strings, non-docstring string expressions, f-strings, bytes literals, or comments.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    targets: list[tuple[ast.Expr, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.body:
                continue
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                needs_pass = (not isinstance(node, ast.Module)) and (len(node.body) == 1)
                targets.append((first, needs_pass))

    if not targets:
        return source

    lines = source.splitlines(keepends=True)
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    def _offset(lineno: int, col_offset: int) -> int:
        line_text = lines[lineno - 1]
        char_col = len(line_text.encode("utf-8")[:col_offset].decode("utf-8"))
        return line_starts[lineno - 1] + char_col

    edits: list[tuple[int, int, str]] = []
    for expr, needs_pass in targets:
        if expr.end_lineno is None or expr.end_col_offset is None:
            continue
        start = _offset(expr.lineno, expr.col_offset)
        end = _offset(expr.end_lineno, expr.end_col_offset)

        # Expand across enclosing parentheses for parenthesized docstrings like `("doc")`.
        while True:
            left = start - 1
            while left >= 0 and source[left] in " \t\r\n":
                left -= 1
            right = end
            while right < len(source) and source[right] in " \t\r\n":
                right += 1
            if left >= 0 and right < len(source) and source[left] == "(" and source[right] == ")":
                start = left
                end = right + 1
            else:
                break

        s_line_start = source.rfind("\n", 0, start) + 1
        e_nl = source.find("\n", end)
        e_line_end = len(source) if e_nl == -1 else e_nl + 1

        prefix = source[s_line_start:start]
        suffix = source[end:e_line_end]
        is_standalone = (prefix.strip() == "") and (suffix.strip() == "")

        if is_standalone:
            if needs_pass:
                edits.append((start, end, "pass"))
            else:
                edits.append((s_line_start, e_line_end, ""))
        else:
            if needs_pass:
                edits.append((start, end, "pass"))
            elif prefix.strip() == "" and suffix.lstrip().startswith("#"):
                edits.append((start, end, ""))
            else:
                edits.append((start, end, "pass"))

    edits.sort(key=lambda item: item[0], reverse=True)
    result = source
    for s, e, rep in edits:
        result = result[:s] + rep + result[e:]
    return result


def strip_comments_and_blanks(source: str) -> str:
    """Strip Python comments and non-string blank lines using `tokenize` while preserving AST semantics.

    Leaves all lines spanning multi-line string literals (and Python 3.12+ multi-line f-strings) untouched so
    embedded `#` characters, blank lines, and trailing whitespace inside string values are never altered.
    """
    lines = source.splitlines(keepends=True)
    if not lines:
        return source
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return source

    comment_ranges: dict[int, tuple[int, int]] = {}
    protected_lines: set[int] = set()
    fstring_start_tok: int | None = getattr(tokenize, "FSTRING_START", None)
    fstring_end_tok: int | None = getattr(tokenize, "FSTRING_END", None)
    fstring_depth = 0
    fstring_start_line = 0

    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            sline, scol = tok.start
            eline, ecol = tok.end
            if sline == eline:
                comment_ranges[sline] = (scol, ecol)
        elif tok.type == tokenize.STRING and tok.start[0] != tok.end[0]:
            for ln in range(tok.start[0], tok.end[0] + 1):
                protected_lines.add(ln)
        elif fstring_start_tok is not None and tok.type == fstring_start_tok:
            if fstring_depth == 0:
                fstring_start_line = tok.start[0]
            fstring_depth += 1
        elif fstring_end_tok is not None and tok.type == fstring_end_tok:
            fstring_depth = max(0, fstring_depth - 1)
            if fstring_depth == 0 and tok.end[0] != fstring_start_line:
                for ln in range(fstring_start_line, tok.end[0] + 1):
                    protected_lines.add(ln)

    out_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        if idx in protected_lines:
            out_lines.append(line)
            continue
        if idx in comment_ranges:
            scol, ecol = comment_ranges[idx]
            before = line[:scol].rstrip(" \t")
            after = line[ecol:]
            if before == "":
                continue
            line = before + after
        if line.strip() == "":
            continue
        out_lines.append(line.rstrip(" \t\r\n") + "\n")
    return "".join(out_lines)


def _archive_member_bytes(path: Path, rel_name: str, *, strip_docs: bool = True) -> bytes:
    """Read a source file for archiving, optionally stripping docstrings/comments/blank lines and verifying compile."""
    raw = path.read_bytes()
    if not strip_docs or not rel_name.endswith(".py"):
        return raw
    text = raw.decode("utf-8")
    stripped = strip_comments_and_blanks(strip_docstrings(text))
    compile(stripped, rel_name, "exec")
    return stripped.encode("utf-8")


def _resolve_dir(raw: str | Path) -> Path:
    here = Path(__file__).resolve().parent.parent
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (here / path).resolve()


def _write_if_changed(target: Path, data: bytes) -> None:
    if not target.is_file() or target.read_bytes() != data:
        target.write_bytes(data)


def names(
    sources: str | Path,
    window: str,
    package: str,
    *,
    exclude: Collection[str] = ARCHIVE_EXCLUDED_MODULES,
) -> list[str]:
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
    excluded = set(exclude)
    parts = [
        rel
        for path in package_dir.rglob("*.py")
        if "__pycache__" not in path.parts
        and path.is_file()
        and (rel := path.relative_to(sources).as_posix()) not in excluded
    ]
    return sorted([window, *parts])


def archive(
    sources: str | Path,
    window: str,
    package: str,
    *,
    strip_docs: bool = True,
    exclude: Collection[str] = ARCHIVE_EXCLUDED_MODULES,
) -> bytes:
    """One archive's bytes."""
    root = Path(sources)
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as file:
        for name in names(root, window, package, exclude=exclude):
            entry = zipfile.ZipInfo(name, date_time=DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3  # (Unix, whatever machine builds: the field is in the bytes)
            entry.external_attr = 0o100644 << 16
            file.writestr(entry, _archive_member_bytes(root / name, name, strip_docs=strip_docs), compresslevel=9)
    return held.getvalue()


def main(sources: str | Path = "src/python", out: str | Path = "src/runtime/built") -> None:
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


def archive_files(sources: str | Path, rel_paths: list[str], *, strip_docs: bool = True) -> bytes:
    """Build a reproducible deflate-9 ZIP containing `rel_paths` from `sources`."""
    root = Path(sources)
    held = io.BytesIO()
    with zipfile.ZipFile(held, "w") as zf:
        for name in sorted(rel_paths):
            entry = zipfile.ZipInfo(name, date_time=DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            zf.writestr(entry, _archive_member_bytes(root / name, name, strip_docs=strip_docs), compresslevel=9)
    return held.getvalue()


def build_feature_archives(
    sources: str | Path = "src/python",
    out: str | Path = "src/runtime/built/features",
    *,
    strip_docs: bool = True,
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
        data = archive_files(src_dir, files, strip_docs=strip_docs)
        _write_if_changed(out_dir / f"{bucket}.zip", data)
        result[f"{bucket}.zip"] = data
    return result


# T1023 / T3135.1.2 / T3155.1: Explicit byte budgets & purity/compression audit gates for main and 5-way Python ZIPs.
MIN_HEADROOM_RATIO: float = 0.15

ARCHIVE_BUDGET_BYTES: dict[str, int] = {
    "engine.zip": 600_000,     # post-T3155.1.3 ~376 KB (~37% headroom)
    "converter.zip": 430_000,  # post-T3155.1.3 ~296 KB (~31% headroom)
}

FEATURE_BUDGET_BYTES: dict[str, int] = {
    "core.zip": 500_000,       # post-T3155.1.3 ~338 KB (~32% headroom)
    "converter.zip": 430_000,  # post-T3155.1.3 ~299 KB (~31% headroom)
    "gpu.zip": 32_000,         # post-T3155.1.3 ~23 KB (~27% headroom)
    "benchmark.zip": 16_000,   # post-T3155.1.3 ~7 KB (~56% headroom)
    "ui.zip": 72_000,          # post-T3155.1.3 ~58 KB (~20% headroom)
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


class ArchiveReport(TypedDict):
    name: str
    file_count: int
    raw_bytes: int
    compressed_bytes: int
    budget_bytes: int
    within_budget: bool
    headroom_ratio: float
    compression_ratio: float
    docstring_bytes: int
    docstring_share: float
    forbidden_files: list[str]


class AuditReport(TypedDict):
    ok: bool
    violations: list[str]
    main: list[ArchiveReport]
    features: list[ArchiveReport]


def audit_archives(
    sources: str | Path = "src/python",
    archive_budgets: dict[str, int] | None = None,
    feature_budgets: dict[str, int] | None = None,
) -> AuditReport:
    """Audit main & 5-way feature ZIPs for byte budgets, deflate-9 ratio, docstring share, and test leakage."""
    src_dir = _resolve_dir(sources)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")
    a_budgets = archive_budgets if archive_budgets is not None else ARCHIVE_BUDGET_BYTES
    f_budgets = feature_budgets if feature_budgets is not None else FEATURE_BUDGET_BYTES

    def inspect_zip(label: str, files: list[str], data: bytes, budget: int) -> ArchiveReport:
        raw_bytes = 0
        doc_bytes = 0
        forbidden: list[str] = []
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            for rel in files:
                if _is_forbidden_archive_member(rel):
                    forbidden.append(rel)
                content = zf.read(rel)
                raw_bytes += len(content)
                doc_bytes += _estimate_docstring_bytes(content.decode("utf-8", errors="ignore"))
        compressed = len(data)
        ratio = round(compressed / raw_bytes, 4) if raw_bytes else 0.0
        doc_share = round(doc_bytes / raw_bytes, 4) if raw_bytes else 0.0
        headroom = round((budget - compressed) / budget, 4) if budget else 0.0
        return {
            "name": label,
            "file_count": len(files),
            "raw_bytes": raw_bytes,
            "compressed_bytes": compressed,
            "budget_bytes": budget,
            "within_budget": compressed <= budget,
            "headroom_ratio": headroom,
            "compression_ratio": ratio,
            "docstring_bytes": doc_bytes,
            "docstring_share": doc_share,
            "forbidden_files": forbidden,
        }

    main_reports: list[ArchiveReport] = []
    for name, (window, package) in ARCHIVES.items():
        files = names(src_dir, window, package)
        data = archive(src_dir, window, package)
        main_reports.append(inspect_zip(name, files, data, a_budgets.get(name, 10**9)))

    feature_reports: list[ArchiveReport] = []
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
        groups: tuple[Literal["main", "features"], ...] = ("main", "features")
        for group in groups:
            for row in report[group]:
                print(
                    f"[{group}] {row['name']}: {row['compressed_bytes']:,} / {row['budget_bytes']:,} B "
                    f"(headroom {row['headroom_ratio'] * 100:.1f}%, raw {row['raw_bytes']:,} B, "
                    f"ratio {row['compression_ratio']:.2f}, docs {row['docstring_share'] * 100:.1f}%, "
                    f"files {row['file_count']})"
                )
        if not report["ok"]:
            for v in report["violations"]:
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
