"""T3149.1.2: Test hygiene audit — deterministic PRNG seeding, zero Python 3.14+/Node 26+ deprecations, docs link integrity, and controlled sleep usage."""

from __future__ import annotations

import ast
import functools
import importlib.util
import re
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = ROOT / "tests"

# Intentional allowlists (keep minimal; every entry must be justified).
PRNG_ALLOWLIST: frozenset[str] = frozenset()
SLEEP_ALLOWLIST: frozenset[str] = frozenset(
    {
        "tests/lib/fetching.py",  # HTTP retry backoff for external Hub fetches
        "tests/unit/test_kernels_build_parallel.py",  # Staggers fake subprocess completion to verify parallel ordering
        "tests/unit/test_multitab.py",  # Waits briefly for waiter thread to block on lock before release
    }
)

GLOBAL_RANDOM_METHODS: frozenset[str] = frozenset(
    {
        "random",
        "randint",
        "randrange",
        "uniform",
        "choice",
        "choices",
        "shuffle",
        "sample",
        "gauss",
        "normalvariate",
        "betavariate",
        "expovariate",
        "gammavariate",
        "lognormvariate",
        "vonmisesvariate",
        "paretovariate",
        "weibullvariate",
        "getrandbits",
        "randbytes",
        "triangular",
        "seed",
    }
)

GLOBAL_NP_RANDOM_METHODS: frozenset[str] = frozenset(
    {
        "rand",
        "randn",
        "randint",
        "random",
        "random_sample",
        "ranf",
        "sample",
        "choice",
        "bytes",
        "shuffle",
        "permutation",
        "normal",
        "uniform",
        "standard_normal",
        "binomial",
        "poisson",
        "exponential",
        "gamma",
        "beta",
        "chisquare",
        "dirichlet",
        "f",
        "geometric",
        "gumbel",
        "hypergeometric",
        "laplace",
        "logistic",
        "lognormal",
        "multinomial",
        "multivariate_normal",
        "negative_binomial",
        "noncentral_chisquare",
        "noncentral_f",
        "pareto",
        "power",
        "rayleigh",
        "standard_cauchy",
        "standard_exponential",
        "standard_gamma",
        "standard_t",
        "triangular",
        "vonmises",
        "wald",
        "weibull",
        "zipf",
        "seed",
    }
)

REMOVED_OR_DEPRECATED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "aifc",
        "audioop",
        "cgi",
        "cgitb",
        "chunk",
        "crypt",
        "distutils",
        "imghdr",
        "mailcap",
        "msilib",
        "nis",
        "nntplib",
        "ossaudiodev",
        "pipes",
        "pkg_resources",
        "sndhdr",
        "spwd",
        "sunau",
        "telnetlib",
        "uu",
        "xdrlib",
    }
)

DEPRECATED_PY314_CALLS: frozenset[tuple[str, str]] = frozenset(
    {
        ("asyncio", "get_event_loop"),
        ("asyncio", "get_event_loop_policy"),
        ("asyncio", "set_event_loop_policy"),
        ("asyncio", "iscoroutinefunction"),
        ("asyncio", "get_child_watcher"),
        ("asyncio", "set_child_watcher"),
        ("codecs", "open"),
        ("datetime", "utcnow"),
        ("datetime", "utcfromtimestamp"),
        ("inspect", "getargspec"),
        ("pkgutil", "find_loader"),
        ("pkgutil", "get_loader"),
        ("tempfile", "mktemp"),
        ("unittest", "findTestCases"),
        ("unittest", "makeSuite"),
    }
)

DEPRECATED_AST_ATTRS: frozenset[str] = frozenset(
    {"Bytes", "Ellipsis", "ExtSlice", "Index", "NameConstant", "Num", "Str"}
)

NODE26_DEPRECATED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("new Buffer(", re.compile(r"\bnew\s+Buffer\s*\(")),
    ("url.parse(", re.compile(r"\burl\.parse\s*\(")),
    ("fs.exists(", re.compile(r"\bfs\.exists\s*\(")),
    ("punycode", re.compile(r"['\"](?:node:)?punycode['\"]")),
    (
        "util.is*",
        re.compile(
            r"\butil\.is(?:Array|Boolean|Null|Number|Object|String|Symbol|Undefined|RegExp|Date|Error|Function|Primitive|Buffer)\s*\("
        ),
    ),
    ("process.binding(", re.compile(r"\bprocess\.binding\s*\(")),
    ("SlowBuffer", re.compile(r"\bSlowBuffer\b")),
)


@functools.lru_cache(maxsize=1)
def _parsed_python_test_files() -> tuple[tuple[str, str, ast.Module], ...]:
    parsed: list[tuple[str, str, ast.Module]] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        parsed.append((rel, text, ast.parse(text, filename=rel)))
    return tuple(parsed)


def _iter_js_ts_test_files() -> list[Path]:
    files = list(TESTS_DIR.rglob("*.ts")) + list(TESTS_DIR.rglob("*.js")) + list(TESTS_DIR.rglob("*.mjs"))
    return sorted(files)


def test_no_unseeded_global_prng_in_tests() -> None:
    """Ensure tests use seeded local PRNGs (Random(seed) / default_rng(seed)) rather than global PRNG state."""
    offenders: list[str] = []
    for rel, _text, tree in _parsed_python_test_files():
        if rel in PRNG_ALLOWLIST:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "random" or mod.startswith("numpy.random"):
                    imported = {alias.name for alias in node.names}
                    bad = sorted(imported & (GLOBAL_RANDOM_METHODS | GLOBAL_NP_RANDOM_METHODS))
                    if bad:
                        offenders.append(f"{rel}:{node.lineno} from {mod} import {', '.join(bad)}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    if func.value.id == "random" and func.attr in GLOBAL_RANDOM_METHODS:
                        offenders.append(f"{rel}:{node.lineno} random.{func.attr}()")
                    elif func.value.id == "torch" and func.attr in {"rand", "randn", "randint"}:
                        if not any(kw.arg == "generator" for kw in node.keywords):
                            offenders.append(f"{rel}:{node.lineno} torch.{func.attr}() without generator=")
                elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute):
                    if (
                        isinstance(func.value.value, ast.Name)
                        and func.value.value.id in {"np", "numpy"}
                        and func.value.attr == "random"
                        and func.attr in GLOBAL_NP_RANDOM_METHODS
                    ):
                        offenders.append(f"{rel}:{node.lineno} {func.value.value.id}.random.{func.attr}()")
                if isinstance(func, ast.Attribute) and func.attr in {"default_rng", "Random", "RandomState"}:
                    if not node.args and not node.keywords:
                        offenders.append(f"{rel}:{node.lineno} unseeded {func.attr}()")
                elif isinstance(func, ast.Name) and func.id in {"default_rng", "Random", "RandomState"}:
                    if not node.args and not node.keywords:
                        offenders.append(f"{rel}:{node.lineno} unseeded {func.id}()")

    assert not offenders, "Unseeded or global PRNG usage detected in tests/:\n" + "\n".join(offenders)


def test_python_314_deprecation_and_syntax_warning_safety() -> None:
    """Verify all Python test modules and helpers are free of SyntaxWarnings and Python 3.14+ deprecated APIs."""
    syntax_warnings: list[str] = []
    deprecations: list[str] = []

    for rel, text, tree in _parsed_python_test_files():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", SyntaxWarning)
            compile(text, rel, "exec")
        syntax_warnings.extend(
            f"{rel}:{item.lineno} {item.message}"
            for item in caught
            if issubclass(item.category, SyntaxWarning)
        )

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in REMOVED_OR_DEPRECATED_STDLIB_MODULES:
                        deprecations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                top = (node.module or "").split(".", 1)[0]
                if top in REMOVED_OR_DEPRECATED_STDLIB_MODULES:
                    deprecations.append(f"{rel}:{node.lineno} from {node.module} import ...")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    pair = (func.value.id, func.attr)
                    if pair in DEPRECATED_PY314_CALLS:
                        deprecations.append(f"{rel}:{node.lineno} {pair[0]}.{pair[1]}()")
                    elif func.value.id == "tarfile" and func.attr == "extractall":
                        if not any(kw.arg == "filter" for kw in node.keywords):
                            deprecations.append(f"{rel}:{node.lineno} tarfile.extractall() without filter=")
                    elif func.value.id == "re" and func.attr in {"sub", "subn", "split"}:
                        max_pos = 3 if func.attr in {"sub", "subn"} else 2
                        if len(node.args) > max_pos:
                            deprecations.append(f"{rel}:{node.lineno} re.{func.attr}() positional count/flags")
                elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute):
                    if (
                        isinstance(func.value.value, ast.Name)
                        and func.value.value.id == "datetime"
                        and func.value.attr == "datetime"
                        and func.attr in {"utcnow", "utcfromtimestamp"}
                    ):
                        deprecations.append(f"{rel}:{node.lineno} datetime.datetime.{func.attr}()")
                if isinstance(func, ast.Attribute) and func.attr == "rmtree":
                    if any(kw.arg == "onerror" for kw in node.keywords):
                        deprecations.append(f"{rel}:{node.lineno} shutil.rmtree(onerror=...)")
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "ast" and node.attr in DEPRECATED_AST_ATTRS:
                    deprecations.append(f"{rel}:{node.lineno} ast.{node.attr}")
                elif node.value.id in {"typing", "abc"} and node.attr == "ByteString":
                    deprecations.append(f"{rel}:{node.lineno} {node.value.id}.ByteString")

    assert not syntax_warnings, "SyntaxWarnings in tests/:\n" + "\n".join(syntax_warnings)
    assert not deprecations, "Python 3.14+ deprecated APIs in tests/:\n" + "\n".join(deprecations)


def test_node26_deprecation_safety_in_ts_js_tests() -> None:
    """Verify TS/JS test files avoid Node 26+ deprecated/removed APIs."""
    offenders: list[str] = []
    for path in _iter_js_ts_test_files():
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, rx in NODE26_DEPRECATED_PATTERNS:
            for match in rx.finditer(text):
                lineno = text.count("\n", 0, match.start()) + 1
                offenders.append(f"{rel}:{lineno} {label}")

    assert not offenders, "Node 26+ deprecated APIs in tests/:\n" + "\n".join(offenders)


def test_sleep_usage_in_tests_is_allowlisted() -> None:
    """Prevent unreviewed time.sleep() calls from introducing timing flakes in tests/."""
    unlisted: list[str] = []
    for rel, _text, tree in _parsed_python_test_files():
        if rel in SLEEP_ALLOWLIST:
            continue
        unlisted.extend(
            f"{rel}:{node.lineno} time.sleep()"
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "time"
                and node.func.attr == "sleep"
            )
        )

    assert not unlisted, "Unallowlisted time.sleep() in tests/:\n" + "\n".join(unlisted)


def test_docs_links_contract_passes() -> None:
    """Verify test_docs_links.py passes all documentation link and orphan-page checks."""
    docs_links_path = TESTS_DIR / "unit" / "test_docs_links.py"
    spec = importlib.util.spec_from_file_location("_t3149_docs_links", docs_links_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mod.test_no_broken_relative_links_in_docs()
    mod.test_markdown_heading_anchors_exist()
    mod.test_external_link_format_valid()
    mod.test_anchor_slug_and_external_url_helpers()
    mod.test_no_orphan_pages_in_docs()
    mod.test_adding_guides_reference_existing_paths()
