"""Complexity, function-length, and TS value-cycle ratchets (T3161.2.2, T3162.1.2, T3162.2.1).

Pure in-process AST / lexer / Tarjan-SCC ratchets (zero subprocess calls):
- Python (`src/python/**/*.py`): function length (>150 lines) and McCabe complexity (C901 > 30).
- TypeScript (`src/**/*.{ts,tsx}`, excluding `src/runtime/built/**` and
  `src/runtime/shaders/wgsl-bundle.ts`): function length (>150 lines) and 0 value-level import cycles.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_SRC = ROOT / "src" / "python"
TS_SRC = ROOT / "src"

LONG_FUNC_THRESHOLD = 150
MCCABE_THRESHOLD = 30

# Exact measured baselines (ratchets: new code must not increase these ceilings).
PY_MAX_LONG_FUNCS = 8
PY_MAX_FUNC_LEN = 195
PY_MAX_COMPLEX_FUNCS = 0
PY_MAX_MCCABE = 30

TS_MAX_LONG_FUNCS = 35
TS_MAX_FUNC_LEN = 555

_TS_EXCLUDED_PREFIXES = ("src/runtime/built/",)
_TS_EXCLUDED_FILES = frozenset({"src/runtime/shaders/wgsl-bundle.ts"})

_TS_CONTROL_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "do",
        "switch",
        "catch",
        "try",
        "finally",
        "with",
        "return",
        "throw",
        "new",
        "typeof",
        "void",
        "delete",
        "await",
        "yield",
        "case",
        "default",
        "in",
        "of",
        "instanceof",
        "class",
        "interface",
        "type",
        "enum",
        "namespace",
        "module",
        "declare",
        "import",
        "export",
        "from",
        "as",
        "extends",
        "implements",
        "super",
        "this",
    }
)

_TS_REGEX_PREV_VALS = frozenset(
    {
        "(",
        "[",
        "{",
        ",",
        ";",
        ":",
        "?",
        "=",
        "=>",
        "!",
        "~",
        "&",
        "|",
        "^",
        "+",
        "-",
        "*",
        "%",
        "<",
        ">",
        "return",
        "throw",
        "case",
        "in",
        "of",
        "typeof",
        "void",
        "delete",
        "yield",
        "await",
        "else",
        "do",
        "new",
    }
)

_TS_METHOD_PREV_VALS = frozenset(
    {
        "{",
        "}",
        ";",
        "async",
        "public",
        "private",
        "protected",
        "static",
        "readonly",
        "override",
        "get",
        "set",
        "*",
        ",",
    }
)

_COMMENT_OR_STR_RE = re.compile(
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|//[^\n]*|/\*[\s\S]*?\*/"""
)
_IMPORT_FROM_RE = re.compile(
    r"""(?:^|[;\n])[ \t]*(import|export)[ \t]+(type\b)?([^;'"=()]*(?:\{[^}]*\}[^;'"=()]*)?)\bfrom[ \t]*['"](\.[^'"]+)['"]""",
    re.MULTILINE,
)
_SIDE_EFFECT_IMPORT_RE = re.compile(
    r"""(?:^|[;\n])[ \t]*import[ \t]+['"](\.[^'"]+)['"]""",
    re.MULTILINE,
)


def _iter_python_files() -> list[Path]:
    return sorted(PY_SRC.rglob("*.py"))


def _iter_ts_files() -> list[Path]:
    files: list[Path] = []
    for path in sorted(TS_SRC.rglob("*")):
        if not path.is_file() or path.suffix not in (".ts", ".tsx"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in _TS_EXCLUDED_FILES or any(rel.startswith(prefix) for prefix in _TS_EXCLUDED_PREFIXES):
            continue
        files.append(path)
    return files


def _body_mccabe_complexity(stmts: list[ast.stmt]) -> int:
    """Compute McCabe decision points for a statement list (matches Ruff C901 / nedbat mccabe)."""
    total = 0
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            total += 1 + _body_mccabe_complexity(stmt.body) + _body_mccabe_complexity(stmt.orelse)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            total += 1 + _body_mccabe_complexity(stmt.body)
            if stmt.orelse:
                total += 1 + _body_mccabe_complexity(stmt.orelse)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            total += _body_mccabe_complexity(stmt.body)
            if stmt.orelse:
                total += 1 + _body_mccabe_complexity(stmt.orelse)
            for handler in stmt.handlers:
                total += 1 + _body_mccabe_complexity(handler.body)
            total += _body_mccabe_complexity(stmt.finalbody)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            total += 1 + _body_mccabe_complexity(stmt.body)
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.ClassDef)):
            total += _body_mccabe_complexity(stmt.body)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                is_irrefutable = (
                    case.guard is None
                    and isinstance(case.pattern, ast.MatchAs)
                    and case.pattern.pattern is None
                )
                if not is_irrefutable:
                    total += 1
                total += _body_mccabe_complexity(case.body)
    return total


def _mccabe_complexity(func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    return 1 + _body_mccabe_complexity(func.body)


def _scan_template_tail(
    code: str,
    i: int,
    line: int,
    brace_depth: int,
    tpl_brace_stack: list[int],
    tokens: list[tuple[str, str, int]],
) -> tuple[int, int, int, str]:
    """Scan inside a TS template literal until closing backtick or `${` interpolation."""
    n = len(code)
    prev_val = "str"
    while i < n:
        c = code[i]
        if c == "\\":
            if i + 1 < n and code[i + 1] == "\n":
                line += 1
            i += 2
            continue
        if c == "\n":
            line += 1
            i += 1
            continue
        if c == "`":
            i += 1
            tokens.append(("str", "`", line))
            return i, line, brace_depth, "str"
        if c == "$" and i + 1 < n and code[i + 1] == "{":
            i += 2
            tpl_brace_stack.append(brace_depth)
            brace_depth += 1
            tokens.append(("punct", "{", line))
            return i, line, brace_depth, "{"
        i += 1
    return i, line, brace_depth, prev_val


def _tokenize_ts(code: str) -> list[tuple[str, str, int]]:
    """Single-pass TS/TSX tokenizer yielding `(kind, value, line)` while skipping comments/strings."""
    tokens: list[tuple[str, str, int]] = []
    n = len(code)
    i = 0
    line = 1
    tpl_brace_stack: list[int] = []
    brace_depth = 0
    prev_val = ";"

    while i < n:
        ch = code[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "/":
            nl = code.find("\n", i + 2)
            if nl == -1:
                break
            i = nl
            continue
        if ch == "/" and i + 1 < n and code[i + 1] == "*":
            end = code.find("*/", i + 2)
            if end == -1:
                break
            line += code.count("\n", i + 2, end)
            i = end + 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                c = code[i]
                if c == "\\":
                    if i + 1 < n and code[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == "\n":
                    line += 1
                if c == quote:
                    i += 1
                    break
                i += 1
            tokens.append(("str", quote, line))
            prev_val = "str"
            continue
        if ch == "`":
            i, line, brace_depth, prev_val = _scan_template_tail(
                code, i + 1, line, brace_depth, tpl_brace_stack, tokens
            )
            continue
        if ch == "/" and prev_val in _TS_REGEX_PREV_VALS:
            j = i + 1
            in_class = False
            ok = False
            while j < n:
                c = code[j]
                if c == "\n":
                    break
                if c == "\\":
                    j += 2
                    continue
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    j += 1
                    while j < n and code[j].isalpha():
                        j += 1
                    ok = True
                    break
                j += 1
            if ok:
                tokens.append(("regex", "/", line))
                prev_val = "regex"
                i = j
                continue
        if ch == "=" and i + 1 < n and code[i + 1] == ">":
            tokens.append(("arrow", "=>", line))
            prev_val = "=>"
            i += 2
            continue
        if ch == "}":
            brace_depth -= 1
            tokens.append(("punct", "}", line))
            prev_val = "}"
            i += 1
            if tpl_brace_stack and brace_depth == tpl_brace_stack[-1]:
                tpl_brace_stack.pop()
                i, line, brace_depth, prev_val = _scan_template_tail(
                    code, i, line, brace_depth, tpl_brace_stack, tokens
                )
            continue
        if ch == "{":
            brace_depth += 1
            tokens.append(("punct", "{", line))
            prev_val = "{"
            i += 1
            continue
        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in ("_", "$")):
                j += 1
            word = code[i:j]
            tokens.append(("id", word, line))
            prev_val = word
            i = j
            continue
        if ch.isdigit():
            j = i + 1
            while j < n and (code[j].isalnum() or code[j] in (".", "_")):
                j += 1
            tokens.append(("num", code[i:j], line))
            prev_val = "num"
            i = j
            continue
        tokens.append(("punct", ch, line))
        prev_val = ch
        i += 1

    return tokens


def _find_matching(tokens: list[tuple[str, str, int]], start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(start, len(tokens)):
        val = tokens[idx][1]
        if val == open_ch:
            depth += 1
        elif val == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _skip_type_annotation(tokens: list[tuple[str, str, int]], idx: int) -> int:
    n = len(tokens)
    if idx >= n or tokens[idx][1] != ":":
        return idx
    idx += 1
    paren = bracket = brace = angle = 0
    while idx < n:
        val = tokens[idx][1]
        if val == "(":
            paren += 1
        elif val == ")":
            paren = max(0, paren - 1)
        elif val == "[":
            bracket += 1
        elif val == "]":
            bracket = max(0, bracket - 1)
        elif val == "<":
            angle += 1
        elif val == ">":
            angle = max(0, angle - 1)
        elif val == "{":
            if paren == 0 and bracket == 0 and brace == 0 and angle == 0:
                close = _find_matching(tokens, idx, "{", "}")
                if close != -1 and close + 1 < n and tokens[close + 1][1] in ("{", "=>", "|", "&", "["):
                    idx = close + 1
                    continue
                return idx
            brace += 1
        elif val == "}":
            brace = max(0, brace - 1)
        elif val in ("=>", ";") and paren == 0 and bracket == 0 and brace == 0 and angle == 0:
            return idx
        idx += 1
    return idx


def _scan_ts_functions(code: str, rel: str) -> list[tuple[int, str, str, int]]:
    tokens = _tokenize_ts(code)
    n = len(tokens)
    brace_match: dict[int, int] = {}
    bstack: list[int] = []
    for idx, (_, val, _) in enumerate(tokens):
        if val == "{":
            bstack.append(idx)
        elif val == "}" and bstack:
            brace_match[bstack.pop()] = idx

    results: list[tuple[int, str, str, int]] = []
    seen_braces: set[int] = set()

    for i, (kind, val, line) in enumerate(tokens):
        if kind == "id" and val == "function":
            j = i + 1
            if j < n and tokens[j][1] == "*":
                j += 1
            name = "<anonymous>"
            if j < n and tokens[j][0] == "id":
                name = tokens[j][1]
                j += 1
            if j < n and tokens[j][1] == "<":
                end_g = _find_matching(tokens, j, "<", ">")
                if end_g != -1:
                    j = end_g + 1
            if j < n and tokens[j][1] == "(":
                end_p = _find_matching(tokens, j, "(", ")")
                if end_p != -1:
                    k = _skip_type_annotation(tokens, end_p + 1)
                    if k < n and tokens[k][1] == "{" and k in brace_match and k not in seen_braces:
                        seen_braces.add(k)
                        end_b = brace_match[k]
                        results.append((tokens[end_b][2] - line + 1, rel, name, line))
        elif kind == "arrow" and i + 1 < n and tokens[i + 1][1] == "{" and (i + 1) in brace_match:
            body_open = i + 1
            if body_open not in seen_braces:
                seen_braces.add(body_open)
                end_b = brace_match[body_open]
                start_line = line
                name = "<arrow>"
                for back in range(i - 1, max(-1, i - 30), -1):
                    if tokens[back][1] in (";", "{", "}"):
                        break
                    if tokens[back][1] == "=" and back > 0 and tokens[back - 1][0] == "id":
                        name = tokens[back - 1][1]
                        start_line = tokens[back - 1][2]
                        break
                results.append((tokens[end_b][2] - start_line + 1, rel, name, start_line))
        elif (
            kind == "id"
            and val not in _TS_CONTROL_KEYWORDS
            and (i == 0 or tokens[i - 1][1] in _TS_METHOD_PREV_VALS)
        ):
            j = i + 1
            if j < n and tokens[j][1] == "<":
                end_g = _find_matching(tokens, j, "<", ">")
                if end_g != -1:
                    j = end_g + 1
            if j < n and tokens[j][1] == "(":
                end_p = _find_matching(tokens, j, "(", ")")
                if end_p != -1:
                    k = _skip_type_annotation(tokens, end_p + 1)
                    if k < n and tokens[k][1] == "{" and k in brace_match and k not in seen_braces:
                        seen_braces.add(k)
                        end_b = brace_match[k]
                        results.append((tokens[end_b][2] - line + 1, rel, val, line))

    return results


def _strip_ts_comments(code: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        text = match.group(0)
        if text.startswith(("//", "/*")):
            return "\n" * text.count("\n")
        return text

    return _COMMENT_OR_STR_RE.sub(_repl, code)


def _is_type_only_clause(clause: str) -> bool:
    stripped = clause.strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        inner = stripped[1:-1].strip()
        if not inner:
            return True
        specifiers = [part.strip() for part in inner.split(",") if part.strip()]
        return all(re.match(r"^type\s+", spec) is not None for spec in specifiers)
    return False


def _resolve_ts_import(src: Path, spec: str) -> Path | None:
    base = (src.parent / spec).resolve()
    if base.is_file():
        return base
    if spec.endswith(".js"):
        stem = (src.parent / spec[:-3]).resolve()
        for ext in (".ts", ".tsx"):
            cand = Path(f"{stem}{ext}")
            if cand.is_file():
                return cand
    for ext in (".ts", ".tsx", ".js"):
        cand = Path(f"{base}{ext}")
        if cand.is_file():
            return cand
    for idx in ("index.ts", "index.tsx", "index.js"):
        cand = base / idx
        if cand.is_file():
            return cand
    return None


def _find_ts_value_cycles(files: list[Path]) -> list[list[str]]:
    resolved_files = [f.resolve() for f in files]
    file_set = set(resolved_files)
    graph: dict[Path, list[Path]] = {f: [] for f in resolved_files}

    for f in resolved_files:
        clean = _strip_ts_comments(f.read_text(encoding="utf-8", errors="replace"))
        targets: set[Path] = set()
        for match in _IMPORT_FROM_RE.finditer(clean):
            type_kw, clause, spec = match.group(2), match.group(3), match.group(4)
            if type_kw is not None or _is_type_only_clause(clause):
                continue
            target = _resolve_ts_import(f, spec)
            if target is not None and target in file_set:
                targets.add(target)
        for match in _SIDE_EFFECT_IMPORT_RE.finditer(clean):
            target = _resolve_ts_import(f, match.group(1))
            if target is not None and target in file_set:
                targets.add(target)
        graph[f] = sorted(targets)

    index = 0
    indices: dict[Path, int] = {}
    lowlink: dict[Path, int] = {}
    stack: list[Path] = []
    on_stack: set[Path] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: Path) -> None:
        nonlocal index
        indices[node] = lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in graph[node]:
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[Path] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            if len(comp) >= 2:
                sccs.append(sorted(p.relative_to(ROOT).as_posix() for p in comp))

    for f in sorted(file_set):
        if f not in indices:
            strongconnect(f)

    return sorted(sccs)


def test_python_function_length_ratchet() -> None:
    """Python functions >150 lines count and max length in src/python/ must not exceed baseline."""
    lengths: list[tuple[int, str, str, int]] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.end_lineno is not None
                lengths.append((node.end_lineno - node.lineno + 1, rel, node.name, node.lineno))

    over = sorted((x for x in lengths if x[0] > LONG_FUNC_THRESHOLD), reverse=True)
    max_len = max((x[0] for x in lengths), default=0)

    assert len(over) <= PY_MAX_LONG_FUNCS, (
        f"Python functions >{LONG_FUNC_THRESHOLD} lines grew from {PY_MAX_LONG_FUNCS} to {len(over)}: {over[:10]}"
    )
    assert max_len <= PY_MAX_FUNC_LEN, (
        f"Python max function length grew from {PY_MAX_FUNC_LEN} to {max_len}: {over[:5]}"
    )


def test_python_mccabe_complexity_ratchet() -> None:
    """Python McCabe complexity (C901 > 30) count and max in src/python/ must not exceed baseline."""
    complexities: list[tuple[int, str, str, int]] = []
    for path in _iter_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT).as_posix()
        complexities.extend(
            (_mccabe_complexity(node), rel, node.name, node.lineno)
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        )

    over = sorted((x for x in complexities if x[0] > MCCABE_THRESHOLD), reverse=True)
    max_cc = max((x[0] for x in complexities), default=0)

    assert len(over) <= PY_MAX_COMPLEX_FUNCS, (
        f"Python functions with McCabe >{MCCABE_THRESHOLD} grew from {PY_MAX_COMPLEX_FUNCS} to {len(over)}: {over[:10]}"
    )
    assert max_cc <= PY_MAX_MCCABE, (
        f"Python max McCabe complexity grew from {PY_MAX_MCCABE} to {max_cc}: {over[:5]}"
    )


def test_ts_function_length_ratchet() -> None:
    """TypeScript functions >150 lines count and max length in src/ must not exceed baseline."""
    lengths: list[tuple[int, str, str, int]] = []
    for path in _iter_ts_files():
        rel = path.relative_to(ROOT).as_posix()
        lengths.extend(_scan_ts_functions(path.read_text(encoding="utf-8", errors="replace"), rel))

    over = sorted((x for x in lengths if x[0] > LONG_FUNC_THRESHOLD), reverse=True)
    max_len = max((x[0] for x in lengths), default=0)

    assert len(over) <= TS_MAX_LONG_FUNCS, (
        f"TS functions >{LONG_FUNC_THRESHOLD} lines grew from {TS_MAX_LONG_FUNCS} to {len(over)}: {over[:10]}"
    )
    assert max_len <= TS_MAX_FUNC_LEN, (
        f"TS max function length grew from {TS_MAX_FUNC_LEN} to {max_len}: {over[:5]}"
    )


def test_ts_zero_value_import_cycles() -> None:
    """Value-level TS import graph across src/**/*.{ts,tsx} must have 0 Tarjan SCC cycles."""
    cycles = _find_ts_value_cycles(_iter_ts_files())
    assert cycles == [], f"Value-level TypeScript import cycles detected ({len(cycles)}): {cycles}"
