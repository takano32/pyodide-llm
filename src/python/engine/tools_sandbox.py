"""T1199 / T929 / T2859 / T2860: AST-guarded local Python sandbox executor, session state, and reset."""
from __future__ import annotations

import ast
import builtins
import importlib
import io
import posixpath
import signal
import string
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

DEFAULT_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "math",
        "cmath",
        "statistics",
        "decimal",
        "fractions",
        "random",
        "itertools",
        "functools",
        "collections",
        "csv",
        "json",
        "re",
        "datetime",
        "time",
        "numpy",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
        "help",
        "exit",
        "quit",
        "copyright",
        "credits",
        "license",
    }
)

PYTHON_TOOL_NAMES: frozenset[str] = frozenset(
    {"python", "execute_python", "run_python", "code_interpreter"}
)

DEFAULT_TIMEOUT_SEC = 2.0
DEFAULT_MAX_OUTPUT_BYTES = 8192
DEFAULT_MAX_RECURSION_DEPTH = 200
MAX_LITERAL_EXPONENT = 10_000
_READ_ONLY_MODES: frozenset[str] = frozenset({"r", "rt", "tr", "rb", "br"})


class SandboxSecurityError(Exception):
    """Raised when code violates AST or runtime sandbox restrictions."""


class SandboxTimeoutError(TimeoutError):
    """Raised when sandboxed execution exceeds the configured wall-clock limit."""


@dataclass
class CodeRequest:
    """A Python code execution request extracted from model output."""

    code: str
    source: str  # "tool_call" | "tag" | "fence"
    call_id: str = "py_0"
    tool_name: str = "execute_python"


@dataclass
class ExecutionResult:
    """Structured outcome of executing a Python snippet in the local sandbox."""

    ok: bool
    stdout: str
    stderr: str
    result_repr: str
    error: str
    timed_out: bool
    truncated: bool
    elapsed_ms: float
    code: str
    rejected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "result": self.result_repr,
            "error": self.error,
            "timed_out": self.timed_out,
            "truncated": self.truncated,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "rejected": self.rejected,
        }


# ---------------------------------------------------------------------------
# T2859: Read-only virtualized CSV/JSON attachment mount helpers
# ---------------------------------------------------------------------------


def _normalize_mount_path(raw_path: str) -> str:
    """Normalize a virtual attachment path and reject traversal/backslash/NUL escapes."""
    raw_path_obj = cast(object, raw_path)
    if not isinstance(raw_path_obj, str) or not raw_path_obj.strip():
        raise SandboxSecurityError("Attachment path must be a non-empty string")
    if "\x00" in raw_path or "\\" in raw_path:
        raise SandboxSecurityError(f"Unsafe attachment path: {raw_path!r}")
    parts = [seg for seg in raw_path.split("/") if seg]
    if not parts or any(seg in (".", "..") for seg in parts):
        raise SandboxSecurityError(f"Path traversal is forbidden in attachment path: {raw_path!r}")
    normalized = posixpath.normpath("/".join(parts))
    if normalized.startswith("..") or normalized in ("", "."):
        raise SandboxSecurityError(f"Invalid attachment path: {raw_path!r}")
    return normalized


def _prepare_ro_mounts(
    ro_mounts: Mapping[str, str | bytes | Path] | None,
) -> dict[str, bytes]:
    """Snapshot mounted attachments into an immutable in-memory read-only map."""
    if not ro_mounts:
        return {}
    snapshots: dict[str, bytes] = {}
    for raw_name, raw_source in ro_mounts.items():
        source = cast(object, raw_source)
        key = _normalize_mount_path(raw_name)
        if isinstance(source, bytes):
            snapshots[key] = source
        elif isinstance(source, str):
            snapshots[key] = source.encode("utf-8")
        elif isinstance(source, Path):
            if not source.is_file():
                raise FileNotFoundError(f"Mounted attachment file not found: {source}")
            snapshots[key] = source.read_bytes()
        else:
            raise TypeError(
                f"Unsupported ro_mounts source type for {raw_name!r}: {type(source).__name__}"
            )
    return snapshots


# ---------------------------------------------------------------------------
# T929.1.2: AST security guard & allowed module enforcement
# ---------------------------------------------------------------------------


def validate_python_ast(
    code: str,
    allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES,
    *,
    allow_ro_open: bool = False,
) -> list[str]:
    """Inspect Python source AST and return a list of security violation messages."""
    allowed = frozenset(allowed_modules)
    forbidden = FORBIDDEN_NAMES - {"open"} if allow_ro_open else FORBIDDEN_NAMES
    violations: list[str] = []

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in allowed:
                    violations.append(f"Disallowed module import: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Relative imports are not allowed in sandbox")
            elif node.module:
                top = node.module.split(".", 1)[0]
                if top not in allowed:
                    violations.append(f"Disallowed module import: '{node.module}'")
            else:
                violations.append("Disallowed bare relative import")
        elif isinstance(node, ast.Name):
            if node.id in forbidden:
                violations.append(f"Forbidden builtin or identifier: '{node.id}'")
            elif node.id.startswith("__") and node.id.endswith("__"):
                violations.append(f"Forbidden dunder identifier: '{node.id}'")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"Forbidden dunder attribute access: '.{node.attr}'")
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "type"
                and len(node.args) >= 3
            ):
                violations.append("Dynamic class creation via 3-arg type() is forbidden")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "format_map":
                violations.append("format_map() is forbidden in sandbox")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                if not (
                    isinstance(node.func.value, ast.Constant)
                    and isinstance(node.func.value.value, str)
                ):
                    violations.append(
                        "Dynamic str.format() receiver is forbidden in sandbox (use f-strings or literal format)"
                    )
                else:
                    tpl = node.func.value.value
                    has_traversal = "__" in tpl
                    if not has_traversal and "{" in tpl:
                        try:
                            for _, field_name, _, _ in string.Formatter().parse(tpl):
                                if field_name and ("." in field_name or "[" in field_name):
                                    has_traversal = True
                                    break
                        except ValueError:
                            has_traversal = True
                    if has_traversal:
                        violations.append(
                            "Forbidden attribute/dunder traversal inside str.format() template"
                        )
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.LShift)):
            if (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, (int, float))
                and not isinstance(node.right.value, bool)
                and abs(node.right.value) > MAX_LITERAL_EXPONENT
            ):
                violations.append(
                    f"Exponent/shift exceeds sandbox limit ({MAX_LITERAL_EXPONENT})"
                )

    return violations


# ---------------------------------------------------------------------------
# T929.1.3: Bounded stdout/stderr, timeout, restricted builtins, execution wrapper
# ---------------------------------------------------------------------------


class _LimitedTextIO(io.TextIOBase):
    """In-memory text stream that enforces a strict UTF-8 byte cap."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(0, max_bytes)
        self._chunks: list[str] = []
        self._written_bytes = 0
        self.truncated = False

    def write(self, s: str) -> int:
        if not s:
            return 0
        encoded = s.encode("utf-8")
        remaining = self._max_bytes - self._written_bytes
        if remaining <= 0:
            self.truncated = True
            return len(s)
        if len(encoded) <= remaining:
            self._chunks.append(s)
            self._written_bytes += len(encoded)
            return len(s)
        # Slice safely on UTF-8 boundary
        clipped = encoded[:remaining].decode("utf-8", errors="ignore")
        if clipped:
            self._chunks.append(clipped)
            self._written_bytes += len(clipped.encode("utf-8"))
        self.truncated = True
        return len(s)

    def getvalue(self) -> str:
        return "".join(self._chunks)


_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
    # Safe standard exception classes
    "Exception",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "FileNotFoundError",
    "IndexError",
    "KeyError",
    "LookupError",
    "NameError",
    "OverflowError",
    "PermissionError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)


def _make_safe_builtins(
    allowed_modules: frozenset[str],
    stdout_stream: _LimitedTextIO,
    ro_snapshots: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for name in _SAFE_BUILTIN_NAMES:
        val = getattr(builtins, name, None)
        if val is not None:
            safe[name] = val

    def _safe_print(*args: Any, sep: str = " ", end: str = "\n", **kwargs: Any) -> None:
        if "file" in kwargs and kwargs["file"] is not None:
            raise SandboxSecurityError("Redirecting print() to custom files is forbidden")
        stdout_stream.write(sep.join(str(a) for a in args) + end)

    def _safe_import(
        name: str,
        _globals: Any = None,
        _locals: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise SandboxSecurityError("Relative imports are not allowed in sandbox")
        top = name.split(".", 1)[0]
        if top not in allowed_modules:
            raise SandboxSecurityError(f"Disallowed module import: '{name}'")
        mod = importlib.import_module(name)
        if fromlist:
            return mod
        return importlib.import_module(top)

    safe["print"] = _safe_print
    safe["__import__"] = _safe_import

    if ro_snapshots is not None:
        def _ro_open(
            file: str,
            mode: str = "r",
            buffering: int = -1,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> io.StringIO | io.BytesIO:
            del buffering
            file_obj = cast(object, file)
            if not isinstance(file_obj, str):
                raise SandboxSecurityError("Only string attachment paths are allowed in sandbox open()")
            mode_obj = cast(object, mode)
            if not isinstance(mode_obj, str) or mode_obj not in _READ_ONLY_MODES:
                raise SandboxSecurityError(
                    f"Mounted attachments are read-only; disallowed open() mode: {mode!r}"
                )
            key = _normalize_mount_path(file)
            if key not in ro_snapshots:
                raise FileNotFoundError(f"Attachment not mounted in read-only sandbox: {file!r}")
            raw = ro_snapshots[key]
            if "b" in mode:
                return io.BytesIO(raw)
            text = raw.decode(encoding or "utf-8", errors=errors or "strict")
            return io.StringIO(text, newline=newline if newline is not None else "")

        def _list_attachments() -> list[str]:
            return sorted(ro_snapshots.keys())

        def _read_attachment(file: str, encoding: str = "utf-8") -> str:
            key = _normalize_mount_path(file)
            if key not in ro_snapshots:
                raise FileNotFoundError(f"Attachment not mounted in read-only sandbox: {file!r}")
            return ro_snapshots[key].decode(encoding)

        safe["open"] = _ro_open
        safe["list_attachments"] = _list_attachments
        safe["read_attachment"] = _read_attachment

    return safe


def _format_exception(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def execute_python_sandbox(
    code: str,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES,
    max_recursion_depth: int = DEFAULT_MAX_RECURSION_DEPTH,
    ro_mounts: Mapping[str, str | bytes | Path] | None = None,
    session: SandboxSession | None = None,
    _namespace: dict[str, Any] | None = None,
) -> ExecutionResult:
    """Execute Python code in a restricted sandbox with AST guard, timeout, and output cap."""
    if session is not None:
        return session.execute(
            code,
            timeout_sec=timeout_sec,
            max_output_bytes=max_output_bytes,
            allowed_modules=allowed_modules,
            max_recursion_depth=max_recursion_depth,
            ro_mounts=ro_mounts,
        )
    start = time.monotonic()
    allowed = frozenset(allowed_modules)
    has_ro_mounts = ro_mounts is not None
    ro_snapshots = _prepare_ro_mounts(ro_mounts) if has_ro_mounts else None

    violations = validate_python_ast(
        code,
        allowed_modules=allowed,
        allow_ro_open=has_ro_mounts,
    )
    if violations:
        elapsed = (time.monotonic() - start) * 1000.0
        return ExecutionResult(
            ok=False,
            stdout="",
            stderr="",
            result_repr="",
            error=f"SandboxSecurityError: {'; '.join(violations)}",
            timed_out=False,
            truncated=False,
            elapsed_ms=elapsed,
            code=code,
        )

    stdout_buf = _LimitedTextIO(max_output_bytes)
    stderr_buf = _LimitedTextIO(max_output_bytes)
    safe_builtins = _make_safe_builtins(allowed, stdout_buf, ro_snapshots=ro_snapshots)
    env: dict[str, Any] = _namespace if _namespace is not None else {}
    env["__builtins__"] = safe_builtins

    # Parse so we can evaluate a trailing expression (REPL-style) and capture its repr
    tree = ast.parse(code, mode="exec")
    last_expr: ast.Expression | None = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_stmt = tree.body.pop()
        if isinstance(last_stmt, ast.Expr):
            last_expr = ast.Expression(body=last_stmt.value)
            ast.fix_missing_locations(last_expr)

    exec_code = compile(tree, "<sandbox>", "exec")
    eval_code = compile(last_expr, "<sandbox>", "eval") if last_expr is not None else None

    deadline = time.monotonic() + max(0.01, timeout_sec)
    in_sandbox = False

    def _trace_timeout(frame: Any, event: str, _arg: Any) -> Any:
        nonlocal in_sandbox
        if time.monotonic() > deadline:
            in_sandbox = False
            raise SandboxTimeoutError(
                f"Execution timed out after {timeout_sec:.2f}s"
            )
        return _trace_timeout

    use_alarm = (
        hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    prev_handler: Any = None

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        nonlocal in_sandbox
        if not in_sandbox:
            return
        in_sandbox = False
        raise SandboxTimeoutError(f"Execution timed out after {timeout_sec:.2f}s")

    prev_trace = sys.gettrace()
    prev_recursion_limit = sys.getrecursionlimit()
    effective_recursion_limit = max(64, min(prev_recursion_limit, max_recursion_depth))
    result_repr = ""
    error = ""
    timed_out = False
    ok = True

    try:
        in_sandbox = True
        if use_alarm:
            prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.setitimer(signal.ITIMER_REAL, max(0.05, timeout_sec))
        sys.setrecursionlimit(effective_recursion_limit)
        sys.settrace(_trace_timeout)
        exec(exec_code, env, env)
        if eval_code is not None:
            val = eval(eval_code, env, env)
            if val is not None:
                raw_repr = repr(val)
                encoded = raw_repr.encode("utf-8")
                if len(encoded) > max_output_bytes:
                    result_repr = encoded[:max_output_bytes].decode("utf-8", errors="ignore") + "...(truncated)"
                    stdout_buf.truncated = True
                else:
                    result_repr = raw_repr
        in_sandbox = False
    except SandboxTimeoutError as exc:
        in_sandbox = False
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        sys.settrace(prev_trace)
        ok = False
        timed_out = True
        error = _format_exception(exc)
    except Exception as exc:
        in_sandbox = False
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
        sys.settrace(prev_trace)
        ok = False
        error = _format_exception(exc)
    finally:
        in_sandbox = False
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)
        sys.settrace(prev_trace)
        sys.setrecursionlimit(prev_recursion_limit)

    elapsed = (time.monotonic() - start) * 1000.0
    return ExecutionResult(
        ok=ok,
        stdout=stdout_buf.getvalue(),
        stderr=stderr_buf.getvalue(),
        result_repr=result_repr,
        error=error,
        timed_out=timed_out,
        truncated=stdout_buf.truncated or stderr_buf.truncated,
        elapsed_ms=elapsed,
        code=code,
    )


# ---------------------------------------------------------------------------
# T2860: Persistent sandbox session & one-tap state reset ("Python 状態を初期化")
# ---------------------------------------------------------------------------


class SandboxSession:
    """Stateful Python sandbox session that persists variables across calls and supports clean reset."""

    def __init__(self, allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES) -> None:
        self._allowed_modules: frozenset[str] = frozenset(allowed_modules)
        self._core_builtins: dict[str, Any] = _make_safe_builtins(
            self._allowed_modules,
            _LimitedTextIO(DEFAULT_MAX_OUTPUT_BYTES),
        )
        self._namespace: dict[str, Any] = {"__builtins__": dict(self._core_builtins)}
        self._ro_mounts: dict[str, bytes] = {}
        self._execution_count: int = 0

    @property
    def execution_count(self) -> int:
        return self._execution_count

    def list_variables(self) -> list[str]:
        """Return sorted user-defined variable/import/function names currently in session."""
        return sorted(k for k in self._namespace if k != "__builtins__")

    def list_mounts(self) -> list[str]:
        """Return sorted virtual read-only mount paths currently attached to session."""
        return sorted(self._ro_mounts.keys())

    def execute(
        self,
        code: str,
        *,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        allowed_modules: Iterable[str] | None = None,
        max_recursion_depth: int = DEFAULT_MAX_RECURSION_DEPTH,
        ro_mounts: Mapping[str, str | bytes | Path] | None = None,
    ) -> ExecutionResult:
        if ro_mounts is not None:
            self._ro_mounts = _prepare_ro_mounts(ro_mounts)
        active_mounts: dict[str, bytes] | None = self._ro_mounts if self._ro_mounts else None
        effective_allowed = (
            frozenset(allowed_modules) if allowed_modules is not None else self._allowed_modules
        )
        result = execute_python_sandbox(
            code,
            timeout_sec=timeout_sec,
            max_output_bytes=max_output_bytes,
            allowed_modules=effective_allowed,
            max_recursion_depth=max_recursion_depth,
            ro_mounts=active_mounts,
            _namespace=self._namespace,
        )
        # Re-bind core safe builtins without retaining transient per-call stdout closures
        self._namespace["__builtins__"] = dict(self._core_builtins)
        self._execution_count += 1
        return result

    def reset(self) -> dict[str, Any]:
        """Clear all user variables, imports, and transient mounts while preserving core helpers."""
        cleared_variables = sorted(k for k in self._namespace if k != "__builtins__")
        cleared_mounts = sorted(self._ro_mounts.keys())
        executions_before = self._execution_count

        self._namespace.clear()
        self._namespace["__builtins__"] = dict(self._core_builtins)
        self._ro_mounts.clear()
        self._execution_count = 0

        return {
            "reset": True,
            "label": "Python 状態を初期化",
            "cleared_variables": cleared_variables,
            "cleared_count": len(cleared_variables),
            "cleared_mounts": cleared_mounts,
            "preserved_keys": ["__builtins__"],
            "execution_count_before": executions_before,
        }


_DEFAULT_SANDBOX_SESSION = SandboxSession()


def get_default_sandbox_session() -> SandboxSession:
    """Return the shared default SandboxSession instance."""
    return _DEFAULT_SANDBOX_SESSION


def reset_sandbox_state(
    target: SandboxSession | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reset sandbox session or namespace dict, clearing user state and returning metadata."""
    if target is None:
        return _DEFAULT_SANDBOX_SESSION.reset()
    if isinstance(target, SandboxSession):
        return target.reset()
    raw_target = cast(object, target)
    if isinstance(raw_target, dict):
        cleared = sorted(k for k in target if k != "__builtins__")
        preserved_builtins = target.get("__builtins__")
        target.clear()
        if preserved_builtins is not None:
            target["__builtins__"] = preserved_builtins
        return {
            "reset": True,
            "label": "Python 状態を初期化",
            "cleared_variables": cleared,
            "cleared_count": len(cleared),
            "cleared_mounts": [],
            "preserved_keys": ["__builtins__"] if preserved_builtins is not None else [],
            "execution_count_before": 0,
        }
    raise TypeError(f"Unsupported sandbox reset target: {type(target).__name__}")
