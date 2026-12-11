"""engine/tools.py (T929): Local Python Code Interpreter with AST guard & sandbox execution.

Runs model-requested Python snippets safely inside the Pyodide/Python runtime without
external servers:
- Extracts Python execution requests from fenced blocks, <python> tags, or universal
  tool calls (engine.tool_calling)
- Validates AST against an allowlist of safe modules (math, numpy, json, etc.) and
  blocks dangerous builtins, file/OS access, and dunder attribute traversal
- Executes in a restricted namespace with wall-clock timeout, stdout byte cap, and
  clean exception formatting
- Drives multi-turn extraction -> optional manual approval -> execution -> reinjection loops
"""

from __future__ import annotations

import ast
import builtins
import importlib
import io
import re
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from engine.tool_calling import (
    ToolDefinition,
    ToolExecutionResult,
    ToolRegistry,
    format_tool_result,
    parse_tool_calls,
)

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

_FENCED_PY_RE = re.compile(
    r"```(?:python_exec|python|py)[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_TAG_PY_RE = re.compile(
    r"<(?:python|code_interpreter)>(.*?)</(?:python|code_interpreter)>",
    re.DOTALL | re.IGNORECASE,
)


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
# T929.1.2: AST security guard & allowed module enforcement
# ---------------------------------------------------------------------------


def validate_python_ast(
    code: str,
    allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES,
) -> list[str]:
    """Inspect Python source AST and return a list of security violation messages."""
    allowed = frozenset(allowed_modules)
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
            if node.id in FORBIDDEN_NAMES:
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
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "format"
                and isinstance(node.func.value, ast.Constant)
                and isinstance(node.func.value.value, str)
                and "__" in node.func.value.value
            ):
                violations.append("Forbidden dunder traversal inside str.format() template")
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
    "IndexError",
    "KeyError",
    "LookupError",
    "NameError",
    "OverflowError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)


def _make_safe_builtins(
    allowed_modules: frozenset[str],
    stdout_stream: _LimitedTextIO,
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
) -> ExecutionResult:
    """Execute Python code in a restricted sandbox with AST guard, timeout, and output cap."""
    start = time.monotonic()
    allowed = frozenset(allowed_modules)

    violations = validate_python_ast(code, allowed_modules=allowed)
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
    safe_builtins = _make_safe_builtins(allowed, stdout_buf)
    env: dict[str, Any] = {"__builtins__": safe_builtins}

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
# T929.1.1: Code request extraction & multi-turn reinjection loop
# ---------------------------------------------------------------------------


def extract_python_requests(
    text: str,
    *,
    family: str | None = None,
) -> list[CodeRequest]:
    """Extract Python code execution requests from model output."""
    requests: list[CodeRequest] = []

    # 1. Structured tool calls via engine.tool_calling
    for call in parse_tool_calls(text, family=family):
        if call.name in PYTHON_TOOL_NAMES:
            code = call.arguments.get("code")
            if isinstance(code, str) and code.strip():
                requests.append(
                    CodeRequest(
                        code=code,
                        source="tool_call",
                        call_id=call.id,
                        tool_name=call.name,
                    )
                )
    if requests:
        return requests

    # 2. Explicit <python>...</python> or <code_interpreter>...</code_interpreter> tags
    for idx, match in enumerate(_TAG_PY_RE.finditer(text)):
        code = match.group(1).strip()
        if code:
            requests.append(
                CodeRequest(code=code, source="tag", call_id=f"py_tag_{idx}")
            )
    if requests:
        return requests

    # 3. Fenced ```python / ```py / ```python_exec blocks
    for idx, match in enumerate(_FENCED_PY_RE.finditer(text)):
        code = match.group(1).strip()
        if code:
            requests.append(
                CodeRequest(code=code, source="fence", call_id=f"py_fence_{idx}")
            )
    return requests


def format_execution_feedback(
    request: CodeRequest,
    execution: ExecutionResult,
    *,
    family: str = "qwen",
) -> str:
    """Format a sandbox ExecutionResult for reinjection into the conversation."""
    tool_result = ToolExecutionResult(
        call_id=request.call_id,
        name=request.tool_name,
        arguments={"code": request.code},
        ok=execution.ok,
        output=execution.to_dict(),
        error=execution.error or None,
    )
    return format_tool_result(tool_result, family=family)


def register_code_interpreter(
    registry: ToolRegistry,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES,
) -> ToolRegistry:
    """Register the sandboxed execute_python tool into a ToolRegistry."""
    definition = ToolDefinition(
        name="execute_python",
        description=(
            "Execute Python code locally in a restricted sandbox (math, numpy, json, statistics) "
            "and return stdout, result, or error."
        ),
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute in the sandbox.",
                }
            },
            "required": ["code"],
        },
    )

    def _handler(code: str) -> dict[str, Any]:
        res = execute_python_sandbox(
            code,
            timeout_sec=timeout_sec,
            max_output_bytes=max_output_bytes,
            allowed_modules=allowed_modules,
        )
        return res.to_dict()

    registry.register(definition, _handler)
    return registry


def run_code_interpreter_loop(
    generate_fn: Callable[[list[dict[str, str]]], str],
    messages: Sequence[dict[str, str]],
    *,
    max_iterations: int = 4,
    family: str = "qwen",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    allowed_modules: Iterable[str] = DEFAULT_ALLOWED_MODULES,
    approval_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Run a multi-turn Code Interpreter loop: generate -> extract -> approve -> execute -> reinject."""
    history: list[dict[str, str]] = [dict(m) for m in messages]
    executions: list[ExecutionResult] = []
    final_text = ""

    for _ in range(max_iterations):
        assistant_text = generate_fn(history)
        history.append({"role": "assistant", "content": assistant_text})
        final_text = assistant_text

        requests = extract_python_requests(assistant_text, family=family)
        if not requests:
            break

        feedback_chunks: list[str] = []
        stopped_by_user = False

        for req in requests:
            if approval_fn is not None and not approval_fn(req.code):
                rejected = ExecutionResult(
                    ok=False,
                    stdout="",
                    stderr="",
                    result_repr="",
                    error="Execution rejected by user",
                    timed_out=False,
                    truncated=False,
                    elapsed_ms=0.0,
                    code=req.code,
                    rejected=True,
                )
                executions.append(rejected)
                feedback_chunks.append(
                    format_execution_feedback(req, rejected, family=family)
                )
                stopped_by_user = True
                break

            res = execute_python_sandbox(
                req.code,
                timeout_sec=timeout_sec,
                max_output_bytes=max_output_bytes,
                allowed_modules=allowed_modules,
            )
            executions.append(res)
            feedback_chunks.append(format_execution_feedback(req, res, family=family))

        history.append({"role": "tool", "content": "\n".join(feedback_chunks)})
        if stopped_by_user:
            break

    return {
        "final_text": final_text,
        "messages": history,
        "executions": executions,
        "iterations": len([m for m in history if m["role"] == "assistant"]),
    }
