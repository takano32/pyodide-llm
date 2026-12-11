"""engine/tools.py (T929 / T1199): Local Python Code Interpreter protocol integration & agent loop.

AST validation and sandboxed execution live in `engine.tools_sandbox`; this module handles
request extraction, feedback formatting, tool-registry wiring, and multi-turn execution loops
while re-exporting all sandbox symbols for backwards compatibility.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from engine.tool_calling import (
    ToolDefinition,
    ToolExecutionResult,
    ToolRegistry,
    format_tool_result,
    parse_tool_calls,
)
from engine.tools_sandbox import (
    DEFAULT_ALLOWED_MODULES,
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_MAX_RECURSION_DEPTH,
    DEFAULT_TIMEOUT_SEC,
    FORBIDDEN_NAMES,
    MAX_LITERAL_EXPONENT,
    PYTHON_TOOL_NAMES,
    CodeRequest,
    ExecutionResult,
    SandboxSecurityError,
    SandboxTimeoutError,
    _format_exception,
    _LimitedTextIO,
    _make_safe_builtins,
    execute_python_sandbox,
    validate_python_ast,
)

__all__ = [
    "DEFAULT_MAX_RECURSION_DEPTH",
    "FORBIDDEN_NAMES",
    "MAX_LITERAL_EXPONENT",
    "CodeRequest",
    "DEFAULT_ALLOWED_MODULES",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_TIMEOUT_SEC",
    "ExecutionResult",
    "SandboxSecurityError",
    "SandboxTimeoutError",
    "_LimitedTextIO",
    "_format_exception",
    "_make_safe_builtins",
    "execute_python_sandbox",
    "extract_python_requests",
    "format_execution_feedback",
    "register_code_interpreter",
    "run_code_interpreter_loop",
    "validate_python_ast",
]


_FENCED_PY_RE = re.compile(
    r"```(?:python_exec|python|py)[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_TAG_PY_RE = re.compile(
    r"<(?:python|code_interpreter)>(.*?)</(?:python|code_interpreter)>",
    re.DOTALL | re.IGNORECASE,
)



def _validate_sandbox_limits(timeout_sec: float, max_output_bytes: int) -> None:
    if isinstance(timeout_sec, bool) or not isinstance(timeout_sec, (int, float)) or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("timeout_sec must be a positive finite number.")
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes <= 0:
        raise ValueError("max_output_bytes must be a positive integer.")


def extract_python_requests(
    text: str,
    *,
    family: str | None = None,
) -> list[CodeRequest]:
    """Extract Python code execution requests from model output."""
    if not isinstance(text, str):
        raise TypeError("text must be a str.")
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
    _validate_sandbox_limits(timeout_sec, max_output_bytes)
    allowed_tuple = tuple(allowed_modules)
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
            allowed_modules=allowed_tuple,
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
    if not callable(generate_fn):
        raise TypeError("generate_fn must be callable.")
    if approval_fn is not None and not callable(approval_fn):
        raise TypeError("approval_fn must be callable or None.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    _validate_sandbox_limits(timeout_sec, max_output_bytes)
    allowed_tuple = tuple(allowed_modules)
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
                allowed_modules=allowed_tuple,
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
