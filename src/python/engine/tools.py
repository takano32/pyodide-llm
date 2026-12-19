"""engine/tools.py (T929 / T1199): Local Python Code Interpreter protocol integration & agent loop.

AST validation and sandboxed execution live in `engine.tools_sandbox`; this module handles
request extraction, feedback formatting, tool-registry wiring, and multi-turn execution loops
while re-exporting all sandbox symbols for backwards compatibility.
"""
from __future__ import annotations

import ast
import datetime as _dt
import decimal
import math
import operator
import re
from collections.abc import Callable, Iterable, Sequence
from decimal import Decimal
from typing import Any, cast
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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
    execute_python_sandbox,
    validate_python_ast,
)

MAX_DECIMAL_EXPONENT = 1_000
MAX_DECIMAL_PRECISION = 50
MAX_DECIMAL_DEPTH = 24
MAX_DECIMAL_EXPR_LENGTH = 256

__all__ = [
    "DEFAULT_MAX_RECURSION_DEPTH",
    "FORBIDDEN_NAMES",
    "MAX_DECIMAL_DEPTH",
    "MAX_DECIMAL_EXPONENT",
    "MAX_DECIMAL_EXPR_LENGTH",
    "MAX_DECIMAL_PRECISION",
    "MAX_LITERAL_EXPONENT",
    "CodeRequest",
    "DEFAULT_ALLOWED_MODULES",
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_TIMEOUT_SEC",
    "ExecutionResult",
    "SandboxSecurityError",
    "SandboxTimeoutError",
    "execute_python_sandbox",
    "extract_python_requests",
    "format_execution_feedback",
    "get_current_datetime",
    "register_code_interpreter",
    "register_datetime_tool",
    "register_decimal_calculator",
    "run_code_interpreter_loop",
    "safe_decimal_calculate",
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
    raw_timeout = cast(object, timeout_sec)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)) or not math.isfinite(raw_timeout) or raw_timeout <= 0:
        raise ValueError("timeout_sec must be a positive finite number.")
    raw_max_out = cast(object, max_output_bytes)
    if isinstance(raw_max_out, bool) or not isinstance(raw_max_out, int) or raw_max_out <= 0:
        raise ValueError("max_output_bytes must be a positive integer.")


_DEC_BIN_OPS: dict[type[ast.operator], Callable[[Decimal, Decimal], Decimal]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}
_DEC_UNARY_OPS: dict[type[ast.unaryop], Callable[[Decimal], Decimal]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_DEC_CONSTS: dict[str, Decimal] = {
    "pi": Decimal("3.1415926535897932384626433832795028841971693993751"),
    "e": Decimal("2.71828182845904523536028747135266249775724709369995"),
}


def _decimal_error(message: str) -> dict[str, Any]:
    return {"ok": False, "result": "", "error": message}


def _bounded_decimal_pow(base: Decimal, exp: Decimal, max_exponent: int) -> Decimal:
    if not base.is_finite() or not exp.is_finite():
        raise ValueError("Non-finite operand in exponentiation.")
    if abs(exp) > max_exponent:
        raise ValueError(f"Exponent {exp} exceeds safe limit ({max_exponent}).")
    if base == 0 and exp < 0:
        raise ZeroDivisionError("Zero cannot be raised to a negative power.")
    if base < 0 and exp != exp.to_integral_value():
        raise ValueError("Negative base with non-integer exponent is not supported.")
    return base**exp


def _format_decimal_result(value: Decimal) -> str:
    if value == 0:
        return "0"
    normalized = value.normalize()
    text = format(normalized, "f") if abs(normalized.adjusted()) < 30 else str(normalized)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _validate_decimal_calc_inputs(
    expression: object,
    precision: object,
    max_exponent: object,
    max_depth: object,
    max_length: int,
) -> dict[str, Any] | None:
    if not isinstance(expression, str) or not expression.strip():
        return _decimal_error("Expression must be a non-empty string.")
    if len(expression) > max_length:
        return _decimal_error(f"Expression length exceeds safe limit ({max_length} characters).")
    if isinstance(precision, bool) or not isinstance(precision, int) or not (1 <= precision <= 200):
        return _decimal_error("precision must be an integer between 1 and 200.")
    if isinstance(max_exponent, bool) or not isinstance(max_exponent, int) or max_exponent <= 0:
        return _decimal_error("max_exponent must be a positive integer.")
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth <= 0:
        return _decimal_error("max_depth must be a positive integer.")
    return None


def _eval_decimal_binop(
    node: ast.BinOp,
    depth: int,
    *,
    precision: int,
    max_exponent: int,
    max_depth: int,
) -> Decimal:
    left = _eval_decimal_node(node.left, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
    right = _eval_decimal_node(node.right, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
    if isinstance(node.op, ast.Pow):
        return _bounded_decimal_pow(left, right, max_exponent)
    if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
        if right == 0:
            raise ZeroDivisionError("Division or modulo by zero is not allowed.")
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return left // right
        return left % right
    if type(node.op) in _DEC_BIN_OPS:
        return _DEC_BIN_OPS[type(node.op)](left, right)
    raise ValueError(f"Unsupported operator: {type(node.op).__name__}")


def _eval_decimal_round_call(args: list[Decimal], precision: int) -> Decimal:
    if len(args) == 1:
        return args[0].to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
    ndigits = int(args[1])
    if args[1] != ndigits or abs(ndigits) > precision:
        raise ValueError("Invalid round() precision.")
    quant = Decimal(1).scaleb(-ndigits)
    return args[0].quantize(quant, rounding=decimal.ROUND_HALF_EVEN)


def _eval_decimal_pow_call(args: list[Decimal], max_exponent: int) -> Decimal:
    powered = _bounded_decimal_pow(args[0], args[1], max_exponent)
    if len(args) == 3:
        mod = args[2]
        if mod == 0:
            raise ZeroDivisionError("Modulo by zero in pow().")
        if (
            args[0] != args[0].to_integral_value()
            or args[1] != args[1].to_integral_value()
            or mod != mod.to_integral_value()
            or args[1] < 0
        ):
            raise ValueError("3-argument pow() requires integer base, non-negative exponent, and integer modulus.")
        return Decimal(pow(int(args[0]), int(args[1]), int(mod)))
    return powered


def _eval_decimal_call(
    node: ast.Call,
    depth: int,
    *,
    precision: int,
    max_exponent: int,
    max_depth: int,
) -> Decimal:
    if not isinstance(node.func, ast.Name) or node.keywords:
        raise ValueError("Only simple positional function calls are allowed.")
    fname = node.func.id
    if fname == "Decimal":
        if len(node.args) != 1:
            raise ValueError("Decimal() requires exactly 1 argument.")
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            val = Decimal(arg0.value.strip())
            if not val.is_finite():
                raise ValueError("Non-finite Decimal value.")
            return val
        return _eval_decimal_node(arg0, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)

    args = [
        _eval_decimal_node(arg, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
        for arg in node.args
    ]
    if fname == "abs" and len(args) == 1:
        return abs(args[0])
    if fname == "min" and len(args) >= 1:
        return min(args)
    if fname == "max" and len(args) >= 1:
        return max(args)
    if fname == "sqrt" and len(args) == 1:
        if args[0] < 0:
            raise ValueError("Cannot take sqrt of a negative number.")
        return args[0].sqrt()
    if fname == "round" and len(args) in (1, 2):
        return _eval_decimal_round_call(args, precision)
    if fname == "pow" and len(args) in (2, 3):
        return _eval_decimal_pow_call(args, max_exponent)
    raise ValueError(f"Unsupported function call or arity: '{fname}'")


def _eval_decimal_node(
    node: ast.AST,
    depth: int = 0,
    *,
    precision: int,
    max_exponent: int,
    max_depth: int,
) -> Decimal:
    if depth > max_depth:
        raise ValueError(f"Expression nesting depth exceeds safe limit ({max_depth}).")
    if isinstance(node, ast.Expression):
        return _eval_decimal_node(node.body, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric literals are allowed.")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("Non-finite numeric literal.")
        return Decimal(str(node.value))
    if isinstance(node, ast.Name):
        if node.id in _DEC_CONSTS:
            return _DEC_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: '{node.id}'")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _DEC_UNARY_OPS:
        operand = _eval_decimal_node(node.operand, depth + 1, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
        return _DEC_UNARY_OPS[type(node.op)](operand)
    if isinstance(node, ast.BinOp):
        return _eval_decimal_binop(node, depth, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
    if isinstance(node, ast.Call):
        return _eval_decimal_call(node, depth, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
    raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")


def safe_decimal_calculate(
    expression: str,
    *,
    precision: int = MAX_DECIMAL_PRECISION,
    max_exponent: int = MAX_DECIMAL_EXPONENT,
    max_depth: int = MAX_DECIMAL_DEPTH,
    max_length: int = MAX_DECIMAL_EXPR_LENGTH,
) -> dict[str, Any]:
    """Evaluate a high-precision Decimal math expression with DoS & zero-division guards.

    Returns a structured dict `{"ok": bool, "result": str, "error": str}` without raising
    unhandled exceptions on division by zero, modulo by zero, huge exponents (`10**10**10`,
    `pow(10, 1000000)`), deep nesting, or invalid syntax.
    """
    err = _validate_decimal_calc_inputs(
        cast(object, expression), cast(object, precision), cast(object, max_exponent), cast(object, max_depth), max_length
    )
    if err is not None:
        return err

    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        return _decimal_error(f"Invalid expression syntax: {exc}")

    try:
        with decimal.localcontext() as ctx:
            ctx.prec = precision
            ctx.traps[decimal.DivisionByZero] = True
            ctx.traps[decimal.InvalidOperation] = True
            ctx.traps[decimal.Overflow] = True
            result = _eval_decimal_node(tree, 0, precision=precision, max_exponent=max_exponent, max_depth=max_depth)
            if not result.is_finite():
                return _decimal_error("Calculation produced a non-finite result.")
            return {"ok": True, "result": _format_decimal_result(result), "error": ""}
    except (
        ZeroDivisionError,
        decimal.DivisionByZero,
        decimal.InvalidOperation,
        decimal.Overflow,
        ArithmeticError,
        ValueError,
        RecursionError,
    ) as exc:
        return _decimal_error(str(exc) or type(exc).__name__)


def register_decimal_calculator(
    registry: ToolRegistry,
    *,
    precision: int = MAX_DECIMAL_PRECISION,
    max_exponent: int = MAX_DECIMAL_EXPONENT,
    max_depth: int = MAX_DECIMAL_DEPTH,
) -> ToolRegistry:
    """Register the bounded high-precision Decimal calculator tool into a ToolRegistry."""
    definition = ToolDefinition(
        name="calculate_decimal",
        description=(
            "Evaluate a high-precision Decimal arithmetic expression safely with zero-division "
            "and exponent-bounds protection."
        ),
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression to evaluate using Decimal precision.",
                }
            },
            "required": ["expression"],
        },
    )

    def _handler(expression: str) -> dict[str, Any]:
        return safe_decimal_calculate(
            expression,
            precision=precision,
            max_exponent=max_exponent,
            max_depth=max_depth,
        )

    registry.register(definition, _handler)
    return registry


_UTC_OFFSET_RE = re.compile(r"^(?:UTC|GMT)?([+-])(\d{1,2})(?::?(\d{2}))?$", re.IGNORECASE)
_TZ_ABBREV_ALIASES: dict[str, str] = {
    "JST": "Asia/Tokyo",
    "KST": "Asia/Seoul",
    "EST": "America/New_York",
    "PST": "America/Los_Angeles",
    "CST": "America/Chicago",
    "MST": "America/Denver",
    "CET": "Europe/Berlin",
    "IST": "Asia/Kolkata",
}


def _datetime_error(message: str, *, timezone_name: str = "") -> dict[str, Any]:
    return {
        "ok": False,
        "iso": "",
        "date": "",
        "time": "",
        "timezone": timezone_name,
        "utc_offset": "",
        "weekday": "",
        "unix_timestamp": 0,
        "error": message,
    }


def _format_utc_offset(dt_value: _dt.datetime) -> str:
    offset = dt_value.utcoffset()
    if offset is None:
        return "+00:00"
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    abs_mins = abs(total_minutes)
    hours, mins = divmod(abs_mins, 60)
    return f"{sign}{hours:02d}:{mins:02d}"


def _resolve_timezone(tz_name: str) -> tuple[_dt.tzinfo, str]:
    cleaned = tz_name.strip()
    upper = cleaned.upper()
    if upper in ("UTC", "Z", "GMT", "ETC/UTC"):
        return _dt.UTC, "UTC"

    offset_match = _UTC_OFFSET_RE.match(cleaned)
    if offset_match:
        sign = 1 if offset_match.group(1) == "+" else -1
        hours = int(offset_match.group(2))
        mins = int(offset_match.group(3) or "0")
        if hours > 23 or mins > 59:
            raise ValueError(f"UTC offset out of range: '{cleaned}'")
        delta = _dt.timedelta(hours=hours, minutes=mins) * sign
        label = f"UTC{'+' if sign > 0 else '-'}{hours:02d}:{mins:02d}"
        return _dt.timezone(delta, name=label), label

    iana_name = _TZ_ABBREV_ALIASES.get(upper, cleaned)
    try:
        zone = ZoneInfo(iana_name)
        return zone, iana_name
    except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
        if upper == "JST":
            return _dt.timezone(_dt.timedelta(hours=9), name="JST"), "Asia/Tokyo"
        raise ValueError(f"Unknown or invalid timezone: '{cleaned}'") from exc


def _coerce_utc_datetime(
    *,
    fixed_now: _dt.datetime | str | None = None,
    now_fn: Callable[[], _dt.datetime] | None = None,
) -> _dt.datetime:
    if fixed_now is not None:
        if isinstance(fixed_now, str):
            normalized = fixed_now.strip()
            if normalized.endswith("Z"):
                normalized = normalized[:-1] + "+00:00"
            dt_val = _dt.datetime.fromisoformat(normalized)
        elif isinstance(cast(object, fixed_now), _dt.datetime):
            dt_val = fixed_now
        else:
            raise TypeError("fixed_now must be a datetime, ISO-8601 str, or None.")
    elif now_fn is not None:
        if not callable(now_fn):
            raise TypeError("now_fn must be callable.")
        dt_val = now_fn()
        if not isinstance(cast(object, dt_val), _dt.datetime):
            raise TypeError("now_fn must return a datetime instance.")
    else:
        dt_val = _dt.datetime.now(_dt.UTC)

    if dt_val.tzinfo is None:
        return dt_val.replace(tzinfo=_dt.UTC)
    return dt_val.astimezone(_dt.UTC)


def get_current_datetime(
    tz: str | None = None,
    *,
    timezone: str | None = None,
    local_tz: str | None = None,
    fixed_now: _dt.datetime | str | None = None,
    now_fn: Callable[[], _dt.datetime] | None = None,
) -> dict[str, Any]:
    """Return current date/time in the requested or user-local timezone with optional clock injection."""
    requested = tz if tz is not None else timezone
    if requested is not None and not isinstance(cast(object, requested), str):
        return _datetime_error("timezone must be a string.")

    chosen_raw = requested.strip() if isinstance(requested, str) else ""
    if not chosen_raw or chosen_raw.lower() == "local":
        if local_tz is not None:
            if not isinstance(cast(object, local_tz), str):
                return _datetime_error("local_tz must be a string.")
            chosen_raw = local_tz.strip()
        else:
            chosen_raw = ""

    try:
        base_utc = _coerce_utc_datetime(fixed_now=fixed_now, now_fn=now_fn)
    except (TypeError, ValueError) as exc:
        return _datetime_error(f"Invalid clock timestamp: {exc}", timezone_name=chosen_raw)

    if not chosen_raw or chosen_raw.lower() == "local":
        system_tz = _dt.datetime.now().astimezone().tzinfo
        target_tz: _dt.tzinfo = system_tz if system_tz is not None else _dt.UTC
        localized = base_utc.astimezone(target_tz)
        tz_label = localized.tzname() or "local"
    else:
        try:
            target_tz, tz_label = _resolve_timezone(chosen_raw)
        except ValueError as exc:
            return _datetime_error(str(exc), timezone_name=chosen_raw)
        localized = base_utc.astimezone(target_tz)

    return {
        "ok": True,
        "iso": localized.isoformat(),
        "date": localized.date().isoformat(),
        "time": localized.time().isoformat(timespec="seconds"),
        "timezone": tz_label,
        "utc_offset": _format_utc_offset(localized),
        "weekday": localized.strftime("%A"),
        "unix_timestamp": int(localized.timestamp()),
        "error": "",
    }


def register_datetime_tool(
    registry: ToolRegistry,
    *,
    default_tz: str | None = None,
    fixed_now: _dt.datetime | str | None = None,
    now_fn: Callable[[], _dt.datetime] | None = None,
    tool_name: str = "current_datetime",
) -> ToolRegistry:
    """Register the timezone-aware built-in datetime tool with optional fixed clock injection."""
    definition = ToolDefinition(
        name=tool_name,
        description=(
            "Return the current ISO-8601 date and time in the requested IANA timezone "
            "or the user's local timezone."
        ),
        parameters={
            "type": "object",
            "properties": {
                "tz": {
                    "type": "string",
                    "description": "Optional IANA timezone (e.g. 'Asia/Tokyo', 'UTC') or 'local'.",
                },
                "timezone": {
                    "type": "string",
                    "description": "Alias for tz.",
                },
            },
        },
    )

    def _handler(tz: str | None = None, timezone: str | None = None) -> dict[str, Any]:
        return get_current_datetime(
            tz=tz,
            timezone=timezone,
            local_tz=default_tz,
            fixed_now=fixed_now,
            now_fn=now_fn,
        )

    registry.register(definition, _handler)
    return registry


def extract_python_requests(
    text: str,
    *,
    family: str | None = None,
) -> list[CodeRequest]:
    """Extract Python code execution requests from model output."""
    if not isinstance(cast(object, text), str):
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
    raw_max_iter = cast(object, max_iterations)
    if isinstance(raw_max_iter, bool) or not isinstance(raw_max_iter, int) or raw_max_iter < 1:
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
