"""T944: Universal Tool Calling / Function Calling protocol & multi-turn execution loop (Python SSoT).

Supports:
- Model-family tool prompt formatters & structured parsers:
  - Qwen 2.5 / Qwen 3 (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`)
  - Llama 3.2 / 3.3 (`<|python_tag|>{"name": ..., "parameters": ...}`)
  - Gemma / Phi (```tool_call ...``` or ```json ...``` function call blocks)
- Incremental streaming parser (`StreamingToolCallParser`)
- JSON Schema argument validation via `engine.grammar.validate_json_value` (T916) + automatic retry
- OpenAI `tools` / `tool_choice` compatible `ToolRegistry` & `run_tool_loop` with `max_iterations` guard
- Safe built-in tools (`calculate`, `current_datetime`, `search_documents`)
"""
from __future__ import annotations

import ast
import datetime as _dt
import json
import math
import operator
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from engine.grammar import validate_json_value

SUPPORTED_FAMILIES = ("qwen", "llama3", "gemma", "phi")
_QWEN_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_LLAMA3_RE = re.compile(r"<\|python_tag\|>\s*(\{.*?\})(?:<\|eom_id\|>|$)", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:tool_call|json)\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass(frozen=True)
class ToolDefinition:
    """OpenAI-compatible function tool specification."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    handler: Callable[..., Any] | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @classmethod
    def from_openai_dict(
        cls,
        spec: dict[str, Any],
        handler: Callable[..., Any] | None = None,
    ) -> ToolDefinition:
        raw_fn: Any = spec.get("function", spec) if isinstance(cast(object, spec), dict) else {}
        fn: dict[str, Any] = cast(dict[str, Any], raw_fn) if isinstance(raw_fn, dict) else {}
        name = str(fn.get("name", "")).strip()
        if not name:
            raise ValueError("Tool definition must include a non-empty function name.")
        description = str(fn.get("description", ""))
        raw_params: Any = fn.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(raw_params, dict):
            raise ValueError(f"Tool {name!r} parameters must be a JSON Schema object.")
        return cls(name=name, description=description, parameters=cast(dict[str, Any], raw_params), handler=handler)


@dataclass(frozen=True)
class ToolCall:
    """Parsed structured tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw: str = ""


@dataclass(frozen=True)
class ToolExecutionResult:
    """Outcome of executing a single ToolCall."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    ok: bool
    output: Any = None
    error: str | None = None


def _normalize_family(family: str) -> str:
    key = family.strip().lower()
    if key.startswith("qwen"):
        return "qwen"
    if key.startswith("llama"):
        return "llama3"
    if key.startswith("gemma"):
        return "gemma"
    if key.startswith("phi"):
        return "phi"
    raise ValueError(f"Unsupported tool-calling family {family!r}; expected one of {SUPPORTED_FAMILIES}.")


def format_tools_prompt(
    tools: Sequence[ToolDefinition | dict[str, Any]],
    *,
    family: str = "qwen",
) -> str:
    """Format tool definitions into a model-family-specific system prompt section (T944.1.1)."""
    fam = _normalize_family(family)
    specs = [t.to_openai_dict() if isinstance(t, ToolDefinition) else t for t in tools]
    serialized = "\n".join(json.dumps(s, ensure_ascii=False, sort_keys=True) for s in specs)
    if fam == "qwen":
        return (
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n"
            "<tools>\n"
            f"{serialized}\n"
            "</tools>\n\n"
            "For each function call, return a json object within <tool_call></tool_call> XML tags:\n"
            '<tool_call>\n{"name": "<function-name>", "arguments": <args-json-object>}\n</tool_call>'
        )
    if fam == "llama3":
        return (
            "Environment: ipython\n"
            "Cutting Knowledge Date: December 2023\n\n"
            "You have access to the following functions:\n"
            f"{serialized}\n\n"
            "To call a function, respond with <|python_tag|> followed by a JSON object "
            '{"name": "<function-name>", "parameters": <args-json-object>}.'
        )
    # Gemma / Phi fenced tool_call protocol
    return (
        "You have access to the following tools:\n"
        f"{serialized}\n\n"
        "To invoke a tool, emit a fenced block:\n"
        '```tool_call\n{"name": "<function-name>", "arguments": <args-json-object>}\n```'
    )


def format_tool_call(call: ToolCall, *, family: str = "qwen") -> str:
    """Serialize a ToolCall in the target model family's wire format (T944.1.1)."""
    fam = _normalize_family(family)
    if fam == "qwen":
        body = json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False, sort_keys=True)
        return f"<tool_call>\n{body}\n</tool_call>"
    if fam == "llama3":
        body = json.dumps({"name": call.name, "parameters": call.arguments}, ensure_ascii=False, sort_keys=True)
        return f"<|python_tag|>{body}<|eom_id|>"
    body = json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False, sort_keys=True)
    return f"```tool_call\n{body}\n```"


def format_tool_result(result: ToolExecutionResult, *, family: str = "qwen") -> str:
    """Serialize a ToolExecutionResult for reinjection into the next conversation turn."""
    fam = _normalize_family(family)
    payload = (
        {"name": result.name, "call_id": result.call_id, "ok": True, "result": result.output}
        if result.ok
        else {"name": result.name, "call_id": result.call_id, "ok": False, "error": result.error}
    )
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    if fam == "qwen":
        return f"<tool_response>\n{body}\n</tool_response>"
    if fam == "llama3":
        return f"<|start_header_id|>ipython<|end_header_id|>\n\n{body}<|eot_id|>"
    return f"```tool_response\n{body}\n```"


def _parse_call_object(obj: Any, idx: int, raw: str) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    obj_dict = cast(dict[str, Any], obj)
    name = obj_dict.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    args: Any = obj_dict.get("arguments", obj_dict.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    call_id = str(obj_dict.get("id") or f"call_{idx}")
    return ToolCall(id=call_id, name=name.strip(), arguments=cast(dict[str, Any], args), raw=raw)


def parse_tool_calls(text: str, *, family: str | None = None) -> list[ToolCall]:
    """Extract structured ToolCall objects from completed model output (T944.1.2)."""
    patterns: list[re.Pattern[str]]
    if family is not None:
        fam = _normalize_family(family)
        if fam == "qwen":
            patterns = [_QWEN_RE]
        elif fam == "llama3":
            patterns = [_LLAMA3_RE]
        else:
            patterns = [_FENCE_RE]
    else:
        patterns = [_QWEN_RE, _LLAMA3_RE, _FENCE_RE]

    calls: list[ToolCall] = []
    for pat in patterns:
        for match in pat.finditer(text):
            raw_json = match.group(1)
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError:
                continue
            call = _parse_call_object(parsed, len(calls) + 1, match.group(0))
            if call is not None:
                calls.append(call)
        if calls:
            return calls
    return calls


MAX_STREAM_BUFFER_CHARS = 262_144


class StreamingToolCallParser:
    """Incremental streaming parser yielding ToolCall objects as soon as each block completes (T944.1.2)."""

    def __init__(
        self,
        *,
        family: str | None = None,
        max_buffer_chars: int = MAX_STREAM_BUFFER_CHARS,
    ) -> None:
        raw_mbc = cast(object, max_buffer_chars)
        if isinstance(raw_mbc, bool) or not isinstance(raw_mbc, int) or raw_mbc <= 0:
            raise ValueError("max_buffer_chars must be a positive integer.")
        self._family = _normalize_family(family) if family is not None else None
        self._max_buffer_chars = max_buffer_chars
        self._buffer = ""
        self._emitted = 0

    def feed(self, chunk: str) -> list[ToolCall]:
        if not isinstance(cast(object, chunk), str):
            raise TypeError("chunk must be a str.")
        if len(self._buffer) + len(chunk) > self._max_buffer_chars:
            raise ValueError(f"StreamingToolCallParser buffer exceeded max_buffer_chars ({self._max_buffer_chars}).")
        self._buffer += chunk
        found = parse_tool_calls(self._buffer, family=self._family)
        if len(found) <= self._emitted:
            return []
        new_calls = found[self._emitted :]
        self._emitted = len(found)
        return new_calls

    def reset(self) -> None:
        """Release buffered text and reset emitted call counter."""
        self._buffer = ""
        self._emitted = 0

    @property
    def buffer(self) -> str:
        return self._buffer


def validate_tool_arguments(tool: ToolDefinition, arguments: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate tool arguments against the tool's JSON Schema via engine.grammar.validate_json_value (T944.1.3)."""
    if not isinstance(cast(object, arguments), dict):
        return False, ["$: arguments must be a JSON object"]
    schema = dict(tool.parameters)
    schema.setdefault("type", "object")
    return validate_json_value(arguments, schema)


# ------------------------------------------------------------------ Built-in safe tools (T944.2.2)
def _safe_truediv(a: float, b: float) -> float:
    return a / b

def _safe_floordiv(a: float, b: float) -> float:
    return a // b

def _safe_round(x: float, ndigits: float | None = None) -> float:
    return float(round(x)) if ndigits is None else float(round(x, int(ndigits)))

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _safe_truediv,
    ast.FloorDiv: _safe_floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def safe_calculate(expression: str) -> float:
    """Evaluate a basic arithmetic expression via restricted AST (no eval, bounded exponents)."""
    if not isinstance(cast(object, expression), str) or not expression.strip() or len(expression) > 256:
        raise ValueError("Expression must be a non-empty string up to 256 characters.")
    tree = ast.parse(expression, mode="eval")

    def _eval(node: ast.AST, depth: int = 0) -> float:
        if depth > 24:
            raise ValueError("Expression nesting depth exceeded.")
        if isinstance(node, ast.Expression):
            return _eval(node.body, depth + 1)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("Non-finite constant.")
            return val
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return _SAFE_UNARY_OPS[type(node.op)](_eval(node.operand, depth + 1))
        if isinstance(node, ast.BinOp):
            left = _eval(node.left, depth + 1)
            right = _eval(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 100.0 or abs(left) > 1e6:
                    raise ValueError("Exponent or base out of safe bounds.")
                raw_pow = left**right
                if isinstance(raw_pow, complex):
                    raise ValueError("Complex power result is not supported.")
                res = float(raw_pow)
            elif type(node.op) in _SAFE_BIN_OPS:
                res = float(_SAFE_BIN_OPS[type(node.op)](left, right))
            else:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            if not math.isfinite(res):
                raise ValueError("Calculation overflowed.")
            return res
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS and not node.keywords:
            args = [_eval(arg, depth + 1) for arg in node.args]
            res = float(_SAFE_FUNCS[node.func.id](*args))
            if not math.isfinite(res):
                raise ValueError("Function result is not finite.")
            return res
        raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")

    return _eval(tree)


def _builtin_current_datetime(tz: str = "UTC") -> str:
    now = _dt.datetime.now(_dt.UTC)
    if tz.upper() in ("UTC", "Z"):
        return now.isoformat()
    if tz.upper() in ("JST", "ASIA/TOKYO"):
        return now.astimezone(_dt.timezone(_dt.timedelta(hours=9))).isoformat()
    return now.isoformat()


def _make_search_documents(documents: Sequence[dict[str, str]]) -> Callable[..., list[dict[str, Any]]]:
    def _search(query: str, top_k: int = 3) -> list[dict[str, Any]]:
        terms = [t for t in re.findall(r"\w+", query.lower()) if t]
        if not terms:
            return []
        scored: list[tuple[int, dict[str, str]]] = []
        for doc in documents:
            haystack = f"{doc.get('title', '')} {doc.get('content', '')}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        limit = max(1, min(int(top_k), 10))
        return [
            {
                "title": doc.get("title", ""),
                "score": score,
                "excerpt": doc.get("content", "")[:240],
            }
            for score, doc in scored[:limit]
        ]

    return _search


class ToolRegistry:
    """OpenAI-compatible registry of callable tools with per-tool enable/disable toggles (T944.2.1, T1283)."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._enabled: dict[str, bool] = {}

    def register(
        self,
        spec: ToolDefinition | dict[str, Any],
        handler: Callable[..., Any] | None = None,
        *,
        enabled: bool = True,
    ) -> ToolDefinition:
        tool = spec if isinstance(spec, ToolDefinition) else ToolDefinition.from_openai_dict(spec, handler=handler)
        if handler is not None and tool.handler is None:
            tool = ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters=tool.parameters,
                handler=handler,
            )
        self._tools[tool.name] = tool
        self._enabled[tool.name] = bool(enabled)
        return tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def set_enabled(self, name: str, enabled: bool) -> bool:
        """Toggle an individual registered tool on or off (T1283)."""
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        self._enabled[name] = bool(enabled)
        return self._enabled[name]

    def is_enabled(self, name: str) -> bool:
        return bool(self._enabled.get(name, False)) if name in self._tools else False

    def apply_toggles(self, toggles: dict[str, bool]) -> dict[str, bool]:
        """Batch-update per-tool enabled flags and return the current toggle map (T1283)."""
        for name in toggles:
            if name not in self._tools:
                raise KeyError(f"Unknown tool: {name!r}")
        for name, flag in toggles.items():
            self._enabled[name] = bool(flag)
        return dict(self._enabled)

    def list_tool_states(self) -> list[dict[str, Any]]:
        """Return metadata and enabled state for all registered tools for UI toggle panels (T1283)."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "enabled": self._enabled.get(tool.name, True),
            }
            for tool in self._tools.values()
        ]

    def list_tools(self, *, include_disabled: bool = False) -> list[ToolDefinition]:
        if include_disabled:
            return list(self._tools.values())
        return [tool for name, tool in self._tools.items() if self._enabled.get(name, True)]

    def to_openai_tools(self, *, include_disabled: bool = False) -> list[dict[str, Any]]:
        return [tool.to_openai_dict() for tool in self.list_tools(include_disabled=include_disabled)]

    def build_system_prompt(self, base_prompt: str = "", *, family: str = "qwen") -> str:
        """Build a system prompt automatically reflecting only currently enabled tools (T1283)."""
        active = self.list_tools(include_disabled=False)
        base = base_prompt.strip()
        if not active:
            return base
        tools_section = format_tools_prompt(active, family=family)
        return f"{base}\n\n{tools_section}" if base else tools_section

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolExecutionResult(call.id, call.name, call.arguments, ok=False, error=f"Unknown tool: {call.name}")
        if not self._enabled.get(call.name, True):
            return ToolExecutionResult(call.id, call.name, call.arguments, ok=False, error=f"Tool {call.name!r} is disabled.")
        valid, errors = validate_tool_arguments(tool, call.arguments)
        if not valid:
            return ToolExecutionResult(
                call.id,
                call.name,
                call.arguments,
                ok=False,
                error=f"Schema validation failed: {'; '.join(errors)}",
            )
        if tool.handler is None:
            return ToolExecutionResult(
                call.id,
                call.name,
                call.arguments,
                ok=False,
                error=f"Tool {call.name!r} has no registered handler.",
            )
        try:
            output = tool.handler(**call.arguments)
            return ToolExecutionResult(call.id, call.name, call.arguments, ok=True, output=output)
        except Exception as exc:
            return ToolExecutionResult(call.id, call.name, call.arguments, ok=False, error=str(exc))


def default_tool_registry(
    documents: Sequence[dict[str, str]] = (),
    *,
    enabled_tools: dict[str, bool] | None = None,
) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with safe built-in tools and optional toggles (T944.2.2, T1283)."""
    reg = ToolRegistry()
    reg.register(
        ToolDefinition(
            name="calculate",
            description="Safely evaluate a mathematical expression.",
            parameters={
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
            handler=safe_calculate,
        )
    )
    reg.register(
        ToolDefinition(
            name="current_datetime",
            description="Return the current ISO-8601 date and time.",
            parameters={
                "type": "object",
                "properties": {"tz": {"type": "string"}},
            },
            handler=_builtin_current_datetime,
        )
    )
    reg.register(
        ToolDefinition(
            name="search_documents",
            description="Search local OPFS documents by keywords.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
            handler=_make_search_documents(documents),
        )
    )
    if enabled_tools:
        reg.apply_toggles(enabled_tools)
    return reg


def tool_call_signature(call: ToolCall) -> str:
    """Return a canonical signature for identical-argument loop detection (T1268)."""
    try:
        canonical_args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        canonical_args = repr(call.arguments)
    return f"{call.name}:{canonical_args}"


def _is_alternating_cycle(history: Sequence[str], next_sig: str) -> bool:
    """Detect A -> B -> A -> B -> A alternating 2-step tool-call cycles."""
    if len(history) < 4:
        return False
    a, b, c, d = history[-4], history[-3], history[-2], history[-1]
    return a != b and a == c and b == d and next_sig == a


def _validate_tool_loop_params(
    generate_fn: Any,
    *,
    max_iterations: int,
    max_schema_retries: int,
    max_total_calls: int,
    max_identical_calls: int,
    max_consecutive_errors: int,
) -> None:
    if not callable(generate_fn):
        raise TypeError("generate_fn must be callable.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1.")
    if max_schema_retries < 0:
        raise ValueError("max_schema_retries must be >= 0.")
    if max_total_calls < 0:
        raise ValueError("max_total_calls must be >= 0.")
    if max_identical_calls < 0:
        raise ValueError("max_identical_calls must be >= 0.")
    if max_consecutive_errors < 0:
        raise ValueError("max_consecutive_errors must be >= 0.")


def _prepare_tool_loop_conversation(
    messages: Sequence[dict[str, str]],
    registry: ToolRegistry,
    fam: str,
    tool_choice: str | dict[str, Any],
) -> tuple[list[dict[str, str]], str | None]:
    convo = [dict(m) for m in messages]
    active_tools = registry.list_tools()

    required_name: str | None = None
    if isinstance(tool_choice, dict):
        fn_obj = tool_choice.get("function", {})
        if isinstance(fn_obj, dict):
            fn_name = cast(dict[str, Any], fn_obj).get("name")
            if isinstance(fn_name, str):
                required_name = fn_name

    if tool_choice != "none" and active_tools:
        tools_prompt = format_tools_prompt(active_tools, family=fam)
        if convo and convo[0].get("role") == "system":
            convo[0]["content"] = f"{convo[0]['content']}\n\n{tools_prompt}"
        else:
            convo.insert(0, {"role": "system", "content": tools_prompt})
    return convo, required_name


def _check_tool_call_guards(
    call: ToolCall,
    *,
    total_calls: int,
    max_total_calls: int,
    sig: str,
    prev_count: int,
    max_identical_calls: int,
    signature_history: Sequence[str],
) -> tuple[str, dict[str, Any], str] | None:
    if max_total_calls > 0 and total_calls >= max_total_calls:
        return (
            "max_total_calls",
            {"kind": "max_total_calls", "name": call.name, "arguments": call.arguments, "limit": max_total_calls},
            f"Stopped tool execution: reached max_total_calls ({max_total_calls}).",
        )
    if max_identical_calls > 0 and prev_count >= max_identical_calls:
        return (
            "repeated_tool_call",
            {
                "kind": "identical_call",
                "name": call.name,
                "arguments": call.arguments,
                "count": prev_count + 1,
                "limit": max_identical_calls,
            },
            f"Stopped tool loop: '{call.name}' was already called {prev_count} times with identical arguments.",
        )
    if max_identical_calls > 0 and _is_alternating_cycle(signature_history, sig):
        return (
            "repeated_tool_call",
            {
                "kind": "alternating_cycle",
                "name": call.name,
                "arguments": call.arguments,
                "cycle": [signature_history[-2], signature_history[-1]],
            },
            f"Stopped tool loop: alternating cycle detected on '{call.name}'.",
        )
    return None


def run_tool_loop(
    generate_fn: Callable[[list[dict[str, str]]], str],
    messages: Sequence[dict[str, str]],
    registry: ToolRegistry,
    *,
    family: str = "qwen",
    tool_choice: str | dict[str, Any] = "auto",
    max_iterations: int = 5,
    max_schema_retries: int = 2,
    max_total_calls: int = 16,
    max_identical_calls: int = 3,
    max_consecutive_errors: int = 3,
) -> dict[str, Any]:
    """Execute a multi-turn tool-calling loop with safety guards (T944.1.3 / T944.2.1 / T1268).

    Guards enforced:
    - `max_iterations`: maximum assistant generation turns.
    - `max_total_calls`: maximum total tool invocations across all turns (0 disables).
    - `max_identical_calls`: maximum executions of the exact same (tool, canonical_args)
      before blocking with `stopped_reason="repeated_tool_call"` (0 disables; also guards
      against 2-step alternating A->B->A->B->A cycles).
    - `max_consecutive_errors`: maximum consecutive runtime tool failures before stopping
      with `stopped_reason="max_consecutive_errors"` (0 disables).
    """
    _validate_tool_loop_params(
        generate_fn,
        max_iterations=max_iterations,
        max_schema_retries=max_schema_retries,
        max_total_calls=max_total_calls,
        max_identical_calls=max_identical_calls,
        max_consecutive_errors=max_consecutive_errors,
    )
    fam = _normalize_family(family)
    convo, required_name = _prepare_tool_loop_conversation(messages, registry, fam, tool_choice)

    trace: list[dict[str, Any]] = []
    signature_counts: dict[str, int] = {}
    signature_history: list[str] = []
    schema_retries = iterations = total_calls = consecutive_errors = 0
    final_text = ""
    stopped_reason = "completed"
    loop_detected: dict[str, Any] | None = None

    while iterations < max_iterations:
        iterations += 1
        assistant_text = generate_fn(convo)
        final_text = assistant_text
        convo.append({"role": "assistant", "content": assistant_text})

        if tool_choice == "none":
            stopped_reason = "completed"
            break

        calls = parse_tool_calls(assistant_text, family=fam)
        if not calls:
            if (tool_choice == "required" or required_name is not None) and iterations == 1 and schema_retries < max_schema_retries:
                schema_retries += 1
                hint = f"You must call tool '{required_name}'." if required_name else "You must call at least one tool."
                convo.append({"role": "user", "content": f"Error: {hint} Please emit a valid tool call."})
                continue
            stopped_reason = "completed"
            break

        retry_needed = halted = False
        for call in calls:
            sig = tool_call_signature(call)
            prev_count = signature_counts.get(sig, 0)
            guard_hit = _check_tool_call_guards(
                call,
                total_calls=total_calls,
                max_total_calls=max_total_calls,
                sig=sig,
                prev_count=prev_count,
                max_identical_calls=max_identical_calls,
                signature_history=signature_history,
            )
            if guard_hit is not None:
                stopped_reason, loop_detected, guard_msg = guard_hit
                convo.append({"role": "user", "content": guard_msg})
                halted = True
                break

            signature_counts[sig] = prev_count + 1
            signature_history.append(sig)
            total_calls += 1

            if required_name is not None and call.name != required_name:
                res = ToolExecutionResult(
                    call.id, call.name, call.arguments, ok=False, error=f"Expected tool {required_name!r}, got {call.name!r}."
                )
            else:
                res = registry.execute(call)
            trace.append({
                "iteration": iterations, "call_id": res.call_id, "name": res.name,
                "arguments": res.arguments, "ok": res.ok, "output": res.output, "error": res.error,
            })
            convo.append({"role": "tool", "content": format_tool_result(res, family=fam)})
            if res.ok:
                consecutive_errors = 0
            elif res.error and res.error.startswith("Schema validation failed"):
                retry_needed = True
                consecutive_errors = 0
            else:
                consecutive_errors += 1
                if max_consecutive_errors > 0 and consecutive_errors >= max_consecutive_errors:
                    stopped_reason = "max_consecutive_errors"
                    loop_detected = {
                        "kind": "consecutive_errors", "name": call.name,
                        "count": consecutive_errors, "limit": max_consecutive_errors,
                    }
                    halted = True
                    break

        if halted:
            break
        if retry_needed:
            schema_retries += 1
            if schema_retries > max_schema_retries:
                stopped_reason = "max_schema_retries"
                break
            convo.append({
                "role": "user",
                "content": "The previous tool call had invalid arguments. Fix the JSON arguments to match the tool schema and retry.",
            })
    else:
        stopped_reason = "max_iterations"

    return {
        "final_text": final_text,
        "messages": convo,
        "trace": trace,
        "iterations": iterations,
        "total_calls": total_calls,
        "schema_retries": schema_retries,
        "stopped_reason": stopped_reason,
        "loop_detected": loop_detected,
    }
