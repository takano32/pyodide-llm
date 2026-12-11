"""T944.3: Unit tests for universal Tool Calling protocol, built-in safe tools, and multi-turn execution loop.

Covers:
- T944.3.1: Format & parse round-trip across Qwen, Llama 3, Gemma, and Phi tool protocols + streaming parser
- T944.3.2: Schema violation auto-retry, max_iterations safety cap, tool_choice modes, error recovery
- T944.2.2: Built-in safe tools (calculate with injection/DoS guards, current_datetime, search_documents)
"""
from __future__ import annotations

import pytest
from engine.tool_calling import (
    SUPPORTED_FAMILIES,
    StreamingToolCallParser,
    ToolCall,
    ToolDefinition,
    ToolRegistry,
    default_tool_registry,
    format_tool_call,
    format_tools_prompt,
    parse_tool_calls,
    run_tool_loop,
    safe_calculate,
    tool_call_signature,
)


# ------------------------------------------------------------------ T944.3.1: Multi-family round-trip & streaming
@pytest.mark.parametrize("family", SUPPORTED_FAMILIES)
def test_format_and_parse_round_trip_for_all_families(family: str):
    reg = default_tool_registry()
    prompt = format_tools_prompt(reg.list_tools(), family=family)
    assert "calculate" in prompt and "current_datetime" in prompt and "search_documents" in prompt

    call = ToolCall(id="call_1", name="calculate", arguments={"expression": "2 + 3 * 4"})
    wire = format_tool_call(call, family=family)
    parsed = parse_tool_calls(f"Let me compute that.\n{wire}", family=family)
    assert len(parsed) == 1
    assert parsed[0].name == "calculate"
    assert parsed[0].arguments == {"expression": "2 + 3 * 4"}

    # Auto-detect family (family=None) also parses cleanly
    auto_parsed = parse_tool_calls(wire)
    assert len(auto_parsed) == 1 and auto_parsed[0].name == "calculate"


def test_streaming_tool_call_parser_emits_incrementally():
    parser = StreamingToolCallParser(family="qwen")
    chunks = [
        "Thinking... <tool_ca",
        'll>\n{"name": "calculate", "argu',
        'ments": {"expression": "6 * 7"}}\n</tool_call>',
        ' next <tool_call>{"name": "current_datetime", "arguments": {"tz": "UTC"}}</tool_call>',
    ]
    emitted: list[ToolCall] = []
    assert parser.feed(chunks[0]) == []
    assert parser.feed(chunks[1]) == []
    first = parser.feed(chunks[2])
    assert len(first) == 1 and first[0].name == "calculate"
    emitted.extend(first)
    second = parser.feed(chunks[3])
    assert len(second) == 1 and second[0].name == "current_datetime"
    emitted.extend(second)
    assert [c.name for c in emitted] == ["calculate", "current_datetime"]


# ------------------------------------------------------------------ T944.2.2: Built-in safe tools
def test_builtin_safe_tools_and_calculate_security_guards():
    docs = [
        {"title": "WebGPU Guide", "content": "WebGPU executes WGSL compute shaders in the browser."},
        {"title": "Pyodide Notes", "content": "Pyodide runs CPython and NumPy inside WebAssembly."},
    ]
    reg = default_tool_registry(documents=docs)

    assert safe_calculate("sqrt(16) + 2 ** 3") == pytest.approx(12.0)
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('id')")
    with pytest.raises(ValueError):
        safe_calculate("10 ** 10000")

    res_dt = reg.execute(ToolCall(id="c1", name="current_datetime", arguments={"tz": "JST"}))
    assert res_dt.ok and "+09:00" in str(res_dt.output)

    res_doc = reg.execute(ToolCall(id="c2", name="search_documents", arguments={"query": "WebGPU WGSL", "top_k": 2}))
    assert res_doc.ok and res_doc.output[0]["title"] == "WebGPU Guide"


# ------------------------------------------------------------------ T944.3.2: Schema retry, max_iterations, recovery
def test_tool_loop_multi_turn_and_schema_violation_auto_retry():
    reg = default_tool_registry()
    # Turn 1: invalid argument type (expression is int instead of string) -> triggers schema validation retry
    # Turn 2: valid tool call -> executes safe_calculate("21 * 2") -> 42.0
    # Turn 3: final assistant answer
    scripted = [
        '<tool_call>\n{"name": "calculate", "arguments": {"expression": 123}}\n</tool_call>',
        '<tool_call>\n{"name": "calculate", "arguments": {"expression": "21 * 2"}}\n</tool_call>',
        "The answer is 42.",
    ]
    idx = {"n": 0}

    def gen(convo):
        out = scripted[idx["n"]]
        idx["n"] += 1
        return out

    result = run_tool_loop(gen, [{"role": "user", "content": "What is 21 * 2?"}], reg, family="qwen")
    assert result["stopped_reason"] == "completed"
    assert result["final_text"] == "The answer is 42."
    assert result["schema_retries"] == 1
    assert len(result["trace"]) == 2
    assert result["trace"][0]["ok"] is False
    assert "Schema validation failed" in result["trace"][0]["error"]
    assert result["trace"][1]["ok"] is True
    assert result["trace"][1]["output"] == pytest.approx(42.0)


def test_tool_loop_stops_safely_at_max_iterations():
    reg = default_tool_registry()

    def infinite_caller(_convo):
        return '<tool_call>{"name": "calculate", "arguments": {"expression": "1 + 1"}}</tool_call>'

    result = run_tool_loop(infinite_caller, [{"role": "user", "content": "loop"}], reg, max_iterations=3)
    assert result["stopped_reason"] == "max_iterations"
    assert result["iterations"] == 3
    assert len(result["trace"]) == 3


def test_tool_loop_recovers_from_tool_exception_and_respects_tool_choice_none():
    reg = ToolRegistry()

    def failing_tool(x: str) -> str:
        raise RuntimeError(f"boom:{x}")

    reg.register(
        ToolDefinition(
            name="explode",
            description="Always fails",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            handler=failing_tool,
        )
    )

    turns = [
        '<tool_call>{"name": "explode", "arguments": {"x": "test"}}</tool_call>',
        "Sorry, the tool failed with boom:test.",
    ]
    it = iter(turns)
    res = run_tool_loop(lambda _c: next(it), [{"role": "user", "content": "run"}], reg)
    assert res["stopped_reason"] == "completed"
    assert res["trace"][0]["ok"] is False
    assert res["trace"][0]["error"] == "boom:test"
    assert "boom:test" in res["final_text"]

    # tool_choice="none" must not execute tool calls even if emitted
    res_none = run_tool_loop(lambda _c: turns[0], [{"role": "user", "content": "run"}], reg, tool_choice="none")
    assert res_none["stopped_reason"] == "completed"
    assert res_none["trace"] == []


# ------------------------------------------------------------------ T1268: Infinite-loop & identical-argument guards
def test_tool_call_signature_canonicalizes_key_order():
    c1 = ToolCall(id="a", name="search", arguments={"query": "webgpu", "top_k": 3})
    c2 = ToolCall(id="b", name="search", arguments={"top_k": 3, "query": "webgpu"})
    c3 = ToolCall(id="c", name="search", arguments={"query": "webgpu", "top_k": 5})
    assert tool_call_signature(c1) == tool_call_signature(c2)
    assert tool_call_signature(c1) != tool_call_signature(c3)


def test_tool_loop_blocks_identical_repeated_calls_without_reexecuting():
    reg = ToolRegistry()
    invocations = {"count": 0}

    def echo(a: str, b: int) -> str:
        invocations["count"] += 1
        return f"{a}:{b}"

    reg.register(
        ToolDefinition(
            name="echo",
            description="Echo args",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            handler=echo,
        )
    )

    # Alternate JSON key order to ensure canonicalization catches semantic duplicates
    turns = [
        '<tool_call>{"name": "echo", "arguments": {"a": "hi", "b": 1}}</tool_call>',
        '<tool_call>{"name": "echo", "arguments": {"b": 1, "a": "hi"}}</tool_call>',
        '<tool_call>{"name": "echo", "arguments": {"a": "hi", "b": 1}}</tool_call>',
    ]
    idx = {"n": 0}

    def gen(_c):
        out = turns[idx["n"] % len(turns)]
        idx["n"] += 1
        return out

    res = run_tool_loop(gen, [{"role": "user", "content": "repeat"}], reg, max_iterations=10, max_identical_calls=2)
    assert res["stopped_reason"] == "repeated_tool_call"
    assert res["total_calls"] == 2
    assert invocations["count"] == 2
    assert res["loop_detected"] is not None
    assert res["loop_detected"]["kind"] == "identical_call"
    assert res["loop_detected"]["name"] == "echo"


def test_tool_loop_detects_alternating_ab_cycle():
    reg = default_tool_registry()
    turns = [
        '<tool_call>{"name": "calculate", "arguments": {"expression": "1 + 1"}}</tool_call>',
        '<tool_call>{"name": "calculate", "arguments": {"expression": "2 + 2"}}</tool_call>',
    ]
    idx = {"n": 0}

    def gen(_c):
        out = turns[idx["n"] % 2]
        idx["n"] += 1
        return out

    res = run_tool_loop(gen, [{"role": "user", "content": "pingpong"}], reg, max_iterations=10, max_identical_calls=5)
    assert res["stopped_reason"] == "repeated_tool_call"
    assert res["total_calls"] == 4
    assert res["loop_detected"] is not None
    assert res["loop_detected"]["kind"] == "alternating_cycle"


def test_tool_loop_enforces_max_total_calls_cap():
    reg = default_tool_registry()
    burst = "\n".join(
        f'<tool_call>{{"name": "calculate", "arguments": {{"expression": "{i} + 1"}}}}</tool_call>'
        for i in range(6)
    )
    res = run_tool_loop(lambda _c: burst, [{"role": "user", "content": "burst"}], reg, max_iterations=5, max_total_calls=3)
    assert res["stopped_reason"] == "max_total_calls"
    assert res["total_calls"] == 3
    assert len(res["trace"]) == 3
    assert res["loop_detected"] is not None
    assert res["loop_detected"]["kind"] == "max_total_calls"


def test_tool_loop_enforces_max_consecutive_errors_and_validates_bounds():
    reg = ToolRegistry()

    def boom(x: str) -> str:
        raise RuntimeError(f"fail:{x}")

    reg.register(
        ToolDefinition(
            name="boom",
            description="Always fails",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            handler=boom,
        )
    )
    n = {"i": 0}

    def gen(_c):
        n["i"] += 1
        return f'<tool_call>{{"name": "boom", "arguments": {{"x": "step{n["i"]}"}}}}</tool_call>'

    res = run_tool_loop(gen, [{"role": "user", "content": "err"}], reg, max_iterations=10, max_consecutive_errors=2)
    assert res["stopped_reason"] == "max_consecutive_errors"
    assert res["total_calls"] == 2
    assert res["loop_detected"]["kind"] == "consecutive_errors"

    with pytest.raises(ValueError):
        run_tool_loop(gen, [], reg, max_total_calls=-1)
    with pytest.raises(ValueError):
        run_tool_loop(gen, [], reg, max_identical_calls=-1)
    with pytest.raises(ValueError):
        run_tool_loop(gen, [], reg, max_consecutive_errors=-1)
