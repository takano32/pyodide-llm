# T1678: Unit regression tests for engine/tool_calling.py guards, edge cases, and memory bounds.
from __future__ import annotations

import pytest
from engine.tool_calling import (
    StreamingToolCallParser,
    ToolCall,
    ToolDefinition,
    ToolRegistry,
    default_tool_registry,
    parse_tool_calls,
    run_tool_loop,
    safe_calculate,
)


class TestStreamingToolCallParserGuards:
    def test_invalid_max_buffer_chars_rejected(self):
        for bad in (0, -10, True, "100"):
            with pytest.raises(ValueError, match="max_buffer_chars"):
                StreamingToolCallParser(max_buffer_chars=bad)  # type: ignore[arg-type]

    def test_non_str_chunk_and_buffer_overflow_rejected(self):
        parser = StreamingToolCallParser(family="qwen", max_buffer_chars=64)
        with pytest.raises(TypeError, match="chunk must be a str"):
            parser.feed(b"abc")  # type: ignore[arg-type]
        parser.feed("a" * 50)
        with pytest.raises(ValueError, match="max_buffer_chars"):
            parser.feed("b" * 20)
        parser.reset()
        assert parser.buffer == ""
        calls = parser.feed('<tool_call>{"name":"ping","arguments":{}}</tool_call>')
        assert len(calls) == 1 and calls[0].name == "ping"


class TestSafeCalculateGuards:
    def test_complex_power_and_nesting_and_unsafe_ast_rejected(self):
        with pytest.raises(ValueError, match="Complex"):
            safe_calculate("(-1) ** 0.5")
        with pytest.raises(ValueError, match="safe bounds"):
            safe_calculate("2 ** 101")
        with pytest.raises(ValueError, match="Disallowed"):
            safe_calculate("__import__('os').system('echo hi')")
        with pytest.raises(ValueError, match="non-empty"):
            safe_calculate("   ")
        with pytest.raises(ValueError, match="nesting depth"):
            safe_calculate("1" + "+1" * 30)

    def test_valid_expressions(self):
        assert safe_calculate("sqrt(16) + 2 * 3") == pytest.approx(10.0)
        assert safe_calculate("round(pi, 2)") == pytest.approx(3.14)


class TestToolLoopAndRegistryGuards:
    def test_parse_malformed_and_missing_name_ignored(self):
        bad = '<tool_call>{"name": "", "arguments": {}}</tool_call><tool_call>{bad json}</tool_call>'
        assert parse_tool_calls(bad, family="qwen") == []

    def test_run_tool_loop_parameter_guards(self):
        reg = default_tool_registry()
        with pytest.raises(TypeError, match="callable"):
            run_tool_loop(None, [], reg)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_iterations"):
            run_tool_loop(lambda _m: "ok", [], reg, max_iterations=0)
        with pytest.raises(ValueError, match="max_schema_retries"):
            run_tool_loop(lambda _m: "ok", [], reg, max_schema_retries=-1)
        with pytest.raises(ValueError, match="max_total_calls"):
            run_tool_loop(lambda _m: "ok", [], reg, max_total_calls=-1)

    def test_alternating_cycle_and_consecutive_errors_halted(self):
        reg = ToolRegistry()
        reg.register(ToolDefinition("a", "tool a", handler=lambda: "ok_a"))
        reg.register(ToolDefinition("b", "tool b", handler=lambda: "ok_b"))
        seq = [
            '<tool_call>{"name":"a","arguments":{}}</tool_call>',
            '<tool_call>{"name":"b","arguments":{}}</tool_call>',
            '<tool_call>{"name":"a","arguments":{}}</tool_call>',
            '<tool_call>{"name":"b","arguments":{}}</tool_call>',
            '<tool_call>{"name":"a","arguments":{}}</tool_call>',
        ]
        idx = 0

        def gen(_msgs):
            nonlocal idx
            out = seq[idx]
            idx += 1
            return out

        res = run_tool_loop(gen, [{"role": "user", "content": "go"}], reg, max_iterations=10, max_identical_calls=5)
        assert res["stopped_reason"] == "repeated_tool_call"
        assert res["loop_detected"]["kind"] == "alternating_cycle"

    def test_registry_no_handler_and_unknown_tool(self):
        reg = ToolRegistry()
        reg.register(ToolDefinition("noop", "no handler"))
        res_unknown = reg.execute(ToolCall("1", "missing", {}))
        assert not res_unknown.ok and "Unknown tool" in (res_unknown.error or "")
        res_no_handler = reg.execute(ToolCall("2", "noop", {}))
        assert not res_no_handler.ok and "no registered handler" in (res_no_handler.error or "")
