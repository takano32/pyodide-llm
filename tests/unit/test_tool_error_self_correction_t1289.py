"""Tests for T1289: 2-turn tool error feedback & model self-correction integration tests."""

from __future__ import annotations

from typing import Any

from engine.tool_calling import ToolDefinition, default_tool_registry, run_tool_loop


def test_runtime_tool_error_feedback_triggers_second_turn_self_correction() -> None:
    registry = default_tool_registry()
    seen_tool_feedback: list[str] = []

    def fake_model(messages: list[dict[str, str]]) -> str:
        tool_msgs = [m["content"] for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            # Turn 1: intentionally trigger division by zero
            return '<tool_call>{"name": "calculate", "arguments": {"expression": "10 / 0"}}</tool_call>'
        last_feedback = tool_msgs[-1]
        seen_tool_feedback.append(last_feedback)
        if '"ok": false' in last_feedback.lower() or "error" in last_feedback.lower():
            # Turn 2: self-correct after observing the error feedback
            return '<tool_call>{"name": "calculate", "arguments": {"expression": "10 / 2"}}</tool_call>'
        # Turn 3: synthesize final answer from corrected tool output
        return "Corrected result is 5."

    result = run_tool_loop(
        fake_model,
        [{"role": "user", "content": "Divide 10 safely"}],
        registry,
        family="qwen",
        max_iterations=5,
    )

    assert result["stopped_reason"] == "completed"
    assert result["final_text"] == "Corrected result is 5."
    assert len(result["trace"]) == 2
    assert result["trace"][0]["ok"] is False
    assert result["trace"][0]["error"]
    assert result["trace"][1]["ok"] is True
    assert result["trace"][1]["output"] == {"result": 5.0} or result["trace"][1]["output"] == 5.0 or result["trace"][1]["output"] == 5
    assert any("division" in fb.lower() or "error" in fb.lower() for fb in seen_tool_feedback)


def test_schema_validation_error_feedback_self_corrects_on_turn_two() -> None:
    registry = default_tool_registry()
    registry.register(
        ToolDefinition(
            name="lookup_price",
            description="Look up item price by SKU.",
            parameters={
                "type": "object",
                "properties": {"sku": {"type": "string"}},
                "required": ["sku"],
            },
            handler=lambda sku: {"sku": sku, "price_jpy": 1200},
        )
    )

    turn = {"n": 0}

    def fake_model(messages: list[dict[str, str]]) -> str:
        turn["n"] += 1
        if turn["n"] == 1:
            # Turn 1: wrong argument type / missing required sku
            return '<tool_call>{"name": "lookup_price", "arguments": {"item": 42}}</tool_call>'
        if turn["n"] == 2:
            # Verify retry guidance was injected into conversation
            assert any("invalid arguments" in str(m.get("content", "")).lower() for m in messages)
            return '<tool_call>{"name": "lookup_price", "arguments": {"sku": "GPU-001"}}</tool_call>'
        return "SKU GPU-001 costs 1200 JPY."

    result = run_tool_loop(
        fake_model,
        [{"role": "user", "content": "What is the price of GPU-001?"}],
        registry,
        family="qwen",
        max_iterations=5,
    )

    assert result["stopped_reason"] == "completed"
    assert result["schema_retries"] == 1
    assert result["trace"][0]["ok"] is False
    assert "Schema validation failed" in str(result["trace"][0]["error"])
    assert result["trace"][1]["ok"] is True
    assert result["trace"][1]["output"] == {"sku": "GPU-001", "price_jpy": 1200}
    assert "1200 JPY" in result["final_text"]


def test_disabled_tool_error_allows_model_to_recover_with_enabled_tool() -> None:
    registry = default_tool_registry(enabled_tools={"calculate": True, "current_datetime": False})
    step = {"n": 0}

    def fake_model(messages: list[dict[str, str]]) -> str:
        step["n"] += 1
        if step["n"] == 1:
            return '<tool_call>{"name": "current_datetime", "arguments": {}}</tool_call>'
        if step["n"] == 2:
            tool_errors = [m["content"] for m in messages if m.get("role") == "tool"]
            assert any("disabled" in e.lower() for e in tool_errors)
            return '<tool_call>{"name": "calculate", "arguments": {"expression": "6 * 7"}}</tool_call>'
        return "Time tool is disabled, but 6 * 7 = 42."

    result = run_tool_loop(
        fake_model,
        [{"role": "user", "content": "Check time or compute 6 * 7"}],
        registry,
        family="qwen",
        max_iterations=5,
    )

    assert result["stopped_reason"] == "completed"
    assert result["trace"][0]["ok"] is False
    assert result["trace"][1]["ok"] is True
    assert result["trace"][1]["output"] in (42, 42.0, {"result": 42}, {"result": 42.0})


def test_unrecoverable_consecutive_errors_halt_cleanly() -> None:
    registry = default_tool_registry()
    idx = {"n": 0}

    def failing_model(_messages: list[dict[str, str]]) -> str:
        idx["n"] += 1
        # Distinct expressions so identical-call guard doesn't trip first
        return f'<tool_call>{{"name": "calculate", "arguments": {{"expression": "{idx["n"]} / 0"}}}}</tool_call>'

    result: dict[str, Any] = run_tool_loop(
        failing_model,
        [{"role": "user", "content": "Keep failing"}],
        registry,
        family="qwen",
        max_iterations=6,
        max_consecutive_errors=2,
    )

    assert result["stopped_reason"] == "max_consecutive_errors"
    assert result["loop_detected"] is not None
    assert result["loop_detected"]["kind"] == "consecutive_errors"
    assert len(result["trace"]) == 2
