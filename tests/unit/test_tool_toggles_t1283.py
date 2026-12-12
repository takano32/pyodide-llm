"""T1283: Unit tests for per-tool enable/disable toggles and automatic system prompt reflection."""

import pytest
from engine.tool_calling import ToolCall, default_tool_registry
from engine.tools import register_code_interpreter


def test_builtin_tool_toggles_and_system_prompt_reflection() -> None:
    reg = default_tool_registry(documents=[{"title": "guide.md", "text": "WebGPU local inference"}])
    register_code_interpreter(reg)

    states = reg.list_tool_states()
    names = [s["name"] for s in states]
    assert names == ["calculate", "current_datetime", "search_documents", "execute_python"]
    assert all(s["enabled"] is True for s in states)

    # Disable current_datetime and execute_python
    reg.apply_toggles({"current_datetime": False, "execute_python": False})
    assert [t.name for t in reg.list_tools()] == ["calculate", "search_documents"]
    assert len(reg.list_tools(include_disabled=True)) == 4

    prompt = reg.build_system_prompt("You are a helpful assistant.", family="qwen")
    assert "You are a helpful assistant." in prompt
    assert '"name": "calculate"' in prompt
    assert '"name": "search_documents"' in prompt
    assert '"name": "current_datetime"' not in prompt
    assert '"name": "execute_python"' not in prompt


def test_all_tools_disabled_strips_tools_section_from_system_prompt() -> None:
    reg = default_tool_registry(
        enabled_tools={"calculate": False, "current_datetime": False, "search_documents": False}
    )
    assert reg.list_tools() == []
    assert reg.to_openai_tools() == []
    assert reg.build_system_prompt("Base instructions only.", family="llama3") == "Base instructions only."
    assert reg.build_system_prompt("", family="gemma") == ""


def test_disabled_tool_execution_is_blocked_and_re_enabling_restores_it() -> None:
    reg = default_tool_registry()
    reg.set_enabled("calculate", False)

    blocked = reg.execute(ToolCall(id="c1", name="calculate", arguments={"expression": "2 + 2"}))
    assert blocked.ok is False
    assert blocked.error is not None and "disabled" in blocked.error

    reg.set_enabled("calculate", True)
    allowed = reg.execute(ToolCall(id="c2", name="calculate", arguments={"expression": "2 + 2"}))
    assert allowed.ok is True
    assert allowed.output == 4


def test_unknown_tool_toggle_raises_key_error() -> None:
    reg = default_tool_registry()
    with pytest.raises(KeyError, match="Unknown tool"):
        reg.set_enabled("nonexistent_tool", False)
    with pytest.raises(KeyError, match="Unknown tool"):
        reg.apply_toggles({"nonexistent_tool": True})
