# T1679: Unit regression tests for engine/tools.py guards, sandbox limits, and code-interpreter loop.
from __future__ import annotations

import pytest
from engine.tool_calling import ToolCall, ToolRegistry
from engine.tools import (
    extract_python_requests,
    register_code_interpreter,
    run_code_interpreter_loop,
)


class TestToolsGuards:
    def test_extract_python_requests_type_guard_and_sources(self):
        with pytest.raises(TypeError, match="text must be a str"):
            extract_python_requests(123)  # type: ignore[arg-type]

        reqs_tag = extract_python_requests("<python>print(1 + 2)</python>")
        assert len(reqs_tag) == 1 and reqs_tag[0].source == "tag"

        reqs_fence = extract_python_requests("```py\nx = 2 + 2\nx\n```")
        assert len(reqs_fence) == 1 and reqs_fence[0].source == "fence"

        reqs_tc = extract_python_requests(
            '<tool_call>{"name":"execute_python","arguments":{"code":"print(42)"}}</tool_call>',
            family="qwen",
        )
        assert len(reqs_tc) == 1 and reqs_tc[0].source == "tool_call"

    def test_register_code_interpreter_limit_guards_and_reusable_allowed_modules(self):
        reg = ToolRegistry()
        with pytest.raises(ValueError, match="timeout_sec"):
            register_code_interpreter(reg, timeout_sec=0)
        with pytest.raises(ValueError, match="timeout_sec"):
            register_code_interpreter(reg, timeout_sec=float("nan"))
        with pytest.raises(ValueError, match="max_output_bytes"):
            register_code_interpreter(reg, max_output_bytes=0)
        with pytest.raises(ValueError, match="max_output_bytes"):
            register_code_interpreter(reg, max_output_bytes=True)

        # Generator allowed_modules must remain usable across multiple calls
        register_code_interpreter(reg, allowed_modules=(m for m in ("math",)))
        for i in range(2):
            res = reg.execute(ToolCall(f"c{i}", "execute_python", {"code": "import math; print(math.floor(3.9))"}))
            assert res.ok and res.output["ok"] and res.output["stdout"].strip() == "3"

    def test_run_code_interpreter_loop_guards_and_rejection(self):
        with pytest.raises(TypeError, match="generate_fn"):
            run_code_interpreter_loop(None, [])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="approval_fn"):
            run_code_interpreter_loop(lambda _m: "hi", [], approval_fn="no")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_iterations"):
            run_code_interpreter_loop(lambda _m: "hi", [], max_iterations=0)
        with pytest.raises(ValueError, match="timeout_sec"):
            run_code_interpreter_loop(lambda _m: "hi", [], timeout_sec=-1)

        out = run_code_interpreter_loop(
            lambda _m: "```python\nprint(1)\n```",
            [{"role": "user", "content": "run"}],
            approval_fn=lambda _code: False,
        )
        assert len(out["executions"]) == 1
        assert out["executions"][0].rejected is True
        assert out["iterations"] == 1

    def test_run_code_interpreter_loop_multi_turn_with_generator_modules(self):
        turns = iter([
            "```python\nimport math\nprint(int(math.sqrt(81)))\n```",
            "The answer is 9.",
        ])
        out = run_code_interpreter_loop(
            lambda _m: next(turns),
            [{"role": "user", "content": "sqrt 81"}],
            allowed_modules=(m for m in ("math",)),
            max_iterations=3,
        )
        assert out["final_text"] == "The answer is 9."
        assert len(out["executions"]) == 1
        assert out["executions"][0].ok and out["executions"][0].stdout.strip() == "9"
