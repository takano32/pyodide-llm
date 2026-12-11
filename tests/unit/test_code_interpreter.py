"""Unit tests for engine/tools.py (T929.3): Code Interpreter sandbox & round-trip."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.tool_calling import ToolCall, ToolRegistry
from engine.tools import (
    execute_python_sandbox,
    extract_python_requests,
    register_code_interpreter,
    run_code_interpreter_loop,
    validate_python_ast,
)

# ---------------------------------------------------------------------------
# T929.3.1: Extraction, arithmetic & NumPy aggregation round-trip
# ---------------------------------------------------------------------------


def test_extract_python_requests_all_formats():
    tc = '<tool_call>{"name": "execute_python", "arguments": {"code": "print(2 + 2)"}}</tool_call>'
    reqs = extract_python_requests(tc, family="qwen")
    assert len(reqs) == 1
    assert reqs[0].source == "tool_call"
    assert reqs[0].code == "print(2 + 2)"

    tagged = "Let me compute:\n<python>\nimport math\nprint(math.factorial(6))\n</python>"
    reqs_tag = extract_python_requests(tagged)
    assert len(reqs_tag) == 1
    assert reqs_tag[0].source == "tag"
    assert "math.factorial(6)" in reqs_tag[0].code

    fenced = "Sure:\n```python\nx = [1, 2, 3]\nprint(sum(x))\n```\n"
    reqs_fence = extract_python_requests(fenced)
    assert len(reqs_fence) == 1
    assert reqs_fence[0].source == "fence"
    assert "sum(x)" in reqs_fence[0].code


def test_sandbox_arithmetic_and_numpy_aggregation():
    res = execute_python_sandbox(
        "import numpy as np\n"
        "arr = np.array([10.0, 20.0, 30.0, 40.0])\n"
        "print('mean=', float(np.mean(arr)))\n"
        "float(np.std(arr))"
    )
    assert res.ok is True
    assert res.timed_out is False
    assert res.truncated is False
    assert "mean= 25.0" in res.stdout
    assert float(res.result_repr) > 11.18


def test_roundtrip_code_interpreter_loop_with_numpy_and_json():
    turns: list[int] = []

    def fake_generate(messages: list[dict[str, str]]) -> str:
        turns.append(len(messages))
        if len(turns) == 1:
            return (
                '<tool_call>{"name": "execute_python", "arguments": {"code": '
                '"import json, numpy as np\\nvals = np.array([2, 4, 6, 8])\\n'
                'print(json.dumps({\\"sum\\": int(vals.sum()), \\"mean\\": float(vals.mean())}))"'
                "}}</tool_call>"
            )
        tool_msg = messages[-1]["content"]
        assert '"sum": 20' in tool_msg or '\\"sum\\": 20' in tool_msg
        return "The sum is 20 and the mean is 5.0."

    out = run_code_interpreter_loop(
        fake_generate,
        [{"role": "user", "content": "Compute sum and mean of [2, 4, 6, 8]"}],
    )
    assert out["iterations"] == 2
    assert len(out["executions"]) == 1
    assert out["executions"][0].ok is True
    parsed = json.loads(out["executions"][0].stdout.strip())
    assert parsed == {"sum": 20, "mean": 5.0}
    assert "20" in out["final_text"]


def test_register_code_interpreter_into_tool_registry():
    reg = register_code_interpreter(ToolRegistry())
    assert reg.get("execute_python") is not None
    result = reg.execute(
        ToolCall(id="c1", name="execute_python", arguments={"code": "6 * 7"})
    )
    assert result.ok is True
    assert result.output["result"] == "42"


# ---------------------------------------------------------------------------
# T929.3.2: AST security guard, timeout, stdout byte cap, exception formatting
# ---------------------------------------------------------------------------


def test_ast_blocks_dangerous_imports_builtins_and_dunder_traversal():
    dangerous_snippets = [
        "import os\nos.listdir('.')",
        "from subprocess import Popen",
        "__import__('os').system('echo hi')",
        "open('/etc/passwd').read()",
        "eval('1 + 1')",
        "exec('x = 1')",
        "().__class__.__bases__[0].__subclasses__()",
        "getattr(object, '__subclasses__')",
        "type('Evil', (object,), {})",
    ]
    for snippet in dangerous_snippets:
        violations = validate_python_ast(snippet)
        assert violations, f"Expected AST rejection for: {snippet}"
        res = execute_python_sandbox(snippet)
        assert res.ok is False
        assert "SandboxSecurityError" in res.error


def test_infinite_loop_timeout():
    res = execute_python_sandbox("while True:\n    pass\n", timeout_sec=0.15)
    assert res.ok is False
    assert res.timed_out is True
    assert "SandboxTimeoutError" in res.error


def test_stdout_byte_limit_truncation():
    res = execute_python_sandbox(
        "for i in range(500):\n    print('A' * 40)\n",
        max_output_bytes=256,
    )
    assert res.ok is True
    assert res.truncated is True
    assert len(res.stdout.encode("utf-8")) <= 256


def test_runtime_exception_formatted_cleanly():
    res = execute_python_sandbox("1 / 0")
    assert res.ok is False
    assert res.timed_out is False
    assert res.error.startswith("ZeroDivisionError:")


def test_manual_approval_rejection_stops_safely():
    executed_flag = {"called": False}

    def fake_generate(_messages: list[dict[str, str]]) -> str:
        return "```python\nprint(1 + 1)\n```"

    def deny(_code: str) -> bool:
        executed_flag["called"] = True
        return False

    out = run_code_interpreter_loop(
        fake_generate,
        [{"role": "user", "content": "Run python"}],
        approval_fn=deny,
    )
    assert executed_flag["called"] is True
    assert out["iterations"] == 1
    assert len(out["executions"]) == 1
    assert out["executions"][0].rejected is True
    assert out["executions"][0].ok is False
    assert out["executions"][0].stdout == ""


# ---------------------------------------------------------------------------
# T1261: SIGALRM race regression, recursion cap, DoS guards, file/OS isolation
# ---------------------------------------------------------------------------


def test_sigalrm_post_timeout_no_race_t1261():
    """Repeated timeouts must never leak SIGALRM into subsequent healthy executions."""
    for _ in range(3):
        timed = execute_python_sandbox("while True:\n    pass\n", timeout_sec=0.06)
        assert timed.ok is False
        assert timed.timed_out is True
        assert "SandboxTimeoutError" in timed.error

        healthy = execute_python_sandbox("sum(range(100))", timeout_sec=1.0)
        assert healthy.ok is True
        assert healthy.timed_out is False
        assert healthy.result_repr == "4950"


def test_infinite_recursion_capped_and_limit_restored_t1261():
    prev = sys.getrecursionlimit()
    res = execute_python_sandbox(
        "def f(n):\n    return f(n + 1)\nf(0)\n",
        max_recursion_depth=120,
    )
    assert res.ok is False
    assert res.timed_out is False
    assert res.error.startswith("RecursionError:")
    assert sys.getrecursionlimit() == prev


def test_worker_thread_timeout_without_sigalrm_t1261():
    """Timeout trace guard must still enforce limits off the main thread (no SIGALRM)."""
    import threading

    out: list[object] = []

    def runner() -> None:
        out.append(execute_python_sandbox("while True:\n    x = 1\n", timeout_sec=0.08))

    t = threading.Thread(target=runner)
    t.start()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert len(out) == 1
    res = out[0]
    assert getattr(res, "ok") is False
    assert getattr(res, "timed_out") is True


def test_format_dunder_and_dos_and_file_access_blocked_t1261():
    blocked = [
        '"{0.__class__.__mro__}".format(1)',
        '"{x}".format_map({"x": 1})',
        "10 ** 100000",
        "1 << 100000",
        "import pathlib\npathlib.Path('/etc/passwd').read_text()",
        "import io\nio.open('/etc/passwd')",
        "import socket\nsocket.socket()",
        "import urllib.request",
        "import ctypes",
        "from os import environ",
        "from . import tools",
    ]
    for snippet in blocked:
        res = execute_python_sandbox(snippet)
        assert res.ok is False, f"Expected rejection for: {snippet}"
        assert "SandboxSecurityError" in res.error, f"Unexpected error for {snippet}: {res.error}"

    redir = execute_python_sandbox("print('leak', file=object())")
    assert redir.ok is False
    assert "SandboxSecurityError" in redir.error or "NameError" in redir.error


def test_large_result_repr_truncated_t1261():
    res = execute_python_sandbox("'x' * 2000", max_output_bytes=128)
    assert res.ok is True
    assert res.truncated is True
    assert res.result_repr.endswith("...(truncated)")
    assert len(res.result_repr.encode("utf-8")) <= 160
