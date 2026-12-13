"""T2860: Unit tests for sandbox state reset (`reset_sandbox_state` & `SandboxSession`)
in `src/python/engine/tools_sandbox.py`."""
from __future__ import annotations

import pytest
from engine.tools_sandbox import (
    SandboxSession,
    execute_python_sandbox,
    get_default_sandbox_session,
    reset_sandbox_state,
)


def test_sandbox_session_persists_state_then_resets_cleanly() -> None:
    session = SandboxSession()

    r1 = session.execute("import math\nx = 42\ndef double(v):\n    return v * 2\n")
    assert r1.ok is True
    assert session.execution_count == 1
    assert session.list_variables() == ["double", "math", "x"]

    r2 = session.execute("double(x) + int(math.sqrt(16))")
    assert r2.ok is True
    assert r2.result_repr == "88"
    assert session.execution_count == 2

    info = reset_sandbox_state(session)
    assert info["reset"] is True
    assert info["label"] == "Python 状態を初期化"
    assert info["cleared_variables"] == ["double", "math", "x"]
    assert info["cleared_count"] == 3
    assert info["preserved_keys"] == ["__builtins__"]
    assert info["execution_count_before"] == 2
    assert session.execution_count == 0
    assert session.list_variables() == []

    # Previous user variables and imports must raise NameError after reset
    after_x = session.execute("x")
    assert after_x.ok is False
    assert "NameError" in after_x.error

    after_math = session.execute("math.pi")
    assert after_math.ok is False
    assert "NameError" in after_math.error

    # Core sandbox builtins remain intact and usable after reset
    core_check = session.execute("sum([1, 2, 3]) + len('abc')")
    assert core_check.ok is True
    assert core_check.result_repr == "9"


def test_reset_clears_transient_ro_mounts_and_is_idempotent() -> None:
    session = SandboxSession()
    r1 = session.execute(
        "with open('notes.csv', 'r') as f:\n    first_line = f.readline().strip()\nfirst_line",
        ro_mounts={"notes.csv": "col1,col2\n1,2\n"},
    )
    assert r1.ok is True
    assert r1.result_repr == "'col1,col2'"
    assert session.list_mounts() == ["notes.csv"]

    first_reset = session.reset()
    assert first_reset["cleared_mounts"] == ["notes.csv"]
    assert first_reset["cleared_variables"] == ["f", "first_line"]
    assert session.list_mounts() == []

    # Second reset on already clean session is a safe no-op
    second_reset = session.reset()
    assert second_reset["reset"] is True
    assert second_reset["cleared_count"] == 0
    assert second_reset["cleared_variables"] == []
    assert second_reset["cleared_mounts"] == []
    assert second_reset["execution_count_before"] == 0


def test_default_session_and_dict_namespace_reset() -> None:
    default_sess = get_default_sandbox_session()
    reset_sandbox_state()

    res = execute_python_sandbox("session_var = 'hello'\nsession_var", session=default_sess)
    assert res.ok is True
    assert res.result_repr == "'hello'"
    assert "session_var" in default_sess.list_variables()

    meta = reset_sandbox_state()
    assert meta["reset"] is True
    assert "session_var" in meta["cleared_variables"]
    assert default_sess.list_variables() == []

    # Arbitrary namespace dict reset preserves __builtins__
    ns: dict[str, object] = {"__builtins__": {"len": len}, "tmp": 123, "foo": "bar"}
    dict_meta = reset_sandbox_state(ns)
    assert dict_meta["cleared_variables"] == ["foo", "tmp"]
    assert dict_meta["cleared_count"] == 2
    assert list(ns.keys()) == ["__builtins__"]

    with pytest.raises(TypeError, match="Unsupported sandbox reset target"):
        reset_sandbox_state("invalid")  # type: ignore[arg-type]
