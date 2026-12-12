"""Resilience, boundary, and abnormal-input unit tests for src/python/engine/proxy.py (T1662)."""

from __future__ import annotations

import json
import math
import types
from typing import Any

import pytest
from engine import proxy as mod
from engine.proxy import (
    DEFAULT_MAX_FRAMES,
    MAX_MESSAGE_CHARS,
    MAX_TRACEBACK_FRAMES,
    BridgeError,
    classify_error_code,
    format_exception_payload,
    format_traceback_frames,
    plain,
    wrap_bridge_error,
)


class _JsProxyLike:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def to_py(self) -> Any:
        return self._payload


class _BrokenStrError(RuntimeError):
    def __str__(self) -> str:
        raise RuntimeError("str failed")


def _raise_nested(depth: int) -> BaseException:
    def _recurse(remaining: int) -> None:
        if remaining <= 0:
            raise ValueError("deep failure")
        _recurse(remaining - 1)

    try:
        _recurse(depth)
    except ValueError as exc:
        return exc
    raise AssertionError("unreachable")


class TestPublicAPIContract:
    def test_dunder_all_exports_resolve_without_private_leaks(self) -> None:
        assert isinstance(mod.__all__, list)
        assert len(mod.__all__) == len(set(mod.__all__))
        for name in mod.__all__:
            assert not name.startswith("_")
            assert hasattr(mod, name)
        assert DEFAULT_MAX_FRAMES == 8
        assert MAX_TRACEBACK_FRAMES >= DEFAULT_MAX_FRAMES
        assert MAX_MESSAGE_CHARS >= 256


class TestPlainUnwrapping:
    def test_unwraps_callable_proxy_and_preserves_python_objects(self) -> None:
        assert plain(_JsProxyLike({"k": [1, 2]})) == {"k": [1, 2]}
        assert plain(_JsProxyLike(None)) is None
        assert plain(None) is None
        assert plain(42) == 42
        assert math.isnan(plain(float("nan")))
        assert math.isinf(plain(float("inf")))

    def test_ignores_non_callable_to_py_and_class_objects(self) -> None:
        obj = types.SimpleNamespace(to_py="not_a_callable")
        assert plain(obj) is obj
        # Passing a class that defines an instance method `to_py` must not invoke it unbound
        assert plain(_JsProxyLike) is _JsProxyLike


class TestClassifyErrorCode:
    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            (BridgeError("x", code="CUSTOM_CODE"), "CUSTOM_CODE"),
            (MemoryError("oom"), "OUT_OF_MEMORY"),
            (TimeoutError("timeout"), "TIMEOUT"),
            (FileNotFoundError("missing"), "NOT_FOUND"),
            (KeyError("k"), "MISSING_KEY"),
            (ValueError("bad"), "INVALID_ARGUMENT"),
            (TypeError("bad type"), "INVALID_ARGUMENT"),
            (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"), "INVALID_ARGUMENT"),
            (RuntimeError("boom"), "PYTHON_ERROR"),
            (ZeroDivisionError("div0"), "PYTHON_ERROR"),
            (KeyboardInterrupt(), "PYTHON_ERROR"),
        ],
    )
    def test_classifies_all_known_exception_types(self, exc: BaseException, expected: str) -> None:
        assert classify_error_code(exc) == expected

    @pytest.mark.parametrize("bad_exc", [None, "error", 123, ValueError, object()])
    def test_rejects_non_exception_inputs(self, bad_exc: Any) -> None:
        with pytest.raises(TypeError, match="BaseException"):
            classify_error_code(bad_exc)


class TestFormatTracebackFrames:
    def test_zero_negative_and_missing_traceback_boundaries(self) -> None:
        exc = _raise_nested(3)
        assert format_traceback_frames(exc, max_frames=0) == ()
        assert format_traceback_frames(exc, max_frames=-5) == ()
        assert format_traceback_frames(ValueError("never raised")) == ()

    def test_caps_at_max_frames_and_hard_ceiling(self) -> None:
        deep_exc = _raise_nested(MAX_TRACEBACK_FRAMES + 15)
        assert len(format_traceback_frames(deep_exc, max_frames=3)) == 3
        capped = format_traceback_frames(deep_exc, max_frames=10_000)
        assert len(capped) == MAX_TRACEBACK_FRAMES

    def test_filters_noisy_pyodide_frames_with_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        exc = _raise_nested(1)
        fake_frames = [
            types.SimpleNamespace(filename="/lib/pyodide/_base.py", lineno=10, name="internal"),
            types.SimpleNamespace(filename="<frozen importlib._bootstrap>", lineno=20, name="load"),
            types.SimpleNamespace(filename=r"C:\repo\src\engine\model.py", lineno=42, name="forward"),
        ]
        monkeypatch.setattr(mod.traceback, "extract_tb", lambda _tb: fake_frames)
        assert format_traceback_frames(exc) == ("model.py:42 in forward",)

        only_noisy = [
            types.SimpleNamespace(filename="/pyodide/webloop.py", lineno=None, name="run"),
        ]
        monkeypatch.setattr(mod.traceback, "extract_tb", lambda _tb: only_noisy)
        assert format_traceback_frames(exc) == ("webloop.py:0 in run",)

    def test_rejects_invalid_arguments(self) -> None:
        exc = ValueError("x")
        with pytest.raises(TypeError, match="BaseException"):
            format_traceback_frames("not exc")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="max_frames"):
            format_traceback_frames(exc, max_frames=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="max_frames"):
            format_traceback_frames(exc, max_frames=2.5)  # type: ignore[arg-type]


class TestBridgeErrorGuards:
    def test_message_and_frames_truncation_boundaries(self) -> None:
        exact_msg = "a" * MAX_MESSAGE_CHARS
        err_exact = BridgeError(exact_msg, code="TEST")
        assert err_exact.raw_message == exact_msg

        long_msg = "b" * (MAX_MESSAGE_CHARS + 500)
        err_long = BridgeError(long_msg, code="TEST")
        assert len(err_long.raw_message) == MAX_MESSAGE_CHARS
        assert err_long.raw_message.endswith("...")

        many_frames = [f"f.py:{i} in fn" for i in range(MAX_TRACEBACK_FRAMES + 10)]
        err_frames = BridgeError("msg", frames=many_frames)
        assert len(err_frames.frames) == MAX_TRACEBACK_FRAMES
        assert err_frames.frames[-1] == many_frames[-1]

        # JSON serialization & defensive list copy
        payload = err_frames.to_dict()
        assert json.loads(json.dumps(payload))["code"] == "PYTHON_ERROR"
        assert isinstance(payload["frames"], list)
        payload["frames"].clear()
        assert len(err_frames.frames) == MAX_TRACEBACK_FRAMES

    def test_rejects_malformed_constructor_arguments(self) -> None:
        with pytest.raises(TypeError, match="message must be str"):
            BridgeError(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="code"):
            BridgeError("msg", code="   ")
        with pytest.raises(TypeError, match="code"):
            BridgeError("msg", code=None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="stage"):
            BridgeError("msg", stage=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="cause_type"):
            BridgeError("msg", cause_type=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="frames must be a sequence"):
            BridgeError("msg", frames="single_string_not_sequence")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"frames\[0\]"):
            BridgeError("msg", frames=[123])  # type: ignore[list-item]

        # Blank stage normalizes cleanly to None
        err = BridgeError("msg", stage="   ")
        assert err.stage is None
        assert err.summary == "[PYTHON_ERROR] msg"


class TestFormatPayloadAndWrapBridgeError:
    def test_format_exception_payload_handles_empty_and_broken_str(self) -> None:
        p_empty = format_exception_payload(RuntimeError())
        assert p_empty["message"] == "RuntimeError"
        assert p_empty["summary"] == "[PYTHON_ERROR] RuntimeError"

        p_broken = format_exception_payload(_BrokenStrError(), stage="decode")
        assert p_broken["message"] == "_BrokenStrError"
        assert p_broken["stage"] == "decode"
        assert p_broken["summary"] == "[PYTHON_ERROR:decode] _BrokenStrError"

    def test_format_exception_payload_bridge_error_overrides_and_max_frames(self) -> None:
        be = BridgeError("fail", code="OLD", stage=None, frames=("a.py:1 in f", "b.py:2 in g"))
        p = format_exception_payload(be, stage="new_stage", code="NEW", max_frames=1)
        assert p["code"] == "NEW"
        assert p["stage"] == "new_stage"
        assert p["frames"] == ["b.py:2 in g"]
        assert p["summary"] == "[NEW:new_stage] fail (b.py:2 in g)"

        p_zero = format_exception_payload(be, max_frames=0)
        assert p_zero["frames"] == []
        assert p_zero["summary"] == "[OLD] fail"

    def test_wrap_bridge_error_preserves_cause_and_guards_inputs(self) -> None:
        cause = _BrokenStrError()
        wrapped = wrap_bridge_error(cause, stage="worker.run", code="CUSTOM", max_frames=4)
        assert wrapped.__cause__ is cause
        assert wrapped.code == "CUSTOM"
        assert wrapped.stage == "worker.run"
        assert wrapped.raw_message == "_BrokenStrError"
        assert wrap_bridge_error(wrapped, stage="outer") is wrapped

        with pytest.raises(TypeError, match="BaseException"):
            wrap_bridge_error("bad", stage="s")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="stage"):
            wrap_bridge_error(ValueError("x"), stage="  ")
        with pytest.raises(TypeError, match="stage"):
            wrap_bridge_error(ValueError("x"), stage=None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="code"):
            wrap_bridge_error(ValueError("x"), stage="s", code="")
        with pytest.raises(TypeError, match="max_frames"):
            wrap_bridge_error(ValueError("x"), stage="s", max_frames=False)  # type: ignore[arg-type]
