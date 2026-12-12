"""T1223: Verify unified Python -> JS structured error propagation and readable tracebacks in proxy.py & external.py."""
from __future__ import annotations

import types

import numpy as np
import pytest
from engine.external import ExternalForward
from engine.proxy import (
    BridgeError,
    classify_error_code,
    format_exception_payload,
    format_traceback_frames,
    plain,
    wrap_bridge_error,
)


class _JsProxyStub:
    def __init__(self, payload: object) -> None:
        self._payload = payload

    def to_py(self) -> object:
        return self._payload


def test_plain_unwraps_jsproxy_and_preserves_python_values() -> None:
    assert plain(_JsProxyStub({"a": 1})) == {"a": 1}
    assert plain(None) is None
    assert plain([1, 2, 3]) == [1, 2, 3]


def test_classify_error_code_and_structured_payload() -> None:
    assert classify_error_code(ValueError("bad")) == "INVALID_ARGUMENT"
    assert classify_error_code(MemoryError("oom")) == "OUT_OF_MEMORY"
    assert classify_error_code(TimeoutError("slow")) == "TIMEOUT"
    assert classify_error_code(FileNotFoundError("missing")) == "NOT_FOUND"
    assert classify_error_code(KeyError("vocab_size")) == "MISSING_KEY"
    assert classify_error_code(RuntimeError("boom")) == "PYTHON_ERROR"

    try:
        raise ValueError("negative seq_len")
    except ValueError as exc:
        payload = format_exception_payload(exc, stage="convert.plan")
        frames = format_traceback_frames(exc)

    assert payload["name"] == "BridgeError"
    assert payload["code"] == "INVALID_ARGUMENT"
    assert payload["stage"] == "convert.plan"
    assert payload["cause_type"] == "ValueError"
    assert payload["message"] == "negative seq_len"
    assert len(frames) >= 1
    assert "test_proxy_external_errors_t1223.py" in frames[-1]
    assert "[INVALID_ARGUMENT:convert.plan] negative seq_len" in str(payload["summary"])


def test_wrap_bridge_error_is_idempotent() -> None:
    err1 = wrap_bridge_error(MemoryError("gpu buffer exhausted"), stage="external.start")
    err2 = wrap_bridge_error(err1, stage="outer")
    assert err2 is err1
    assert err1.code == "OUT_OF_MEMORY"
    assert err1.stage == "external.start"
    assert err1.to_dict()["cause_type"] == "MemoryError"


def test_external_forward_wraps_js_failures_and_releases_resources() -> None:
    class FailingStart:
        def start(self, _plan):
            raise MemoryError("WASM heap allocation failed")

    with pytest.raises(BridgeError) as start_exc:
        ExternalForward({"vocab_size": 8}, FailingStart())
    assert start_exc.value.code == "OUT_OF_MEMORY"
    assert start_exc.value.stage == "external.start"
    assert "WASM heap allocation failed" in start_exc.value.summary

    class FailingForwardEngine:
        backend = "webgpu"

        def __init__(self) -> None:
            self.bound = None
            self.released = False

        def bind(self, arr) -> None:
            self.bound = arr

        def forward(self, _token, _pos, _need_logits) -> None:
            raise RuntimeError("GPU device lost")

        def release(self) -> None:
            self.released = True
            raise TimeoutError("release ack timed out")

    eng = FailingForwardEngine()
    ef = ExternalForward({"vocab_size": 8}, types.SimpleNamespace(start=lambda _p: eng))
    with pytest.raises(BridgeError) as fwd_exc:
        ef.forward(1, 0)
    assert fwd_exc.value.code == "PYTHON_ERROR"
    assert fwd_exc.value.stage == "external.forward"
    assert "GPU device lost" in fwd_exc.value.summary

    # Release still clears self.engine / self.logits even when JS release throws
    with pytest.raises(BridgeError) as rel_exc:
        ef.release()
    assert rel_exc.value.code == "TIMEOUT"
    assert rel_exc.value.stage == "external.release"
    assert eng.released is True
    assert ef.engine is None
    assert ef.logits is None
    # Second release is a safe no-op
    assert ef.release() is None

    # Shape validation error in forward_embeddings stays ValueError before crossing JS
    class EmbedsEngine:
        backend = "wasm"

        def bind(self, _arr) -> None:
            pass

        def forward(self, _t, _p, _n) -> None:
            pass

        def forwardEmbeddings(self, _flat, _pos, _need) -> None:
            pass

        def release(self) -> None:
            pass

    ef2 = ExternalForward({"vocab_size": 4, "dim": 4}, types.SimpleNamespace(start=lambda _p: EmbedsEngine()))
    with pytest.raises(ValueError, match="Expected embeddings"):
        ef2.forward_embeddings(np.zeros((2, 3), dtype=np.float32))
