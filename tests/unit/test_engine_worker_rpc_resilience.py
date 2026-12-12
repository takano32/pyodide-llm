"""T1685: Comprehensive resilience, boundary, and malformed-input unit tests for engine.worker_rpc."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from engine.worker_rpc import (
    ALLOWED_COMMANDS,
    MAX_ERROR_TEXT_LEN,
    MAX_MESSAGE_KEYS,
    MAX_MODEL_ID_LEN,
    MAX_THREADS,
    WorkerRpcController,
)
from engine.worker_state import LoadLifecycle


class TestControllerInitAndRegister:
    def test_rejects_invalid_lifecycle_and_handlers_on_init(self) -> None:
        with pytest.raises(TypeError, match="lifecycle must be LoadLifecycle"):
            WorkerRpcController(lifecycle="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="handlers must be dict"):
            WorkerRpcController(handlers=[])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported worker RPC command"):
            WorkerRpcController(handlers={"bogus": lambda _m, _e: {}})
        with pytest.raises(TypeError, match="must be callable"):
            WorkerRpcController(handlers={"load": "not-callable"})  # type: ignore[dict-item]

    def test_register_validates_command_and_callable(self) -> None:
        rpc = WorkerRpcController()
        with pytest.raises(TypeError, match="command must be str"):
            rpc.register(123, lambda _m, _e: {})  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unsupported worker RPC command"):
            rpc.register("delete_everything", lambda _m, _e: {})
        with pytest.raises(TypeError, match="must be callable"):
            rpc.register("load", None)  # type: ignore[arg-type]


class TestDispatchNormalAndLifecyclePaths:
    def test_all_allowed_commands_dispatch_with_default_and_custom_handlers(self) -> None:
        rpc = WorkerRpcController()
        # Default load -> status
        load_res = rpc.dispatch({"type": "load", "model": {"id": "shisa-350m"}})
        assert load_res == {"type": "status", "load": 1, "text": "queued load shisa-350m"}
        assert rpc.lifecycle.state == "loading"

        # Default acks for auxiliary commands
        for cmd in ("reset", "threads", "switches", "benchmark"):
            ack = rpc.dispatch({"type": cmd})
            assert ack == {"type": "ack", "command": cmd, "epoch": 1}

        # Mark ready and test default generate
        assert rpc.lifecycle.mark_ready(1) is True
        gen_res = rpc.dispatch({"type": "generate", "max_tokens": 32, "temperature": 0.7, "top_p": 0.9})
        assert gen_res == {"type": "done", "epoch": 1}
        assert rpc.lifecycle.state == "ready"

        # Stop bumps epoch
        stop_res = rpc.dispatch({"type": "stop"})
        assert stop_res == {"type": "stopped", "epoch": 2}
        assert "stop" in ALLOWED_COMMANDS

    def test_generate_handler_exception_restores_ready_state(self) -> None:
        rpc = WorkerRpcController()
        epoch = rpc.lifecycle.begin_load("tiny")
        rpc.lifecycle.mark_ready(epoch)

        def boom(_msg: Mapping[str, Any], _ep: int) -> dict[str, Any]:
            assert rpc.lifecycle.state == "generating"
            raise RuntimeError("kernel exploded")

        rpc.register("generate", boom)
        with pytest.raises(RuntimeError, match="kernel exploded"):
            rpc.dispatch({"type": "generate"})
        assert rpc.lifecycle.state == "ready"

    def test_handler_returning_non_dict_raises_type_error(self) -> None:
        rpc = WorkerRpcController()
        rpc.register("reset", lambda _m, _e: "not-a-dict")  # type: ignore[arg-type,return-value]
        with pytest.raises(TypeError, match="must return dict"):
            rpc.dispatch({"type": "reset"})


class TestMalformedMessagesAndBoundaryGuards:
    @pytest.mark.parametrize("bad_msg", [None, [], "load", 42, 3.14])
    def test_non_mapping_message_returns_structured_error(self, bad_msg: Any) -> None:
        rpc = WorkerRpcController()
        res = rpc.dispatch(bad_msg)
        assert res["type"] == "error"
        assert "expected mapping" in res["message"]

    def test_oversized_key_count_and_oversized_unknown_command_are_bounded(self) -> None:
        rpc = WorkerRpcController()
        huge_msg = {f"k{i}": i for i in range(MAX_MESSAGE_KEYS + 1)}
        huge_msg["type"] = "reset"
        res = rpc.dispatch(huge_msg)
        assert res["type"] == "error"
        assert "MAX_MESSAGE_KEYS" in res["message"]

        huge_cmd = "x" * 10_000
        res2 = rpc.dispatch({"type": huge_cmd})
        assert res2["type"] == "error"
        assert len(res2["message"]) <= MAX_ERROR_TEXT_LEN

    @pytest.mark.parametrize(
        ("model_payload", "expected_id"),
        [
            (None, "unknown"),
            ("not-a-mapping", "unknown"),
            ({}, "unknown"),
            ({"id": ""}, "unknown"),
            ({"id": "   "}, "unknown"),
            ({"id": True}, "unknown"),
            ({"id": "clean\x00id"}, "cleanid"),
            ({"id": "m" * (MAX_MODEL_ID_LEN + 50)}, "m" * MAX_MODEL_ID_LEN),
        ],
    )
    def test_load_sanitizes_and_bounds_model_id(self, model_payload: Any, expected_id: str) -> None:
        rpc = WorkerRpcController()
        res = rpc.dispatch({"type": "load", "model": model_payload})
        assert res["type"] == "status"
        assert rpc.lifecycle.active_model_id == expected_id
        assert len(rpc.lifecycle.active_model_id) <= MAX_MODEL_ID_LEN

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            ({"max_tokens": -1}, "max_tokens"),
            ({"max_tokens": True}, "max_tokens"),
            ({"max_tokens": "10"}, "max_tokens"),
            ({"temperature": -0.1}, "temperature"),
            ({"temperature": float("nan")}, "temperature"),
            ({"temperature": float("inf")}, "temperature"),
            ({"temperature": True}, "temperature"),
            ({"top_p": 0.0}, "top_p"),
            ({"top_p": 1.1}, "top_p"),
            ({"top_p": float("nan")}, "top_p"),
            ({"top_p": False}, "top_p"),
        ],
    )
    def test_generate_rejects_invalid_optional_params_without_changing_state(
        self, extra: dict[str, Any], match: str
    ) -> None:
        rpc = WorkerRpcController(lifecycle=LoadLifecycle(epoch=1, state="ready"))
        res = rpc.dispatch({"type": "generate", **extra})
        assert res["type"] == "error"
        assert match in res["message"]
        assert rpc.lifecycle.state == "ready"

    @pytest.mark.parametrize("bad_threads", [0, -2, True, False, "4", MAX_THREADS + 1])
    def test_threads_rejects_invalid_counts(self, bad_threads: Any) -> None:
        rpc = WorkerRpcController()
        res = rpc.dispatch({"type": "threads", "threads": bad_threads})
        assert res["type"] == "error"
        assert "invalid threads count" in res["message"]
