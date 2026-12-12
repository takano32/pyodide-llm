"""Unit and compliance tests for engine.openai_compat (T930, T1225)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from engine.openai_compat import (
    SSE_DONE_LINE,
    OpenAICompatError,
    format_chat_chunk,
    format_chat_completion,
    format_sse_chunk,
    format_tool_call,
    format_usage,
    iter_chat_chunks,
    iter_chat_sse,
    messages_to_prompt,
    normalize_chat_request,
)


def test_normalize_valid_request_and_prompt() -> None:
    req = normalize_chat_request(
        {
            "model": "qwen2.5-0.5b",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            ],
            "temperature": 0.2,
            "top_p": 0.85,
            "max_tokens": 64,
            "stream": True,
            "stream_options": {"include_usage": True},
            "stop": "END",
            "seed": 42,
            "logit_bias": {"123": -5.5},
        }
    )
    assert req.model == "qwen2.5-0.5b"
    assert len(req.messages) == 2
    assert req.messages[1].content == "Hello"
    assert req.stop == ("END",)
    assert req.stream is True
    assert req.include_usage is True
    kwargs = req.to_generate_kwargs()
    assert kwargs["steps"] == 64
    assert kwargs["temperature"] == 0.2
    assert kwargs["topp"] == 0.85
    assert kwargs["stop"] == ["END"]
    assert kwargs["seed"] == 42
    assert kwargs["logit_bias"] == {"123": -5.5}

    prompt = messages_to_prompt(req.messages)
    assert "system: Be concise." in prompt
    assert "user: Hello" in prompt
    assert prompt.endswith("assistant:")


def test_normalize_max_completion_tokens_alias() -> None:
    req = normalize_chat_request(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "max_completion_tokens": 128,
        }
    )
    assert req.max_tokens == 128
    assert req.to_generate_kwargs()["steps"] == 128


def test_normalize_tool_call_conversation_history() -> None:
    tc = format_tool_call("get_weather", {"city": "Tokyo"}, call_id="call_weather_1")
    req = normalize_chat_request(
        {
            "model": "local-q8",
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {"role": "assistant", "content": None, "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": "call_weather_1", "content": '{"temp_c": 22}'},
            ],
        }
    )
    assert req.messages[1].role == "assistant"
    assert req.messages[1].content == ""
    assert len(req.messages[1].tool_calls) == 1
    assert req.messages[1].tool_calls[0]["function"]["name"] == "get_weather"
    assert req.messages[2].role == "tool"
    assert req.messages[2].tool_call_id == "call_weather_1"


def test_normalize_rejects_invalid_requests_with_openai_error() -> None:
    with pytest.raises(OpenAICompatError) as exc_info:
        normalize_chat_request({"messages": []})
    err = exc_info.value.to_dict()["error"]
    assert err["code"] == "invalid_request_error"
    assert err["type"] == "invalid_request_error"
    assert err["param"] == "messages"
    assert isinstance(err["message"], str) and err["message"]

    with pytest.raises(OpenAICompatError):
        normalize_chat_request({"messages": [{"role": "unknown", "content": "hi"}]})

    with pytest.raises(OpenAICompatError):
        normalize_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 3.5}
        )

    for bad_float in (math.nan, math.inf, -math.inf):
        with pytest.raises(OpenAICompatError) as exc_f:
            normalize_chat_request(
                {"messages": [{"role": "user", "content": "hi"}], "temperature": bad_float}
            )
        assert exc_f.value.param == "temperature"

    with pytest.raises(OpenAICompatError) as exc_so:
        normalize_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "stream_options": {"include_usage": True},
            }
        )
    assert exc_so.value.param == "stream_options"

    with pytest.raises(OpenAICompatError) as exc_lb:
        normalize_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "logit_bias": {"1": 150.0},
            }
        )
    assert exc_lb.value.param == "logit_bias"

    with pytest.raises(OpenAICompatError) as exc_tc:
        normalize_chat_request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "hi",
                        "tool_calls": [format_tool_call("f", "{}")],
                    }
                ]
            }
        )
    assert exc_tc.value.param == "messages"


def test_non_streaming_completion_schema_and_usage() -> None:
    resp = format_chat_completion(
        "Hello world",
        model="local-q8",
        prompt_tokens=10,
        completion_tokens=4,
        finish_reason="stop",
        completion_id="chatcmpl-test",
        created=1700000000,
    )
    assert resp["id"] == "chatcmpl-test"
    assert resp["object"] == "chat.completion"
    assert resp["created"] == 1700000000
    assert resp["model"] == "local-q8"
    assert resp["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello world"},
            "finish_reason": "stop",
        }
    ]
    assert resp["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 4,
        "total_tokens": 14,
    }
    assert format_usage(-5, -2) == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }


def test_non_streaming_tool_calls_completion() -> None:
    tc1 = format_tool_call("search_docs", {"query": "webgpu"}, call_id="call_1")
    tc2 = format_tool_call("get_time", "{}", call_id="call_2")
    resp = format_chat_completion(
        None,
        model="local-q8",
        prompt_tokens=20,
        completion_tokens=15,
        finish_reason="tool_calls",
        completion_id="chatcmpl-tools",
        created=1700000002,
        tool_calls=[tc1, tc2],
    )
    choice = resp["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] is None
    assert len(choice["message"]["tool_calls"]) == 2
    assert choice["message"]["tool_calls"][0]["id"] == "call_1"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "query": "webgpu"
    }
    assert resp["usage"]["total_tokens"] == 35


def test_streaming_chunks_schema_and_finish_reason() -> None:
    chunks = list(
        iter_chat_chunks(
            ["Hel", "", "lo!"],
            model="local-q8",
            finish_reason="length",
            completion_id="chatcmpl-stream",
            created=1700000001,
        )
    )
    assert len(chunks) == 4
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["id"] == "chatcmpl-stream" for c in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[0]["choices"][0]["finish_reason"] is None
    assert chunks[1]["choices"][0]["delta"] == {"content": "Hel"}
    assert chunks[2]["choices"][0]["delta"] == {"content": "lo!"}
    assert chunks[3]["choices"][0]["delta"] == {}
    assert chunks[3]["choices"][0]["finish_reason"] == "length"

    single = format_chat_chunk(delta={"content": "x"}, finish_reason=None)
    assert single["object"] == "chat.completion.chunk"


def test_sse_streaming_with_include_usage_and_done_frame() -> None:
    usage = format_usage(prompt_tokens=12, completion_tokens=5)
    lines = list(
        iter_chat_sse(
            ["Hi", " there"],
            model="local-q8",
            finish_reason="stop",
            completion_id="chatcmpl-sse-1",
            created=1700000010,
            usage=usage,
            include_usage=True,
        )
    )
    assert lines[-1] == SSE_DONE_LINE
    assert all(line.startswith("data: ") and line.endswith("\n\n") for line in lines)

    payloads: list[dict[str, Any]] = [
        json.loads(line[len("data: ") : -2]) for line in lines[:-1]
    ]
    assert len(payloads) == 5
    assert all(p["id"] == "chatcmpl-sse-1" for p in payloads)
    assert all(p["created"] == 1700000010 for p in payloads)
    assert all(p["model"] == "local-q8" for p in payloads)
    assert all(p["object"] == "chat.completion.chunk" for p in payloads)

    reconstructed = "".join(
        c["choices"][0]["delta"].get("content", "")
        for c in payloads
        if c["choices"]
    )
    assert reconstructed == "Hi there"
    assert payloads[-2]["choices"][0]["finish_reason"] == "stop"
    assert "usage" not in payloads[-2]
    assert payloads[-1]["choices"] == []
    assert payloads[-1]["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }


def test_sse_streaming_tool_calls_reconstruction() -> None:
    tc = format_tool_call("calc", {"expr": "2+2"}, call_id="call_calc_1")
    lines = list(
        iter_chat_sse(
            [],
            model="local-q8",
            finish_reason="tool_calls",
            completion_id="chatcmpl-sse-tc",
            created=1700000020,
            tool_calls=[tc],
        )
    )
    assert lines[-1] == SSE_DONE_LINE
    payloads = [json.loads(line[len("data: ") : -2]) for line in lines[:-1]]

    # Reassemble streamed tool_calls deltas according to OpenAI client semantics
    assembled: dict[int, dict[str, Any]] = {}
    finish_reason = None
    for chunk in payloads:
        choice = chunk["choices"][0]
        if choice["finish_reason"] is not None:
            finish_reason = choice["finish_reason"]
        for tc_delta in choice["delta"].get("tool_calls", []):
            idx = tc_delta["index"]
            slot = assembled.setdefault(
                idx,
                {"id": "", "type": "", "function": {"name": "", "arguments": ""}},
            )
            if "id" in tc_delta:
                slot["id"] = tc_delta["id"]
            if "type" in tc_delta:
                slot["type"] = tc_delta["type"]
            fn_delta = tc_delta.get("function", {})
            if "name" in fn_delta:
                slot["function"]["name"] += fn_delta["name"]
            if "arguments" in fn_delta:
                slot["function"]["arguments"] += fn_delta["arguments"]

    assert finish_reason == "tool_calls"
    assert assembled[0] == tc
    assert json.loads(assembled[0]["function"]["arguments"]) == {"expr": "2+2"}
    assert format_sse_chunk(payloads[0]).startswith("data: {")


def test_invalid_finish_reason_and_malformed_tool_call_rejected() -> None:
    with pytest.raises(OpenAICompatError) as exc1:
        format_chat_completion("hi", finish_reason="bogus")
    assert exc1.value.param == "finish_reason"

    with pytest.raises(OpenAICompatError) as exc2:
        list(iter_chat_chunks(["hi"], finish_reason="bogus"))
    assert exc2.value.param == "finish_reason"

    with pytest.raises(OpenAICompatError) as exc3:
        format_chat_completion(
            None,
            finish_reason="tool_calls",
            tool_calls=[{"id": "call_1", "type": "other", "function": {"name": "f", "arguments": "{}"}}],
        )
    assert exc3.value.param == "tool_calls"
