"""Unit tests for engine.openai_compat (T930)."""

from __future__ import annotations

import pytest
from engine.openai_compat import (
    OpenAICompatError,
    format_chat_chunk,
    format_chat_completion,
    iter_chat_chunks,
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
            "stop": "END",
            "seed": 42,
        }
    )
    assert req.model == "qwen2.5-0.5b"
    assert len(req.messages) == 2
    assert req.messages[1].content == "Hello"
    assert req.stop == ("END",)
    assert req.stream is True
    kwargs = req.to_generate_kwargs()
    assert kwargs["steps"] == 64
    assert kwargs["temperature"] == 0.2
    assert kwargs["topp"] == 0.85
    assert kwargs["stop"] == ["END"]
    assert kwargs["seed"] == 42

    prompt = messages_to_prompt(req.messages)
    assert "system: Be concise." in prompt
    assert "user: Hello" in prompt
    assert prompt.endswith("assistant:")


def test_normalize_rejects_invalid_requests_with_openai_error() -> None:
    with pytest.raises(OpenAICompatError) as exc_info:
        normalize_chat_request({"messages": []})
    err = exc_info.value.to_dict()["error"]
    assert err["code"] == "invalid_request_error"
    assert err["param"] == "messages"

    with pytest.raises(OpenAICompatError):
        normalize_chat_request({"messages": [{"role": "unknown", "content": "hi"}]})

    with pytest.raises(OpenAICompatError):
        normalize_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "temperature": 3.5}
        )


def test_non_streaming_completion_schema() -> None:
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
