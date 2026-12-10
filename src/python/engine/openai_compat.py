"""OpenAI-compatible chat.completions request normalization and response formatting (T930)."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, cast

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
VALID_FINISH_REASONS = frozenset({"stop", "length", "content_filter", "tool_calls"})


class OpenAICompatError(ValueError):
    """Error carrying OpenAI-compatible error payload metadata."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_request_error",
        error_type: str = "invalid_request_error",
        param: str | None = None,
        status: int = 400,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.error_type = error_type
        self.param = param
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": self.param,
                "code": self.code,
            }
        }


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    name: str | None = None


@dataclass(frozen=True)
class ChatCompletionRequest:
    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int | None = None
    stream: bool = False
    stop: tuple[str, ...] = ()
    seed: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict[str, float] = field(default_factory=lambda: dict[str, float]())

    def to_generate_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "topp": self.top_p,
            "steps": self.max_tokens if self.max_tokens is not None else 0,
            "presence_penalty": self.presence_penalty,
            "frequency_penalty": self.frequency_penalty,
        }
        if self.stop:
            kwargs["stop"] = list(self.stop)
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.logit_bias:
            kwargs["logit_bias"] = dict(self.logit_bias)
        return kwargs


def _extract_text_content(raw: Any, *, index: int) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for raw_item in cast(list[object], raw):
            if not isinstance(raw_item, dict):
                raise OpenAICompatError(
                    f"messages[{index}].content array items must be objects",
                    param="messages",
                )
            item = cast(dict[str, object], raw_item)
            part_type = item.get("type")
            if part_type == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    raise OpenAICompatError(
                        f"messages[{index}].content text part requires string 'text'",
                        param="messages",
                    )
                parts.append(text)
            elif part_type == "image_url":
                continue
            else:
                raise OpenAICompatError(
                    f"Unsupported content part type: {part_type!r}",
                    param="messages",
                )
        return "".join(parts)
    raise OpenAICompatError(
        f"messages[{index}].content must be a string or content-part array",
        param="messages",
    )


def _as_float_in_range(
    val: Any,
    *,
    name: str,
    low: float,
    high: float,
    default: float,
) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise OpenAICompatError(f"'{name}' must be a number", param=name)
    num = float(val)
    if num < low or num > high:
        raise OpenAICompatError(
            f"'{name}' must be between {low} and {high}",
            param=name,
        )
    return num


def normalize_chat_request(payload: dict[str, Any]) -> ChatCompletionRequest:
    """Validate and normalize an OpenAI chat.completions.create() payload."""
    if not isinstance(cast(object, payload), dict):
        raise OpenAICompatError("Request payload must be a JSON object")

    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise OpenAICompatError("'messages' must be a non-empty list", param="messages")

    messages: list[ChatMessage] = []
    for idx, raw_msg in enumerate(cast(list[object], raw_messages)):
        if not isinstance(raw_msg, dict):
            raise OpenAICompatError(f"messages[{idx}] must be an object", param="messages")
        msg = cast(dict[str, object], raw_msg)
        role = msg.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise OpenAICompatError(
                f"messages[{idx}].role must be one of {sorted(VALID_ROLES)}",
                param="messages",
            )
        content = _extract_text_content(msg.get("content"), index=idx)
        name = msg.get("name")
        if name is not None and not isinstance(name, str):
            raise OpenAICompatError(f"messages[{idx}].name must be a string", param="messages")
        messages.append(ChatMessage(role=role, content=content, name=name))

    model = payload.get("model")
    if model is None:
        model = "local"
    elif not isinstance(model, str) or not model.strip():
        raise OpenAICompatError("'model' must be a non-empty string", param="model")

    temperature = _as_float_in_range(
        payload.get("temperature"), name="temperature", low=0.0, high=2.0, default=0.7
    )
    top_p = _as_float_in_range(payload.get("top_p"), name="top_p", low=0.0, high=1.0, default=0.9)
    presence_penalty = _as_float_in_range(
        payload.get("presence_penalty"),
        name="presence_penalty",
        low=-2.0,
        high=2.0,
        default=0.0,
    )
    frequency_penalty = _as_float_in_range(
        payload.get("frequency_penalty"),
        name="frequency_penalty",
        low=-2.0,
        high=2.0,
        default=0.0,
    )

    max_tokens_raw = payload.get("max_tokens")
    max_tokens: int | None = None
    if max_tokens_raw is not None:
        if isinstance(max_tokens_raw, bool) or not isinstance(max_tokens_raw, int) or max_tokens_raw < 1:
            raise OpenAICompatError("'max_tokens' must be a positive integer", param="max_tokens")
        max_tokens = max_tokens_raw

    stream_raw = payload.get("stream", False)
    if not isinstance(stream_raw, bool):
        raise OpenAICompatError("'stream' must be a boolean", param="stream")

    stop_raw = payload.get("stop")
    stop_list: list[str] = []
    if isinstance(stop_raw, str):
        if stop_raw:
            stop_list.append(stop_raw)
    elif isinstance(stop_raw, list):
        for s in cast(list[object], stop_raw):
            if not isinstance(s, str):
                raise OpenAICompatError("'stop' items must be strings", param="stop")
            if s:
                stop_list.append(s)
    elif stop_raw is not None:
        raise OpenAICompatError("'stop' must be a string or list of strings", param="stop")

    seed_raw = payload.get("seed")
    if seed_raw is not None and (isinstance(seed_raw, bool) or not isinstance(seed_raw, int)):
        raise OpenAICompatError("'seed' must be an integer", param="seed")

    logit_bias_raw = payload.get("logit_bias")
    logit_bias: dict[str, float] = {}
    if logit_bias_raw is not None:
        if not isinstance(logit_bias_raw, dict):
            raise OpenAICompatError("'logit_bias' must be an object", param="logit_bias")
        for k, v in cast(dict[object, object], logit_bias_raw).items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise OpenAICompatError("'logit_bias' values must be numbers", param="logit_bias")
            logit_bias[str(k)] = float(v)

    return ChatCompletionRequest(
        model=model,
        messages=tuple(messages),
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stream=stream_raw,
        stop=tuple(stop_list),
        seed=seed_raw,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        logit_bias=logit_bias,
    )


def messages_to_prompt(messages: Iterable[ChatMessage]) -> str:
    """Format normalized chat messages into a plain fallback prompt."""
    lines = [f"{msg.role}: {msg.content}" for msg in messages]
    lines.append("assistant:")
    return "\n".join(lines)


def _new_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def format_chat_completion(
    content: str,
    *,
    model: str = "local",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
    completion_id: str | None = None,
    created: int | None = None,
) -> dict[str, Any]:
    """Build a non-streaming OpenAI chat.completion response object."""
    if finish_reason not in VALID_FINISH_REASONS:
        raise OpenAICompatError(f"Invalid finish_reason: {finish_reason!r}", param="finish_reason")
    return {
        "id": completion_id or _new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()) if created is None else int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": max(0, int(prompt_tokens)),
            "completion_tokens": max(0, int(completion_tokens)),
            "total_tokens": max(0, int(prompt_tokens)) + max(0, int(completion_tokens)),
        },
    }


def format_chat_chunk(
    *,
    delta: dict[str, Any],
    model: str = "local",
    finish_reason: str | None = None,
    completion_id: str | None = None,
    created: int | None = None,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build a streaming OpenAI chat.completion.chunk delta object."""
    if finish_reason is not None and finish_reason not in VALID_FINISH_REASONS:
        raise OpenAICompatError(f"Invalid finish_reason: {finish_reason!r}", param="finish_reason")
    chunk: dict[str, Any] = {
        "id": completion_id or _new_completion_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def iter_chat_chunks(
    pieces: Iterable[str],
    *,
    model: str = "local",
    finish_reason: str = "stop",
    completion_id: str | None = None,
    created: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield OpenAI-compatible SSE/delta chunks for a stream of text pieces."""
    cid = completion_id or _new_completion_id()
    ts = int(time.time()) if created is None else int(created)
    yield format_chat_chunk(
        delta={"role": "assistant"},
        model=model,
        finish_reason=None,
        completion_id=cid,
        created=ts,
    )
    for piece in pieces:
        if piece:
            yield format_chat_chunk(
                delta={"content": piece},
                model=model,
                finish_reason=None,
                completion_id=cid,
                created=ts,
            )
    yield format_chat_chunk(
        delta={},
        model=model,
        finish_reason=finish_reason,
        completion_id=cid,
        created=ts,
    )
