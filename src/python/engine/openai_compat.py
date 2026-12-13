"""OpenAI-compatible chat.completions request normalization and response formatting (T930, T1225)."""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})
VALID_FINISH_REASONS = frozenset({"stop", "length", "content_filter", "tool_calls"})
SSE_DONE_LINE = "data: [DONE]\n\n"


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
    tool_call_id: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ChatCompletionRequest:
    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int | None = None
    stream: bool = False
    include_usage: bool = False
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


def _extract_text_content(raw: Any, *, index: int, allow_none: bool = False) -> str:
    if raw is None and allow_none:
        return ""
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
    if not math.isfinite(num) or num < low or num > high:
        raise OpenAICompatError(
            f"'{name}' must be a finite number between {low} and {high}",
            param=name,
        )
    return num


def _validate_tool_call(raw: Any, *, param: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise OpenAICompatError(f"'{param}' entries must be objects", param=param)
    item = cast(dict[str, object], raw)
    call_id = item.get("id")
    if not isinstance(call_id, str) or not call_id.strip():
        raise OpenAICompatError(f"'{param}' entry requires non-empty string 'id'", param=param)
    call_type = item.get("type")
    if call_type != "function":
        raise OpenAICompatError(f"'{param}' entry 'type' must be 'function'", param=param)
    fn_raw = item.get("function")
    if not isinstance(fn_raw, dict):
        raise OpenAICompatError(f"'{param}' entry requires object 'function'", param=param)
    fn = cast(dict[str, object], fn_raw)
    fn_name = fn.get("name")
    fn_args = fn.get("arguments")
    if not isinstance(fn_name, str) or not fn_name.strip():
        raise OpenAICompatError(f"'{param}' function requires non-empty string 'name'", param=param)
    if not isinstance(fn_args, str):
        raise OpenAICompatError(f"'{param}' function 'arguments' must be a JSON string", param=param)
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": fn_name,
            "arguments": fn_args,
        },
    }


def format_tool_call(
    name: str,
    arguments: str | dict[str, Any],
    *,
    call_id: str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible function tool_call object."""
    if not isinstance(cast(object, name), str) or not name.strip():
        raise OpenAICompatError("'name' must be a non-empty string", param="tool_calls")
    raw_args = cast(object, arguments)
    if isinstance(raw_args, dict):
        args_json = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
    elif isinstance(raw_args, str):
        args_json = raw_args
    else:
        raise OpenAICompatError("'arguments' must be a JSON string or object", param="tool_calls")
    cid = call_id if call_id is not None else f"call_{uuid.uuid4().hex[:24]}"
    if not isinstance(cast(object, cid), str) or not cid.strip():
        raise OpenAICompatError("'call_id' must be a non-empty string", param="tool_calls")
    return {
        "id": cid,
        "type": "function",
        "function": {
            "name": name,
            "arguments": args_json,
        },
    }


def format_usage(prompt_tokens: int = 0, completion_tokens: int = 0) -> dict[str, int]:
    """Build an OpenAI-compatible usage object with non-negative counts."""
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
    }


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
        raw_tool_calls = msg.get("tool_calls")
        normalized_tool_calls: list[dict[str, Any]] = []
        if raw_tool_calls is not None:
            if role != "assistant":
                raise OpenAICompatError(
                    f"messages[{idx}].tool_calls is only valid for assistant messages",
                    param="messages",
                )
            if not isinstance(raw_tool_calls, list) or not raw_tool_calls:
                raise OpenAICompatError(
                    f"messages[{idx}].tool_calls must be a non-empty list",
                    param="messages",
                )
            normalized_tool_calls.extend(
                _validate_tool_call(tc, param="messages")
                for tc in cast(list[object], raw_tool_calls)
            )

        tool_call_id = msg.get("tool_call_id")
        if tool_call_id is not None and (not isinstance(tool_call_id, str) or not tool_call_id.strip()):
            raise OpenAICompatError(
                f"messages[{idx}].tool_call_id must be a non-empty string",
                param="messages",
            )

        content = _extract_text_content(
            msg.get("content"),
            index=idx,
            allow_none=(role == "assistant" and bool(normalized_tool_calls)),
        )
        name = msg.get("name")
        if name is not None and not isinstance(name, str):
            raise OpenAICompatError(f"messages[{idx}].name must be a string", param="messages")
        messages.append(
            ChatMessage(
                role=role,
                content=content,
                name=name,
                tool_call_id=tool_call_id,
                tool_calls=tuple(normalized_tool_calls),
            )
        )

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

    max_tokens_raw = payload.get("max_completion_tokens")
    max_tokens_param = "max_completion_tokens"
    if max_tokens_raw is None:
        max_tokens_raw = payload.get("max_tokens")
        max_tokens_param = "max_tokens"
    max_tokens: int | None = None
    if max_tokens_raw is not None:
        if isinstance(max_tokens_raw, bool) or not isinstance(max_tokens_raw, int) or max_tokens_raw < 1:
            raise OpenAICompatError(
                f"'{max_tokens_param}' must be a positive integer",
                param=max_tokens_param,
            )
        max_tokens = max_tokens_raw

    stream_raw = payload.get("stream", False)
    if not isinstance(stream_raw, bool):
        raise OpenAICompatError("'stream' must be a boolean", param="stream")

    include_usage = False
    stream_options_raw = payload.get("stream_options")
    if stream_options_raw is not None:
        if not isinstance(stream_options_raw, dict):
            raise OpenAICompatError("'stream_options' must be an object", param="stream_options")
        so = cast(dict[str, object], stream_options_raw)
        inc_raw = so.get("include_usage", False)
        if not isinstance(inc_raw, bool):
            raise OpenAICompatError(
                "'stream_options.include_usage' must be a boolean",
                param="stream_options",
            )
        if inc_raw and not stream_raw:
            raise OpenAICompatError(
                "'stream_options.include_usage' requires 'stream' to be true",
                param="stream_options",
            )
        include_usage = inc_raw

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
            fv = float(v)
            if not math.isfinite(fv) or fv < -100.0 or fv > 100.0:
                raise OpenAICompatError(
                    "'logit_bias' values must be finite numbers between -100 and 100",
                    param="logit_bias",
                )
            logit_bias[str(k)] = fv

    return ChatCompletionRequest(
        model=model,
        messages=tuple(messages),
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stream=stream_raw,
        include_usage=include_usage,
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
    content: str | None,
    *,
    model: str = "local",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    finish_reason: str = "stop",
    completion_id: str | None = None,
    created: int | None = None,
    tool_calls: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a non-streaming OpenAI chat.completion response object."""
    if finish_reason not in VALID_FINISH_REASONS:
        raise OpenAICompatError(f"Invalid finish_reason: {finish_reason!r}", param="finish_reason")
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [_validate_tool_call(tc, param="tool_calls") for tc in tool_calls]
    return {
        "id": completion_id or _new_completion_id(),
        "object": "chat.completion",
        "created": int(time.time()) if created is None else int(created),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": format_usage(prompt_tokens, completion_tokens),
    }


def format_chat_chunk(
    *,
    delta: dict[str, Any] | None = None,
    model: str = "local",
    finish_reason: str | None = None,
    completion_id: str | None = None,
    created: int | None = None,
    usage: dict[str, int] | None = None,
    choices: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a streaming OpenAI chat.completion.chunk delta object."""
    if finish_reason is not None and finish_reason not in VALID_FINISH_REASONS:
        raise OpenAICompatError(f"Invalid finish_reason: {finish_reason!r}", param="finish_reason")
    if choices is None:
        choices_payload: list[dict[str, Any]] = [
            {
                "index": 0,
                "delta": {} if delta is None else delta,
                "finish_reason": finish_reason,
            }
        ]
    else:
        choices_payload = choices
    chunk: dict[str, Any] = {
        "id": completion_id or _new_completion_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()) if created is None else int(created),
        "model": model,
        "choices": choices_payload,
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def format_sse_chunk(chunk: dict[str, Any]) -> str:
    """Serialize a chat.completion.chunk dictionary as a single SSE data frame."""
    return f"data: {json.dumps(chunk, ensure_ascii=False, separators=(',', ':'))}\n\n"


def iter_chat_chunks(
    pieces: Iterable[str],
    *,
    model: str = "local",
    finish_reason: str = "stop",
    completion_id: str | None = None,
    created: int | None = None,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
    include_usage: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield OpenAI-compatible SSE/delta chunks for text pieces and optional tool_calls."""
    if finish_reason not in VALID_FINISH_REASONS:
        raise OpenAICompatError(f"Invalid finish_reason: {finish_reason!r}", param="finish_reason")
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
    if tool_calls:
        for idx, raw_tc in enumerate(tool_calls):
            tc = _validate_tool_call(raw_tc, param="tool_calls")
            yield format_chat_chunk(
                delta={
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": "",
                            },
                        }
                    ]
                },
                model=model,
                finish_reason=None,
                completion_id=cid,
                created=ts,
            )
            args_str = tc["function"]["arguments"]
            if args_str:
                yield format_chat_chunk(
                    delta={
                        "tool_calls": [
                            {
                                "index": idx,
                                "function": {"arguments": args_str},
                            }
                        ]
                    },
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
    if include_usage and usage is not None:
        yield format_chat_chunk(
            choices=[],
            model=model,
            completion_id=cid,
            created=ts,
            usage=usage,
        )


def iter_chat_sse(
    pieces: Iterable[str],
    *,
    model: str = "local",
    finish_reason: str = "stop",
    completion_id: str | None = None,
    created: int | None = None,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    usage: dict[str, int] | None = None,
    include_usage: bool = False,
) -> Iterator[str]:
    """Yield OpenAI-compatible SSE lines (`data: {...}\\n\\n`) terminated by `data: [DONE]\\n\\n`."""
    for chunk in iter_chat_chunks(
        pieces,
        model=model,
        finish_reason=finish_reason,
        completion_id=completion_id,
        created=created,
        tool_calls=tool_calls,
        usage=usage,
        include_usage=include_usage,
    ):
        yield format_sse_chunk(chunk)
    yield SSE_DONE_LINE
