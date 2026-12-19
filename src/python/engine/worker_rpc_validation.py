"""Validation constants and parameter validators for Worker RPC messages."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

ALLOWED_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "load",
        "generate",
        "stop",
        "reset",
        "threads",
        "switches",
        "benchmark",
        "embed",
        "rerank",
        "audio_codec",
    }
)
ALLOWED_AUDIO_CODEC_ACTIONS: Final[frozenset[str]] = frozenset(
    {"list", "spec", "align", "decode"}
)
ALLOWED_POOLING_MODES: Final[frozenset[str]] = frozenset({"cls", "mean", "last_token"})
ALLOWED_RERANK_MODES: Final[frozenset[str]] = frozenset(
    {"auto", "cross_encoder", "qwen3", "cosine", "lexical"}
)
MAX_MODEL_ID_LEN: Final[int] = 256
MAX_MESSAGE_KEYS: Final[int] = 128
MAX_ERROR_TEXT_LEN: Final[int] = 256
MAX_THREADS: Final[int] = 1024
MAX_EMBED_BATCH: Final[int] = 1024
MAX_RERANK_CANDIDATES: Final[int] = 1024

RpcResponse = dict[str, Any]
RpcHandler = Callable[[Mapping[str, Any], int], RpcResponse]



def _error_response(message: str, *, request_id: str | int | None = None) -> RpcResponse:
    res: RpcResponse = {"type": "error", "message": message[:MAX_ERROR_TEXT_LEN]}
    if request_id is not None:
        res["request_id"] = request_id
    return res


def _extract_request_id(message: Mapping[str, Any]) -> tuple[str | int | None, str | None]:
    if "request_id" not in message or message["request_id"] is None:
        return None, None
    raw = message["request_id"]
    if isinstance(raw, bool) or not isinstance(raw, (str, int)):
        return None, f"invalid request_id: {raw!r}"
    return raw, None


def _sanitize_model_id(model: object) -> str:
    if not isinstance(model, Mapping):
        return "unknown"
    model_map = cast(Mapping[str, Any], model)
    raw_id: Any = model_map.get("id")
    if raw_id is None or isinstance(raw_id, bool):
        return "unknown"
    text = str(raw_id).replace("\x00", "").strip()
    if not text:
        return "unknown"
    return text[:MAX_MODEL_ID_LEN]


def _validate_optional_generate_params(message: Mapping[str, Any]) -> str | None:
    if "max_tokens" in message and message["max_tokens"] is not None:
        raw_max = message["max_tokens"]
        if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 0:
            return f"invalid max_tokens: {raw_max!r}"
    if "temperature" in message and message["temperature"] is not None:
        raw_temp = message["temperature"]
        if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
            return f"invalid temperature: {raw_temp!r}"
        temp = float(raw_temp)
        if not math.isfinite(temp) or temp < 0.0:
            return f"invalid temperature: {raw_temp!r}"
    if "top_p" in message and message["top_p"] is not None:
        raw_top_p = message["top_p"]
        if isinstance(raw_top_p, bool) or not isinstance(raw_top_p, (int, float)):
            return f"invalid top_p: {raw_top_p!r}"
        top_p = float(raw_top_p)
        if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
            return f"invalid top_p: {raw_top_p!r}"
    if "forced_bos_token_id" in message and message["forced_bos_token_id"] is not None:
        raw_bos = message["forced_bos_token_id"]
        if isinstance(raw_bos, bool) or not isinstance(raw_bos, int) or raw_bos < 0:
            return f"invalid forced_bos_token_id: {raw_bos!r}"
    for lang_key in ("lang", "target_lang"):
        if lang_key in message and message[lang_key] is not None:
            raw_lang = message[lang_key]
            if not isinstance(raw_lang, str) or not raw_lang.strip():
                return f"invalid {lang_key}: {raw_lang!r}"
    return None


def _validate_optional_threads_param(message: Mapping[str, Any]) -> str | None:
    if "threads" in message and message["threads"] is not None:
        raw_threads = message["threads"]
        if isinstance(raw_threads, bool) or not isinstance(raw_threads, int) or raw_threads < 1 or raw_threads > MAX_THREADS:
            return f"invalid threads count: {raw_threads!r}"
    return None


def _is_int_token(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_token_id_matrix(raw: object, *, label: str, max_batch: int) -> str | None:
    if isinstance(raw, np.ndarray):
        arr = cast(NDArray[Any], raw)
        if arr.ndim not in (1, 2):
            return f"invalid {label}: expected 1D or 2D array, got ndim={arr.ndim}"
        if arr.size == 0:
            return f"invalid {label}: must be non-empty"
        if arr.ndim == 2 and arr.shape[0] > max_batch:
            return f"invalid {label}: batch size {arr.shape[0]} exceeds limit {max_batch}"
        if not np.issubdtype(arr.dtype, np.integer):
            return f"invalid {label}: expected integer token IDs"
        return None

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return f"invalid {label}: expected sequence of token IDs"
    seq = cast(Sequence[Any], raw)
    if len(seq) == 0:
        return f"invalid {label}: must be non-empty"
    first: Any = seq[0]
    if isinstance(first, bool):
        return f"invalid {label}: all token IDs must be integers"
    if _is_int_token(first):
        if not all(_is_int_token(v) for v in seq):
            return f"invalid {label}: all token IDs must be integers"
        return None
    if len(seq) > max_batch:
        return f"invalid {label}: batch size {len(seq)} exceeds limit {max_batch}"
    for row in seq:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            return f"invalid {label}: each sequence must be a non-empty list of integers"
        row_seq = cast(Sequence[Any], row)
        if len(row_seq) == 0:
            return f"invalid {label}: each sequence must be a non-empty list of integers"
        if not all(_is_int_token(v) for v in row_seq):
            return f"invalid {label}: all token IDs must be integers"
    return None


def _validate_string_sequence(raw: object, *, label: str, max_items: int, allow_empty: bool = False) -> str | None:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        return f"invalid {label}: expected sequence of strings"
    seq = cast(Sequence[Any], raw)
    if not allow_empty and len(seq) == 0:
        return f"invalid {label}: must be non-empty"
    if len(seq) > max_items:
        return f"invalid {label}: length {len(seq)} exceeds limit {max_items}"
    if not all(isinstance(item, str) for item in seq):
        return f"invalid {label}: all items must be strings"
    return None


def _validate_embed_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    has_ids = "input_ids" in message and message["input_ids"] is not None
    has_texts = "texts" in message and message["texts"] is not None
    if not has_ids and not has_texts:
        return "embed requires 'input_ids' or 'texts'"

    if has_ids:
        err = _validate_token_id_matrix(message["input_ids"], label="input_ids", max_batch=MAX_EMBED_BATCH)
        if err is not None:
            return err

    if has_texts:
        err = _validate_string_sequence(message["texts"], label="texts", max_items=MAX_EMBED_BATCH)
        if err is not None:
            return err

    if "pooling" in message and message["pooling"] is not None:
        raw_pooling = message["pooling"]
        if not isinstance(raw_pooling, str) or raw_pooling not in ALLOWED_POOLING_MODES:
            return f"invalid pooling: {raw_pooling!r}"

    if "normalize" in message and message["normalize"] is not None:
        if not isinstance(message["normalize"], bool):
            return f"invalid normalize: {message['normalize']!r}"

    return None


def _validate_rerank_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    if "top_k" in message and message["top_k"] is not None:
        raw_top_k = message["top_k"]
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 0:
            return f"invalid top_k: {raw_top_k!r}"

    if "apply_sigmoid" in message and message["apply_sigmoid"] is not None:
        if not isinstance(message["apply_sigmoid"], bool):
            return f"invalid apply_sigmoid: {message['apply_sigmoid']!r}"

    if "mode" in message and message["mode"] is not None:
        raw_mode = message["mode"]
        if not isinstance(raw_mode, str) or raw_mode not in ALLOWED_RERANK_MODES:
            return f"invalid rerank mode: {raw_mode!r}"

    if "query" in message and message["query"] is not None:
        if not isinstance(message["query"], str):
            return f"invalid query: expected str, got {type(message['query']).__name__}"

    docs = message.get("documents", message.get("texts"))
    if docs is not None:
        err = _validate_string_sequence(docs, label="documents", max_items=MAX_RERANK_CANDIDATES, allow_empty=True)
        if err is not None:
            return err

    if "pair_input_ids" in message and message["pair_input_ids"] is not None:
        err = _validate_token_id_matrix(
            message["pair_input_ids"], label="pair_input_ids", max_batch=MAX_RERANK_CANDIDATES
        )
        if err is not None:
            return err

    has_any_input = any(
        message.get(key) is not None
        for key in ("pair_input_ids", "logits", "query_embedding", "documents", "texts")
    )
    if not has_any_input:
        return "rerank requires 'documents', 'pair_input_ids', 'logits', or 'query_embedding'"

    return None


def _validate_audio_codec_params(message: Mapping[str, Any]) -> str | None:
    _, req_err = _extract_request_id(message)
    if req_err is not None:
        return req_err

    raw_action = message.get("action")
    if raw_action is None:
        action = "decode" if message.get("tokens") is not None else "list"
    else:
        if not isinstance(raw_action, str) or raw_action not in ALLOWED_AUDIO_CODEC_ACTIONS:
            return f"invalid audio_codec action: {raw_action!r}"
        action = raw_action

    if "codec" in message and message["codec"] is not None:
        raw_codec = message["codec"]
        if not isinstance(raw_codec, str) or not raw_codec.strip():
            return f"invalid codec: {raw_codec!r}"

    if action == "spec" and message.get("codec") is None:
        return "audio_codec spec requires 'codec'"

    if action in ("align", "decode") and message.get("tokens") is None:
        return f"audio_codec {action} requires 'tokens'"

    if "scale_ratios" in message and message["scale_ratios"] is not None:
        raw_ratios = message["scale_ratios"]
        if isinstance(raw_ratios, (str, bytes)) or not isinstance(raw_ratios, Sequence):
            return f"invalid scale_ratios: {raw_ratios!r}"
        ratios_seq = cast(Sequence[Any], raw_ratios)
        if len(ratios_seq) == 0:
            return f"invalid scale_ratios: {raw_ratios!r}"
        if not all(_is_int_token(r) and int(r) > 0 for r in ratios_seq):
            return f"invalid scale_ratios: {raw_ratios!r}"

    if "weights" in message and message["weights"] is not None:
        raw_weights = message["weights"]
        if isinstance(raw_weights, (str, bytes)) or not isinstance(raw_weights, (Sequence, np.ndarray)):
            return f"invalid weights: {raw_weights!r}"

    return None


def _validate_handler_response(response: object, command: str) -> RpcResponse:
    if not isinstance(response, dict):
        raise TypeError(f"worker RPC handler for {command!r} must return dict, got {type(response).__name__}")
    return cast(RpcResponse, response)


def _empty_handlers() -> dict[str, RpcHandler]:
    return {}

__all__ = [
    "ALLOWED_AUDIO_CODEC_ACTIONS",
    "ALLOWED_COMMANDS",
    "ALLOWED_POOLING_MODES",
    "ALLOWED_RERANK_MODES",
    "MAX_EMBED_BATCH",
    "MAX_ERROR_TEXT_LEN",
    "MAX_MESSAGE_KEYS",
    "MAX_MODEL_ID_LEN",
    "MAX_RERANK_CANDIDATES",
    "MAX_THREADS",
    "RpcHandler",
    "RpcResponse",
    "_empty_handlers",
    "_error_response",
    "_extract_request_id",
    "_is_int_token",
    "_sanitize_model_id",
    "_validate_audio_codec_params",
    "_validate_embed_params",
    "_validate_handler_response",
    "_validate_optional_generate_params",
    "_validate_optional_threads_param",
    "_validate_rerank_params",
    "_validate_string_sequence",
    "_validate_token_id_matrix",
]
