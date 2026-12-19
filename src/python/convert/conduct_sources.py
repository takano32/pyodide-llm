"""Pure metadata, override, shard-name, and tokenizer-candidate helpers for convert.conduct."""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final, NamedTuple, TypeGuard, cast
from urllib.parse import urlsplit

from convert.gguf_split import (
    MAX_GGUF_SPLIT_COUNT,
    expected_split_filenames,
    parse_split_filename,
    validate_split_filenames,
)
from convert.gguf_split import (
    SPLIT_GGUF_RE as SPLIT_GGUF_RE,
)

# The tokenizers of a model that names none, in the order they are tried: the first that is there and that the
# converter can read.
TOKENIZERS: Final[tuple[str, ...]] = ("tokenizer.json", "tokenizer.model", "spiece.model")

# Upper bound for split GGUF shard expansion to prevent memory exhaustion on malformed filenames.
MAX_GGUF_SHARDS: Final[int] = MAX_GGUF_SPLIT_COUNT

ALLOWED_URL_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})

_HEADER_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _has_control_chars(text: str) -> bool:
    return any(ch in text for ch in ("\x00", "\r", "\n"))


def _is_safe_shard_name(name: str) -> bool:
    if not name or not name.strip() or _has_control_chars(name):
        return False
    if name.startswith(("/", "\\")):
        return False
    return ".." not in name.replace("\\", "/").split("/")


def _coerce_path_str(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, os.PathLike):
        raw: str | bytes = os.fspath(cast(os.PathLike[Any], value))
        return raw if isinstance(raw, str) else None
    return None


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(constant)


def _decode_json_text(raw: object) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            return bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Input is not valid UTF-8 JSON.") from exc
    raise ValueError("Input is not JSON text.")


def validate_source_url(url: object) -> str:
    """Validate and normalize an HTTP(S) source URL, rejecting malformed schemes, hosts, or control chars."""
    if not isinstance(url, str):
        raise ValueError(f"Source URL must be a string, got {type(url).__name__}.")
    if _has_control_chars(url):
        raise ValueError("Source URL must not contain control characters.")
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("Source URL must not be empty.")
    try:
        parts = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError(f"Malformed source URL: {exc}") from exc
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        raise ValueError(f"Unsupported URL scheme {parts.scheme!r}; expected http or https.")
    if not parts.hostname:
        raise ValueError("Source URL must include a valid host.")
    return cleaned


def validate_header_map(headers: object) -> dict[str, str]:
    """Validate an HTTP header mapping, rejecting invalid names/values and CRLF/NUL injection."""
    if headers is None:
        return {}
    if not isinstance(headers, Mapping):
        raise ValueError(f"Headers must be a mapping, got {type(headers).__name__}.")
    validated: dict[str, str] = {}
    for raw_key, raw_val in cast(Mapping[Any, Any], headers).items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"Header name must be a non-empty string, got {raw_key!r}.")
        if _has_control_chars(raw_key) or not _HEADER_NAME_RE.match(raw_key):
            raise ValueError(f"Malformed HTTP header name: {raw_key!r}.")
        if not isinstance(raw_val, str):
            raise ValueError(f"Header {raw_key!r} value must be a string, got {type(raw_val).__name__}.")
        if _has_control_chars(raw_val):
            raise ValueError(f"Header {raw_key!r} value must not contain control characters.")
        validated[raw_key] = raw_val
    return validated


def validate_source_entry(hf: object) -> dict[str, Any]:
    """Validate a model source descriptor mapping before conversion orchestration."""
    if not isinstance(hf, Mapping):
        raise ValueError(f"Source entry must be a mapping, got {type(hf).__name__}.")
    hf_map = cast(Mapping[str, Any], hf)
    weights = hf_map.get("weights")
    if isinstance(weights, (list, tuple)):
        weights_seq = cast(list[Any] | tuple[Any, ...], weights)
        if not weights_seq:
            raise ValueError("Source entry 'weights' sequence must not be empty.")
        for item in weights_seq:
            coerced = _coerce_path_str(item)
            if coerced is None or not coerced.strip() or _has_control_chars(coerced):
                raise ValueError(f"Malformed weights entry in source: {item!r}.")
    else:
        coerced = _coerce_path_str(weights)
        if coerced is None or not coerced.strip() or _has_control_chars(coerced):
            raise ValueError(f"Source entry must provide non-empty 'weights', got {weights!r}.")

    for url_field in ("url", "base_url"):
        if url_field in hf_map and hf_map[url_field] is not None:
            validate_source_url(hf_map[url_field])

    if "headers" in hf_map and hf_map["headers"] is not None:
        validate_header_map(hf_map["headers"])

    return dict(hf_map)


class Lost(Exception):
    """A file that is needed is not there: (where, name)."""


class Another(Exception):
    """This is not that kind of source: the next row of SOURCES is tried. reason: what stands where no row takes it."""

    def __init__(self, reason: BaseException | None) -> None:
        super().__init__(reason)
        self.reason: BaseException | None = reason


class Weights(NamedTuple):
    """What a row of SOURCES found: the safetensors-like header (text) and where its tensors begin, as Conversion()
    takes them; the streams to feed, one after another: (name, begin, end); before and total: see "stream" above.
    conversion: made already, where the head held the configuration and the vocabulary as well (a GGUF alone).
    ahead: the bytes of the file from base on that are in hand already (T374.3: they came with the head), which the
    conversion is fed before any stream; the first stream begins where they end, and before counts them."""

    header: str | bytes | Mapping[str, Any] | None
    base: int
    streams: list[tuple[str, int, int]]
    before: int
    total: int
    conversion: Any = None
    ahead: bytes | bytearray | memoryview = b""
    stream_aheads: tuple[bytes | bytearray | memoryview, ...] = ()


class Source(NamedTuple):
    """A kind of source. takes(hf): whether the model as it is listed may be of this kind, before anything is asked.
    opened(hf, config, make): a generator that asks for the head of the weights and returns Weights, or raises
    Another where what was answered says it is not this kind. alone: nothing but the weights is asked for (config
    is None then)."""

    title: str
    takes: Callable[[Mapping[str, Any]], bool]
    opened: Callable[..., Any]
    alone: bool = False


def vocabulary_of(hf: Mapping[str, Any] | None) -> Any:
    if not isinstance(hf, Mapping):
        return None
    vocab = hf.get("vocabulary")
    if isinstance(vocab, str):
        return vocab.strip() or None
    return vocab or None


OVERRIDES: Final[dict[str, str]] = {
    "max_position_embeddings": "count",
    "rope_scaling_factor": "number",
    "eos_token_id": "tokens",
    "tie_word_embeddings": "boolean",
}


def integral(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _valid_count(value: object) -> bool:
    return integral(value) and value > 0


def _valid_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _valid_tokens(value: object) -> bool:
    if integral(value) and value >= 0:
        return True
    if not isinstance(value, list):
        return False
    items = cast(list[Any], value)
    return bool(items) and all(integral(one) and one >= 0 for one in items)


def _valid_boolean(value: object) -> bool:
    return isinstance(value, bool)


OVERRIDDEN: Final[dict[str, Callable[[object], bool]]] = {
    "count": _valid_count,
    "number": _valid_number,
    "tokens": _valid_tokens,
    "boolean": _valid_boolean,
}


def overridden(config: str | bytes | bytearray | None, overrides: Mapping[str, Any] | None) -> str | None:
    """config.json's text with what an entry of the list sets over it (T684), once, before anything reads it."""
    if not overrides:
        if config is None:
            return None
        if isinstance(config, (bytes, bytearray)):
            return _decode_json_text(config)
        if not isinstance(cast(object, config), str):
            raise ValueError("config.json is not JSON.")
        return config
    if not isinstance(cast(object, overrides), Mapping):
        raise ValueError(f"overrides must be a mapping, got {type(overrides).__name__}.")
    for key, value in overrides.items():
        if key not in OVERRIDES:
            raise ValueError(
                f"The list sets {key} over config.json, which is not one of the keys it may set "
                f"({', '.join(OVERRIDES)})."
            )
        if not OVERRIDDEN[OVERRIDES[key]](value):
            raise ValueError(f"The list sets {key} over config.json to {value!r}, which is not a {OVERRIDES[key]}.")
    try:
        text = _decode_json_text(config)
        original = json.loads(text, parse_constant=_reject_json_constant)
    except (ValueError, TypeError):
        raise ValueError("config.json is not JSON.") from None
    if not isinstance(original, dict):
        raise ValueError("config.json is not the configuration of a model.")
    return json.dumps({**original, **overrides})


def place_of(hf: Mapping[str, Any] | None) -> str:
    """Where config.json, the tokenizer and the template are: the original's repository, where the model names one."""
    return "vocabulary" if vocabulary_of(hf) else "weights"


def _is_gguf_filename(item: object) -> bool:
    coerced = _coerce_path_str(item)
    if coerced is None or _has_control_chars(coerced):
        return False
    cleaned = coerced.strip()
    if not cleaned.lower().endswith(".gguf"):
        return False
    basename = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    return len(basename) > len(".gguf")


def is_gguf(hf: Mapping[str, Any] | None) -> bool:
    if not isinstance(hf, Mapping):
        return False
    w = hf.get("weights")
    if isinstance(w, (list, tuple)):
        w_seq = cast(list[Any] | tuple[Any, ...], w)
        return len(w_seq) > 0 and all(_is_gguf_filename(item) for item in w_seq)
    return _is_gguf_filename(w)


def split_gguf_names(name: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | None) -> list[str] | None:
    """T841.2/T878.1/T3137.2.1: return ordered shard filenames for explicit list weights: [...] or *-00001-of-0000N.gguf (N >= 2)."""
    if isinstance(name, (list, tuple)):
        items: list[str] = []
        for item in name:
            coerced = _coerce_path_str(item)
            if coerced is None or not coerced.strip() or _has_control_chars(coerced):
                return None
            items.append(coerced)
        if len(items) == 1:
            return split_gguf_names(items[0])
        if len(items) < 2:
            return None
        try:
            parsed_items = [parse_split_filename(item) for item in items]
        except ValueError:
            return items
        if all(parsed is not None for parsed in parsed_items):
            try:
                return validate_split_filenames(items, require_order=False)
            except ValueError:
                return items
        return items
    coerced_name = _coerce_path_str(name)
    if coerced_name is None or _has_control_chars(coerced_name):
        return None
    try:
        parsed = parse_split_filename(coerced_name)
    except ValueError:
        return None
    if parsed is None or parsed.split_count < 2:
        return None
    return expected_split_filenames(coerced_name)


def shards_of(index: str | bytes | bytearray | None) -> list[str]:
    """The files model.safetensors.index.json names, in the order of their names (T105)."""
    try:
        text = _decode_json_text(index)
        parsed = json.loads(text, parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            return []
        weight_map = cast(dict[str, Any], parsed).get("weight_map")
        if not isinstance(weight_map, dict):
            return []
        names = cast(dict[str, Any], weight_map).values()
    except (ValueError, TypeError, KeyError, AttributeError):
        return []
    return sorted(
        {name for name in names if isinstance(name, str) and _is_safe_shard_name(name)},
        key=lambda name: name.encode("utf-16-be", "surrogatepass"),
    )


def says_a_template(tokenizer_config: str | bytes | bytearray | None) -> bool:
    """Whether tokenizer_config.json has a chat template (as the worker told: whatever JavaScript calls true)."""
    try:
        text = _decode_json_text(tokenizer_config)
        parsed = json.loads(text, parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            return False
        template: Any = cast(dict[str, Any], parsed).get("chat_template")
    except (ValueError, AttributeError, TypeError):
        return False
    return bool(template is not None and template is not False and template != 0 and template != "")


def candidates_of(hf: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(hf, Mapping):
        return list(TOKENIZERS)
    vocab = vocabulary_of(hf)
    named: Any = (cast(Mapping[str, Any], vocab).get("tokenizer") if isinstance(vocab, Mapping) else None) or hf.get("tokenizer")
    if isinstance(named, str):
        cleaned = named.strip()
        if cleaned and not _has_control_chars(cleaned):
            return [cleaned]
        return list(TOKENIZERS)
    if isinstance(named, (list, tuple)):
        cleaned_list = [
            item.strip()
            for item in cast(list[Any] | tuple[Any, ...], named)
            if isinstance(item, str) and item.strip() and not _has_control_chars(item)
        ]
        if cleaned_list:
            return cleaned_list
    return list(TOKENIZERS)


DEFAULT_PROGRESS_INTERVAL_S: Final[float] = 0.25


def _validate_finite_number(value: object, name: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        qualifier = " >= 0" if non_negative else ""
        raise ValueError(f"{name} must be a finite number{qualifier}, got {value!r}")
    numeric = float(value)
    if non_negative and numeric < 0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return numeric


class ProgressThrottle:
    """Rate-limiter for conversion progress / state callbacks (T1143).

    Prevents dense chunk bursts from flooding postMessage or Pyodide FFI bridges while
    guaranteeing delivery of the first update and the completion (progress >= 1.0) edge.
    """

    def __init__(
        self,
        min_interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
        *,
        min_delta: float = 0.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.min_interval_s: float = _validate_finite_number(min_interval_s, "min_interval_s", non_negative=True)
        self.min_delta: float = _validate_finite_number(min_delta, "min_delta", non_negative=True)
        if clock is not None and not callable(clock):
            raise TypeError(f"clock must be callable or None, got {type(clock).__name__}")
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._last_emit: float | None = None
        self._last_progress: float | None = None
        self._completed_emitted: bool = False
        self.emitted_count: int = 0
        self.suppressed_count: int = 0

    def should_emit(self, progress: float | None = None, *, force: bool = False) -> bool:
        now = _validate_finite_number(self._clock(), "clock()")
        validated_progress = (
            _validate_finite_number(progress, "progress") if progress is not None else None
        )
        is_completion = validated_progress is not None and validated_progress >= 1.0
        if force:
            return self._record_emit(now, validated_progress, is_completion)
        if self._last_emit is None:
            return self._record_emit(now, validated_progress, is_completion)
        if is_completion and not self._completed_emitted:
            return self._record_emit(now, validated_progress, True)
        if is_completion and self._completed_emitted and self.min_interval_s > 0:
            self.suppressed_count += 1
            return False
        if self.min_interval_s > 0 and (now - self._last_emit) < self.min_interval_s:
            self.suppressed_count += 1
            return False
        if (
            self.min_delta > 0
            and validated_progress is not None
            and self._last_progress is not None
            and abs(validated_progress - self._last_progress) < self.min_delta
        ):
            self.suppressed_count += 1
            return False
        return self._record_emit(now, validated_progress, is_completion)

    def _record_emit(self, now: float, progress: float | None, is_completion: bool) -> bool:
        self._last_emit = now
        if progress is not None:
            self._last_progress = progress
        if is_completion:
            self._completed_emitted = True
        self.emitted_count += 1
        return True

    def call(
        self,
        fn: Callable[..., Any],
        *args: Any,
        progress: float | None = None,
        force: bool = False,
        **kwargs: Any,
    ) -> bool:
        if not callable(fn):
            raise TypeError(f"fn must be callable, got {type(fn).__name__}")
        if not self.should_emit(progress, force=force):
            return False
        fn(*args, **kwargs)
        return True
