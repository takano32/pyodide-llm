"""Pure metadata, override, shard-name, and tokenizer-candidate helpers for convert.conduct."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from typing import Any, NamedTuple

# The tokenizers of a model that names none, in the order they are tried: the first that is there and that the
# converter can read.
TOKENIZERS = ("tokenizer.json", "tokenizer.model", "spiece.model")


class Lost(Exception):
    """A file that is needed is not there: (where, name)."""


class Another(Exception):
    """This is not that kind of source: the next row of SOURCES is tried. reason: what stands where no row takes it."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class Weights(NamedTuple):
    """What a row of SOURCES found: the safetensors-like header (text) and where its tensors begin, as Conversion()
    takes them; the streams to feed, one after another: (name, begin, end); before and total: see "stream" above.
    conversion: made already, where the head held the configuration and the vocabulary as well (a GGUF alone).
    ahead: the bytes of the file from base on that are in hand already (T374.3: they came with the head), which the
    conversion is fed before any stream; the first stream begins where they end, and before counts them."""
    header: Any
    base: int
    streams: list
    before: int
    total: int
    conversion: Any = None
    ahead: Any = b""


class Source(NamedTuple):
    """A kind of source. takes(hf): whether the model as it is listed may be of this kind, before anything is asked.
    opened(hf, config, make): a generator that asks for the head of the weights and returns Weights, or raises
    Another where what was answered says it is not this kind. alone: nothing but the weights is asked for (config
    is None then)."""
    title: str
    takes: Callable
    opened: Callable
    alone: bool = False


def vocabulary_of(hf):
    return hf.get("vocabulary") or None


OVERRIDES = {"max_position_embeddings": "count", "rope_scaling_factor": "number", "eos_token_id": "tokens"}


def integral(value):
    return isinstance(value, int) and not isinstance(value, bool)


OVERRIDDEN = {
    "count": lambda value: integral(value) and value > 0,
    "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0,
    "tokens": lambda value: (integral(value) and value >= 0) or (
        isinstance(value, list) and bool(value) and all(integral(one) and one >= 0 for one in value)
    ),
}


def overridden(config, overrides):
    """config.json's text with what an entry of the list sets over it (T684), once, before anything reads it."""
    if not overrides:
        return config
    for key, value in overrides.items():
        if key not in OVERRIDES:
            raise ValueError(
                f"The list sets {key} over config.json, which is not one of the keys it may set "
                f"({', '.join(OVERRIDES)})."
            )
        if not OVERRIDDEN[OVERRIDES[key]](value):
            raise ValueError(f"The list sets {key} over config.json to {value!r}, which is not a {OVERRIDES[key]}.")
    try:
        original = json.loads(config)
    except ValueError:
        raise ValueError("config.json is not JSON.") from None
    if not isinstance(original, dict):
        raise ValueError("config.json is not the configuration of a model.")
    return json.dumps({**original, **overrides})


def place_of(hf):
    """Where config.json, the tokenizer and the template are: the original's repository, where the model names one."""
    return "vocabulary" if vocabulary_of(hf) else "weights"


def is_gguf(hf):
    w = hf["weights"]
    if isinstance(w, (list, tuple)):
        return len(w) > 0 and all(str(item).lower().endswith(".gguf") for item in w)
    return str(w).lower().endswith(".gguf")


SPLIT_GGUF_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def split_gguf_names(name):
    """T841.2/T878.1: return ordered shard filenames for explicit list weights: [...] or *-00001-of-0000N.gguf (N >= 2)."""
    if isinstance(name, (list, tuple)):
        items = [str(item) for item in name]
        return items if len(items) >= 2 else None
    m = SPLIT_GGUF_RE.match(str(name))
    if not m:
        return None
    prefix, _part, total_s = m.group(1), int(m.group(2)), int(m.group(3))
    if total_s < 2:
        return None
    return [f"{prefix}-{i:05d}-of-{total_s:05d}.gguf" for i in range(1, total_s + 1)]


def shards_of(index):
    """The files model.safetensors.index.json names, in the order of their names (T105)."""
    try:
        names = json.loads(index)["weight_map"].values()
    except (ValueError, TypeError, KeyError, AttributeError):
        return []
    return sorted({name for name in names if isinstance(name, str)}, key=lambda name: name.encode("utf-16-be", "surrogatepass"))


def says_a_template(tokenizer_config):
    """Whether tokenizer_config.json has a chat template (as the worker told: whatever JavaScript calls true)."""
    def no_json(constant):
        raise ValueError(constant)

    try:
        template = json.loads(tokenizer_config, parse_constant=no_json).get("chat_template")
    except (ValueError, AttributeError, TypeError):
        return False
    return template is not None and template is not False and template != 0 and template != ""


def candidates_of(hf):
    named = (vocabulary_of(hf) or {}).get("tokenizer") or hf.get("tokenizer")
    return [named] if isinstance(named, str) else list(named or TOKENIZERS)


DEFAULT_PROGRESS_INTERVAL_S = 0.25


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
        if isinstance(min_interval_s, bool) or not isinstance(min_interval_s, (int, float)) or not math.isfinite(min_interval_s) or min_interval_s < 0:
            raise ValueError(f"min_interval_s must be a finite number >= 0, got {min_interval_s!r}")
        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)) or not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError(f"min_delta must be a finite number >= 0, got {min_delta!r}")
        self.min_interval_s = float(min_interval_s)
        self.min_delta = float(min_delta)
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._last_emit: float | None = None
        self._last_progress: float | None = None
        self._completed_emitted = False
        self.emitted_count = 0
        self.suppressed_count = 0

    def should_emit(self, progress: float | None = None, *, force: bool = False) -> bool:
        now = float(self._clock())
        is_completion = progress is not None and progress >= 1.0
        if force:
            return self._record_emit(now, progress, is_completion)
        if self._last_emit is None:
            return self._record_emit(now, progress, is_completion)
        if is_completion and not self._completed_emitted:
            return self._record_emit(now, progress, True)
        if is_completion and self._completed_emitted and self.min_interval_s > 0:
            self.suppressed_count += 1
            return False
        if self.min_interval_s > 0 and (now - self._last_emit) < self.min_interval_s:
            self.suppressed_count += 1
            return False
        if (
            self.min_delta > 0
            and progress is not None
            and self._last_progress is not None
            and abs(progress - self._last_progress) < self.min_delta
        ):
            self.suppressed_count += 1
            return False
        return self._record_emit(now, progress, is_completion)

    def _record_emit(self, now: float, progress: float | None, is_completion: bool) -> bool:
        self._last_emit = now
        if progress is not None:
            self._last_progress = progress
        if is_completion:
            self._completed_emitted = True
        self.emitted_count += 1
        return True

    def call(self, fn: Callable[..., Any], *args: Any, progress: float | None = None, force: bool = False, **kwargs: Any) -> bool:
        if not self.should_emit(progress, force=force):
            return False
        fn(*args, **kwargs)
        return True
