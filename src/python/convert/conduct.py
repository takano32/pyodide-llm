"""HF/GGUF fetchers and shard orchestrators (re-exports source primitives)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from typing import Any, Final, cast

from convert.conduct_sources import (
    DEFAULT_PROGRESS_INTERVAL_S,
    OVERRIDDEN,
    OVERRIDES,
    SPLIT_GGUF_RE,
    TOKENIZERS,
    Another,
    Lost,
    ProgressThrottle,
    Source,
    Weights,
    candidates_of,
    integral,
    is_gguf,
    overridden,
    place_of,
    says_a_template,
    shards_of,
    split_gguf_names,
    vocabulary_of,
)
from convert.config import normalize
from convert.conversion import Conversion
from convert.gguf import (
    Incomplete,
    attn_factor_taken,
    gguf_agrees,
    gguf_model,
    gguf_read,
    gguf_weights,
    merge_split_gguf_headers,
    parse_split_filename,
    rope_freqs_values,
    validate_split_filenames,
)
from convert.mlx import is_mlx_quantized, mlx_to_safetensors_bytes, resolve_mlx_quant_params
from convert.readers import MAX_SAFETENSORS_HEADER_BYTES, check_safetensors_header_size
from convert.sources import joined_shards
from convert.tokenizer import Later, Only

__all__ = [
    "AHEAD",
    "GGUF_GROWS",
    "GGUF_HEAD",
    "GGUF_PIECES",
    "HEAD",
    "DEFAULT_ETA_ALPHA",
    "DEFAULT_ETA_MIN_DT_S",
    "DEFAULT_PROGRESS_INTERVAL_S",
    "EtaSmoother",
    "OVERRIDDEN",
    "OVERRIDES",
    "SOURCES",
    "SPLIT_GGUF_RE",
    "Source",
    "TOKENIZERS",
    "Another",
    "Lost",
    "ProgressThrottle",
    "Weights",
    "beginning",
    "candidates_of",
    "conduct",
    "gguf_alone",
    "gguf_head",
    "gguf_shards",
    "gguf_with_vocabulary",
    "indexed",
    "integral",
    "is_gguf",
    "joined",
    "needed",
    "one_file",
    "opened",
    "overridden",
    "place_of",
    "safetensors_head",
    "says_a_template",
    "several",
    "shards_of",
    "split_gguf_names",
    "tokenized",
    "vocabulary_of",
    "weights_after_head",
    "whole",
]

# how much of a file's beginning is asked for first: the JSON header of a safetensors file is a few dozen kilobytes
HEAD = 512 * 1024
# a GGUF's head holds its vocabulary, a few megabytes: asked for in pieces that grow until the converter reads all of it
GGUF_HEAD, GGUF_GROWS = 4 * HEAD, 4
# and no more pieces than this (the last would end past any file: the bound is for an answerer that says a size its
# file has not)
GGUF_PIECES = 16
# the tensors that came with a head go to the conversion in pieces no larger than the first part of a stream (the
# worker's is 8 MiB): what converting a piece takes of the memory is what a part takes
AHEAD = 16 * HEAD



DEFAULT_ETA_ALPHA: Final[float] = 0.25
DEFAULT_ETA_MIN_DT_S: Final[float] = 1e-6
_MIN_EFFECTIVE_RATE: Final[float] = 1e-12


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


class EtaSmoother:
    """Exponential moving average (EMA) throughput/ETA smoother for conversion progress (T1599).

    Smooths instantaneous throughput spikes and dips via:
        ema_rate = alpha * (delta_done / delta_t) + (1 - alpha) * ema_rate
        eta_seconds = max(0.0, total - done) / ema_rate
    """

    def __init__(
        self,
        alpha: float = DEFAULT_ETA_ALPHA,
        *,
        min_dt_s: float = DEFAULT_ETA_MIN_DT_S,
        max_eta_s: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not _is_finite_real(alpha) or not (0.0 < float(alpha) <= 1.0):
            raise ValueError(f"alpha must be a finite number in (0, 1], got {alpha!r}.")
        if not _is_finite_real(min_dt_s) or float(min_dt_s) <= 0.0:
            raise ValueError(f"min_dt_s must be a positive finite number, got {min_dt_s!r}.")
        if max_eta_s is not None and (not _is_finite_real(max_eta_s) or float(max_eta_s) <= 0.0):
            raise ValueError(f"max_eta_s must be None or a positive finite number, got {max_eta_s!r}.")
        self._alpha: float = float(alpha)
        self._min_dt_s: float = float(min_dt_s)
        self._max_eta_s: float | None = None if max_eta_s is None else float(max_eta_s)
        self._clock: Callable[[], float] = time.monotonic if clock is None else clock
        self._last_done: float | None = None
        self._last_time: float | None = None
        self._ema_rate: float | None = None
        self._last_eta: float | None = None

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def smoothed_rate(self) -> float | None:
        return self._ema_rate

    @property
    def eta_seconds(self) -> float | None:
        return self._last_eta

    def reset(self) -> None:
        """Reset all accumulated progress and rate history."""
        self._last_done = None
        self._last_time = None
        self._ema_rate = None
        self._last_eta = None

    def _compute_eta(self, remaining: float) -> float | None:
        if remaining <= 0.0:
            return 0.0
        if self._ema_rate is None or self._ema_rate <= _MIN_EFFECTIVE_RATE:
            return None
        eta = remaining / self._ema_rate
        if not math.isfinite(eta):
            return self._max_eta_s
        if self._max_eta_s is not None and eta > self._max_eta_s:
            return self._max_eta_s
        return eta

    def update(self, done: float, total: float, *, now: float | None = None) -> float | None:
        """Record a progress observation and return the smoothed ETA in seconds (or None if unknown)."""
        t = self._clock() if now is None else now
        if not (_is_finite_real(done) and _is_finite_real(total) and _is_finite_real(t)):
            return self._last_eta

        done_f = max(0.0, float(done))
        total_f = float(total)
        t_f = float(t)

        if total_f <= 0.0:
            self._last_eta = None
            return None

        if done_f >= total_f:
            self._last_done = done_f
            self._last_time = t_f
            self._last_eta = 0.0
            return 0.0

        if self._last_time is None or self._last_done is None:
            self._last_done = done_f
            self._last_time = t_f
            self._last_eta = None
            return None

        dt = t_f - self._last_time
        ddone = done_f - self._last_done

        if dt < 0.0:
            # Clock moved backwards: resync baseline without corrupting smoothed rate.
            self._last_done = done_f
            self._last_time = t_f
            self._last_eta = self._compute_eta(total_f - done_f)
            return self._last_eta

        if dt < self._min_dt_s:
            # Tiny/zero elapsed interval: keep baseline so progress accumulates cleanly.
            self._last_eta = self._compute_eta(total_f - done_f)
            return self._last_eta

        if ddone > 0.0:
            inst_rate = ddone / dt
            if self._ema_rate is None:
                self._ema_rate = inst_rate
            else:
                self._ema_rate = self._alpha * inst_rate + (1.0 - self._alpha) * self._ema_rate
            self._last_done = done_f
            self._last_time = t_f
        elif ddone == 0.0:
            # Stalled interval: decay EMA rate toward 0 so ETA rises smoothly instead of dividing by 0.
            if self._ema_rate is not None:
                self._ema_rate = (1.0 - self._alpha) * self._ema_rate
                if self._ema_rate <= _MIN_EFFECTIVE_RATE:
                    self._ema_rate = 0.0
            self._last_time = t_f
        else:
            # Negative progress delta: resync baseline without poisoning rate.
            self._last_done = done_f
            self._last_time = t_f

        self._last_eta = self._compute_eta(total_f - done_f)
        return self._last_eta


def needed(request: tuple[Any, ...]) -> Generator[Any, Any, Any]:
    """The answer to a request for a file there must be."""
    answer = yield request
    if answer is None:
        raise Lost(request[1], request[2])
    return answer


def beginning(where: str, name: str, end: int) -> Generator[Any, Any, tuple[Any, int]]:
    """(the first end bytes of a file, the size of the whole file)."""
    data, size = yield from needed(("range", where, name, 0, end))
    if not size or size != size:  # (None, 0, or the NaN JavaScript makes of a header that is not there)
        size = yield ("size", where, name)
    return data, int(size)


def joined(data: bytes | bytearray | memoryview[Any], more: Any) -> bytearray:
    """data with more after it, in one bytearray made at its full size."""
    javascript = hasattr(more, "assign_to")
    out = bytearray(len(data) + (more.length if javascript else len(more)))
    out[:len(data)] = data
    if javascript:
        more.assign_to(memoryview(out)[len(data):])
    else:
        out[len(data):] = more
    return out


def whole(data: Any) -> bytearray:
    return joined(b"", data)


def _safetensors_head_with_data(name: str, *, max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES) -> Generator[Any, Any, tuple[str, int, int, bytearray]]:
    """T419/T3137.2.2: (JSON header, tensor base, file size, prefetched head bytes) without discarding tail bytes."""
    data, size = yield from beginning("weights", name, HEAD)
    data = whole(data)
    length = int.from_bytes(data[:8], "little") if len(data) >= 8 else -1
    try:
        check_safetensors_header_size(length, max_bytes=max_header_bytes)
    except ValueError:
        raise ValueError("This is not a safetensors file.") from None
    base = 8 + length
    if len(data) < min(base, size):
        data = joined(data, (yield from needed(("range", "weights", name, len(data), base)))[0])
    return data[8:base].decode("utf-8", "replace"), base, size, data


def safetensors_head(name: str, *, max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES) -> Generator[Any, Any, tuple[str, int, int]]:
    """(the JSON header of a safetensors file, where its tensors begin, the size of the file)."""
    header, base, size, _ = yield from _safetensors_head_with_data(name, max_header_bytes=max_header_bytes)
    return header, base, size


def gguf_head(name: str, read: Callable[[bytearray], Any]) -> Generator[Any, Any, tuple[Any, bytearray, int]]:
    """(read(head) of a GGUF's beginning, that beginning, the size of the file)."""
    want = GGUF_HEAD
    data, size = yield from beginning("weights", name, want)
    data = whole(data)
    for _ in range(GGUF_PIECES):
        try:
            return read(data), data, size
        except Incomplete:
            if want >= size and len(data) >= size:
                raise
        want *= GGUF_GROWS
        data = joined(data, (yield from needed(("range", "weights", name, len(data), want)))[0])
    raise Incomplete()


def weights_after_head(name: str, header: str | None, base: int, data: bytearray | bytes, size: int, conversion: Any = None) -> Weights:
    """The Weights of one GGUF whose beginning (data) is in hand."""
    held = min(len(data), size)
    at = max(held, base)
    return Weights(header, base, [(name, at, max(at, size))], at, max(at, size), conversion, memoryview(data)[base:held])


def gguf_shards(names: Iterable[Any], config: str | None = None, make: Mapping[str, Any] | None = None) -> Generator[Any, Any, Weights]:
    """T841.2/T3137.2.1: validate, order, and read all split GGUF shard headers via gguf_split, merging tensor tables with cumulative data offsets."""
    shard_names = [str(name) for name in names]
    if not shard_names:
        raise ValueError("Split GGUF shard filename list must not be empty.")
    parsed_names = [parse_split_filename(name) for name in shard_names]
    if any(p is not None for p in parsed_names):
        if not all(p is not None for p in parsed_names):
            bad = [name for name, p in zip(shard_names, parsed_names, strict=True) if p is None]
            raise ValueError(f"Mixed split and non-split GGUF filenames: {', '.join(bad)}.")
        ordered_names = validate_split_filenames(shard_names, require_order=False)
    else:
        ordered_names = shard_names

    raw_shards: list[tuple[str, Any, bytearray, int]] = []
    for shard_name in ordered_names:
        parsed, data, size = yield from gguf_head(shard_name, gguf_read)
        raw_shards.append((shard_name, parsed, data, size))

    merged = merge_split_gguf_headers(
        [parsed for _, parsed, _, _ in raw_shards],
        filenames=[shard_name for shard_name, _, _, _ in raw_shards],
        require_order=False,
    )
    by_name = {shard_name: (data, size) for shard_name, _, data, size in raw_shards}
    shard_offsets: list[int] = []
    ordered_io: list[tuple[str, int, bytearray, int]] = []
    cursor = 0
    for shard in merged.shards:
        if shard.filename is None:
            raise RuntimeError("Merged GGUF shard is missing a filename")
        data, size = by_name[shard.filename]
        shard_offsets.append(cursor)
        ordered_io.append((shard.filename, shard.data_base, data, size))
        cursor += max(0, size - shard.data_base)

    merged_tensors = {
        tname: {
            "type": entry.type,
            "shape": list(entry.shape),
            "offset": entry.local_offset + shard_offsets[entry.shard_index],
        }
        for tname, entry in merged.tensors.items()
    }

    name_0, base_0, data_0, size_0 = ordered_io[0]
    metadata_0 = merged.metadata
    held_0 = min(len(data_0), size_0)
    at_0 = max(held_0, base_0)
    streams = [(name_0, at_0, max(at_0, size_0))]
    for shard_name, shard_base, _data, shard_size in ordered_io[1:]:
        streams.append((shard_name, shard_base, max(shard_base, shard_size)))
    ahead = memoryview(data_0)[base_0:held_0]
    total_bytes = len(ahead) + sum(end - begin for _, begin, end in streams)

    if config is None:
        table = rope_freqs_values(data_0, merged_tensors, base_0, metadata_0)
        conversion = Conversion.from_gguf_parts(metadata_0, merged_tensors, 0, **(make or {}), table=table)
        return Weights(None, 0, streams, len(ahead), total_bytes, conversion, ahead)
    header, own = gguf_model(metadata_0, merged_tensors, 0, rope_freqs=True)
    original = json.loads(config)
    gguf_agrees(normalize(attn_factor_taken(own, original)), normalize(original))
    return Weights(json.dumps(header), 0, streams, len(ahead), total_bytes, None, ahead)


def gguf_alone(hf: Mapping[str, Any], config: str | None, make: Mapping[str, Any]) -> Generator[Any, Any, Weights]:
    """T74/T841.2/T878.1: a GGUF (single or split shards) holds configuration and vocabulary before its tensors."""
    shards = split_gguf_names(hf["weights"])
    if shards:
        return (yield from gguf_shards(shards, config=None, make=make))
    w_raw = hf["weights"]
    single = str(cast(Sequence[Any], w_raw)[0]) if isinstance(w_raw, (list, tuple)) else str(w_raw)
    def _make_gguf(head: bytearray) -> Conversion:
        return Conversion.from_gguf(head, **make)
    conversion, data, size = yield from gguf_head(single, _make_gguf)
    return weights_after_head(single, None, conversion.base, data, size, conversion)


def gguf_with_vocabulary(hf: Mapping[str, Any], config: str | None, make: Mapping[str, Any]) -> Generator[Any, Any, Weights]:
    """T136/T841.2/T878.1: the GGUF's header as a safetensors one, once the original's config.json agrees with it."""
    shards = split_gguf_names(hf["weights"])
    if shards:
        return (yield from gguf_shards(shards, config=config, make=make))
    w_raw = hf["weights"]
    single = str(cast(Sequence[Any], w_raw)[0]) if isinstance(w_raw, (list, tuple)) else str(w_raw)
    def _read_gguf(head: bytearray) -> tuple[str, int]:
        return gguf_weights(head, config or "")
    (header, base), data, size = yield from gguf_head(single, _read_gguf)
    return weights_after_head(single, header, base, data, size)


def one_file(hf: Mapping[str, Any], config: str | None, make: Mapping[str, Any]) -> Generator[Any, Any, Weights]:
    try:
        header, base, size, data = yield from _safetensors_head_with_data(hf["weights"])
    except (Lost, ValueError) as error:
        raise Another(error) from None
    try:
        cfg = json.loads(config) if config else None
        hdr = json.loads(header) if header else None
    except Exception:
        cfg, hdr = None, None
    if is_mlx_quantized(cfg, hdr):
        bits, group_size = resolve_mlx_quant_params(cfg)
        raw = yield from needed(("bytes", "weights", hf["weights"]))
        plain = mlx_to_safetensors_bytes(raw, group_size=group_size, bits=bits)
        n = int.from_bytes(plain[:8], "little")
        plain_base = 8 + n
        plain_header = plain[8:plain_base].decode("utf-8")
        return Weights(plain_header, plain_base, [], 0, len(plain) - plain_base, ahead=plain[plain_base:])
    return weights_after_head(hf["weights"], header, base, data, size)


def several(files: Iterable[str]) -> Generator[Any, Any, Weights]:
    """T105/T419/T3137.2.2: the shards' headers joined into one virtual file, reusing prefetched head bytes."""
    heads: list[tuple[str, int, int, bytearray]] = []
    for name in files:
        head = yield from _safetensors_head_with_data(name)
        heads.append(head)
    header, lengths = joined_shards([head[0] for head in heads])
    streams: list[tuple[str, int, int]] = []
    shard_aheads: list[bytes | bytearray | memoryview[Any]] = []
    total = 0
    for name, (_, base, size, data), length in zip(files, heads, lengths, strict=False):
        data_end = base + int(length)
        held = min(len(data), size, data_end)
        at = max(held, base)
        end = max(at, data_end)
        shard_ahead = memoryview(data)[base:held] if held > base else b""
        shard_aheads.append(shard_ahead)
        streams.append((name, at, end))
        total += len(shard_ahead) + (end - at)
    first_ahead = shard_aheads[0] if shard_aheads else b""
    rest_aheads = (b"", *shard_aheads[1:]) if len(shard_aheads) > 1 else ()
    total_ahead = sum(len(a) for a in shard_aheads)
    return Weights(header, 0, streams, total_ahead, total, None, first_ahead, rest_aheads)


def indexed(hf: Mapping[str, Any], config: str | None, make: Mapping[str, Any]) -> Generator[Any, Any, Weights]:
    """A model without its one file is split over several, or published under the name of a shard (T78)."""
    index = yield ("text", "weights", f"{hf['weights']}.index.json")
    files = shards_of(index) if index else []
    if not files:
        raise Another(None)
    if len(files) == 1:
        header, base, size, data = yield from _safetensors_head_with_data(files[0])
        return weights_after_head(files[0], header, base, data, size)
    return (yield from several(files))


def _takes_gguf_alone(hf: Mapping[str, Any]) -> bool:
    return bool(is_gguf(hf) and not vocabulary_of(hf))


def _takes_gguf_with_vocab(hf: Mapping[str, Any]) -> bool:
    return bool(vocabulary_of(hf))


def _takes_safetensors(hf: Mapping[str, Any]) -> bool:
    return bool(not is_gguf(hf) and not vocabulary_of(hf))


SOURCES: tuple[Source, ...] = (
    Source("a GGUF alone", _takes_gguf_alone, gguf_alone, alone=True),
    Source("a GGUF with the vocabulary of another repository", _takes_gguf_with_vocab, gguf_with_vocabulary),
    Source("one safetensors file", _takes_safetensors, one_file),
    Source("the safetensors files its index names", _takes_safetensors, indexed),
)


def tokenized(hf: Mapping[str, Any], weights: Weights, config: str | None, make: Mapping[str, Any]) -> Generator[Any, Any, Conversion]:
    """Conversion() with the template of the model, where it publishes one, and the first tokenizer of candidates."""
    place = place_of(hf)
    tokenizer_config = (yield ("text", place, "tokenizer_config.json")) or ""
    chat_template = None if says_a_template(tokenizer_config) else (yield ("text", place, "chat_template.jinja")) or None
    refusal: Exception | None = None
    missing: Exception | None = None
    later: tuple[Any, str] | None = None

    def converted(tokenizer: Any, candidate: str, last: bool) -> Conversion:
        return Conversion(cast(Any, weights.header), weights.base, config or "", tokenizer, candidate, start=weights.base,
                          tokenizer_config=tokenizer_config, chat_template=chat_template, last=last, **make)

    for candidate in candidates_of(hf):
        tokenizer = yield ("bytes", place, candidate)
        if tokenizer is None:
            missing = missing or Lost(place, candidate)
            continue
        try:
            return converted(tokenizer, candidate, False)
        except Later:
            later = later or (tokenizer, candidate)
        except Only as error:
            text = str(error)
            clause = "(its tokenizer.model, which lacks the marks of the format, is not read in its place)"
            raise ValueError(f"{text[:-1]} {clause}." if text.endswith(".") else f"{text} {clause}") from None
        except Exception as error:
            refusal = refusal or error
    if later:
        return converted(*later, True)
    err = refusal or missing
    if err is None:
        raise RuntimeError("Conversion failed without a recorded refusal or missing-file error")
    raise err


def _open_weights(hf: Mapping[str, Any], make: Mapping[str, Any]) -> Generator[Any, Any, tuple[Conversion, Any, list[tuple[str, int, int]], list[Any], int, int]]:
    """Internal open returning (conversion, ahead, streams, stream_aheads, before, total)."""
    rows = [row for row in SOURCES if row.takes(hf)]
    config = None if rows[0].alone else (yield from needed(("text", place_of(hf), hf.get("config") or "config.json")))
    vocab_info: Mapping[str, Any] = vocabulary_of(hf) or {}
    config = overridden(config, vocab_info.get("overrides"))
    reason: BaseException | None = None
    for row in rows:
        try:
            weights = cast(Weights, (yield from row.opened(hf, config, make)))
            break
        except Another as other:
            reason = reason or other.reason
    else:
        if reason is None:
            raise RuntimeError("Weight opener loop exhausted without a recorded failure reason")
        raise reason
    conversion: Conversion = weights.conversion or (yield from tokenized(hf, weights, config, make))
    ahead = weights.ahead
    streams: list[tuple[str, int, int]] = list(weights.streams)
    raw_stream_aheads: list[Any] = list(weights.stream_aheads)
    if len(raw_stream_aheads) < len(streams):
        raw_stream_aheads.extend([b""] * (len(streams) - len(raw_stream_aheads)))
    before = weights.before
    resume = make.get("resume")
    if resume is not None:
        to_skip = max(0, int(resume["begin"]) - weights.base)
        if to_skip > 0:
            cut_ahead = min(to_skip, len(ahead))
            ahead = ahead[cut_ahead:]
            to_skip -= cut_ahead
        trimmed_streams: list[tuple[str, int, int]] = []
        trimmed_aheads: list[Any] = []
        for (name, begin, end), shard_ahead in zip(streams, raw_stream_aheads, strict=False):
            if to_skip > 0 and len(shard_ahead) > 0:
                cut_shard = min(to_skip, len(shard_ahead))
                shard_ahead = shard_ahead[cut_shard:]
                to_skip -= cut_shard
            length = end - begin
            if to_skip >= length and len(shard_ahead) == 0:
                to_skip -= length
                before += length
                continue
            if to_skip > 0:
                begin += to_skip
                before += to_skip
                to_skip = 0
            trimmed_streams.append((name, begin, end))
            trimmed_aheads.append(shard_ahead)
        streams = trimmed_streams
        raw_stream_aheads = trimmed_aheads
    return conversion, ahead, streams, raw_stream_aheads, before, weights.total


def opened(hf: Mapping[str, Any], make: Mapping[str, Any]) -> Generator[Any, Any, tuple[Conversion, list[tuple[str, int, int]], int, int]]:
    """(the conversion of a model, fed what is in hand of its tensors; the streams to feed it next; before and total)."""
    conversion, ahead, streams, _stream_aheads, before, total = yield from _open_weights(hf, make)
    for at in range(0, len(ahead), AHEAD):
        conversion.feed(ahead[at:at + AHEAD])
    return conversion, streams, before, total


_DEFAULT_OPENED = opened


def conduct(hf: Mapping[str, Any], **make: Any) -> Generator[Any, Any, None]:
    """The whole conversion of one model, as a generator of requests."""
    on_state = make.pop("on_state", None)
    on_progress = make.pop("on_progress", None)
    on_eta = make.pop("on_eta", None)
    eta_alpha = make.pop("eta_alpha", DEFAULT_ETA_ALPHA)
    progress_interval_s = make.pop("progress_interval_s", DEFAULT_PROGRESS_INTERVAL_S)
    state_interval_s = make.pop("state_interval_s", 0.0)
    progress_clock = make.pop("progress_clock", None)
    progress_throttle = (
        ProgressThrottle(progress_interval_s, clock=progress_clock) if on_progress is not None else None
    )
    eta_throttle = ProgressThrottle(progress_interval_s, clock=progress_clock) if on_eta is not None else None
    eta_smoother = EtaSmoother(alpha=eta_alpha, clock=progress_clock) if on_eta is not None else None
    state_throttle = (
        ProgressThrottle(state_interval_s, clock=progress_clock)
        if on_state is not None and state_interval_s and state_interval_s > 0
        else None
    )
    # T419/T3137.2.2: seed ETA baseline before head fetch so prefetched bytes account for transfer time.
    if eta_smoother is not None and opened is _DEFAULT_OPENED:
        eta_smoother.update(0.0, 1.0)
    try:
        if opened is _DEFAULT_OPENED:
            conversion, ahead, streams, stream_aheads, before, total = yield from _open_weights(hf, make)
        else:
            conversion, streams, before, total = yield from opened(hf, make)
            ahead = b""
            stream_aheads: list[Any] = []
    except Lost as lost:
        yield ("missing", *lost.args)
        return

    def feed_with_callbacks(part: Any) -> float:
        share = conversion.feed(part)
        if on_progress is not None and progress_throttle is not None:
            progress_throttle.call(on_progress, share, progress=share)
        if on_eta is not None and eta_throttle is not None and eta_smoother is not None:
            eta_s = eta_smoother.update(share, 1.0)
            eta_throttle.call(on_eta, share, eta_s, progress=share)
        if on_state is not None:
            if state_throttle is not None:
                state_throttle.call(on_state, conversion.stream.state, progress=share)
            else:
                on_state(conversion.stream.state)
        return share

    has_callbacks = on_state is not None or on_progress is not None or on_eta is not None
    feed_fn = feed_with_callbacks if has_callbacks else conversion.feed
    for at in range(0, len(ahead), AHEAD):
        feed_fn(ahead[at:at + AHEAD])
    ahead = b""
    for idx, (name, begin, end) in enumerate(streams):
        shard_ahead = stream_aheads[idx] if idx < len(stream_aheads) else b""
        if shard_ahead:
            for at in range(0, len(shard_ahead), AHEAD):
                feed_fn(shard_ahead[at:at + AHEAD])
            stream_aheads[idx] = b""
        shard_ahead = b""
        yield ("stream", "weights", name, begin, end, before, total, feed_fn)
        before += end - begin
    conversion.finish()
    if on_progress is not None and progress_throttle is not None and not getattr(progress_throttle, "_completed_emitted", False):
        progress_throttle.call(on_progress, 1.0, progress=1.0, force=True)
    if on_eta is not None and eta_throttle is not None and eta_smoother is not None and not getattr(eta_throttle, "_completed_emitted", False):
        eta_s = eta_smoother.update(1.0, 1.0)
        eta_throttle.call(on_eta, 1.0, eta_s, progress=1.0, force=True)
    yield ("done", conversion)
