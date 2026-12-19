"""Conversion profiling recorder and JSON summary exporter (T1585)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, cast

from convert.readers import SOURCES

__all__ = [
    "PROFILE_SCHEMA_VERSION",
    "ConversionProfiler",
    "TensorProfile",
]

PROFILE_SCHEMA_VERSION: int = 1


def _validate_ms(value: float, name: str) -> float:
    raw_val = cast(object, value)
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(raw_val) or raw_val < 0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return float(value)


def _round_ms(value: float) -> float:
    return round(float(value), 6)


@dataclass
class TensorProfile:
    """Aggregated conversion timing metrics for a single source tensor."""

    name: str
    dtype: str = ""
    chunks: int = 0
    elements: int = 0
    read_ms: float = 0.0
    quantize_ms: float = 0.0
    convert_ms: float = 0.0

    @property
    def other_ms(self) -> float:
        return max(0.0, self.convert_ms - self.read_ms - self.quantize_ms)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "chunks": self.chunks,
            "elements": self.elements,
            "read_ms": _round_ms(self.read_ms),
            "quantize_ms": _round_ms(self.quantize_ms),
            "other_ms": _round_ms(self.other_ms),
            "convert_ms": _round_ms(self.convert_ms),
            "total_ms": _round_ms(self.convert_ms),
        }


class ConversionProfiler:
    """Records per-tensor read, quantization, and total conversion timings.

    Designed for zero overhead when not attached: callers only instantiate and attach
    this profiler when profiling or JSON summary export is explicitly requested.
    """

    def __init__(self, *, clock: Callable[[], float] = time.perf_counter, top_k: int = 10) -> None:
        if not callable(clock):
            raise TypeError(f"clock must be callable, got {type(clock).__name__}")
        raw_top_k = cast(object, top_k)
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
        self._clock = clock
        self._top_k = top_k
        self._records: dict[str, TensorProfile] = {}

    def record(
        self,
        name: str,
        *,
        read_ms: float = 0.0,
        quantize_ms: float = 0.0,
        convert_ms: float = 0.0,
        dtype: str = "",
        elements: int = 0,
        chunks: int = 1,
    ) -> None:
        if not isinstance(cast(object, name), str) or not name:
            raise ValueError("tensor name must be a non-empty string")
        r_ms = _validate_ms(read_ms, "read_ms")
        q_ms = _validate_ms(quantize_ms, "quantize_ms")
        c_ms = _validate_ms(convert_ms, "convert_ms")
        if c_ms < r_ms + q_ms:
            c_ms = r_ms + q_ms
        raw_el = cast(object, elements)
        if isinstance(raw_el, bool) or not isinstance(raw_el, int) or raw_el < 0:
            raise ValueError(f"elements must be a non-negative integer, got {elements!r}")
        raw_ch = cast(object, chunks)
        if isinstance(raw_ch, bool) or not isinstance(raw_ch, int) or raw_ch < 0:
            raise ValueError(f"chunks must be a non-negative integer, got {chunks!r}")

        entry = self._records.get(name)
        if entry is None:
            entry = TensorProfile(name=name, dtype=dtype)
            self._records[name] = entry
        elif dtype and not entry.dtype:
            entry.dtype = dtype
        entry.chunks += chunks
        entry.elements += elements
        entry.read_ms += r_ms
        entry.quantize_ms += q_ms
        entry.convert_ms += c_ms

    def attach(self, stream: Any) -> None:
        """Instrument a Stream/Kept instance in-place to capture per-tensor timings."""
        clock = self._clock
        orig_convert = stream.convert
        orig_write = stream.writer.write
        orig_copy = getattr(stream.writer, "copy", None)

        state: dict[str, Any] = {
            "active": False,
            "read_s": 0.0,
            "quant_s": 0.0,
            "elements": 0,
            "did_work": False,
        }

        # Wrap all source readers while preserving Stream.widened ("NumPy" vs "kernel") semantics.
        orig_readers = dict(stream.readers)
        was_numpy: dict[str, bool] = {}
        wrapped_readers: dict[str, Callable[[bytes], Any]] = {}
        for source in SOURCES.values():
            source_read = cast(Callable[[bytes], Any], cast(Any, source).read)
            base_reader: Callable[[bytes], Any] = orig_readers.get(source.name) or source_read
            if source.kernel:
                was_numpy[source.name] = base_reader is source_read

            def _make_reader(fn: Callable[[bytes], Any]) -> Callable[[bytes], Any]:
                def _timed_reader(raw: bytes) -> Any:
                    if not state["active"]:
                        return fn(raw)
                    t0 = clock()
                    out = fn(raw)
                    state["read_s"] += max(0.0, clock() - t0)
                    state["did_work"] = True
                    return out

                return _timed_reader

            wrapped_readers[source.name] = _make_reader(base_reader)
        stream.readers = wrapped_readers

        def _timed_write(index: int, first: int, values: Any) -> Any:
            if not state["active"]:
                return orig_write(index, first, values)
            t0 = clock()
            res = orig_write(index, first, values)
            state["quant_s"] += max(0.0, clock() - t0)
            state["elements"] += int(getattr(values, "size", 0))
            state["did_work"] = True
            return res

        stream.writer.write = _timed_write

        if callable(orig_copy):
            def _timed_copy(*args: Any, **kwargs: Any) -> Any:
                if not state["active"]:
                    return orig_copy(*args, **kwargs)
                t0 = clock()
                res = orig_copy(*args, **kwargs)
                state["quant_s"] += max(0.0, clock() - t0)
                state["did_work"] = True
                return res

            stream.writer.copy = _timed_copy

        def _timed_convert(name: str, targets: Any, last: bool) -> Any:
            state["active"] = True
            state["read_s"] = 0.0
            state["quant_s"] = 0.0
            state["elements"] = 0
            state["did_work"] = False
            t0 = clock()
            try:
                return orig_convert(name, targets, last)
            finally:
                elapsed_s = max(0.0, clock() - t0)
                state["active"] = False
                for src_name, is_numpy in was_numpy.items():
                    if is_numpy and src_name in stream.widened:
                        stream.widened[src_name] = "NumPy"
                if state["did_work"]:
                    info = stream.tensors.get(name, {})
                    dtype_name = str(cast(dict[str, Any], info).get("dtype", "")) if isinstance(info, dict) else ""
                    self.record(
                        name,
                        read_ms=state["read_s"] * 1000.0,
                        quantize_ms=state["quant_s"] * 1000.0,
                        convert_ms=elapsed_s * 1000.0,
                        dtype=dtype_name,
                        elements=int(state["elements"]),
                        chunks=1,
                    )

        stream.convert = _timed_convert

    def summary(self, *, top_k: int | None = None, model_dtype: str | None = None) -> dict[str, Any]:
        limit = self._top_k if top_k is None else top_k
        raw_limit = cast(object, limit)
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0:
            raise ValueError(f"top_k must be a non-negative integer, got {limit!r}")
        entries = list(self._records.values())
        total_read_ms = sum(e.read_ms for e in entries)
        total_quantize_ms = sum(e.quantize_ms for e in entries)
        total_convert_ms = sum(e.convert_ms for e in entries)
        total_other_ms = max(0.0, total_convert_ms - total_read_ms - total_quantize_ms)
        total_elements = sum(e.elements for e in entries)
        total_chunks = sum(e.chunks for e in entries)

        tensor_dicts = [e.to_dict() for e in entries]
        slowest = sorted(entries, key=lambda e: (-e.convert_ms, e.name))[:limit]
        return {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "dtype": model_dtype,
            "tensor_count": len(entries),
            "totals": {
                "read_ms": _round_ms(total_read_ms),
                "quantize_ms": _round_ms(total_quantize_ms),
                "other_ms": _round_ms(total_other_ms),
                "convert_ms": _round_ms(total_convert_ms),
                "total_ms": _round_ms(total_convert_ms),
                "elements": total_elements,
                "chunks": total_chunks,
            },
            "slowest_tensors": [e.to_dict() for e in slowest],
            "tensors": tensor_dicts,
        }

    def to_json(
        self,
        *,
        indent: int | None = 2,
        top_k: int | None = None,
        model_dtype: str | None = None,
    ) -> str:
        return json.dumps(self.summary(top_k=top_k, model_dtype=model_dtype), indent=indent)

    def write_json(
        self,
        destination: str | Path | IO[str],
        *,
        indent: int | None = 2,
        top_k: int | None = None,
        model_dtype: str | None = None,
    ) -> dict[str, Any]:
        payload = self.summary(top_k=top_k, model_dtype=model_dtype)
        text = json.dumps(payload, indent=indent) + "\n"
        if isinstance(destination, (str, Path)):
            target = Path(destination)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        elif hasattr(destination, "write") and callable(destination.write):
            destination.write(text)
        else:
            raise TypeError(f"destination must be a path or writable text stream, got {type(destination).__name__}")
        return payload
