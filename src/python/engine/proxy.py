# What JavaScript hands Python, made Python's own (T639.5), plus unified structured error propagation
# across the Python <-> Pyodide/JS boundary (T1223). This file reads nothing of the engine; the
# converter reads it too (convert/ imports engine/, never the other way).
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository).
from __future__ import annotations

import traceback
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import Any, Final

DEFAULT_MAX_FRAMES: Final[int] = 8
MAX_TRACEBACK_FRAMES: Final[int] = 64
MAX_MESSAGE_CHARS: Final[int] = 4096

_NOISY_FRAME_MARKERS: Final[tuple[str, ...]] = ("importlib._bootstrap", "/pyodide/", "<frozen ")

__all__ = [
    "DEFAULT_MAX_FRAMES",
    "MAX_MESSAGE_CHARS",
    "MAX_TRACEBACK_FRAMES",
    "BridgeError",
    "classify_error_code",
    "format_exception_payload",
    "format_traceback_frames",
    "plain",
    "wrap_bridge_error",
]


def _require_exception(exc: Any, name: str = "exc") -> BaseException:
    if not isinstance(exc, BaseException):
        raise TypeError(f"{name} must be a BaseException instance, got {type(exc).__name__}")
    return exc


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def _require_optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str or None, got {type(value).__name__}")
    stripped = value.strip()
    return stripped if stripped else None


def _truncate_message(message: str) -> str:
    if len(message) <= MAX_MESSAGE_CHARS:
        return message
    return f"{message[: MAX_MESSAGE_CHARS - 3]}..."


def _safe_exception_message(exc: BaseException) -> str:
    try:
        raw = str(exc)
    except Exception:
        raw = ""
    msg = raw if raw else type(exc).__name__
    return _truncate_message(msg)


def _format_summary(code: str, stage: str | None, message: str, frames: Sequence[str]) -> str:
    prefix = f"[{code}:{stage}]" if stage else f"[{code}]"
    tail = f" ({frames[-1]})" if frames else ""
    return f"{prefix} {message}{tail}"


def plain(value: Any) -> Any:
    """value as Python has it: a JsProxy's to_py(), anything else as it is (None stays None)."""
    if isinstance(value, type):
        return value
    to_py = getattr(value, "to_py", None)
    return to_py() if callable(to_py) else value


def classify_error_code(exc: BaseException) -> str:
    """Map a Python exception to a stable machine-readable error code for JS callers."""
    _require_exception(exc)
    if isinstance(exc, BridgeError):
        return exc.code
    if isinstance(exc, MemoryError):
        return "OUT_OF_MEMORY"
    if isinstance(exc, TimeoutError):
        return "TIMEOUT"
    if isinstance(exc, FileNotFoundError):
        return "NOT_FOUND"
    if isinstance(exc, KeyError):
        return "MISSING_KEY"
    if isinstance(exc, (ValueError, TypeError)):
        return "INVALID_ARGUMENT"
    return "PYTHON_ERROR"


def format_traceback_frames(exc: BaseException, *, max_frames: int = DEFAULT_MAX_FRAMES) -> tuple[str, ...]:
    """Extract concise, readable `<file>:<line> in <func>` frames, filtering internal Pyodide noise."""
    _require_exception(exc)
    limit = _require_int(max_frames, "max_frames")
    if limit <= 0:
        return ()
    capped_limit = min(limit, MAX_TRACEBACK_FRAMES)
    tb = exc.__traceback__
    if tb is None:
        return ()
    raw_frames = traceback.extract_tb(tb)
    cleaned: list[str] = []
    for frame in raw_frames:
        fname = frame.filename.replace("\\", "/")
        if any(marker in fname for marker in _NOISY_FRAME_MARKERS):
            continue
        short = PurePosixPath(fname).name if "/" in fname else fname
        lineno = frame.lineno if frame.lineno is not None else 0
        cleaned.append(f"{short}:{lineno} in {frame.name}")
    if not cleaned:
        cleaned = [
            f"{PurePosixPath(f.filename.replace(chr(92), '/')).name}:{f.lineno if f.lineno is not None else 0} in {f.name}"
            for f in raw_frames
        ]
    return tuple(cleaned[-capped_limit:])


class BridgeError(RuntimeError):
    """Structured error raised across the Python <-> JS/Pyodide boundary (T1223)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PYTHON_ERROR",
        stage: str | None = None,
        cause_type: str | None = None,
        frames: Sequence[str] = (),
    ) -> None:
        if not isinstance(message, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"message must be str, got {type(message).__name__}")
        resolved_code = _require_non_empty_str(code, "code")
        resolved_stage = _require_optional_str(stage, "stage")
        resolved_cause = _require_optional_str(cause_type, "cause_type")
        if isinstance(frames, (str, bytes, bytearray)) or not isinstance(frames, Sequence):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"frames must be a sequence of str, got {type(frames).__name__}")
        validated_frames: list[str] = []
        for idx, frame in enumerate(frames):
            if not isinstance(frame, str):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"frames[{idx}] must be str, got {type(frame).__name__}")
            validated_frames.append(frame)

        self.code: str = resolved_code
        self.stage: str | None = resolved_stage
        self.cause_type: str | None = resolved_cause
        self.frames: tuple[str, ...] = tuple(validated_frames[-MAX_TRACEBACK_FRAMES:])
        self.raw_message: str = _truncate_message(message)
        self.summary: str = _format_summary(self.code, self.stage, self.raw_message, self.frames)
        super().__init__(self.summary)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": "BridgeError",
            "code": self.code,
            "stage": self.stage,
            "cause_type": self.cause_type,
            "message": self.raw_message,
            "frames": list(self.frames),
            "summary": self.summary,
        }


def format_exception_payload(
    exc: BaseException,
    *,
    stage: str | None = None,
    code: str | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> dict[str, object]:
    """Convert any Python exception into a JS-friendly structured error dictionary."""
    _require_exception(exc)
    resolved_stage = _require_optional_str(stage, "stage")
    override_code = _require_non_empty_str(code, "code") if code is not None else None
    limit = _require_int(max_frames, "max_frames")

    if isinstance(exc, BridgeError):
        payload = exc.to_dict()
        if resolved_stage and not payload["stage"]:
            payload["stage"] = resolved_stage
        if override_code:
            payload["code"] = override_code
        if limit <= 0:
            frames_list: list[str] = []
        else:
            capped = min(limit, MAX_TRACEBACK_FRAMES)
            frames_list = list(exc.frames[-capped:])
        payload["frames"] = frames_list
        payload["summary"] = _format_summary(
            str(payload["code"]),
            payload["stage"] if isinstance(payload["stage"], str) else None,
            str(payload["message"]),
            frames_list,
        )
        return payload

    resolved_code = override_code or classify_error_code(exc)
    frames = format_traceback_frames(exc, max_frames=limit)
    msg = _safe_exception_message(exc)
    return {
        "name": "BridgeError",
        "code": resolved_code,
        "stage": resolved_stage,
        "cause_type": type(exc).__name__,
        "message": msg,
        "frames": list(frames),
        "summary": _format_summary(resolved_code, resolved_stage, msg, frames),
    }


def wrap_bridge_error(
    exc: BaseException,
    *,
    stage: str,
    code: str | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> BridgeError:
    """Wrap an exception in a structured BridgeError without double-wrapping."""
    _require_exception(exc)
    resolved_stage = _require_non_empty_str(stage, "stage")
    override_code = _require_non_empty_str(code, "code") if code is not None else None
    limit = _require_int(max_frames, "max_frames")

    if isinstance(exc, BridgeError):
        return exc
    resolved_code = override_code or classify_error_code(exc)
    frames = format_traceback_frames(exc, max_frames=limit)
    msg = _safe_exception_message(exc)
    err = BridgeError(
        msg,
        code=resolved_code,
        stage=resolved_stage,
        cause_type=type(exc).__name__,
        frames=frames,
    )
    err.__cause__ = exc
    return err
