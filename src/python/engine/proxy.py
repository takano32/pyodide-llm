# What JavaScript hands Python, made Python's own (T639.5), plus unified structured error propagation
# across the Python <-> Pyodide/JS boundary (T1223). This file reads nothing of the engine; the
# converter reads it too (convert/ imports engine/, never the other way).
#
# This file is under the Mozilla Public License 2.0 (the LICENSE file at the top of the repository).
from __future__ import annotations

import traceback
from pathlib import PurePosixPath

_NOISY_FRAME_MARKERS = ("importlib._bootstrap", "/pyodide/", "<frozen ")


def plain(value):
    """value as Python has it: a JsProxy's to_py(), anything else as it is (None stays None)."""
    return value.to_py() if hasattr(value, "to_py") else value


def classify_error_code(exc: BaseException) -> str:
    """Map a Python exception to a stable machine-readable error code for JS callers."""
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


def format_traceback_frames(exc: BaseException, *, max_frames: int = 8) -> tuple[str, ...]:
    """Extract concise, readable `<file>:<line> in <func>` frames, filtering internal Pyodide noise."""
    if max_frames <= 0:
        return ()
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
        cleaned.append(f"{short}:{frame.lineno} in {frame.name}")
    if not cleaned:
        cleaned = [
            f"{PurePosixPath(f.filename.replace(chr(92), '/')).name}:{f.lineno} in {f.name}"
            for f in raw_frames
        ]
    return tuple(cleaned[-max_frames:])


class BridgeError(RuntimeError):
    """Structured error raised across the Python <-> JS/Pyodide boundary (T1223)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PYTHON_ERROR",
        stage: str | None = None,
        cause_type: str | None = None,
        frames: tuple[str, ...] = (),
    ) -> None:
        self.code = code
        self.stage = stage
        self.cause_type = cause_type
        self.frames = tuple(frames)
        self.raw_message = message
        prefix = f"[{code}:{stage}]" if stage else f"[{code}]"
        tail = f" ({self.frames[-1]})" if self.frames else ""
        self.summary = f"{prefix} {message}{tail}"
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
    max_frames: int = 8,
) -> dict[str, object]:
    """Convert any Python exception into a JS-friendly structured error dictionary."""
    if isinstance(exc, BridgeError):
        payload = exc.to_dict()
        if stage and not payload["stage"]:
            payload["stage"] = stage
        if code:
            payload["code"] = code
        return payload
    resolved_code = code or classify_error_code(exc)
    frames = format_traceback_frames(exc, max_frames=max_frames)
    msg = str(exc) or type(exc).__name__
    prefix = f"[{resolved_code}:{stage}]" if stage else f"[{resolved_code}]"
    tail = f" ({frames[-1]})" if frames else ""
    return {
        "name": "BridgeError",
        "code": resolved_code,
        "stage": stage,
        "cause_type": type(exc).__name__,
        "message": msg,
        "frames": list(frames),
        "summary": f"{prefix} {msg}{tail}",
    }


def wrap_bridge_error(exc: BaseException, *, stage: str, code: str | None = None) -> BridgeError:
    """Wrap an exception in a structured BridgeError without double-wrapping."""
    if isinstance(exc, BridgeError):
        return exc
    resolved_code = code or classify_error_code(exc)
    frames = format_traceback_frames(exc)
    msg = str(exc) or type(exc).__name__
    err = BridgeError(
        msg,
        code=resolved_code,
        stage=stage,
        cause_type=type(exc).__name__,
        frames=frames,
    )
    err.__cause__ = exc
    return err
