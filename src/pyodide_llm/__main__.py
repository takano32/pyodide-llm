"""Module entry point for ``python -m pyodide_llm`` (T935, T1688)."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from typing import Any, Final, cast

from pyodide_llm.cli import EXIT_OK, main

MAX_ARGV_COUNT: Final[int] = 4096
MAX_ARG_LENGTH: Final[int] = 1_048_576
MIN_EXIT_CODE: Final[int] = 0
MAX_EXIT_CODE: Final[int] = 255
EXIT_INTERRUPTED: Final[int] = 130

__all__ = [
    "EXIT_INTERRUPTED",
    "MAX_ARGV_COUNT",
    "MAX_ARG_LENGTH",
    "MAX_EXIT_CODE",
    "MIN_EXIT_CODE",
    "main",
    "normalize_exit_code",
    "run",
    "validate_argv",
]


def validate_argv(argv: Sequence[str] | None) -> list[str]:
    """Validate CLI argument sequence bounds, element types, and NUL-byte safety."""
    raw: object = cast(object, sys.argv[1:] if argv is None else argv)
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise TypeError(f"argv must be a sequence of str, got {type(raw).__name__}")
    raw_seq = cast(Sequence[object], raw)
    if len(raw_seq) > MAX_ARGV_COUNT:
        raise ValueError(f"argv length ({len(raw_seq)}) exceeds maximum ({MAX_ARGV_COUNT})")

    cleaned: list[str] = []
    for idx, arg in enumerate(raw_seq):
        if not isinstance(arg, str):
            raise TypeError(f"argv[{idx}] must be str, got {type(arg).__name__}")
        if "\x00" in arg:
            raise ValueError(f"argv[{idx}] must not contain NUL bytes")
        if len(arg) > MAX_ARG_LENGTH:
            raise ValueError(f"argv[{idx}] length ({len(arg)}) exceeds maximum ({MAX_ARG_LENGTH})")
        cleaned.append(arg)
    return cleaned


def normalize_exit_code(code: Any) -> int:
    """Ensure a CLI exit code is a strict integer in [0, 255]."""
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError(f"exit code must be int, got {type(code).__name__}")
    if code < MIN_EXIT_CODE or code > MAX_EXIT_CODE:
        raise ValueError(f"exit code ({code}) out of range [{MIN_EXIT_CODE}, {MAX_EXIT_CODE}]")
    return code


def run(
    argv: Sequence[str] | None = None,
    *,
    entrypoint: Callable[[Sequence[str]], int] = main,
) -> int:
    """Validate arguments, invoke the CLI entrypoint, and normalize process exit status."""
    if not callable(entrypoint):
        raise TypeError(f"entrypoint must be callable, got {type(entrypoint).__name__}")
    clean_argv = validate_argv(argv)
    try:
        rc = entrypoint(clean_argv)
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except BrokenPipeError:
        return EXIT_OK
    return normalize_exit_code(rc)


if __name__ == "__main__":
    raise SystemExit(run())
