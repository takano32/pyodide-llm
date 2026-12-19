"""Shared CLI constants and helpers for pyodide_llm subcommands (T1481, T1491)."""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, cast

from engine import kernels as _engine_kernels

load_kernels: Callable[[str], dict[str, Any] | None] = cast(
    Callable[[str], dict[str, Any] | None],
    cast(Any, _engine_kernels).load_kernels,
)

EXIT_OK = 0
EXIT_RUNTIME_ERROR = 1
EXIT_USAGE_ERROR = 2
EXIT_NOT_FOUND = 3

GGUF_MAGIC = b"GGUF"


def detect_simdkernel(explicit: str | os.PathLike[str] | None = None, *, disable: bool = False) -> dict[str, Any]:
    """Auto-detect a locally built `simdkernel.so` or cleanly fall back to pure NumPy (T935.1.4).

    Returns a dictionary with keys:
    - backend: "simdkernel" | "numpy"
    - kernel_path: str | None
    - kernels: dict | None
    """
    if disable:
        return {"backend": "numpy", "kernel_path": None, "kernels": None}

    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_path = os.environ.get("PYODIDE_LLM_KERNEL")
    if env_path:
        candidates.append(Path(env_path))
    cwd = Path.cwd()
    repo_root = Path(__file__).resolve().parent.parent.parent
    for base in (cwd, repo_root):
        candidates.extend(
            [
                base / "simdkernel.so",
                base / "kernels" / "simdkernel.so",
                base / "public" / "simdkernel.so",
                base / "dist" / "simdkernel.so",
            ]
        )

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        loaded = load_kernels(str(resolved))
        if loaded is not None:
            return {"backend": "simdkernel", "kernel_path": str(resolved), "kernels": loaded}

    return {"backend": "numpy", "kernel_path": None, "kernels": None}


def validate_gguf_file(path: str | os.PathLike[str]) -> Path:
    """Validate that a local GGUF path exists, is non-empty, and starts with the GGUF magic header."""
    gguf_path = Path(path)
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF model file not found: {gguf_path}. Check the path and try again.")
    if not gguf_path.is_file():
        raise ValueError(f"GGUF path is not a regular file: {gguf_path}")
    if gguf_path.stat().st_size == 0:
        raise ValueError(f"GGUF model file is empty (0 bytes): {gguf_path}. Provide a valid .gguf file.")
    with gguf_path.open("rb") as fh:
        magic = fh.read(len(GGUF_MAGIC))
    if magic != GGUF_MAGIC:
        raise ValueError(
            f"Invalid GGUF model file (missing 'GGUF' magic header): {gguf_path}. "
            "Ensure the file is a valid GGUF checkpoint."
        )
    return gguf_path


def resolve_model_paths(model_arg: str, tokenizer_arg: str | None = None) -> tuple[Path, Path]:
    """Resolve checkpoint and tokenizer file paths with clear FileNotFoundError messages."""
    model_path = Path(model_arg)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    if tokenizer_arg is not None:
        tok_path = Path(tokenizer_arg)
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
        return model_path, tok_path

    # Auto-discover sibling tokenizer.bin / <stem>.tokenizer.bin
    guesses = [
        model_path.with_suffix(".tokenizer.bin"),
        model_path.parent / "tokenizer.bin",
    ]
    for guess in guesses:
        if guess.is_file():
            return model_path, guess
    raise FileNotFoundError(
        f"Tokenizer file not specified and not found alongside {model_path} "
        f"(tried {', '.join(g.name for g in guesses)}; pass --tokenizer PATH)"
    )


def add_common_flags(parser: argparse.ArgumentParser, *, subparser: bool = False) -> None:
    default_false: Any = argparse.SUPPRESS if subparser else False
    default_none: Any = argparse.SUPPRESS if subparser else None
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        default=default_false,
        help="Emit machine-readable JSON output",
    )
    parser.add_argument("--kernel", default=default_none, help="Explicit path to simdkernel.so")
    parser.add_argument(
        "--no-kernel",
        action="store_true",
        default=default_false,
        help="Force pure-NumPy backend (skip simdkernel.so)",
    )


def emit_json(payload: dict[str, Any], stream: IO[str]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()
