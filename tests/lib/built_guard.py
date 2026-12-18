"""Python counterpart to ``tests/lib/built-guard.ts`` (T3148.3.1).

Provides identical recovery guidance when ``src/runtime/built/`` has not yet been
generated in a fresh checkout or git worktree.
"""
from __future__ import annotations

from pathlib import Path

BUILT_RECOVERY_COMMANDS: tuple[str, str] = (
    "python3 scripts/python_archive.py && python3 scripts/python_facts.py",
    "make models kernels",
)


def _display_path(target_path: str | Path) -> str:
    path = Path(target_path)
    try:
        rel = path.relative_to(Path.cwd())
        return str(rel) if str(rel) != "." else str(path)
    except ValueError:
        return str(path)


def format_missing_built_message(target_path: str | Path) -> str:
    """Format the canonical missing-artifact guidance message for ``src/runtime/built/``."""
    return "\n".join(
        [
            f"Missing generated artifact: {target_path}",
            "This git worktree or checkout does not yet have src/runtime/built/ generated.",
            "Run one of:",
            f"  {BUILT_RECOVERY_COMMANDS[0]}",
            f"  {BUILT_RECOVERY_COMMANDS[1]}",
        ]
    )


def assert_built_file_exists(target_path: str | Path) -> Path:
    """Assert that a generated file under ``src/runtime/built/`` exists, or raise FileNotFoundError."""
    path = Path(target_path)
    if not path.exists():
        raise FileNotFoundError(format_missing_built_message(_display_path(path)))
    return path


def assert_built_dir_exists(dir_path: str | Path | None = None) -> Path:
    """Assert that ``src/runtime/built/`` (or ``dir_path``) exists as a directory."""
    path = Path.cwd() / "src" / "runtime" / "built" if dir_path is None else Path(dir_path)
    if not path.is_dir():
        raise FileNotFoundError(format_missing_built_message(_display_path(path)))
    return path
