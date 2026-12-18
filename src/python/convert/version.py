"""Converter format version and manifest compatibility checks (T628.4, T1135, T1551, T1597).

T116: the version of what llama2_convert.py writes, the checkpoint's bytes and the options the engine gets.
Raise CONVERTER when either changes: a conversion kept by an older converter is then converted again, and deleted
(the options of T106, BOS and specials, stayed wrong in what was kept before).

Version history:
- 1: manifests without a converter field.
- 3: T127, templates the converter reads (selectattr, namespace(), chat_template.jinja, trim_blocks).
- 4: control pieces of a sentencepiece model as their specials.
- 5: nmt and collapse of a sentencepiece model's normalizer (T126 review: rinna's newlines).
- 6: template's strftime_now() as {date:format}, filled when sent, and Jinja or/and, comments, escapes (T127 review).
- 7: rms_norm_eps for models where it is not 1e-5 (T124: Qwen2.5, TinySwallow, DeepSeek-R1, llm-jp-4 at 1e-6).
- 8: {prompt:trim} for templates that trim typed input (T138: Llama 3.1/3.2, Swallow 8B).
- 9: (2026-09-28) added non-special tokens as specials, tokenizer BOS, GGUF padding as empty pieces, byte-level
  tokenizer.bin U+2581 (T143), sentencepiece charsmap replacing nfkc/nmt (T216).
- 10: (2026-10-10, T369) template's own first token (T264), lower case for sentencepiece (T265), dummy prefix after
  special token (T308), jinja2 template support (T397, T269), qk_norm from Llama file alone.
- 11: ternary group scale as float16, PQ2_0's own (T533: 34 bytes per group of 128).
- 12: binary dtype (T634.2: 1-bit Bonsai Q1_0) and Metaspace dummy prefix handling (T400).
- 13: unigram Metaspace prefixed "never" (T635) and yarn RoPE scaling defaults (T541).
- 14: T693.2 keeps Q3_K, Q5_K, and Q6_K rows as blocks instead of widening to int8; T659 tokenizer.json refusal note.
  (The page reads CONVERTER via src/runtime/kept.ts, written by scripts/python_facts.py.)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

ConverterStatus = Literal["current", "outdated", "future"]
MigrationAction = Literal["load", "reconvert", "upgrade_app"]

CONVERTER: Final[int] = 14
MIN_COMPATIBLE_CONVERTER: Final[int] = 1
MAX_COMPATIBLE_CONVERTER: Final[int] = 1_000_000

__all__ = [
    "CONVERTER",
    "CheckpointMigrationPlan",
    "ConverterStatus",
    "MAX_COMPATIBLE_CONVERTER",
    "MIN_COMPATIBLE_CONVERTER",
    "MigrationAction",
    "check_converter_compat",
    "check_manifest_compat",
    "parse_manifest_converter_version",
    "plan_checkpoint_migration",
    "plan_manifest_migration",
]


@dataclass(frozen=True)
class CheckpointMigrationPlan:
    """Actionable migration guidance and auto-reconversion decision for a cached checkpoint (T1597)."""

    status: ConverterStatus
    action: MigrationAction
    stored_version: int | None
    current_version: int
    needs_reconvert: bool
    auto_reconvert: bool
    delete_stale_cache: bool
    message: str


def _validate_version(manifest_version: Any) -> int:
    if (
        isinstance(manifest_version, bool)
        or not isinstance(manifest_version, int)
        or manifest_version < MIN_COMPATIBLE_CONVERTER
        or manifest_version > MAX_COMPATIBLE_CONVERTER
    ):
        raise ValueError(f"Invalid checkpoint converter version: {manifest_version!r}")
    return manifest_version


def check_converter_compat(manifest_version: int | None) -> tuple[bool, ConverterStatus]:
    """Classify a stored checkpoint manifest converter version against the current CONVERTER.

    Returns ``(is_current, status)`` where ``status`` is one of:
    - ``"current"``: matches ``CONVERTER`` exactly and can be loaded directly.
    - ``"outdated"``: missing (legacy v1) or ``< CONVERTER``; requires re-conversion.
    - ``"future"``: ``> CONVERTER`` (and ``<= MAX_COMPATIBLE_CONVERTER``); created by a newer converter build.
    """
    if manifest_version is None:
        return False, "outdated"
    version = _validate_version(manifest_version)
    if version == CONVERTER:
        return True, "current"
    if version < CONVERTER:
        return False, "outdated"
    return False, "future"


def parse_manifest_converter_version(manifest: Mapping[str, Any]) -> int | None:
    """Extract and validate the optional ``converter`` field from a checkpoint manifest mapping."""
    if not isinstance(manifest, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"manifest must be a mapping, got {type(manifest).__name__}")
    raw = manifest.get("converter")
    if raw is None:
        return None
    return _validate_version(raw)


def check_manifest_compat(manifest: Mapping[str, Any]) -> tuple[bool, ConverterStatus]:
    """Validate a checkpoint manifest mapping and classify its converter version compatibility."""
    return check_converter_compat(parse_manifest_converter_version(manifest))


def plan_checkpoint_migration(
    manifest_version: int | None,
    *,
    model_name: str | None = None,
    can_auto_reconvert: bool = True,
) -> CheckpointMigrationPlan:
    """Build user-facing migration guidance and auto-reconversion triggers for a checkpoint version."""
    _is_current, status = check_converter_compat(manifest_version)
    cleaned_name = model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
    label = f"Checkpoint for {cleaned_name}" if cleaned_name else "Stored checkpoint"

    if status == "current":
        return CheckpointMigrationPlan(
            status="current",
            action="load",
            stored_version=manifest_version,
            current_version=CONVERTER,
            needs_reconvert=False,
            auto_reconvert=False,
            delete_stale_cache=False,
            message=f"{label} matches converter format v{CONVERTER} and is ready to load.",
        )

    if status == "outdated":
        stored_desc = "legacy v1 (unversioned)" if manifest_version is None else f"v{manifest_version}"
        auto = bool(can_auto_reconvert)
        if auto:
            guidance = (
                f"{label} uses outdated converter format {stored_desc} (current: v{CONVERTER}). "
                "The stale cache will be cleared and re-converted automatically."
            )
        else:
            guidance = (
                f"{label} uses outdated converter format {stored_desc} (current: v{CONVERTER}). "
                "Re-convert from the original model weights before loading."
            )
        return CheckpointMigrationPlan(
            status="outdated",
            action="reconvert",
            stored_version=manifest_version,
            current_version=CONVERTER,
            needs_reconvert=True,
            auto_reconvert=auto,
            delete_stale_cache=True,
            message=guidance,
        )

    return CheckpointMigrationPlan(
        status="future",
        action="upgrade_app",
        stored_version=manifest_version,
        current_version=CONVERTER,
        needs_reconvert=False,
        auto_reconvert=False,
        delete_stale_cache=False,
        message=(
            f"{label} was created by newer converter format v{manifest_version} "
            f"(this build supports up to v{CONVERTER}). Reload or update the app to open it."
        ),
    )


def plan_manifest_migration(
    manifest: Mapping[str, Any],
    *,
    model_name: str | None = None,
    can_auto_reconvert: bool = True,
) -> CheckpointMigrationPlan:
    """Validate a manifest mapping and return its migration guidance and reconversion trigger plan."""
    version = parse_manifest_converter_version(manifest)
    resolved_name = model_name
    if resolved_name is None and isinstance(manifest.get("name"), str):
        resolved_name = manifest["name"]
    return plan_checkpoint_migration(
        version,
        model_name=resolved_name,
        can_auto_reconvert=can_auto_reconvert,
    )
