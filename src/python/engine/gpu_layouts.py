"""Static WebGPU bind-group & pipeline layout metadata (T951.1.1, T972.2, T1626).

Parses WGSL `@group(g) @binding(b)` resource declarations into canonical
layout signatures so `src/runtime/gpu/pipeline-cache.ts` can share
`GPUBindGroupLayout` and `GPUPipelineLayout` objects across compute shaders
instead of relying on per-pipeline `layout: "auto"`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, TypeGuard, cast

__all__ = [
    "LAYOUT_BY_SIGNATURE",
    "MAX_BINDING_INDEX",
    "MAX_BIND_GROUPS",
    "MAX_WGSL_SOURCE_BYTES",
    "PIPELINE_LAYOUT_CATALOG",
    "BindGroupBindingSpec",
    "BufferBindingType",
    "PipelineLayoutSpec",
    "extract_wgsl_bindings",
    "group0_layout_signature",
    "layout_catalog_json",
    "strip_wgsl_comments",
]

BufferBindingType = Literal["uniform", "read-only-storage", "storage"]

_VALID_BUFFER_TYPES: tuple[str, ...] = ("uniform", "read-only-storage", "storage")
MAX_BIND_GROUPS: int = 4
MAX_BINDING_INDEX: int = 1000
MAX_WGSL_SOURCE_BYTES: int = 2 * 1024 * 1024  # 2 MiB upper bound on WGSL source size

_WGSL_BINDING_RE = re.compile(
    r"@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)\s*"
    r"var\s*<\s*(uniform|storage)(?:\s*,\s*(read|read_write))?\s*>",
    re.MULTILINE,
)

_WGSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_WGSL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_positive_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class BindGroupBindingSpec:
    """Single WebGPU buffer binding entry inside a bind group."""

    binding: int
    buffer_type: BufferBindingType
    role: str = ""

    def __post_init__(self) -> None:
        if not _is_non_negative_int(self.binding) or self.binding >= MAX_BINDING_INDEX:
            raise ValueError(
                f"binding must be an integer in [0, {MAX_BINDING_INDEX - 1}], got {self.binding!r}"
            )
        raw_buffer_type = cast(object, self.buffer_type)
        if not isinstance(raw_buffer_type, str) or raw_buffer_type not in _VALID_BUFFER_TYPES:
            raise ValueError(
                f"buffer_type must be one of {_VALID_BUFFER_TYPES}, got {self.buffer_type!r}"
            )
        raw_role = cast(object, self.role)
        if not isinstance(raw_role, str):
            raise TypeError(f"role must be a str, got {type(self.role).__name__}")

    @property
    def short_code(self) -> str:
        if self.buffer_type == "uniform":
            return "u"
        if self.buffer_type == "read-only-storage":
            return "r"
        return "rw"


@dataclass(frozen=True)
class PipelineLayoutSpec:
    """Canonical shared GPUPipelineLayout definition for group 0 compute shaders."""

    name: str
    description: str
    bindings: tuple[BindGroupBindingSpec, ...]

    def __post_init__(self) -> None:
        raw_name = cast(object, self.name)
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("PipelineLayoutSpec.name must be a non-empty string")
        raw_description = cast(object, self.description)
        if not isinstance(raw_description, str):
            raise TypeError(
                f"PipelineLayoutSpec.description must be a str, got {type(self.description).__name__}"
            )
        raw_bindings = cast(object, self.bindings)
        if not isinstance(raw_bindings, tuple) or not raw_bindings:
            raise ValueError("PipelineLayoutSpec.bindings must be a non-empty tuple of BindGroupBindingSpec")
        seen: set[int] = set()
        for item in self.bindings:
            raw_item = cast(object, item)
            if not isinstance(raw_item, BindGroupBindingSpec):
                raise TypeError(
                    f"PipelineLayoutSpec.bindings elements must be BindGroupBindingSpec, got {type(item).__name__}"
                )
            if item.binding in seen:
                raise ValueError(f"Duplicate binding index {item.binding} in PipelineLayoutSpec {self.name!r}")
            seen.add(item.binding)

    @property
    def signature(self) -> str:
        ordered = sorted(self.bindings, key=lambda b: b.binding)
        return "|".join(f"{b.binding}:{b.short_code}" for b in ordered)


# Canonical shared group-0 layouts covering the primary runtime shader families
# (weights, activations, uniform params, KV cache).
PIPELINE_LAYOUT_CATALOG: tuple[PipelineLayoutSpec, ...] = (
    PipelineLayoutSpec(
        name="act_norm_3",
        description="Activation read/write + weights + uniform params (RMSNorm / LayerNorm / RoPE)",
        bindings=(
            BindGroupBindingSpec(0, "storage", "activations"),
            BindGroupBindingSpec(1, "read-only-storage", "weights"),
            BindGroupBindingSpec(2, "uniform", "params"),
        ),
    ),
    PipelineLayoutSpec(
        name="matvec_4",
        description="Input activation + weights + output activation + uniform params (batch classifier / linear)",
        bindings=(
            BindGroupBindingSpec(0, "read-only-storage", "input"),
            BindGroupBindingSpec(1, "read-only-storage", "weights"),
            BindGroupBindingSpec(2, "storage", "output"),
            BindGroupBindingSpec(3, "uniform", "params"),
        ),
    ),
    PipelineLayoutSpec(
        name="quant_matvec_5",
        description="Quantized input + scales + packed weights + output + uniform params",
        bindings=(
            BindGroupBindingSpec(0, "read-only-storage", "x_q"),
            BindGroupBindingSpec(1, "read-only-storage", "x_scales"),
            BindGroupBindingSpec(2, "read-only-storage", "weights"),
            BindGroupBindingSpec(3, "storage", "output"),
            BindGroupBindingSpec(4, "uniform", "params"),
        ),
    ),
    PipelineLayoutSpec(
        name="kv_attention_6",
        description="Query + K cache + V cache + K/V scales + output + attention uniform params",
        bindings=(
            BindGroupBindingSpec(0, "read-only-storage", "q"),
            BindGroupBindingSpec(1, "read-only-storage", "k_cache"),
            BindGroupBindingSpec(2, "read-only-storage", "v_cache"),
            BindGroupBindingSpec(3, "read-only-storage", "kv_scales"),
            BindGroupBindingSpec(4, "storage", "output"),
            BindGroupBindingSpec(5, "uniform", "params"),
        ),
    ),
)

LAYOUT_BY_SIGNATURE: dict[str, PipelineLayoutSpec] = {
    spec.signature: spec for spec in PIPELINE_LAYOUT_CATALOG
}


def strip_wgsl_comments(code: str, *, max_bytes: int = MAX_WGSL_SOURCE_BYTES) -> str:
    """Remove WGSL line and block comments before scanning bindings."""
    raw_code = cast(object, code)
    if not isinstance(raw_code, str):
        raise TypeError(f"code must be a str, got {type(code).__name__}")
    if not _is_positive_int(max_bytes):
        raise ValueError(f"max_bytes must be a positive integer, got {max_bytes!r}")
    if len(code) > max_bytes or len(code.encode("utf-8", errors="replace")) > max_bytes:
        raise ValueError(f"WGSL source exceeds maximum allowed size of {max_bytes} bytes")
    no_block = _WGSL_BLOCK_COMMENT_RE.sub("", code)
    return _WGSL_LINE_COMMENT_RE.sub("", no_block)


def extract_wgsl_bindings(
    code: str,
    *,
    max_bytes: int = MAX_WGSL_SOURCE_BYTES,
    max_groups: int = MAX_BIND_GROUPS,
    max_binding_index: int = MAX_BINDING_INDEX,
) -> dict[int, tuple[BindGroupBindingSpec, ...]]:
    """Extract buffer bindings grouped by `@group(N)` from WGSL source.

    Returns `{group_index: (BindGroupBindingSpec, ...)}` sorted by binding index.
    """
    if not _is_positive_int(max_groups):
        raise ValueError(f"max_groups must be a positive integer, got {max_groups!r}")
    if not _is_positive_int(max_binding_index):
        raise ValueError(f"max_binding_index must be a positive integer, got {max_binding_index!r}")
    cleaned = strip_wgsl_comments(code, max_bytes=max_bytes)
    grouped: dict[int, dict[int, BindGroupBindingSpec]] = {}
    for m in _WGSL_BINDING_RE.finditer(cleaned):
        group_idx = int(m.group(1))
        binding_idx = int(m.group(2))
        if group_idx >= max_groups:
            raise ValueError(f"WGSL @group({group_idx}) exceeds max_groups ({max_groups})")
        if binding_idx >= max_binding_index:
            raise ValueError(f"WGSL @binding({binding_idx}) exceeds max_binding_index ({max_binding_index})")
        space = m.group(3)
        access = m.group(4)
        if space == "uniform":
            buf_type: BufferBindingType = "uniform"
        elif access == "read_write":
            buf_type = "storage"
        else:
            buf_type = "read-only-storage"
        group_map = grouped.setdefault(group_idx, {})
        if binding_idx in group_map:
            raise ValueError(f"Duplicate WGSL binding @group({group_idx}) @binding({binding_idx})")
        group_map[binding_idx] = BindGroupBindingSpec(
            binding=binding_idx,
            buffer_type=buf_type,
        )
    return {
        g: tuple(b_map[idx] for idx in sorted(b_map))
        for g, b_map in sorted(grouped.items())
    }


def group0_layout_signature(
    code: str,
    *,
    max_bytes: int = MAX_WGSL_SOURCE_BYTES,
) -> str | None:
    """Return canonical group-0 layout signature if shader only uses group 0 buffer bindings."""
    grouped = extract_wgsl_bindings(code, max_bytes=max_bytes)
    if not grouped or set(grouped.keys()) != {0}:
        return None
    return "|".join(f"{b.binding}:{b.short_code}" for b in grouped[0])


def layout_catalog_json() -> list[dict[str, object]]:
    """Serialize static pipeline layout metadata for TS/WebGPU consumers (T972.2)."""
    return [
        {
            "name": spec.name,
            "signature": spec.signature,
            "description": spec.description,
            "bindings": [
                {
                    "binding": b.binding,
                    "bufferType": b.buffer_type,
                    "role": b.role,
                }
                for b in spec.bindings
            ],
        }
        for spec in PIPELINE_LAYOUT_CATALOG
    ]
