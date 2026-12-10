"""Static WebGPU bind-group & pipeline layout metadata (T951.1.1, T972.2).

Parses WGSL `@group(g) @binding(b)` resource declarations into canonical
layout signatures so `src/runtime/gpu/pipeline-cache.ts` can share
`GPUBindGroupLayout` and `GPUPipelineLayout` objects across compute shaders
instead of relying on per-pipeline `layout: "auto"`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

BufferBindingType = Literal["uniform", "read-only-storage", "storage"]

_WGSL_BINDING_RE = re.compile(
    r"@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)\s*"
    r"var\s*<\s*(uniform|storage)(?:\s*,\s*(read|read_write))?\s*>",
    re.MULTILINE,
)

_WGSL_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_WGSL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


@dataclass(frozen=True)
class BindGroupBindingSpec:
    """Single WebGPU buffer binding entry inside a bind group."""

    binding: int
    buffer_type: BufferBindingType
    role: str = ""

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


def strip_wgsl_comments(code: str) -> str:
    """Remove WGSL line and block comments before scanning bindings."""
    no_block = _WGSL_BLOCK_COMMENT_RE.sub("", code)
    return _WGSL_LINE_COMMENT_RE.sub("", no_block)


def extract_wgsl_bindings(code: str) -> dict[int, tuple[BindGroupBindingSpec, ...]]:
    """Extract buffer bindings grouped by `@group(N)` from WGSL source.

    Returns `{group_index: (BindGroupBindingSpec, ...)}` sorted by binding index.
    """
    cleaned = strip_wgsl_comments(code)
    grouped: dict[int, dict[int, BindGroupBindingSpec]] = {}
    for m in _WGSL_BINDING_RE.finditer(cleaned):
        group_idx = int(m.group(1))
        binding_idx = int(m.group(2))
        space = m.group(3)
        access = m.group(4)
        if space == "uniform":
            buf_type: BufferBindingType = "uniform"
        elif access == "read_write":
            buf_type = "storage"
        else:
            buf_type = "read-only-storage"
        grouped.setdefault(group_idx, {})[binding_idx] = BindGroupBindingSpec(
            binding=binding_idx,
            buffer_type=buf_type,
        )
    return {
        g: tuple(b_map[idx] for idx in sorted(b_map))
        for g, b_map in sorted(grouped.items())
    }


def group0_layout_signature(code: str) -> str | None:
    """Return canonical group-0 layout signature if shader only uses group 0 buffer bindings."""
    grouped = extract_wgsl_bindings(code)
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
