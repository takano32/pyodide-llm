"""T3078: WGSL shader templates, dispatch descriptors, and NumPy references for extended/CPU-fallback ops.

Covers newly added model families and operations that currently fall back to CPU:
- 1D depthwise causal convolution (LFM2/LFM3/Mamba2)
- WKV7 Generalized Delta Rule recurrence step (RWKV-7)
- MLA compressed KV projection (DeepSeek-V2/V3)
- Sigmoid + bias group-limited Top-K MoE router
- Bidirectional non-causal attention mask helper (BERT/Nomic-BERT/ModernBERT)
- ViT patch embedding linear projection
- BitNet ternary dequant-dot helper

Implementation split (T3161.1.3):
- ``engine.gpu_extended_shaders_defs``: WGSL templates, ``ExtendedShaderSpec``, catalog & validation.
- ``engine.gpu_extended_shaders_refs``: Pure-NumPy reference implementations & BitNet packer.
"""

from __future__ import annotations

from engine.gpu_extended_shaders_defs import (
    EXTENDED_SHADER_CATALOG,
    EXTENDED_SHADERS_BY_NAME,
    ExtendedShaderSpec,
    extended_shader_registry_json,
    validate_wgsl_structure,
)
from engine.gpu_extended_shaders_refs import (
    pack_bitnet_ternary_2bit,
    ref_bidirectional_attn_mask,
    ref_bitnet_ternary_dequant_dot,
    ref_depthwise_causal_conv1d,
    ref_mla_compressed_kv_proj,
    ref_moe_sigmoid_group_topk,
    ref_vit_patch_embed_proj,
    ref_wkv7_step,
)

__all__ = [
    "EXTENDED_SHADERS_BY_NAME",
    "EXTENDED_SHADER_CATALOG",
    "ExtendedShaderSpec",
    "extended_shader_registry_json",
    "pack_bitnet_ternary_2bit",
    "ref_bidirectional_attn_mask",
    "ref_bitnet_ternary_dequant_dot",
    "ref_depthwise_causal_conv1d",
    "ref_mla_compressed_kv_proj",
    "ref_moe_sigmoid_group_topk",
    "ref_vit_patch_embed_proj",
    "ref_wkv7_step",
    "validate_wgsl_structure",
]
