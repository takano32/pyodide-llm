"""tests/unit/test_gguf_arch_aliases_t1148.py (T1148): Unit tests for GGUF
`general.architecture` community derivative alias mapping and fallback metadata lookup.
"""

from __future__ import annotations

import pytest
from convert.families import GGUF, GGUF_ARCH_ALIASES, resolve_gguf_arch
from convert.gguf_mapping import gguf_model


def test_all_gguf_arch_aliases_target_canonical_gguf_keys() -> None:
    assert len(GGUF_ARCH_ALIASES) >= 25
    for alias, target in GGUF_ARCH_ALIASES.items():
        assert target in GGUF, f"Alias {alias!r} points to unknown GGUF key {target!r}"
        assert resolve_gguf_arch(alias) == target
        assert resolve_gguf_arch(alias.upper()) == target
        assert resolve_gguf_arch(f"  {alias}  ") == target


def test_resolve_gguf_arch_rejects_unknown_and_invalid() -> None:
    assert resolve_gguf_arch("llama") == "llama"
    assert resolve_gguf_arch("Qwen2") == "qwen2"
    assert resolve_gguf_arch("qwen2.5") == "qwen2"
    assert resolve_gguf_arch("gemma-3") == "gemma3"
    assert resolve_gguf_arch("lfm2.5") == "lfm2"
    assert resolve_gguf_arch("pythia") == "gptneox"
    assert resolve_gguf_arch("mamba_unknown") is None
    assert resolve_gguf_arch("") is None
    assert resolve_gguf_arch(None) is None


def test_gguf_model_converts_aliased_architecture_with_raw_or_canonical_keys() -> None:
    tensors = {
        "token_embd.weight": {"type": 0, "shape": [64, 32], "offset": 0},
        "output_norm.weight": {"type": 0, "shape": [32], "offset": 8192},
        "blk.0.attn_norm.weight": {"type": 0, "shape": [32], "offset": 8320},
        "blk.0.attn_q.weight": {"type": 0, "shape": [32, 32], "offset": 8448},
        "blk.0.attn_k.weight": {"type": 0, "shape": [32, 32], "offset": 12544},
        "blk.0.attn_v.weight": {"type": 0, "shape": [32, 32], "offset": 16640},
        "blk.0.attn_output.weight": {"type": 0, "shape": [32, 32], "offset": 20736},
        "blk.0.ffn_norm.weight": {"type": 0, "shape": [32], "offset": 24832},
        "blk.0.ffn_gate.weight": {"type": 0, "shape": [64, 32], "offset": 24960},
        "blk.0.ffn_up.weight": {"type": 0, "shape": [64, 32], "offset": 33152},
        "blk.0.ffn_down.weight": {"type": 0, "shape": [32, 64], "offset": 41344},
    }

    # Case 1: raw alias-prefixed metadata keys ("llama3.*")
    meta_raw = {
        "general.architecture": "llama3",
        "llama3.embedding_length": 32,
        "llama3.feed_forward_length": 64,
        "llama3.block_count": 1,
        "llama3.attention.head_count": 4,
        "llama3.attention.head_count_kv": 4,
        "llama3.context_length": 128,
        "llama3.attention.layer_norm_rms_epsilon": 1e-5,
    }
    header1, cfg1 = gguf_model(meta_raw, tensors, base=0)
    assert cfg1["model_type"] == "llama"
    assert cfg1["hidden_size"] == 32
    assert "model.embed_tokens.weight" in header1

    # Case 2: alias architecture ("qwen2.5") with canonical-prefixed metadata keys ("qwen2.*")
    meta_canon = {
        "general.architecture": "qwen2.5",
        "qwen2.embedding_length": 32,
        "qwen2.feed_forward_length": 64,
        "qwen2.block_count": 1,
        "qwen2.attention.head_count": 4,
        "qwen2.attention.head_count_kv": 4,
        "qwen2.context_length": 128,
        "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
    }
    _header2, cfg2 = gguf_model(meta_canon, tensors, base=0)
    assert cfg2["model_type"] == "qwen2"
    assert cfg2["hidden_size"] == 32

    # Unsupported architecture still raises ValueError
    with pytest.raises(ValueError, match="only"):
        gguf_model({"general.architecture": "unsupported_arch_xyz"}, tensors, base=0)
