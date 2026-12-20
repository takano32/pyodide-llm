"""T3061: GGUF family completion, delegation contract, and synthetic GGUF round-trip checks."""

from __future__ import annotations

import pytest
from convert.config import check_config, normalize
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_DELEGATES,
    gguf_delegate_of,
    resolve_gguf_arch,
    resolve_gguf_family,
)
from convert.families.bitnet import GGUF_BITNET_LAYER, bitnet_check, bitnet_gguf_config
from convert.families.moe import MIXTRAL_GGUF_LAYER, moe_from_config
from convert.gguf_mapping import gguf_model


def _f32_tensor(shape: list[int], offset: int = 0) -> dict[str, object]:
    return {"type": 0, "shape": shape, "offset": offset}


def test_no_unintended_gguf_none_in_families() -> None:
    """Every FAMILIES entry with gguf=None must explicitly delegate via GGUF_DELEGATES."""
    none_entries = {name for name, fam in FAMILIES.items() if fam.gguf is None}
    assert none_entries == set(GGUF_DELEGATES.keys())
    for wrapper, target in GGUF_DELEGATES.items():
        assert wrapper in FAMILIES, f"delegate source {wrapper!r} missing from FAMILIES"
        assert target in FAMILIES, f"delegate target {target!r} missing from FAMILIES"
        target_gguf = FAMILIES[target].gguf
        assert target_gguf is not None, f"delegate target {target!r} has gguf=None"
        assert target_gguf in GGUF, f"target gguf {target_gguf!r} missing from GGUF"
        assert resolve_gguf_arch(wrapper) == target_gguf
        assert gguf_delegate_of(wrapper) == target


def test_gguf_delegate_of_rejects_direct_and_invalid_names() -> None:
    assert gguf_delegate_of("llama") is None
    assert gguf_delegate_of("bitnet") is None
    assert gguf_delegate_of("mixtral") is None
    assert gguf_delegate_of("unknown_family") is None
    assert gguf_delegate_of("") is None
    assert gguf_delegate_of(None) is None


def test_bitnet_gguf_synthetic_conversion_and_subln_mapping() -> None:
    dim, ffn, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 4, 2, 16
    metadata = {
        "general.architecture": "bitnet",
        "bitnet.block_count": 2,
        "bitnet.embedding_length": dim,
        "bitnet.feed_forward_length": ffn,
        "bitnet.attention.head_count": n_heads,
        "bitnet.attention.head_count_kv": n_kv,
        "bitnet.attention.key_length": head_dim,
        "bitnet.context_length": 128,
        "bitnet.rope.freq_base": 500000.0,
        "bitnet.attention.layer_norm_rms_epsilon": 1e-5,
    }
    tensors = {
        "token_embd.weight": _f32_tensor([vocab, dim]),
        "output_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_norm.weight": _f32_tensor([dim]),
        "blk.0.ffn_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_sub_norm.weight": _f32_tensor([n_heads * head_dim]),
        "blk.0.ffn_sub_norm.weight": _f32_tensor([ffn]),
        "blk.0.attn_q.weight": _f32_tensor([n_heads * head_dim, dim]),
        "blk.0.attn_k.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_v.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_output.weight": _f32_tensor([dim, n_heads * head_dim]),
        "blk.0.ffn_gate.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_up.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_down.weight": _f32_tensor([dim, ffn]),
    }

    header, config = gguf_model(metadata, tensors, 0)
    assert config["model_type"] == "bitnet"
    assert config["hidden_act"] == "relu2"
    assert config["quantization_config"]["quant_method"] == "bitnet"
    assert config["quantization_config"]["linear_class"] == "autobitlinear"
    assert config["quantization_config"]["quantization_mode"] == "offline"
    bitnet_check(config)
    check_config(normalize(config))

    assert "model.layers.0.self_attn.attn_sub_norm.weight" in header
    assert "model.layers.0.mlp.ffn_sub_norm.weight" in header
    assert header["model.layers.0.self_attn.q_proj.weight"]["turned"] == n_heads
    assert header["model.layers.0.self_attn.k_proj.weight"]["turned"] == n_kv
    assert "attn_sub_norm" in GGUF_BITNET_LAYER
    assert "ffn_sub_norm" in GGUF_BITNET_LAYER

    # Consistency check with safetensors config defaults
    st_config = {
        "model_type": "bitnet",
        "hidden_size": dim,
        "intermediate_size": ffn,
        "num_hidden_layers": 2,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "vocab_size": vocab,
        "hidden_act": "relu2",
        "tie_word_embeddings": True,
        "quantization_config": {
            "quant_method": "bitnet",
            "linear_class": "autobitlinear",
            "quantization_mode": "offline",
            "use_rms_norm": False,
        },
    }
    norm_gguf = normalize(config)
    norm_st = normalize(st_config)
    for key in ("model_type", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hidden_act"):
        assert norm_gguf[key] == norm_st[key]


def test_bitnet_gguf_config_rejects_non_callable_reader() -> None:
    with pytest.raises(ValueError, match="not callable"):
        bitnet_gguf_config(None, {})  # type: ignore[arg-type]


@pytest.mark.parametrize("alias", ["bitnet", "BitNet", "bitnet-b1.58", "bitnet_b158"])
def test_bitnet_gguf_aliases(alias: str) -> None:
    assert resolve_gguf_arch(alias) == "bitnet"


def test_mixtral_gguf_synthetic_conversion_and_consistency() -> None:
    dim, expert_dim, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 8, 2, 8
    n_experts, top_k = 4, 2
    metadata = {
        "general.architecture": "mixtral",
        "mixtral.block_count": 2,
        "mixtral.embedding_length": dim,
        "mixtral.feed_forward_length": expert_dim,
        "mixtral.expert_feed_forward_length": expert_dim,
        "mixtral.expert_count": n_experts,
        "mixtral.expert_used_count": top_k,
        "mixtral.attention.head_count": n_heads,
        "mixtral.attention.head_count_kv": n_kv,
        "mixtral.attention.key_length": head_dim,
        "mixtral.context_length": 256,
        "mixtral.rope.freq_base": 1000000.0,
        "mixtral.attention.layer_norm_rms_epsilon": 1e-5,
    }
    tensors = {
        "token_embd.weight": _f32_tensor([vocab, dim]),
        "output_norm.weight": _f32_tensor([dim]),
        "output.weight": _f32_tensor([vocab, dim]),
        "blk.0.attn_norm.weight": _f32_tensor([dim]),
        "blk.0.ffn_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_q.weight": _f32_tensor([n_heads * head_dim, dim]),
        "blk.0.attn_k.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_v.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_output.weight": _f32_tensor([dim, n_heads * head_dim]),
        "blk.0.ffn_gate_inp.weight": _f32_tensor([n_experts, dim]),
        "blk.0.ffn_gate_exps.weight": _f32_tensor([n_experts, expert_dim, dim]),
        "blk.0.ffn_down_exps.weight": _f32_tensor([n_experts, dim, expert_dim]),
        "blk.0.ffn_up_exps.weight": _f32_tensor([n_experts, expert_dim, dim]),
    }

    header, config = gguf_model(metadata, tensors, 0)
    assert config["model_type"] == "mixtral"
    assert config["num_experts"] == n_experts
    assert config["num_experts_per_tok"] == top_k
    assert config["moe_intermediate_size"] == expert_dim
    check_config(normalize(config))

    assert "model.layers.0.block_sparse_moe.gate.weight" in header
    assert "model.layers.0.block_sparse_moe.experts.w1.weight" in header
    assert "model.layers.0.block_sparse_moe.experts.w2.weight" in header
    assert "model.layers.0.block_sparse_moe.experts.w3.weight" in header
    assert header["model.layers.0.self_attn.q_proj.weight"]["turned"] == n_heads
    assert header["model.layers.0.self_attn.k_proj.weight"]["turned"] == n_kv
    assert MIXTRAL_GGUF_LAYER["ffn_gate_inp"] == "block_sparse_moe.gate"

    st_config = {
        "model_type": "mixtral",
        "hidden_size": dim,
        "intermediate_size": expert_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "num_local_experts": n_experts,
        "num_experts_per_tok": top_k,
        "max_position_embeddings": 256,
        "vocab_size": vocab,
    }
    assert moe_from_config(normalize(config)) == moe_from_config(normalize(st_config))
    assert resolve_gguf_arch("mixtral") == "mixtral"


@pytest.mark.parametrize(
    ("wrapper", "backbone", "gguf_arch"),
    [
        ("mistral", "llama", "llama"),
        ("chatglm", "glm4", "glm4"),
        ("gemma3", "gemma3_text", "gemma3"),
        ("gemma4", "gemma4_text", "gemma4"),
        ("gemma4_unified", "gemma4_text", "gemma4"),
        ("gemma4_unified_text", "gemma4_text", "gemma4"),
        ("qwen3_5", "qwen3_5_text", "qwen35"),
        ("qwen3_5_moe", "qwen3_5_moe_text", "qwen35moe"),
        ("qwen4exp", "qwen4exp_text", "qwen4exp"),
        ("qwen4_moe", "qwen4exp_text", "qwen4exp"),
        ("qwen4_moe_text", "qwen4exp_text", "qwen4exp"),
    ],
)
def test_multimodal_and_alias_wrappers_delegate_to_text_backbone(
    wrapper: str,
    backbone: str,
    gguf_arch: str,
) -> None:
    assert gguf_delegate_of(wrapper) == backbone
    assert FAMILIES[backbone].gguf == gguf_arch
    assert resolve_gguf_arch(wrapper) == gguf_arch


def _minimal_delegated_gguf_payload(
    arch_header: str,
    meta_prefix: str,
    target_family: object,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Build a minimal synthetic GGUF metadata + tensor table for any delegated target family."""
    from convert.families.family import Family

    assert isinstance(target_family, Family)
    dim, ffn, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 4, 2, 16
    metadata: dict[str, object] = {
        "general.architecture": arch_header,
        f"{meta_prefix}.block_count": 2,
        f"{meta_prefix}.embedding_length": dim,
        f"{meta_prefix}.feed_forward_length": ffn,
        f"{meta_prefix}.attention.head_count": n_heads,
        f"{meta_prefix}.attention.head_count_kv": n_kv,
        f"{meta_prefix}.attention.key_length": head_dim,
        f"{meta_prefix}.attention.value_length": head_dim,
        f"{meta_prefix}.context_length": 256,
        f"{meta_prefix}.rope.freq_base": 10000.0,
        f"{meta_prefix}.rope.dimension_count": head_dim,
        f"{meta_prefix}.attention.layer_norm_rms_epsilon": 1e-5,
        f"{meta_prefix}.attention.layer_norm_epsilon": 1e-5,
        f"{meta_prefix}.attention.sliding_window": 128,
        f"{meta_prefix}.attention.key_length_mla": head_dim,
        f"{meta_prefix}.attention.value_length_mla": head_dim,
        f"{meta_prefix}.attention.q_lora_rank": 32,
        f"{meta_prefix}.attention.kv_lora_rank": 16,
        f"{meta_prefix}.rope.dimension_count_swa": head_dim,
        f"{meta_prefix}.full_attention_interval": 2,
        f"{meta_prefix}.ssm.conv_kernel": 4,
        f"{meta_prefix}.ssm.state_size": 16,
        f"{meta_prefix}.ssm.group_count": 2,
        f"{meta_prefix}.ssm.time_step_rank": 2,
        f"{meta_prefix}.ssm.inner_size": 32,
        f"{meta_prefix}.expert_count": 4,
        f"{meta_prefix}.expert_used_count": 2,
        f"{meta_prefix}.expert_feed_forward_length": ffn,
        f"{meta_prefix}.expert_shared_feed_forward_length": ffn,
        f"{meta_prefix}.leading_dense_block_count": 0,
    }
    tensors: dict[str, dict[str, object]] = {
        "token_embd.weight": _f32_tensor([vocab, dim]),
        "output_norm.weight": _f32_tensor([dim]),
        "output.weight": _f32_tensor([vocab, dim]),
        "blk.0.attn_norm.weight": _f32_tensor([dim]),
        "blk.0.ffn_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_q.weight": _f32_tensor([n_heads * head_dim, dim]),
        "blk.0.attn_k.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_v.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_output.weight": _f32_tensor([dim, n_heads * head_dim]),
        "blk.0.ffn_gate.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_up.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_down.weight": _f32_tensor([dim, ffn]),
    }
    return metadata, tensors


def test_resolve_gguf_family_covers_all_152_families() -> None:
    """T3137.2.2: Every FAMILIES entry (119 direct + 33 delegated) resolves cleanly via resolve_gguf_family."""
    direct_count = 0
    delegated_count = 0
    for model_type, family in FAMILIES.items():
        resolved = resolve_gguf_family(model_type)
        assert resolved is not None, f"{model_type!r} failed to resolve via resolve_gguf_family"
        gguf_arch, target_type, target_fam = resolved
        assert gguf_arch in GGUF
        assert callable(target_fam.gguf_config)
        assert isinstance(target_fam.gguf_names, tuple) and len(target_fam.gguf_names) == 3
        if family.gguf is not None:
            direct_count += 1
            assert gguf_arch == family.gguf
            assert target_type == model_type
            assert target_fam is family
        else:
            delegated_count += 1
            assert target_type == GGUF_DELEGATES[model_type]
            assert gguf_arch == FAMILIES[target_type].gguf
            assert target_fam is FAMILIES[target_type]
    assert delegated_count == len(GGUF_DELEGATES) == 34
    assert direct_count + delegated_count == len(FAMILIES)
    assert resolve_gguf_family(None) is None
    assert resolve_gguf_family("") is None
    assert resolve_gguf_family("not_a_real_arch_xyz") is None


@pytest.mark.parametrize("wrapper", sorted(GGUF_DELEGATES.keys()))
def test_all_33_delegated_families_gguf_model_resolution(wrapper: str) -> None:
    """T3137.2.2: Every one of the 33 delegated families resolves metadata and tensors through gguf_model."""
    target = GGUF_DELEGATES[wrapper]
    target_family = FAMILIES[target]
    canonical_gguf = target_family.gguf
    assert canonical_gguf is not None

    # 1. Using wrapper as general.architecture with canonical metadata prefix
    meta_canon, tensors = _minimal_delegated_gguf_payload(wrapper, canonical_gguf, target_family)
    header_canon, cfg_canon = gguf_model(meta_canon, tensors, 0)
    assert cfg_canon["model_type"] == target
    assert len(header_canon) > 0

    # 2. Using mixed-case wrapper as general.architecture with wrapper metadata prefix
    meta_wrap, _ = _minimal_delegated_gguf_payload(f"  {wrapper.upper()}  ", wrapper, target_family)
    header_wrap, cfg_wrap = gguf_model(meta_wrap, tensors, 0)
    assert cfg_wrap["model_type"] == target
    assert len(header_wrap) == len(header_canon)
