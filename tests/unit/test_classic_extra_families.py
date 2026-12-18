"""T3101: Unit tests for additional classic, multilingual, code, and hybrid LLM families."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    GGUF_ARCH_ALIASES,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.classic_extra import (
    CLASSIC_EXTRA_FAMILY_SPECS,
    DEFAULT_PERSIMMON_ROPE_THETA,
    classic_extra_tensor_map,
    normalize_classic_extra_config,
)
from convert.gguf_mapping import gguf_model

EXPECTED_CLASSIC_EXTRA_FAMILIES = (
    "phi",
    "phi2",
    "plamo2",
    "xverse",
    "persimmon",
    "codegen",
    "granite_hybrid",
)


def _f32_tensor(shape: list[int], offset: int = 0) -> dict[str, object]:
    return {"type": 0, "shape": shape, "offset": offset}


@pytest.mark.parametrize("model_type", EXPECTED_CLASSIC_EXTRA_FAMILIES)
def test_classic_extra_family_registered_in_all_tables(model_type: str) -> None:
    assert model_type in CLASSIC_EXTRA_FAMILY_SPECS
    spec = CLASSIC_EXTRA_FAMILY_SPECS[model_type]

    assert model_type in FAMILIES
    fam = FAMILIES[model_type]
    assert family_of({"model_type": model_type}) is fam
    assert fam.title == spec.title
    assert fam.gguf == spec.gguf_arch
    assert GGUF[spec.gguf_arch] == (model_type, fam)
    assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type
    assert resolve_gguf_arch(spec.gguf_arch) == spec.gguf_arch


def test_plamo_legacy_architecture_maps_to_plamo2() -> None:
    assert KNOWN_ARCHITECTURES["PlamoForCausalLM"] == "plamo2"
    assert KNOWN_ARCHITECTURES["Plamo2ForCausalLM"] == "plamo2"


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("phi-1", "phi"),
        ("phi1", "phi"),
        ("phi-1.5", "phi"),
        ("phi1.5", "phi"),
        ("phi1_5", "phi"),
        ("phi-2", "phi2"),
        ("phi_2", "phi2"),
        ("plamo-2", "plamo2"),
        ("plamo_2", "plamo2"),
        ("xverse-7b", "xverse"),
        ("xverse-13b", "xverse"),
        ("xverse-65b", "xverse"),
        ("persimmon-8b", "persimmon"),
        ("adept-persimmon", "persimmon"),
        ("codegen2", "codegen"),
        ("codegen-2", "codegen"),
        ("codegen25", "codegen"),
        ("codegen-2.5", "codegen"),
        ("granite_hybrid", "granitehybrid"),
        ("granite-hybrid", "granitehybrid"),
        ("granite-4-tiny", "granitehybrid"),
    ],
)
def test_classic_extra_gguf_aliases(alias: str, expected: str) -> None:
    assert GGUF_ARCH_ALIASES[alias] == expected
    assert resolve_gguf_arch(alias) == expected


@pytest.mark.parametrize("model_type", EXPECTED_CLASSIC_EXTRA_FAMILIES)
def test_classic_extra_tensor_map_formats_layer_indices(model_type: str) -> None:
    hf, gguf = classic_extra_tensor_map(model_type, 2)
    assert set(hf) == set(CLASSIC_EXTRA_FAMILY_SPECS[model_type].hf_tensors)
    assert set(gguf) == set(CLASSIC_EXTRA_FAMILY_SPECS[model_type].gguf_tensors)
    for val in hf.values():
        assert "{i}" not in val
    for val in gguf.values():
        assert "{i}" not in val
    assert any(".2." in val for val in hf.values())
    assert any(val.startswith("blk.2.") for val in gguf.values())


def test_classic_extra_tensor_map_specific_layouts() -> None:
    # Phi-2 parallel residual: shared input_layernorm, dense out_proj, fc1/fc2 MLP
    hf_phi2, gguf_phi2 = classic_extra_tensor_map("phi2", 0)
    assert hf_phi2["attn_norm"] == "model.layers.0.input_layernorm.weight"
    assert hf_phi2["o_proj"] == "model.layers.0.self_attn.dense.weight"
    assert hf_phi2["up_proj"] == "model.layers.0.mlp.fc1.weight"
    assert hf_phi2["down_proj"] == "model.layers.0.mlp.fc2.weight"
    assert gguf_phi2["o_proj"] == "blk.0.attn_output.weight"

    # PLaMo-2 hybrid SSM + attention mixer
    hf_plamo2, gguf_plamo2 = classic_extra_tensor_map("plamo2", 1)
    assert hf_plamo2["ssm_a_log"] == "model.layers.1.mixer.A_log"
    assert hf_plamo2["gate_up_proj"] == "model.layers.1.mlp.gate_up_proj.weight"
    assert gguf_plamo2["ssm_a_log"] == "blk.1.ssm_a"

    # Persimmon fused QKV + QK LayerNorm
    hf_pers, gguf_pers = classic_extra_tensor_map("persimmon", 4)
    assert hf_pers["qkv_proj"] == "model.layers.4.self_attn.query_key_value.weight"
    assert hf_pers["q_norm"] == "model.layers.4.self_attn.q_layernorm.weight"
    assert gguf_pers["q_norm"] == "blk.4.attn_q_norm.weight"

    # CodeGen GPT-J style transformer.h.{i}
    hf_cg, gguf_cg = classic_extra_tensor_map("codegen", 5)
    assert hf_cg["embed_tokens"] == "transformer.wte.weight"
    assert hf_cg["qkv_proj"] == "transformer.h.5.attn.qkv_proj.weight"
    assert hf_cg["up_proj"] == "transformer.h.5.mlp.fc_in.weight"
    assert gguf_cg["qkv_proj"] == "blk.5.attn_qkv.weight"

    # Granite Hybrid dense Mamba2 + Llama attention
    hf_gh, gguf_gh = classic_extra_tensor_map("granite_hybrid", 3)
    assert hf_gh["ssm_in_proj"] == "model.layers.3.mamba.in_proj.weight"
    assert hf_gh["q_proj"] == "model.layers.3.self_attn.q_proj.weight"
    assert gguf_gh["ssm_in_proj"] == "blk.3.ssm_in.weight"


def test_classic_extra_tensor_map_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="unknown classic_extra model_type"):
        classic_extra_tensor_map("not_a_family", 0)
    with pytest.raises(ValueError, match="layer_idx"):
        classic_extra_tensor_map("phi2", -1)
    with pytest.raises(ValueError, match="layer_idx"):
        classic_extra_tensor_map("phi2", True)  # type: ignore[arg-type]


def test_normalize_classic_extra_configs_across_variants() -> None:
    # Phi-1.5 parallel Attention+MLP with partial RoPE 0.5
    phi = normalize_classic_extra_config(
        {
            "model_type": "phi",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 24,
            "num_attention_heads": 32,
            "max_position_embeddings": 2048,
        }
    )
    assert phi["parallel_residual"] is True
    assert phi["norm_kind"] == "layernorm"
    assert phi["hidden_act"] == "gelu_new"
    assert phi["partial_rotary_factor"] == pytest.approx(0.5)
    assert phi["rotary_dim"] == 32
    assert phi["has_bias"] is True

    # Phi-2 parallel Attention+MLP with partial RoPE 0.4
    phi2 = normalize_classic_extra_config(
        {
            "model_type": "phi2",
            "hidden_size": 2560,
            "intermediate_size": 10240,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "max_position_embeddings": 2048,
            "qk_layernorm": True,
        }
    )
    assert phi2["parallel_residual"] is True
    assert phi2["partial_rotary_factor"] == pytest.approx(0.4)
    assert phi2["rotary_dim"] == 32
    assert phi2["qk_norm"] is True

    # PLaMo-2 hybrid SSM + Attention + plamo2 tokenizer
    plamo2 = normalize_classic_extra_config(
        {
            "model_type": "plamo2",
            "hidden_size": 4096,
            "intermediate_size": 10752,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "mamba_d_state": 64,
            "mamba_d_conv": 4,
            "mamba_num_heads": 64,
            "layer_types": ["mamba", "mamba", "attention", "mamba"],
        }
    )
    assert plamo2["uses_ssm"] is True
    assert plamo2["tokenizer_kind"] == "plamo2"
    assert plamo2["qk_norm"] is True
    assert plamo2["mamba_d_state"] == 64
    assert plamo2["mamba_num_heads"] == 64
    assert plamo2["layer_types"] == ["mamba", "mamba", "attention", "mamba"]

    # XVERSE multilingual dense Transformer
    xverse = normalize_classic_extra_config(
        {
            "model_type": "xverse",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "max_position_embeddings": 4096,
        }
    )
    assert xverse["norm_kind"] == "rmsnorm"
    assert xverse["norm_eps"] == pytest.approx(1e-6)
    assert xverse["hidden_act"] == "silu"
    assert xverse["uses_ssm"] is False

    # Persimmon with ReLU^2, QK norm, rope_theta=25000
    persimmon = normalize_classic_extra_config(
        {
            "model_type": "persimmon",
            "hidden_size": 4096,
            "intermediate_size": 16384,
            "num_hidden_layers": 36,
            "num_attention_heads": 64,
            "max_position_embeddings": 16384,
        }
    )
    assert persimmon["hidden_act"] == "relu2"
    assert persimmon["qk_norm"] is True
    assert persimmon["rope_theta"] == pytest.approx(DEFAULT_PERSIMMON_ROPE_THETA)
    assert persimmon["partial_rotary_factor"] == pytest.approx(0.5)
    assert persimmon["rotary_dim"] == 32

    # CodeGen with GPT-style keys (n_embd, n_layer, n_head, rotary_dim, n_positions)
    codegen = normalize_classic_extra_config(
        {
            "model_type": "codegen",
            "n_embd": 2048,
            "n_layer": 28,
            "n_head": 16,
            "rotary_dim": 64,
            "n_positions": 2048,
        }
    )
    assert codegen["hidden_size"] == 2048
    assert codegen["num_hidden_layers"] == 28
    assert codegen["num_attention_heads"] == 16
    assert codegen["head_dim"] == 128
    assert codegen["rotary_dim"] == 64
    assert codegen["partial_rotary_factor"] == pytest.approx(0.5)
    assert codegen["intermediate_size"] == 8192
    assert codegen["parallel_residual"] is True

    # Granite Hybrid with SSM + scaling multipliers
    granite_hybrid = normalize_classic_extra_config(
        {
            "model_type": "granite_hybrid",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "mamba_d_state": 128,
            "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22,
            "attention_multiplier": 0.015625,
            "logits_scaling": 16.0,
            "layer_types": ["mamba", "attention"],
        }
    )
    assert granite_hybrid["uses_ssm"] is True
    assert granite_hybrid["tie_word_embeddings"] is True
    assert granite_hybrid["mamba_d_state"] == 128
    assert granite_hybrid["embedding_multiplier"] == pytest.approx(12.0)
    assert granite_hybrid["residual_multiplier"] == pytest.approx(0.22)
    assert granite_hybrid["attention_multiplier"] == pytest.approx(0.015625)
    assert granite_hybrid["logits_scaling"] == pytest.approx(16.0)


def test_normalize_classic_extra_config_validation_errors() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_classic_extra_config("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown classic_extra model_type"):
        normalize_classic_extra_config({"model_type": "llama"})
    with pytest.raises(ValueError, match="hidden_size"):
        normalize_classic_extra_config(
            {"model_type": "phi", "hidden_size": 0, "num_hidden_layers": 2, "num_attention_heads": 4}
        )
    with pytest.raises(ValueError, match="divisible"):
        normalize_classic_extra_config(
            {"model_type": "xverse", "hidden_size": 100, "num_hidden_layers": 2, "num_attention_heads": 8}
        )
    with pytest.raises(ValueError, match="partial_rotary_factor"):
        normalize_classic_extra_config(
            {
                "model_type": "phi2",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "partial_rotary_factor": 1.5,
            }
        )
    with pytest.raises(ValueError, match="rotary_dim"):
        normalize_classic_extra_config(
            {
                "model_type": "codegen",
                "n_embd": 256,
                "n_layer": 2,
                "n_head": 4,
                "rotary_dim": 128,
            }
        )


@pytest.mark.parametrize(
    ("arch", "expected_model_type"),
    [
        ("phi", "phi"),
        ("phi2", "phi2"),
        ("plamo2", "plamo2"),
        ("xverse", "xverse"),
        ("persimmon", "persimmon"),
        ("codegen", "codegen"),
        ("granitehybrid", "granite_hybrid"),
    ],
)
def test_classic_extra_gguf_synthetic_header_mapping(arch: str, expected_model_type: str) -> None:
    dim, ffn, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 4, 2, 16
    metadata = {
        "general.architecture": arch,
        f"{arch}.block_count": 2,
        f"{arch}.embedding_length": dim,
        f"{arch}.feed_forward_length": ffn,
        f"{arch}.attention.head_count": n_heads,
        f"{arch}.attention.head_count_kv": n_kv,
        f"{arch}.attention.key_length": head_dim,
        f"{arch}.context_length": 128,
        f"{arch}.rope.freq_base": 10000.0,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
    }
    tensors = {
        "token_embd.weight": _f32_tensor([vocab, dim]),
        "output_norm.weight": _f32_tensor([dim]),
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
    if expected_model_type in ("phi", "phi2", "persimmon", "codegen"):
        tensors["blk.0.attn_qkv.weight"] = _f32_tensor([3 * dim, dim])
    header, config = gguf_model(metadata, tensors, 0)
    assert config["model_type"] == expected_model_type
    if expected_model_type in ("phi", "phi2", "persimmon", "codegen"):
        assert "wte.weight" in header
        assert "h.0.attn.c_attn.weight" in header
        assert header["h.0.attn.c_attn.weight"]["transposed"] is True
    else:
        assert "model.embed_tokens.weight" in header
        assert "model.layers.0.self_attn.q_proj.weight" in header
        assert header["model.layers.0.self_attn.q_proj.weight"]["turned"] == n_heads
        assert header["model.layers.0.self_attn.k_proj.weight"]["turned"] == n_kv
