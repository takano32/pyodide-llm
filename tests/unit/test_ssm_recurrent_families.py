"""T3099: Unit tests for standalone SSM / Recurrent converter families."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
    suggest_family_for_architecture,
)
from convert.families.ssm_recurrent import (
    DEFAULT_ATTENTION_WINDOW_SIZE,
    DEFAULT_CONV_KERNEL,
    DEFAULT_MAMBA1_STATE_SIZE,
    DEFAULT_MAMBA2_CHUNK_SIZE,
    DEFAULT_MAMBA2_HEAD_DIM,
    DEFAULT_MAMBA2_STATE_SIZE,
    DEFAULT_RECURRENT_GEMMA_NORM_EPS,
    DEFAULT_RWKV6_HEAD_SIZE,
    DEFAULT_ZAMBA2_STATE_SIZE,
    SSM_RECURRENT_SPECS,
    normalize_ssm_recurrent_config,
    ssm_recurrent_tensor_map,
)

ALL_MODEL_TYPES = (
    "mamba",
    "mamba2",
    "falcon_mamba",
    "zamba",
    "zamba2",
    "recurrent_gemma",
    "rwkv6",
)


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_registry_and_gguf_entries(model_type: str) -> None:
    assert model_type in FAMILIES
    assert model_type in SSM_RECURRENT_SPECS
    spec = SSM_RECURRENT_SPECS[model_type]
    family = family_of({"model_type": model_type})
    assert family is FAMILIES[model_type]
    assert family.title == spec.title
    assert family.gguf == spec.gguf_arch
    assert family.gguf is not None
    assert GGUF[spec.gguf_arch] == (model_type, family)
    assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type
    assert resolve_gguf_arch(spec.gguf_arch) == spec.gguf_arch
    suggestions = suggest_family_for_architecture(spec.hf_architecture, limit=1)
    assert suggestions and suggestions[0].model_type == model_type
    assert suggestions[0].match_kind == "exact"


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("mamba-1", "mamba"),
        ("mamba1", "mamba"),
        ("mamba-2", "mamba2"),
        ("falcon-mamba", "falcon_mamba"),
        ("falconmamba", "falcon_mamba"),
        ("zamba-1", "zamba"),
        ("zamba-2", "zamba2"),
        ("recurrent-gemma", "recurrent_gemma"),
        ("recurrentgemma", "recurrent_gemma"),
        ("griffin", "recurrent_gemma"),
        ("rwkv-6", "rwkv6"),
        ("rwkv6qwen2", "rwkv6"),
        ("finch", "rwkv6"),
    ],
)
def test_gguf_aliases_resolve(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


def test_normalize_mamba1_variants() -> None:
    mamba = normalize_ssm_recurrent_config(
        {"model_type": "mamba", "hidden_size": 768, "num_hidden_layers": 24}
    )
    assert mamba["kind"] == "mamba1"
    assert mamba["d_model"] == 768
    assert mamba["d_inner"] == 1536
    assert mamba["state_size"] == DEFAULT_MAMBA1_STATE_SIZE
    assert mamba["conv_kernel"] == DEFAULT_CONV_KERNEL
    assert mamba["time_step_rank"] == 48
    assert mamba["has_mixer_rms"] is False
    assert mamba["shared_attn"] is False
    assert mamba["state_bytes_per_layer"] == ((3 * 1536) + (1536 * 16)) * 4

    falcon = normalize_ssm_recurrent_config(
        {
            "model_type": "falcon_mamba",
            "hidden_size": 512,
            "num_hidden_layers": 8,
            "time_step_rank": 32,
            "use_conv_bias": False,
        }
    )
    assert falcon["has_mixer_rms"] is True
    assert falcon["time_step_rank"] == 32
    assert falcon["use_conv_bias"] is False

    zamba = normalize_ssm_recurrent_config(
        {
            "model_type": "zamba",
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "layers_block_type": ["mamba", "mamba", "hybrid", "mamba"],
        }
    )
    assert zamba["shared_attn"] is True
    assert zamba["layer_types"] == ["mamba", "mamba", "hybrid", "mamba"]


def test_normalize_mamba2_and_zamba2() -> None:
    mamba2 = normalize_ssm_recurrent_config(
        {"model_type": "mamba2", "hidden_size": 512, "num_hidden_layers": 12}
    )
    assert mamba2["kind"] == "mamba2"
    assert mamba2["d_inner"] == 1024
    assert mamba2["head_dim"] == DEFAULT_MAMBA2_HEAD_DIM
    assert mamba2["n_heads"] == 16
    assert mamba2["state_size"] == DEFAULT_MAMBA2_STATE_SIZE
    assert mamba2["n_groups"] == 1
    assert mamba2["chunk_size"] == DEFAULT_MAMBA2_CHUNK_SIZE
    assert mamba2["conv_dim"] == 1024 + 2 * 1 * 128

    zamba2 = normalize_ssm_recurrent_config(
        {
            "model_type": "zamba2",
            "hidden_size": 256,
            "num_hidden_layers": 6,
            "num_heads": 8,
            "head_dim": 64,
            "n_groups": 2,
            "num_mem_blocks": 2,
        }
    )
    assert zamba2["shared_attn"] is True
    assert zamba2["state_size"] == DEFAULT_ZAMBA2_STATE_SIZE
    assert zamba2["d_inner"] == 512
    assert zamba2["num_mem_blocks"] == 2
    assert zamba2["conv_dim"] == 512 + 2 * 2 * 64


def test_normalize_recurrent_gemma() -> None:
    cfg = normalize_ssm_recurrent_config(
        {
            "model_type": "recurrent_gemma",
            "hidden_size": 256,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "rnn_hidden_size": 512,
        }
    )
    assert cfg["kind"] == "rg_lru"
    assert cfg["norm_eps"] == DEFAULT_RECURRENT_GEMMA_NORM_EPS
    assert cfg["attention_window_size"] == DEFAULT_ATTENTION_WINDOW_SIZE
    assert cfg["head_dim"] == 64
    assert cfg["layer_types"] == ["recurrent", "recurrent", "attention", "recurrent", "recurrent", "attention"]
    assert cfg["n_recurrent_layers"] == 4
    assert cfg["n_attn_layers"] == 2
    assert cfg["state_bytes_per_layer"] == ((3 * 512) + 512) * 4


def test_normalize_rwkv6() -> None:
    cfg = normalize_ssm_recurrent_config(
        {"model_type": "rwkv6", "hidden_size": 256, "num_hidden_layers": 8}
    )
    assert cfg["kind"] == "rwkv6"
    assert cfg["head_size"] == DEFAULT_RWKV6_HEAD_SIZE
    assert cfg["n_heads"] == 4
    assert cfg["intermediate_size"] == int(256 * 3.5)
    assert cfg["layer_types"] == ["rwkv6"] * 8
    assert cfg["state_bytes_per_layer"] == (4 * 64 * 64 + 2 * 256) * 4


@pytest.mark.parametrize("model_type", ALL_MODEL_TYPES)
def test_tensor_mapping_formats_layer_index(model_type: str) -> None:
    hf, gguf = ssm_recurrent_tensor_map(model_type, 3)
    assert set(hf) == set(gguf)
    assert all("{i}" not in name for name in hf.values())
    assert all("{i}" not in name for name in gguf.values())
    assert any("blk.3." in name for name in gguf.values())
    assert any(".3." in name for name in hf.values())


def test_rwkv6_and_recurrent_gemma_tensor_names() -> None:
    hf_rg, gguf_rg = ssm_recurrent_tensor_map("recurrent_gemma", 1)
    assert hf_rg["recurrent_param"] == "model.layers.1.temporal_block.rg_lru.recurrent_param"
    assert gguf_rg["recurrent_param"] == "blk.1.rg_lru_a"

    hf_r6, gguf_r6 = ssm_recurrent_tensor_map("rwkv6", 2)
    assert hf_r6["time_faaaa"] == "rwkv.blocks.2.attention.time_faaaa"
    assert gguf_r6["time_faaaa"] == "blk.2.time_mix_first"


def test_invalid_config_diagnostics() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_ssm_recurrent_config(["not", "a", "dict"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown SSM/recurrent model_type"):
        normalize_ssm_recurrent_config({"model_type": "unknown_ssm"})

    with pytest.raises(ValueError, match="positive integer hidden_size"):
        normalize_ssm_recurrent_config({"model_type": "mamba", "hidden_size": 0, "num_hidden_layers": 2})

    with pytest.raises(ValueError, match="positive integer num_hidden_layers"):
        normalize_ssm_recurrent_config({"model_type": "mamba", "hidden_size": 64, "num_hidden_layers": True})

    with pytest.raises(ValueError, match="divisible by head_dim"):
        normalize_ssm_recurrent_config(
            {"model_type": "mamba2", "hidden_size": 50, "num_hidden_layers": 2, "head_dim": 64}
        )

    with pytest.raises(ValueError, match="divisible by n_groups"):
        normalize_ssm_recurrent_config(
            {
                "model_type": "mamba2",
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "num_heads": 7,
                "n_groups": 3,
            }
        )

    with pytest.raises(ValueError, match="non-negative integer num_mem_blocks"):
        normalize_ssm_recurrent_config(
            {"model_type": "zamba2", "hidden_size": 256, "num_hidden_layers": 2, "num_mem_blocks": -1}
        )

    with pytest.raises(ValueError, match="divisible by num_attention_heads"):
        normalize_ssm_recurrent_config(
            {
                "model_type": "recurrent_gemma",
                "hidden_size": 100,
                "num_hidden_layers": 3,
                "num_attention_heads": 3,
            }
        )

    with pytest.raises(ValueError, match="divisible by head_size"):
        normalize_ssm_recurrent_config(
            {"model_type": "rwkv6", "hidden_size": 100, "num_hidden_layers": 2, "head_size": 64}
        )

    with pytest.raises(ValueError, match="unknown SSM/recurrent model_type"):
        ssm_recurrent_tensor_map("bad_type", 0)

    with pytest.raises(ValueError, match="non-negative integer"):
        ssm_recurrent_tensor_map("mamba", -1)
