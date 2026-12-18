"""T3108: Unit tests for bidirectional encoder conversion families."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.encoders import (
    DEFAULT_DEBERTA_NORM_EPS,
    DEFAULT_ENCODER_NORM_EPS,
    DEFAULT_MODERNBERT_ROPE_THETA,
    DEFAULT_NOMIC_ROPE_THETA,
    DEFAULT_ROBERTA_NORM_EPS,
    ENCODER_FAMILY_SPECS,
    encoder_gguf_metadata,
    encoder_tensor_map,
    normalize_encoder_config,
)

ALL_ENCODER_TYPES = (
    "bert",
    "nomic_bert",
    "modernbert",
    "roberta",
    "xlm_roberta",
    "deberta_v2",
    "bge_m3",
    "mpnet",
    "distilbert",
    "albert",
    "electra",
)


def _base_config(model_type: str, **overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "model_type": model_type,
        "vocab_size": 30522,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 512,
    }
    cfg.update(overrides)
    return cfg


def test_all_11_encoder_families_registered() -> None:
    assert set(ENCODER_FAMILY_SPECS) == set(ALL_ENCODER_TYPES)
    for model_type in ALL_ENCODER_TYPES:
        assert model_type in FAMILIES
        spec = ENCODER_FAMILY_SPECS[model_type]
        fam = family_of({"model_type": model_type})
        assert fam is FAMILIES[model_type]
        assert fam.title == spec.title
        assert fam.gguf == spec.gguf_arch
        assert GGUF[spec.gguf_arch] == (model_type, fam)
        assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("bert", "bert"),
        ("nomic-bert", "nomic-bert"),
        ("nomic_bert", "nomic-bert"),
        ("modernbert", "modernbert"),
        ("modern-bert", "modernbert"),
        ("roberta", "roberta"),
        ("xlm-roberta", "xlm-roberta"),
        ("xlm_roberta", "xlm-roberta"),
        ("xlmroberta", "xlm-roberta"),
        ("deberta-v2", "deberta-v2"),
        ("deberta_v2", "deberta-v2"),
        ("deberta-v3", "deberta-v2"),
        ("deberta_v3", "deberta-v2"),
        ("bge-m3", "bge-m3"),
        ("bge_m3", "bge-m3"),
        ("bgem3", "bge-m3"),
        ("mpnet", "mpnet"),
        ("distilbert", "distilbert"),
        ("distil-bert", "distilbert"),
        ("albert", "albert"),
        ("electra", "electra"),
    ],
)
def test_encoder_gguf_aliases_resolve(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


@pytest.mark.parametrize("model_type", ALL_ENCODER_TYPES)
def test_normalize_encoder_config_defaults(model_type: str) -> None:
    spec = ENCODER_FAMILY_SPECS[model_type]
    norm = normalize_encoder_config(_base_config(model_type))
    assert norm["model_type"] == model_type
    assert norm["title"] == spec.title
    assert norm["gguf_arch"] == spec.gguf_arch
    assert norm["encoder_arch"] == spec.encoder_arch
    assert norm["pos_encoding"] == spec.pos_encoding
    assert norm["activation"] == spec.activation
    assert norm["norm_kind"] == spec.norm_kind
    assert norm["pre_norm"] is spec.pre_norm
    assert norm["head_dim"] == 64
    assert norm["pooling"] == spec.default_pooling
    assert norm["has_fused_qkv"] is spec.has_fused_qkv
    assert norm["has_relative_position_bias"] is spec.has_relative_position_bias
    assert norm["has_pooler"] is spec.has_pooler
    assert norm["metadata"]["qkv_layout"] == ("fused" if spec.has_fused_qkv else "separate")
    assert norm["metadata"]["has_relative_position_bias"] is spec.has_relative_position_bias


def test_normalize_encoder_config_specific_defaults_and_aliases() -> None:
    bert = normalize_encoder_config(_base_config("bert"))
    assert bert["layer_norm_eps"] == DEFAULT_ENCODER_NORM_EPS
    assert bert["pooling"] == "cls"
    assert bert["padding_idx"] == 0
    assert bert["metadata"]["pooling_type_id"] == 2

    nomic = normalize_encoder_config(_base_config("nomic_bert"))
    assert nomic["rope_theta"] == DEFAULT_NOMIC_ROPE_THETA
    assert nomic["activation"] == "swiglu"
    assert nomic["has_fused_qkv"] is True
    assert nomic["pre_norm"] is True

    modern = normalize_encoder_config(
        _base_config("modernbert", local_attention=256, global_attn_every_n_layers=4, global_rope_theta=100000.0)
    )
    assert modern["norm_kind"] == "rmsnorm"
    assert modern["activation"] == "geglu"
    assert modern["rope_theta"] == 100000.0
    assert modern["local_attention_window"] == 256
    assert modern["global_attn_every_n_layers"] == 4
    assert normalize_encoder_config(_base_config("modernbert"))["rope_theta"] == DEFAULT_MODERNBERT_ROPE_THETA

    xlmr = normalize_encoder_config(_base_config("xlm_roberta"))
    assert xlmr["layer_norm_eps"] == DEFAULT_ROBERTA_NORM_EPS
    assert xlmr["padding_idx"] == 1
    assert xlmr["type_vocab_size"] == 1

    deberta = normalize_encoder_config(_base_config("deberta_v2"))
    assert deberta["layer_norm_eps"] == DEFAULT_DEBERTA_NORM_EPS
    assert deberta["has_relative_position_bias"] is True
    assert deberta["metadata"]["relative_position_kind"] == "disentangled"

    distil = normalize_encoder_config(
        {
            "model_type": "distilbert",
            "vocab_size": 30522,
            "dim": 512,
            "n_layers": 6,
            "n_heads": 8,
            "hidden_dim": 2048,
            "n_positions": 512,
        }
    )
    assert distil["hidden_size"] == 512
    assert distil["num_hidden_layers"] == 6
    assert distil["num_attention_heads"] == 8
    assert distil["intermediate_size"] == 2048
    assert distil["has_token_type_embeddings"] is False

    albert = normalize_encoder_config(_base_config("albert", embedding_size=128))
    assert albert["embedding_size"] == 128
    assert albert["uses_weight_sharing"] is True


@pytest.mark.parametrize("model_type", ALL_ENCODER_TYPES)
def test_encoder_tensor_map_formats_layers(model_type: str) -> None:
    hf, gguf = encoder_tensor_map(model_type, 3)
    assert set(hf) == set(ENCODER_FAMILY_SPECS[model_type].hf_tensors)
    assert set(gguf) == set(ENCODER_FAMILY_SPECS[model_type].gguf_tensors)
    assert all("{i}" not in name for name in hf.values())
    assert all("{i}" not in name for name in gguf.values())
    assert any(name.startswith("blk.3.") for name in gguf.values())

    if model_type == "albert":
        # HF ALBERT reuses layer 0 weights across all transformer layers.
        assert hf["q_proj"] == "encoder.albert_layer_groups.0.albert_layers.0.attention.query.weight"
        assert gguf["q_proj"] == "blk.3.attn_q.weight"
        assert hf["embedding_hidden_mapping_in"] == "encoder.embedding_hidden_mapping_in.weight"
    elif model_type == "distilbert":
        assert hf["q_proj"] == "transformer.layer.3.attention.q_lin.weight"
        assert gguf["q_proj"] == "blk.3.attn_q.weight"
    elif model_type == "nomic_bert":
        assert hf["qkv_proj"] == "encoder.layers.3.attn.Wqkv.weight"
        assert gguf["qkv_proj"] == "blk.3.attn_qkv.weight"
    elif model_type == "modernbert":
        assert hf["qkv_proj"] == "layers.3.attn.Wqkv.weight"
        assert gguf["qkv_proj"] == "blk.3.attn_qkv.weight"
        assert hf["word_embeddings"] == "embeddings.tok_embeddings.weight"
    elif model_type == "deberta_v2":
        assert hf["rel_embeddings"] == "encoder.rel_embeddings.weight"
        assert gguf["rel_embeddings"] == "token_rel_embd.weight"
    elif model_type == "mpnet":
        assert hf["relative_attention_bias"] == "encoder.relative_attention_bias.weight"
        assert gguf["relative_attention_bias"] == "attn_rel_b.weight"


def test_encoder_gguf_metadata() -> None:
    meta_bert = encoder_gguf_metadata("bert")
    assert meta_bert["general.architecture"] == "bert"
    assert meta_bert["bert.pooling_type"] == 2
    assert meta_bert["qkv_layout"] == "separate"
    assert meta_bert["has_relative_position_bias"] is False

    meta_nomic = encoder_gguf_metadata("nomic_bert", pooling="mean")
    assert meta_nomic["general.architecture"] == "nomic-bert"
    assert meta_nomic["nomic-bert.pooling_type"] == 1
    assert meta_nomic["qkv_layout"] == "fused"

    meta_deberta = encoder_gguf_metadata("deberta_v2", pooling="last_token")
    assert meta_deberta["deberta-v2.pooling_type"] == 3
    assert meta_deberta["has_relative_position_bias"] is True
    assert meta_deberta["relative_position_kind"] == "disentangled"


def test_invalid_encoder_configs_and_args_rejected() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_encoder_config("not-a-dict")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="string model_type"):
        normalize_encoder_config({"vocab_size": 100})

    with pytest.raises(ValueError, match="unknown encoder model_type"):
        normalize_encoder_config(_base_config("gpt2"))

    with pytest.raises(ValueError, match="positive integer vocab_size"):
        normalize_encoder_config(_base_config("bert", vocab_size=0))

    with pytest.raises(ValueError, match="positive integer hidden_size"):
        normalize_encoder_config(_base_config("bert", hidden_size=-64))

    with pytest.raises(ValueError, match="positive integer num_hidden_layers"):
        normalize_encoder_config(_base_config("bert", num_hidden_layers=False))

    with pytest.raises(ValueError, match="divisible by num_attention_heads"):
        normalize_encoder_config(_base_config("bert", hidden_size=100, num_attention_heads=12))

    with pytest.raises(ValueError, match="even for RoPE"):
        normalize_encoder_config(_base_config("modernbert", hidden_size=12, num_attention_heads=4))

    with pytest.raises(ValueError, match="layer_norm_eps"):
        normalize_encoder_config(_base_config("roberta", layer_norm_eps=0.0))

    with pytest.raises(ValueError, match="rope_theta"):
        normalize_encoder_config(_base_config("nomic_bert", rope_theta=float("nan")))

    with pytest.raises(ValueError, match="unsupported pooling"):
        normalize_encoder_config(_base_config("bert", pooling="max"))

    with pytest.raises(ValueError, match="non-negative integer"):
        encoder_tensor_map("bert", -1)

    with pytest.raises(ValueError, match="non-negative integer"):
        encoder_tensor_map("bert", True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown encoder model_type"):
        encoder_tensor_map("unknown", 0)

    with pytest.raises(ValueError, match="unsupported pooling"):
        encoder_gguf_metadata("bert", pooling="invalid")
