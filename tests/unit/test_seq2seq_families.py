"""T3109: Unit tests for Encoder-Decoder (Seq2Seq) conversion families."""

from __future__ import annotations

import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    resolve_gguf_arch,
    suggest_family_for_architecture,
)
from convert.families.seq2seq import (
    SEQ2SEQ_FAMILY_SPECS,
    normalize_seq2seq_config,
    seq2seq_tensor_map,
)

EXPECTED_TYPES = (
    "t5",
    "mt5",
    "umt5",
    "byt5",
    "t5gemma",
    "bart",
    "mbart",
    "nllb",
    "m2m_100",
    "marian",
)


def test_seq2seq_families_registered_in_registry() -> None:
    assert tuple(SEQ2SEQ_FAMILY_SPECS) == EXPECTED_TYPES
    for model_type in EXPECTED_TYPES:
        spec = SEQ2SEQ_FAMILY_SPECS[model_type]
        assert model_type in FAMILIES
        assert FAMILIES[model_type].title == spec.title
        assert FAMILIES[model_type].gguf == spec.gguf_arch
        assert spec.gguf_arch in GGUF
        assert GGUF[spec.gguf_arch][0] == model_type
        assert spec.hf_architecture in KNOWN_ARCHITECTURES


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("t5", "t5"),
        ("flan-t5", "t5"),
        ("flan_t5", "t5"),
        ("t5-v1.1", "t5"),
        ("t5encoder", "t5"),
        ("mt5", "mt5"),
        ("m-t5", "mt5"),
        ("umt5", "umt5"),
        ("um-t5", "umt5"),
        ("byt5", "byt5"),
        ("by-t5", "byt5"),
        ("t5gemma", "t5gemma"),
        ("t5-gemma", "t5gemma"),
        ("bart", "bart"),
        ("mbart", "mbart"),
        ("m-bart", "mbart"),
        ("nllb", "nllb"),
        ("nllb-200", "nllb"),
        ("nllb200", "nllb"),
        ("m2m_100", "m2m_100"),
        ("m2m100", "m2m_100"),
        ("m2m-100", "m2m_100"),
        ("marian", "marian"),
        ("opus-mt", "marian"),
    ],
)
def test_seq2seq_gguf_aliases_resolve(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


@pytest.mark.parametrize(
    ("arch", "model_type"),
    [
        ("T5ForConditionalGeneration", "t5"),
        ("MT5ForConditionalGeneration", "mt5"),
        ("UMT5ForConditionalGeneration", "umt5"),
        ("T5GemmaForConditionalGeneration", "t5gemma"),
        ("BartForConditionalGeneration", "bart"),
        ("MBartForConditionalGeneration", "mbart"),
        ("M2M100ForConditionalGeneration", "m2m_100"),
        ("MarianMTModel", "marian"),
    ],
)
def test_suggest_family_for_seq2seq_architectures(arch: str, model_type: str) -> None:
    suggestions = suggest_family_for_architecture(arch, limit=1)
    assert len(suggestions) == 1
    assert suggestions[0].model_type == model_type
    assert suggestions[0].match_kind == "exact"


def test_normalize_t5_family_variants() -> None:
    base_t5 = {
        "model_type": "t5",
        "vocab_size": 32128,
        "d_model": 512,
        "d_kv": 64,
        "d_ff": 2048,
        "num_heads": 8,
        "num_layers": 6,
        "num_decoder_layers": 6,
        "feed_forward_proj": "relu",
        "relative_attention_num_buckets": 32,
        "relative_attention_max_distance": 128,
        "layer_norm_epsilon": 1e-6,
    }
    norm = normalize_seq2seq_config(base_t5)
    assert norm["model_type"] == "t5"
    assert norm["pos_encoding"] == "relative_bias"
    assert norm["norm_kind"] == "rmsnorm"
    assert norm["activation"] == "relu"
    assert norm["is_gated_act"] is False
    assert norm["uses_relative_position_bias"] is True
    assert norm["encoder_layers"] == 6
    assert norm["decoder_layers"] == 6
    assert norm["d_kv"] == 64

    flan = normalize_seq2seq_config({**base_t5, "feed_forward_proj": "gated-gelu"})
    assert flan["activation"] == "gelu"
    assert flan["is_gated_act"] is True

    mt5 = normalize_seq2seq_config({**base_t5, "model_type": "mt5", "vocab_size": 250112})
    assert mt5["is_gated_act"] is True
    assert mt5["tie_word_embeddings"] is False

    umt5 = normalize_seq2seq_config({**base_t5, "model_type": "umt5", "num_decoder_layers": 4})
    assert umt5["encoder_layers"] == 6
    assert umt5["decoder_layers"] == 4

    byt5 = normalize_seq2seq_config({**base_t5, "model_type": "byt5", "vocab_size": 384})
    assert byt5["byte_level"] is True


def test_normalize_t5gemma_nested_config() -> None:
    cfg = {
        "model_type": "t5gemma",
        "encoder": {
            "vocab_size": 256000,
            "hidden_size": 1152,
            "num_hidden_layers": 18,
            "num_attention_heads": 9,
            "head_dim": 128,
            "intermediate_size": 4608,
        },
        "decoder": {
            "num_hidden_layers": 12,
            "num_attention_heads": 9,
            "intermediate_size": 4608,
        },
    }
    norm = normalize_seq2seq_config(cfg)
    assert norm["model_type"] == "t5gemma"
    assert norm["pos_encoding"] == "rope"
    assert norm["d_model"] == 1152
    assert norm["d_kv"] == 128
    assert norm["encoder_layers"] == 18
    assert norm["decoder_layers"] == 12
    assert norm["encoder_ffn_dim"] == 4608
    assert norm["decoder_ffn_dim"] == 4608
    assert norm["scale_embedding"] is True
    assert norm["uses_relative_position_bias"] is False


def test_normalize_bart_mbart_nllb_m2m100_marian() -> None:
    bart = normalize_seq2seq_config(
        {
            "model_type": "bart",
            "vocab_size": 50265,
            "d_model": 768,
            "encoder_layers": 6,
            "decoder_layers": 6,
            "encoder_attention_heads": 12,
            "decoder_attention_heads": 12,
            "encoder_ffn_dim": 3072,
            "decoder_ffn_dim": 3072,
            "forced_bos_token_id": 0,
        }
    )
    assert bart["normalize_before"] is False
    assert bart["scale_embedding"] is False
    assert bart["forced_bos_token_id"] == 0
    assert bart["d_kv"] == 64

    nllb = normalize_seq2seq_config(
        {
            "model_type": "nllb",
            "vocab_size": 256206,
            "d_model": 1024,
            "encoder_layers": 12,
            "decoder_layers": 12,
            "encoder_attention_heads": 16,
            "decoder_attention_heads": 16,
            "encoder_ffn_dim": 4096,
            "decoder_ffn_dim": 4096,
            "lang_code_to_id": {"eng_Latn": 256047, "jpn_Jpan": 256079},
        }
    )
    assert nllb["pos_encoding"] == "sinusoidal"
    assert nllb["normalize_before"] is True
    assert nllb["scale_embedding"] is True
    assert nllb["supports_lang_codes"] is True
    assert nllb["lang_code_to_id"] == {"eng_Latn": 256047, "jpn_Jpan": 256079}

    mbart = normalize_seq2seq_config(
        {
            "model_type": "mbart",
            "vocab_size": 250054,
            "d_model": 1024,
            "encoder_layers": 12,
            "decoder_layers": 12,
            "encoder_attention_heads": 16,
            "decoder_attention_heads": 16,
            "encoder_ffn_dim": 4096,
            "decoder_ffn_dim": 4096,
        }
    )
    assert mbart["supports_lang_codes"] is True
    assert mbart["normalize_before"] is True

    m2m = normalize_seq2seq_config(
        {
            "model_type": "m2m_100",
            "vocab_size": 128112,
            "d_model": 1024,
            "encoder_layers": 12,
            "decoder_layers": 12,
            "encoder_attention_heads": 16,
            "decoder_attention_heads": 16,
            "encoder_ffn_dim": 4096,
            "decoder_ffn_dim": 4096,
        }
    )
    assert m2m["pos_encoding"] == "sinusoidal"
    assert m2m["supports_lang_codes"] is True

    marian = normalize_seq2seq_config(
        {
            "model_type": "marian",
            "vocab_size": 65001,
            "d_model": 512,
            "encoder_layers": 6,
            "decoder_layers": 6,
            "encoder_attention_heads": 8,
            "decoder_attention_heads": 8,
            "encoder_ffn_dim": 2048,
            "decoder_ffn_dim": 2048,
        }
    )
    assert marian["activation"] == "swish"
    assert marian["scale_embedding"] is True
    assert marian["normalize_before"] is False


@pytest.mark.parametrize("model_type", EXPECTED_TYPES)
def test_seq2seq_tensor_map_formats_layers(model_type: str) -> None:
    hf, gguf = seq2seq_tensor_map(model_type, 3)
    assert set(hf) == set(gguf)
    assert "dec_cross_q_proj" in hf
    assert "dec_cross_k_proj" in hf
    assert "dec_cross_v_proj" in hf
    assert "dec_cross_o_proj" in hf
    assert "enc_q_proj" in hf
    assert "dec_q_proj" in hf
    assert all("{i}" not in name for name in hf.values())
    assert all("{i}" not in name for name in gguf.values())
    assert ".3." in hf["enc_q_proj"]
    assert "enc.blk.3." in gguf["enc_q_proj"]
    assert "dec.blk.3." in gguf["dec_cross_q_proj"]
    if SEQ2SEQ_FAMILY_SPECS[model_type].uses_relative_position_bias:
        assert "relative_attention_bias" in hf["enc_rel_attn_bias"]
        assert "attn_rel_b" in gguf["enc_rel_attn_bias"]


def test_seq2seq_invalid_config_validation() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_seq2seq_config("not-a-dict")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unknown seq2seq model_type"):
        normalize_seq2seq_config({"model_type": "bert"})

    valid = {
        "model_type": "t5",
        "vocab_size": 1000,
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 2,
        "d_ff": 128,
    }

    with pytest.raises(ValueError, match="positive integer vocab_size"):
        normalize_seq2seq_config({**valid, "vocab_size": 0})

    with pytest.raises(ValueError, match="positive integer d_model"):
        normalize_seq2seq_config({**valid, "d_model": True})

    with pytest.raises(ValueError, match="divisible"):
        normalize_seq2seq_config({**valid, "d_model": 65})

    with pytest.raises(ValueError, match="positive norm_eps"):
        normalize_seq2seq_config({**valid, "layer_norm_epsilon": -1e-6})

    with pytest.raises(ValueError, match="relative_attention_num_buckets"):
        normalize_seq2seq_config({**valid, "relative_attention_num_buckets": 0})

    with pytest.raises(ValueError, match="forced_bos_token_id"):
        normalize_seq2seq_config({**valid, "model_type": "bart", "forced_bos_token_id": -1})

    with pytest.raises(ValueError, match="lang_code_to_id"):
        normalize_seq2seq_config({**valid, "model_type": "nllb", "lang_code_to_id": ["eng_Latn"]})

    with pytest.raises(ValueError, match="non-empty strings"):
        normalize_seq2seq_config({**valid, "model_type": "nllb", "lang_code_to_id": {"": 1}})

    with pytest.raises(ValueError, match="non-negative integer"):
        seq2seq_tensor_map("t5", -1)

    with pytest.raises(ValueError, match="unknown seq2seq model_type"):
        seq2seq_tensor_map("llama", 0)
