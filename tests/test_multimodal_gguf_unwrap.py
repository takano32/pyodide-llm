"""Unit tests for T3058: multimodal GGUF text-backbone extraction and config.json unwrap."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.config import normalize
from convert.families import (
    MULTIMODAL_MODEL_TYPE_ALIASES,
    TEXT_CONFIG_KEYS,
    is_multimodal_config,
    unwrap_text_config,
)
from convert.gguf_mapping import gguf_model
from convert.gguf_validate import (
    COMPATIBLE_GGUF_ARCHITECTURES,
    gguf_agrees,
    is_auxiliary_multimodal_key,
)


def _base_own(model_type: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model_type": model_type,
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    base.update(overrides)
    return base


def _lfm2_text_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "lfm2",
        "num_hidden_layers": 16,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "hidden_size": 1024,
        "block_ff_dim": 6656,
        "block_auto_adjust_ff_dim": True,
        "block_ffn_dim_multiplier": 1.0,
        "block_multiple_of": 256,
        "conv_L_cache": 3,
        "full_attn_idxs": [2, 5, 8, 10, 12, 14],
        "rope_theta": 1_000_000.0,
        "norm_eps": 1e-5,
        "tie_embedding": True,
    }
    cfg.update(overrides)
    return cfg


def _lfm3_text_config(**overrides: Any) -> dict[str, Any]:
    layer_types = [
        "conv" if i % 4 != 3 else ("full_attention" if i % 8 == 7 else "sliding_attention")
        for i in range(24)
    ]
    cfg: dict[str, Any] = {
        "model_type": "lfm3",
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "conv_L_cache": 7,
        "layer_types": layer_types,
        "sliding_window": 256,
        "rope_parameters": {
            "full_attention": {"rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_theta": 10_000.0, "partial_rotary_factor": 1.0},
        },
        "norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    cfg.update(overrides)
    return cfg


def test_text_config_keys_and_aliases_present() -> None:
    for key in ("text_config", "llm_config", "language_config", "lfm"):
        assert key in TEXT_CONFIG_KEYS
    for composite, backbone in (
        ("lfm2_vl", "lfm2"),
        ("lfm2_audio", "lfm2"),
        ("lfm3_vl", "lfm3"),
        ("lfm3_audio", "lfm3"),
        ("lfm3_omni", "lfm3"),
        ("granite_vision", "granite"),
        ("phi4_multimodal", "phi3"),
        ("qwen2_5_vl", "qwen2"),
        ("qwen3_vl", "qwen3"),
    ):
        assert MULTIMODAL_MODEL_TYPE_ALIASES[composite] == backbone
        assert (backbone, composite) in COMPATIBLE_GGUF_ARCHITECTURES


@pytest.mark.parametrize("wrapper_key", ["text_config", "llm_config", "language_config", "lfm"])
def test_unwrap_text_config_supports_all_wrapper_keys(wrapper_key: str) -> None:
    wrapped = {
        "model_type": "lfm2_vl",
        "bos_token_id": 1,
        "eos_token_id": 7,
        "tie_word_embeddings": True,
        "vision_config": {"hidden_size": 768, "num_hidden_layers": 27},
        wrapper_key: {
            "model_type": "lfm2",
            "hidden_size": 1024,
            "num_hidden_layers": 16,
        },
    }
    assert is_multimodal_config(wrapped)
    unwrapped = unwrap_text_config(wrapped)
    assert unwrapped["model_type"] == "lfm2"
    assert unwrapped["hidden_size"] == 1024
    assert unwrapped["bos_token_id"] == 1
    assert unwrapped["eos_token_id"] == 7
    assert unwrapped["tie_word_embeddings"] is True


def test_unwrap_lfm2_audio_without_top_level_model_type() -> None:
    cfg = {
        "architectures": ["Lfm2AudioForConditionalGeneration"],
        "codebooks": 8,
        "encoder": {"hidden_size": 512},
        "lfm": _lfm2_text_config(),
    }
    assert is_multimodal_config(cfg)
    norm = normalize(cfg)
    assert norm["model_type"] == "lfm2"
    assert norm["intermediate_size"] == 4608
    assert norm["num_hidden_layers"] == 16


def test_gguf_agrees_lfm2_vl_and_audio_normalized_and_raw() -> None:
    vl_cfg = {
        "model_type": "lfm2_vl",
        "bos_token_id": 1,
        "eos_token_id": 7,
        "vision_config": {"hidden_size": 768, "num_hidden_layers": 27},
        "text_config": _lfm2_text_config(),
    }
    own = normalize(
        _base_own(
            "lfm2",
            intermediate_size=4608,
            conv_L_cache=3,
            layer_types=normalize(_lfm2_text_config())["layer_types"],
            block_auto_adjust_ff_dim=False,
        )
    )
    gguf_agrees(own, normalize(vl_cfg))
    # Direct raw composite config should also unwrap inside gguf_agrees when normalized fields align.
    raw_vl_simple = {
        "model_type": "lfm2_vl",
        "vision_config": {"hidden_size": 768},
        "text_config": {
            "model_type": "lfm2",
            "num_hidden_layers": 16,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "hidden_size": 1024,
            "intermediate_size": 4608,
            "block_auto_adjust_ff_dim": False,
            "conv_L_cache": 3,
            "layer_types": own["layer_types"],
            "rope_theta": 1_000_000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
        },
    }
    gguf_agrees(own, raw_vl_simple)


def test_gguf_agrees_lfm3_vl_audio_omni() -> None:
    text_cfg = _lfm3_text_config()
    norm_text = normalize(text_cfg)
    own = normalize(
        {
            **norm_text,
            "model_type": "lfm3",
        }
    )
    for model_type, key in (("lfm3_vl", "text_config"), ("lfm3_audio", "lfm"), ("lfm3_omni", "text_config")):
        composite = {
            "model_type": model_type,
            "tie_word_embeddings": True,
            "vision_config": {"hidden_size": 1024},
            "audio_encoder_config": {"hidden_size": 512},
            key: {**text_cfg},
        }
        gguf_agrees(own, normalize(composite))


def test_gguf_agrees_allows_single_trailing_aux_block_for_multimodal() -> None:
    text_cfg = {
        "model_type": "qwen2",
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "hidden_size": 512,
        "intermediate_size": 2048,
        "rope_theta": 1_000_000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    mm_cfg = {
        "model_type": "qwen2_5_vl",
        "vision_config": {"hidden_size": 1280},
        "text_config": text_cfg,
    }
    own_plus_one = _base_own(
        "qwen2",
        num_hidden_layers=9,
        num_attention_heads=8,
        num_key_value_heads=4,
        hidden_size=512,
        intermediate_size=2048,
        rms_norm_eps=1e-6,
    )
    gguf_agrees(own_plus_one, mm_cfg)

    # Fewer layers than config.json must still be rejected.
    own_minus_one = {**own_plus_one, "num_hidden_layers": 7}
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(own_minus_one, mm_cfg)

    # Plain non-multimodal qwen2 config must still reject +1 layer difference.
    with pytest.raises(ValueError, match="number of layers"):
        gguf_agrees(own_plus_one, text_cfg)


def test_gguf_agrees_granite_vision_phi4_mm_qwen3_vl() -> None:
    cases = [
        ("granite", "granite_vision", "text_config"),
        ("phi3", "phi4_multimodal", "language_config"),
        ("llama", "phi4_multimodal", "language_config"),
        ("qwen3", "qwen3_vl", "text_config"),
    ]
    for gguf_arch, mm_type, wrapper_key in cases:
        own = _base_own(gguf_arch, num_hidden_layers=8)
        cfg = {
            "model_type": mm_type,
            "vision_config": {"hidden_size": 768},
            wrapper_key: _base_own(
                MULTIMODAL_MODEL_TYPE_ALIASES[mm_type],
                num_hidden_layers=8,
            ),
        }
        gguf_agrees(own, cfg)


def test_gguf_agrees_rejects_incompatible_architecture_mismatch() -> None:
    own = _base_own("llama", num_hidden_layers=8)
    cfg = {
        "model_type": "lfm2_vl",
        "text_config": _lfm2_text_config(num_hidden_layers=8, full_attn_idxs=[2, 5]),
    }
    with pytest.raises(ValueError, match="architecture"):
        gguf_agrees(own, normalize(cfg))


def test_is_auxiliary_multimodal_key() -> None:
    for aux in ("vision.block_count", "audio.encoder.layers", "mm.projector.weight", "mmproj.dim", "v.patch_embd", "a.conv"):
        assert is_auxiliary_multimodal_key(aux)
    for text in ("llama.block_count", "lfm2.block_count", "token_embd.weight", "blk.0.attn_q.weight"):
        assert not is_auxiliary_multimodal_key(text)


def test_gguf_model_skips_auxiliary_vision_and_audio_tensors() -> None:
    metadata = {
        "general.architecture": "llama",
        "llama.block_count": 1,
        "llama.attention.head_count": 2,
        "llama.attention.head_count_kv": 2,
        "llama.embedding_length": 16,
        "llama.feed_forward_length": 32,
        "llama.context_length": 64,
        "llama.rope.freq_base": 10000.0,
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "vision.block_count": 27,
        "audio.encoder.dim": 512,
    }
    tensors = {
        "token_embd.weight": {"type": 0, "shape": [8, 16], "offset": 0},
        "output_norm.weight": {"type": 0, "shape": [16], "offset": 512},
        "vision.patch_embd.weight": {"type": 0, "shape": [16, 16], "offset": 576},
        "audio.conv1.weight": {"type": 0, "shape": [16, 16], "offset": 1600},
    }
    header, own = gguf_model(metadata, tensors, base=0, rope_freqs=True)
    assert own["model_type"] == "llama"
    assert "model.embed_tokens.weight" in header
    assert not any("vision" in k or "audio" in k for k in header)


def test_format_check_unconvertible_removed_lfm_multimodal_entries() -> None:
    sys.path.insert(0, str(ROOT / "tests" / "eval"))
    import format_check

    for entry_id in list(format_check.UNCONVERTIBLE):
        assert not entry_id.startswith("hf-lfm2.5-vl-")
        assert not entry_id.startswith("hf-lfm2.5-audio-")
        assert not entry_id.startswith("hf-lfm3-")
