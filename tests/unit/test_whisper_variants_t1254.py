"""T1254: Regression tests for Whisper multilingual, .en, large-v3, and turbo variants."""

from __future__ import annotations

import numpy as np
import pytest
from convert.families.whisper import (
    classify_whisper_variant,
    convert_asr_weights,
    extract_asr_config,
    whisper_log_mel_spectrogram,
)


def _make_synthetic_whisper_tensors(cfg: dict[str, int | str]) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1254)
    d = int(cfg["d_model"])
    enc_ffn = int(cfg["encoder_ffn_dim"])
    dec_ffn = int(cfg["decoder_ffn_dim"])
    mels = int(cfg["num_mel_bins"])
    vocab = int(cfg["vocab_size"])
    max_src = int(cfg["max_source_positions"])
    max_tgt = int(cfg["max_target_positions"])
    enc_layers = int(cfg["encoder_layers"])
    dec_layers = int(cfg["decoder_layers"])

    t: dict[str, np.ndarray] = {
        "model.encoder.conv1.weight": rng.normal(0, 0.02, (d, mels, 3)).astype(np.float32),
        "model.encoder.conv1.bias": np.zeros(d, dtype=np.float32),
        "model.encoder.conv2.weight": rng.normal(0, 0.02, (d, d, 3)).astype(np.float32),
        "model.encoder.conv2.bias": np.zeros(d, dtype=np.float32),
        "model.encoder.embed_positions.weight": rng.normal(0, 0.02, (max_src, d)).astype(np.float32),
        "model.encoder.layer_norm.weight": np.ones(d, dtype=np.float32),
        "model.encoder.layer_norm.bias": np.zeros(d, dtype=np.float32),
        "model.decoder.embed_tokens.weight": rng.normal(0, 0.02, (vocab, d)).astype(np.float32),
        "model.decoder.embed_positions.weight": rng.normal(0, 0.02, (max_tgt, d)).astype(np.float32),
        "model.decoder.layer_norm.weight": np.ones(d, dtype=np.float32),
        "model.decoder.layer_norm.bias": np.zeros(d, dtype=np.float32),
    }
    for i in range(enc_layers):
        p = f"model.encoder.layers.{i}"
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj"):
            t[f"{p}.{proj}.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        t[f"{p}.fc1.weight"] = rng.normal(0, 0.02, (enc_ffn, d)).astype(np.float32)
        t[f"{p}.fc2.weight"] = rng.normal(0, 0.02, (d, enc_ffn)).astype(np.float32)
        for ln in ("self_attn_layer_norm", "final_layer_norm"):
            t[f"{p}.{ln}.weight"] = np.ones(d, dtype=np.float32)
    for i in range(dec_layers):
        p = f"model.decoder.layers.{i}"
        for proj in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "encoder_attn.q_proj",
            "encoder_attn.k_proj",
            "encoder_attn.v_proj",
            "encoder_attn.out_proj",
        ):
            t[f"{p}.{proj}.weight"] = rng.normal(0, 0.02, (d, d)).astype(np.float32)
        t[f"{p}.fc1.weight"] = rng.normal(0, 0.02, (dec_ffn, d)).astype(np.float32)
        t[f"{p}.fc2.weight"] = rng.normal(0, 0.02, (d, dec_ffn)).astype(np.float32)
        for ln in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
            t[f"{p}.{ln}.weight"] = np.ones(d, dtype=np.float32)
    return t


@pytest.mark.parametrize(
    ("raw_cfg", "expected_variant", "expected_mels", "expected_bos", "expected_eos", "expected_ts"),
    [
        (
            {
                "model_type": "whisper",
                "d_model": 32,
                "encoder_layers": 2,
                "decoder_layers": 2,
                "encoder_attention_heads": 4,
                "decoder_attention_heads": 4,
                "vocab_size": 51864,
                "num_mel_bins": 80,
                "max_source_positions": 32,
                "max_target_positions": 16,
            },
            "english_only",
            80,
            50257,
            50256,
            50363,
        ),
        (
            {
                "model_type": "whisper",
                "d_model": 32,
                "encoder_layers": 2,
                "decoder_layers": 2,
                "encoder_attention_heads": 4,
                "decoder_attention_heads": 4,
                "vocab_size": 51865,
                "num_mel_bins": 80,
                "max_source_positions": 32,
                "max_target_positions": 16,
            },
            "multilingual_v2",
            80,
            50258,
            50257,
            50364,
        ),
        (
            {
                "model_type": "whisper",
                "d_model": 32,
                "encoder_layers": 4,
                "decoder_layers": 4,
                "encoder_attention_heads": 4,
                "decoder_attention_heads": 4,
                "vocab_size": 51866,
                "num_mel_bins": 128,
                "max_source_positions": 32,
                "max_target_positions": 16,
            },
            "multilingual_v3",
            128,
            50258,
            50257,
            50365,
        ),
        (
            {
                "model_type": "whisper",
                "d_model": 32,
                "encoder_layers": 4,
                "decoder_layers": 1,
                "encoder_attention_heads": 4,
                "decoder_attention_heads": 4,
                "vocab_size": 51866,
                "num_mel_bins": 128,
                "max_source_positions": 32,
                "max_target_positions": 16,
            },
            "turbo",
            128,
            50258,
            50257,
            50365,
        ),
    ],
)
def test_whisper_variant_config_and_weight_conversion(
    raw_cfg: dict[str, int | str],
    expected_variant: str,
    expected_mels: int,
    expected_bos: int,
    expected_eos: int,
    expected_ts: int,
) -> None:
    cfg = extract_asr_config(raw_cfg)
    assert classify_whisper_variant(cfg) == expected_variant
    assert cfg["num_mel_bins"] == expected_mels
    assert cfg["bos_token_id"] == expected_bos
    assert cfg["eos_token_id"] == expected_eos
    assert cfg["timestamp_begin_id"] == expected_ts

    # Keep small vocab for fast synthetic tensor build while preserving variant metadata
    tiny_cfg = {**cfg, "vocab_size": 64}
    tensors = _make_synthetic_whisper_tensors(tiny_cfg)
    converted = convert_asr_weights(tensors, tiny_cfg)
    assert converted["encoder.conv1.weight"].shape == (32, expected_mels, 3)
    assert f"encoder.layers.{cfg['encoder_layers'] - 1}.fc2.weight" in converted
    assert f"decoder.layers.{cfg['decoder_layers'] - 1}.fc2.weight" in converted
    # Asymmetric turbo must not materialize extra decoder layers
    assert f"decoder.layers.{cfg['decoder_layers']}.fc2.weight" not in converted
    # Tied proj_out falls back to decoder.embed_tokens
    assert np.array_equal(converted["proj_out.weight"], converted["decoder.embed_tokens.weight"])


def test_whisper_mel_80_vs_128_and_conv1_mismatch_rejection() -> None:
    pcm = np.sin(np.linspace(0, 40 * np.pi, 8000, dtype=np.float32))
    mel80 = whisper_log_mel_spectrogram(pcm, sample_rate=16_000, n_mels=80, target_frames=64)
    mel128 = whisper_log_mel_spectrogram(pcm, sample_rate=16_000, n_mels=128, target_frames=64)
    assert mel80.shape == (80, 64)
    assert mel128.shape == (128, 64)
    assert np.all(np.isfinite(mel80))
    assert np.all(np.isfinite(mel128))

    cfg_128 = extract_asr_config(
        {
            "model_type": "whisper",
            "d_model": 16,
            "encoder_layers": 1,
            "decoder_layers": 1,
            "encoder_attention_heads": 2,
            "decoder_attention_heads": 2,
            "vocab_size": 32,
            "num_mel_bins": 128,
            "max_source_positions": 16,
            "max_target_positions": 8,
        }
    )
    wrong_80 = _make_synthetic_whisper_tensors({**cfg_128, "num_mel_bins": 80})
    with pytest.raises(ValueError, match="do not match config num_mel_bins"):
        convert_asr_weights(wrong_80, cfg_128)
