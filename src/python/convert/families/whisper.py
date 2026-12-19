"""T958.1.1 & T3106: Whisper & Moonshine Encoder-Decoder ASR weight converter and log-Mel preprocessing."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

import numpy as np
from engine.audio import log_mel_spectrogram, resample_mono_pcm
from numpy.typing import NDArray

from convert.families.family import Family
from convert.families.llama import LLAMA

SUPPORTED_ASR_ARCHS: tuple[str, ...] = ("whisper", "moonshine")

# T3106: Family registry record for Whisper (GGUF architecture "whisper").
WHISPER: Final[Family] = LLAMA._replace(title="Whisper", gguf="whisper")


def extract_asr_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract and normalize Whisper or Moonshine ASR architecture parameters from `config.json`."""
    model_type = str(config.get("model_type", "whisper")).strip().lower()
    if model_type not in SUPPORTED_ASR_ARCHS:
        raise ValueError(f"Unsupported ASR model_type {model_type!r}; expected one of {SUPPORTED_ASR_ARCHS}")

    d_model = int(config.get("d_model", config.get("hidden_size", 384)))
    encoder_layers = int(config.get("encoder_layers", config.get("num_hidden_layers", 4)))
    decoder_layers = int(config.get("decoder_layers", encoder_layers))
    encoder_heads = int(config.get("encoder_attention_heads", config.get("num_attention_heads", 6)))
    decoder_heads = int(config.get("decoder_attention_heads", encoder_heads))
    encoder_ffn_dim = int(config.get("encoder_ffn_dim", d_model * 4))
    decoder_ffn_dim = int(config.get("decoder_ffn_dim", encoder_ffn_dim))
    vocab_size = int(config.get("vocab_size", 51865))
    num_mel_bins = int(config.get("num_mel_bins", 80))
    max_source_positions = int(config.get("max_source_positions", 1500))
    max_target_positions = int(config.get("max_target_positions", 448))

    if d_model <= 0 or encoder_layers <= 0 or decoder_layers <= 0 or vocab_size <= 0 or num_mel_bins <= 0:
        raise ValueError(
            "ASR config requires positive d_model, encoder_layers, decoder_layers, vocab_size, and num_mel_bins."
        )
    if d_model % encoder_heads != 0 or d_model % decoder_heads != 0:
        raise ValueError("ASR d_model must be divisible by encoder_attention_heads and decoder_attention_heads.")

    default_bos = 50257 if vocab_size == 51864 else 50258
    default_eos = 50256 if vocab_size == 51864 else 50257
    if vocab_size == 51864:
        default_ts = 50363
    elif vocab_size >= 51866:
        default_ts = 50365
    else:
        default_ts = 50364

    return {
        "arch": model_type,
        "d_model": d_model,
        "encoder_layers": encoder_layers,
        "decoder_layers": decoder_layers,
        "encoder_attention_heads": encoder_heads,
        "decoder_attention_heads": decoder_heads,
        "encoder_ffn_dim": encoder_ffn_dim,
        "decoder_ffn_dim": decoder_ffn_dim,
        "vocab_size": vocab_size,
        "num_mel_bins": num_mel_bins,
        "max_source_positions": max_source_positions,
        "max_target_positions": max_target_positions,
        "bos_token_id": int(config.get("decoder_start_token_id", config.get("bos_token_id", default_bos))),
        "eos_token_id": int(config.get("eos_token_id", default_eos)),
        "pad_token_id": int(config.get("pad_token_id", default_eos)),
        "timestamp_begin_id": int(config.get("timestamp_begin_id", default_ts)),
    }


def classify_whisper_variant(cfg: Mapping[str, Any]) -> str:
    """Classify a normalized Whisper config as english_only, multilingual_v2, multilingual_v3, or turbo (T1254)."""
    vocab_size = int(cfg.get("vocab_size", 51865))
    num_mel_bins = int(cfg.get("num_mel_bins", 80))
    enc_layers = int(cfg.get("encoder_layers", 4))
    dec_layers = int(cfg.get("decoder_layers", enc_layers))
    if vocab_size == 51864:
        return "english_only"
    if num_mel_bins >= 128 and enc_layers > dec_layers:
        return "turbo"
    if num_mel_bins >= 128 or vocab_size >= 51866:
        return "multilingual_v3"
    return "multilingual_v2"


def whisper_log_mel_spectrogram(
    samples: NDArray[Any],
    sample_rate: int,
    *,
    n_mels: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    target_frames: int | None = None,
) -> NDArray[Any]:
    """Compute Whisper-normalized log-Mel spectrogram `(n_mels, frames)` from arbitrary-rate PCM.

    Reuses `engine.audio.resample_to_16khz` and `engine.audio.log_mel_spectrogram`, then converts
    natural-log mel energies to Whisper's clamped log10 scale `(clip(log10, max - 8) + 4) / 4`.
    """
    pcm16k = resample_mono_pcm(samples, sample_rate, target_sample_rate=16_000)
    # engine.audio.log_mel_spectrogram returns (frames, n_mels) in natural log
    nat_log = log_mel_spectrogram(
        pcm16k,
        sample_rate=16_000,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        n_mels=n_mels,
    )
    log10_mel = (nat_log / np.float32(np.log(10.0))).T  # (n_mels, frames)
    if log10_mel.size > 0:
        max_val = float(np.max(log10_mel))
        log10_mel = np.maximum(log10_mel, np.float32(max_val - 8.0))
        log10_mel = (log10_mel + np.float32(4.0)) / np.float32(4.0)

    if target_frames is not None and target_frames > 0:
        cur = log10_mel.shape[1]
        if cur < target_frames:
            pad = np.zeros((n_mels, target_frames - cur), dtype=np.float32)
            log10_mel = np.concatenate([log10_mel, pad], axis=1)
        elif cur > target_frames:
            log10_mel = log10_mel[:, :target_frames]
    return np.ascontiguousarray(log10_mel, dtype=np.float32)


def _find_tensor(tensors: Mapping[str, NDArray[Any]], keys: tuple[str, ...]) -> NDArray[Any] | None:
    for key in keys:
        if key in tensors:
            return np.asarray(tensors[key], dtype=np.float32)
    return None


def _require_tensor(tensors: Mapping[str, NDArray[Any]], keys: tuple[str, ...], label: str) -> NDArray[Any]:
    found = _find_tensor(tensors, keys)
    if found is None:
        raise KeyError(f"Missing required ASR tensor {label!r} (tried {keys})")
    return found


def convert_asr_weights(
    tensors: Mapping[str, NDArray[Any]],
    cfg: Mapping[str, Any],
) -> dict[str, NDArray[Any]]:
    """Convert Hugging Face Whisper or Moonshine tensors into canonical `engine.asr.AsrModel` keys."""
    arch = str(cfg.get("arch", "whisper"))
    enc_layers = int(cfg["encoder_layers"])
    dec_layers = int(cfg["decoder_layers"])
    out: dict[str, NDArray[Any]] = {}

    # Audio frontend stem (Whisper conv1+conv2 or Moonshine linear/conv stem)
    if arch == "whisper":
        expected_mels = int(cfg.get("num_mel_bins", 80))
        for conv_name in ("conv1", "conv2"):
            weight = _require_tensor(
                tensors,
                (f"model.encoder.{conv_name}.weight", f"encoder.{conv_name}.weight"),
                f"encoder.{conv_name}.weight",
            )
            if conv_name == "conv1" and weight.ndim == 3 and weight.shape[1] != expected_mels:
                raise ValueError(
                    f"Whisper conv1 input channels ({weight.shape[1]}) do not match config num_mel_bins ({expected_mels})"
                )
            out[f"encoder.{conv_name}.weight"] = weight
            bias = _find_tensor(tensors, (f"model.encoder.{conv_name}.bias", f"encoder.{conv_name}.bias"))
            if bias is not None:
                out[f"encoder.{conv_name}.bias"] = bias
    else:
        # Moonshine uses a compact waveform/feature projection stem (`conv1` or `frontend.weight`)
        out["encoder.frontend.weight"] = _require_tensor(
            tensors,
            ("model.encoder.conv1.weight", "encoder.frontend.weight", "encoder.conv1.weight"),
            "encoder.frontend.weight",
        )
        bias = _find_tensor(tensors, ("model.encoder.conv1.bias", "encoder.frontend.bias", "encoder.conv1.bias"))
        if bias is not None:
            out["encoder.frontend.bias"] = bias

    enc_pos = _find_tensor(tensors, ("model.encoder.embed_positions.weight", "encoder.embed_positions.weight"))
    if enc_pos is not None:
        out["encoder.embed_positions.weight"] = enc_pos

    for i in range(enc_layers):
        for pfx_out, pfx_in in ((f"encoder.layers.{i}", f"model.encoder.layers.{i}"),):
            for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "fc1", "fc2"):
                out[f"{pfx_out}.{proj}.weight"] = _require_tensor(
                    tensors, (f"{pfx_in}.{proj}.weight", f"{pfx_out}.{proj}.weight"), f"{pfx_out}.{proj}.weight"
                )
                b = _find_tensor(tensors, (f"{pfx_in}.{proj}.bias", f"{pfx_out}.{proj}.bias"))
                if b is not None:
                    out[f"{pfx_out}.{proj}.bias"] = b
            for ln in ("self_attn_layer_norm", "final_layer_norm"):
                out[f"{pfx_out}.{ln}.weight"] = _require_tensor(
                    tensors, (f"{pfx_in}.{ln}.weight", f"{pfx_out}.{ln}.weight"), f"{pfx_out}.{ln}.weight"
                )
                b = _find_tensor(tensors, (f"{pfx_in}.{ln}.bias", f"{pfx_out}.{ln}.bias"))
                if b is not None:
                    out[f"{pfx_out}.{ln}.bias"] = b

    out["encoder.layer_norm.weight"] = _require_tensor(
        tensors, ("model.encoder.layer_norm.weight", "encoder.layer_norm.weight"), "encoder.layer_norm.weight"
    )
    enc_ln_b = _find_tensor(tensors, ("model.encoder.layer_norm.bias", "encoder.layer_norm.bias"))
    if enc_ln_b is not None:
        out["encoder.layer_norm.bias"] = enc_ln_b

    # Decoder embeddings & blocks
    out["decoder.embed_tokens.weight"] = _require_tensor(
        tensors, ("model.decoder.embed_tokens.weight", "decoder.embed_tokens.weight"), "decoder.embed_tokens.weight"
    )
    dec_pos = _find_tensor(tensors, ("model.decoder.embed_positions.weight", "decoder.embed_positions.weight"))
    if dec_pos is not None:
        out["decoder.embed_positions.weight"] = dec_pos

    for i in range(dec_layers):
        for pfx_out, pfx_in in ((f"decoder.layers.{i}", f"model.decoder.layers.{i}"),):
            for proj in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.out_proj",
                "encoder_attn.q_proj",
                "encoder_attn.k_proj",
                "encoder_attn.v_proj",
                "encoder_attn.out_proj",
                "fc1",
                "fc2",
            ):
                out[f"{pfx_out}.{proj}.weight"] = _require_tensor(
                    tensors, (f"{pfx_in}.{proj}.weight", f"{pfx_out}.{proj}.weight"), f"{pfx_out}.{proj}.weight"
                )
                b = _find_tensor(tensors, (f"{pfx_in}.{proj}.bias", f"{pfx_out}.{proj}.bias"))
                if b is not None:
                    out[f"{pfx_out}.{proj}.bias"] = b
            for ln in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
                out[f"{pfx_out}.{ln}.weight"] = _require_tensor(
                    tensors, (f"{pfx_in}.{ln}.weight", f"{pfx_out}.{ln}.weight"), f"{pfx_out}.{ln}.weight"
                )
                b = _find_tensor(tensors, (f"{pfx_in}.{ln}.bias", f"{pfx_out}.{ln}.bias"))
                if b is not None:
                    out[f"{pfx_out}.{ln}.bias"] = b

    out["decoder.layer_norm.weight"] = _require_tensor(
        tensors, ("model.decoder.layer_norm.weight", "decoder.layer_norm.weight"), "decoder.layer_norm.weight"
    )
    dec_ln_b = _find_tensor(tensors, ("model.decoder.layer_norm.bias", "decoder.layer_norm.bias"))
    if dec_ln_b is not None:
        out["decoder.layer_norm.bias"] = dec_ln_b

    proj_out = _find_tensor(tensors, ("proj_out.weight", "lm_head.weight"))
    out["proj_out.weight"] = proj_out if proj_out is not None else out["decoder.embed_tokens.weight"]
    return out
