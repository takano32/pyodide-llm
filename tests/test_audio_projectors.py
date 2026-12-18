"""T3074: Unit tests for audio_projectors registry, 16kHz/24kHz preprocessing,
Conformer/Whisper-style projectors, and Omni TTS decoder hook."""
from __future__ import annotations

import math

import numpy as np
import pytest
from engine.audio_projectors import (
    AudioProjectorConfig,
    OmniAudioDecoderHook,
    create_audio_projector,
    decode_omni_audio_tokens,
    expected_projected_frames,
    list_audio_projectors,
    preprocess_audio_features,
    resolve_audio_projector_spec,
)
from engine.tts import ConvNeXtBlock1D, VocosCodecDecoder

PROJECTOR_NAMES: tuple[str, ...] = (
    "lfm2.5-audio",
    "lfm3-audio",
    "lfm3-omni",
    "qwen2.5-omni",
    "ultravox",
    "phi4-audio",
)


def _sine_wave(freq_hz: float, sample_rate: int, duration_s: float) -> np.ndarray:
    n = max(1, int(round(sample_rate * duration_s)))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return (0.5 * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _make_tiny_config(model_type: str, sample_rate: int, n_mels: int, subsampling_factor: int) -> AudioProjectorConfig:
    return AudioProjectorConfig(
        model_type=model_type,
        sample_rate=sample_rate,
        n_mels=n_mels,
        encoder_dim=24,
        projector_hidden_dim=32,
        text_hidden_size=48,
        subsampling_factor=subsampling_factor,
        conv_kernel_size=5,
        supports_omni_output=model_type in ("lfm3-omni", "qwen2.5-omni"),
        normalize_mel=(model_type == "qwen2.5-omni"),
    )


def _make_tiny_vocos_decoder(sample_rate: int = 24_000) -> VocosCodecDecoder:
    rng = np.random.default_rng(7)
    vocab, d_in, c, h, k, n_fft, hop = 16, 8, 12, 24, 3, 64, 16
    scale = np.float32(0.05)
    blk = ConvNeXtBlock1D(
        dwconv_weight=rng.standard_normal((c, 1, k)).astype(np.float32) * scale,
        dwconv_bias=np.zeros(c, dtype=np.float32),
        norm_weight=np.ones(c, dtype=np.float32),
        norm_bias=np.zeros(c, dtype=np.float32),
        pwconv1_weight=rng.standard_normal((h, c)).astype(np.float32) * scale,
        pwconv1_bias=np.zeros(h, dtype=np.float32),
        pwconv2_weight=rng.standard_normal((c, h)).astype(np.float32) * scale,
        pwconv2_bias=np.zeros(c, dtype=np.float32),
        gamma=np.ones(c, dtype=np.float32) * np.float32(0.1),
    )
    return VocosCodecDecoder(
        codebook=rng.standard_normal((vocab, d_in)).astype(np.float32) * scale,
        embed_weight=rng.standard_normal((c, d_in, k)).astype(np.float32) * scale,
        embed_bias=np.zeros(c, dtype=np.float32),
        norm_in_weight=np.ones(c, dtype=np.float32),
        norm_in_bias=np.zeros(c, dtype=np.float32),
        blocks=(blk,),
        norm_out_weight=np.ones(c, dtype=np.float32),
        norm_out_bias=np.zeros(c, dtype=np.float32),
        head_weight=rng.standard_normal((n_fft + 2, c)).astype(np.float32) * scale,
        head_bias=np.zeros(n_fft + 2, dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop,
        sample_rate=sample_rate,
    )


def test_registry_lists_all_required_projectors_and_aliases() -> None:
    registered = set(list_audio_projectors())
    for name in PROJECTOR_NAMES:
        assert name in registered
        spec = resolve_audio_projector_spec(name)
        assert spec.name == name

    assert resolve_audio_projector_spec("lfm25_audio").name == "lfm2.5-audio"
    assert resolve_audio_projector_spec("phi-4-audio").name == "phi4-audio"
    assert resolve_audio_projector_spec("qwen25-omni").name == "qwen2.5-omni"
    assert resolve_audio_projector_spec("fixie-ultravox").name == "ultravox"

    with pytest.raises(KeyError, match="Unknown audio projector"):
        resolve_audio_projector_spec("does-not-exist")


@pytest.mark.parametrize("target_sr", [16_000, 24_000])
def test_preprocess_audio_features_16k_and_24k(target_sr: int) -> None:
    pcm_48k = _sine_wave(440.0, 48_000, 0.25)
    mel = preprocess_audio_features(pcm_48k, 48_000, target_sample_rate=target_sr, n_mels=64, normalize=True)
    assert mel.dtype == np.float32
    assert mel.ndim == 2
    assert mel.shape[0] > 0
    assert mel.shape[1] == 64
    assert np.all(np.isfinite(mel))

    with pytest.raises(ValueError, match="Unsupported target_sample_rate"):
        preprocess_audio_features(pcm_48k, 48_000, target_sample_rate=8_000)


@pytest.mark.parametrize("name", PROJECTOR_NAMES)
@pytest.mark.parametrize("waveform_kind", ["sine", "silence", "short"])
def test_all_projectors_produce_finite_shape_accurate_embeddings(name: str, waveform_kind: str) -> None:
    spec = resolve_audio_projector_spec(name)
    sr = spec.default_config.sample_rate
    factor = spec.default_config.subsampling_factor
    n_mels = 32 if name == "phi4-audio" else 40
    cfg = _make_tiny_config(name, sample_rate=sr, n_mels=n_mels, subsampling_factor=factor)
    projector = create_audio_projector(name, config=cfg, seed=123)

    if waveform_kind == "sine":
        pcm = _sine_wave(440.0, sr, 0.25)
    elif waveform_kind == "silence":
        pcm = np.zeros(int(sr * 0.2), dtype=np.float32)
    else:
        # Very short audio (~10 ms)
        pcm = _sine_wave(880.0, sr, 0.01)

    mel = preprocess_audio_features(
        pcm,
        sr,
        target_sample_rate=sr,
        n_mels=n_mels,
        normalize=cfg.normalize_mel,
    )
    emb_from_mel = projector.encode_features(mel)
    emb_from_pcm = projector.encode_pcm(pcm, sr)

    expected_tokens = expected_projected_frames(mel.shape[0], factor)
    assert emb_from_mel.dtype == np.float32
    assert emb_from_mel.shape == (expected_tokens, cfg.text_hidden_size)
    assert np.all(np.isfinite(emb_from_mel))

    assert emb_from_pcm.dtype == np.float32
    assert emb_from_pcm.shape == (expected_tokens, cfg.text_hidden_size)
    assert np.all(np.isfinite(emb_from_pcm))
    np.testing.assert_allclose(emb_from_mel, emb_from_pcm, rtol=1e-5, atol=1e-5)


def test_projector_rejects_invalid_feature_shape() -> None:
    cfg = _make_tiny_config("lfm3-omni", sample_rate=24_000, n_mels=40, subsampling_factor=4)
    projector = create_audio_projector("lfm3-omni", config=cfg, seed=0)
    with pytest.raises(ValueError, match="Expected non-empty log-Mel shape"):
        projector.encode_features(np.zeros((10, 32), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected non-empty log-Mel shape"):
        projector.encode_features(np.zeros((0, 40), dtype=np.float32))


def test_omni_audio_decoder_hook_without_and_with_tts_decoder() -> None:
    token_ids = [1, 2, 1000, 1003, 1007, 5, 1015]
    # No decoder attached -> extracts tokens cleanly without failing
    res_none = decode_omni_audio_tokens(
        token_ids,
        audio_token_start=1000,
        codebook_size=16,
        decoder=None,
        sample_rate=24_000,
        return_wav=True,
    )
    assert res_none.codec_tokens == (0, 3, 7, 15)
    assert res_none.waveform is None
    assert res_none.wav_bytes is None
    assert res_none.backend == "none"

    # Connected to engine.tts.VocosCodecDecoder
    decoder = _make_tiny_vocos_decoder(sample_rate=24_000)
    hook = OmniAudioDecoderHook(
        audio_token_start=1000,
        codebook_size=16,
        sample_rate=24_000,
        codec_decoder=decoder,
    )
    res_tts = hook.decode_tokens(token_ids, return_wav=True)
    assert res_tts.codec_tokens == (0, 3, 7, 15)
    assert res_tts.backend == "engine.tts"
    assert res_tts.waveform is not None
    assert res_tts.waveform.dtype == np.float32
    assert res_tts.waveform.ndim == 1
    assert res_tts.waveform.size > 0
    assert np.all(np.isfinite(res_tts.waveform))
    assert res_tts.wav_bytes is not None
    assert res_tts.wav_bytes[:4] == b"RIFF"
    assert res_tts.wav_bytes[8:12] == b"WAVE"
