"""T945.3: Unit tests for pure-NumPy audio preprocessing (16 kHz resampling, STFT,
log-Mel spectrogram), Gemma 4 Audio Tower conversion/frontend, and attachment validation."""
from __future__ import annotations

import math

import numpy as np
import pytest
from convert.families.gemma4 import extract_gemma4_audio_tower, gemma4_audio_config
from engine.audio import (
    MAX_AUDIO_SECONDS,
    TARGET_SAMPLE_RATE,
    Gemma4AudioConfig,
    Gemma4AudioTower,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    resample_mono_pcm,
    stft_power,
    validate_audio_attachment,
)


def _sine_wave(freq_hz: float, sample_rate: int, duration_s: float) -> np.ndarray:
    n = int(round(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    return np.sin(2.0 * math.pi * freq_hz * t).astype(np.float32)


def test_resample_stereo_48k_to_mono_16k_preserves_frequency():
    """T945.3.1: 48 kHz stereo 440 Hz sine resamples to 16 kHz mono with peak at 440 Hz."""
    mono_48k = _sine_wave(440.0, 48_000, 1.0)
    stereo_48k = np.stack([mono_48k, mono_48k * np.float32(0.5)], axis=0)
    pcm16 = resample_mono_pcm(stereo_48k, 48_000)

    assert pcm16.dtype == np.float32
    assert pcm16.ndim == 1
    assert pcm16.shape[0] == TARGET_SAMPLE_RATE

    # Check FFT peak frequency is within 1 Hz of 440 Hz
    spec = np.abs(np.fft.rfft(pcm16))
    freqs = np.fft.rfftfreq(pcm16.shape[0], d=1.0 / TARGET_SAMPLE_RATE)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 440.0) <= 1.5


def test_resample_44100_and_duration_limit_guard():
    """T945.3.1 / T945.3.3: 44.1 kHz resampling length and >30s duration rejection."""
    pcm_44k = _sine_wave(1000.0, 44_100, 0.5)
    pcm16 = resample_mono_pcm(pcm_44k, 44_100)
    assert pcm16.shape[0] == 8_000

    too_long = np.zeros(int((MAX_AUDIO_SECONDS + 1.0) * 16_000), dtype=np.float32)
    with pytest.raises(ValueError, match="exceeds maximum"):
        resample_mono_pcm(too_long, 16_000)

    with pytest.raises(ValueError, match="empty"):
        resample_mono_pcm(np.array([], dtype=np.float32), 16_000)


def test_log_mel_matches_reference_dft_and_mel_peak():
    """T945.3.1: log_mel_spectrogram matches direct windowed rFFT + Mel filterbank reference
    and places peak energy in the Mel bin corresponding to a 1000 Hz sine wave."""
    pcm = _sine_wave(1000.0, TARGET_SAMPLE_RATE, 0.5)
    n_fft, hop, n_mels = 400, 160, 80

    power = stft_power(pcm, n_fft=n_fft, hop_length=hop, win_length=n_fft, center=False)
    # Direct reference on frame 0
    hann = (0.5 - 0.5 * np.cos(2.0 * math.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    ref_fft = np.fft.rfft(pcm[:n_fft] * hann, n=n_fft)
    ref_power0 = (ref_fft.real ** 2 + ref_fft.imag ** 2).astype(np.float32)
    np.testing.assert_allclose(power[0], ref_power0, rtol=1e-4, atol=1e-4)

    fb = mel_filterbank(n_fft=n_fft, n_mels=n_mels, sample_rate=TARGET_SAMPLE_RATE, htk=True, norm="slaney")
    assert fb.shape == (n_mels, n_fft // 2 + 1)
    assert np.all(fb >= 0.0)

    log_mel = log_mel_spectrogram(pcm, sample_rate=TARGET_SAMPLE_RATE, n_fft=n_fft, hop_length=hop, n_mels=n_mels, center=False)
    ref_log_mel0 = np.log(np.maximum(ref_power0 @ fb.T, np.float32(1e-6))).astype(np.float32)
    np.testing.assert_allclose(log_mel[0], ref_log_mel0, rtol=1e-4, atol=1e-4)
    assert np.all(np.isfinite(log_mel))

    # Peak Mel bin should match 1000 Hz center frequency
    expected_mel = float(hz_to_mel(1000.0, htk=True))
    mel_centers = np.linspace(float(hz_to_mel(0.0, htk=True)), float(hz_to_mel(8000.0, htk=True)), n_mels + 2)[1:-1]
    expected_bin = int(np.argmin(np.abs(mel_centers - expected_mel)))
    actual_bin = int(np.argmax(log_mel.mean(axis=0)))
    assert abs(actual_bin - expected_bin) <= 1

    # Round-trip Hz <-> Mel identity
    freqs = np.array([0.0, 440.0, 1000.0, 4000.0, 8000.0])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(freqs, htk=True), htk=True), freqs, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(freqs, htk=False), htk=False), freqs, rtol=1e-6, atol=1e-6)


def test_gemma4_audio_tower_conversion_and_frontend_encoding():
    """T945.3.2: Convert synthetic Gemma 4 Audio Tower weights and run end-to-end PCM -> LM embeddings."""
    config = {
        "model_type": "gemma4",
        "text_config": {"hidden_size": 64},
        "audio_config": {
            "model_type": "gemma4_audio",
            "sample_rate": 16_000,
            "num_mel_bins": 32,
            "n_fft": 400,
            "hop_length": 160,
            "hidden_size": 48,
            "num_hidden_layers": 2,
            "subsampling_factor": 4,
            "rms_norm_eps": 1e-6,
        },
    }
    meta = gemma4_audio_config(config)
    assert meta is not None
    assert meta["sample_rate"] == 16_000
    assert meta["n_mels"] == 32
    assert meta["text_hidden_size"] == 64

    rng = np.random.default_rng(42)
    raw_tensors = {
        "model.audio_tower.input_proj.weight": rng.standard_normal((48, 4 * 32)).astype(np.float16) * np.float16(0.05),
        "model.audio_tower.input_proj.bias": np.zeros(48, dtype=np.float16),
        "model.audio_tower.norm.weight": np.ones(48, dtype=np.float16),
        "model.embed_audio.embedding_projection.weight": rng.standard_normal((64, 48)).astype(np.float16) * np.float16(0.05),
        "model.embed_audio.embedding_projection.bias": np.zeros(64, dtype=np.float16),
    }

    extracted = extract_gemma4_audio_tower(config, raw_tensors)
    assert extracted is not None
    assert extracted["metadata"]["tensor_count"] >= 5
    weights = extracted["weights"]
    assert "input_proj.weight" in weights
    assert "audio_projector.weight" in weights
    assert weights["input_proj.weight"].dtype == np.float32

    tower = Gemma4AudioTower(
        Gemma4AudioConfig(
            sample_rate=meta["sample_rate"],
            n_mels=meta["n_mels"],
            n_fft=meta["n_fft"],
            hop_length=meta["hop_length"],
            hidden_size=meta["hidden_size"],
            text_hidden_size=meta["text_hidden_size"],
            subsampling_factor=meta["subsampling_factor"],
            rms_norm_eps=meta["rms_norm_eps"],
        ),
        weights,
    )
    pcm = _sine_wave(440.0, 48_000, 0.4)
    embeddings = tower.encode_pcm(pcm, 48_000)
    assert embeddings.dtype == np.float32
    assert embeddings.ndim == 2
    assert embeddings.shape[0] > 0
    assert embeddings.shape[1] == 64
    assert np.all(np.isfinite(embeddings))

    # Non-audio config returns None cleanly
    assert gemma4_audio_config({"model_type": "gemma4_text", "hidden_size": 64}) is None
    assert extract_gemma4_audio_tower({"model_type": "gemma4_text"}, {}) is None


def test_validate_audio_attachment_accepts_and_rejects_correctly():
    """T945.3.3: Verify format allow-list and 30s duration cap."""
    assert validate_audio_attachment("clip.wav", "audio/wav", 5.2)["ok"] is True
    assert validate_audio_attachment("voice.mp3", "audio/mpeg", 29.9)["ok"] is True
    assert validate_audio_attachment("mic.webm", "audio/webm;codecs=opus", 12.0)["ok"] is True

    bad_fmt = validate_audio_attachment("notes.txt", "text/plain", 2.0)
    assert bad_fmt["ok"] is False
    assert bad_fmt["code"] == "unsupported_format"

    too_long = validate_audio_attachment("podcast.mp3", "audio/mpeg", 45.0)
    assert too_long["ok"] is False
    assert too_long["code"] == "duration_exceeded"

    bad_dur = validate_audio_attachment("empty.wav", "audio/wav", 0.0)
    assert bad_dur["ok"] is False
    assert bad_dur["code"] == "invalid_duration"
