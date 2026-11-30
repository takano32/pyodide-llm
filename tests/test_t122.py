"""Tests for T122 codec LM TTS decoder (Conv1D, ISTFT, VocosCodecDecoder, WAV)."""

from __future__ import annotations

import io
import wave

import numpy as np

from engine.tts import (
    ConvNeXtBlock1D,
    VocosCodecDecoder,
    conv1d_im2col,
    extract_audio_tokens,
    hann_window_periodic,
    istft,
    write_wav_pcm16,
)


def _naive_conv1d(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
) -> np.ndarray:
    c_in, _ = x.shape
    c_out, c_in_g, k = w.shape
    c_out_g = c_out // groups
    xp = np.pad(x, ((0, 0), (padding, padding))) if padding else x
    eff_k = (k - 1) * dilation + 1
    l_out = (xp.shape[1] - eff_k) // stride + 1
    out = np.zeros((c_out, l_out), dtype=np.float32)
    for g in range(groups):
        for oc in range(c_out_g):
            o_idx = g * c_out_g + oc
            for t in range(l_out):
                acc = 0.0
                for ic in range(c_in_g):
                    i_idx = g * c_in_g + ic
                    for j in range(k):
                        acc += float(xp[i_idx, t * stride + j * dilation]) * float(w[o_idx, ic, j])
                if b is not None:
                    acc += float(b[o_idx])
                out[o_idx, t] = acc
    return out


def test_conv1d_im2col_matches_naive() -> None:
    rng = np.random.default_rng(122)
    # Standard conv
    x = rng.standard_normal((6, 17)).astype(np.float32)
    w = rng.standard_normal((4, 6, 3)).astype(np.float32)
    b = rng.standard_normal(4).astype(np.float32)
    np.testing.assert_allclose(
        conv1d_im2col(x, w, b, stride=2, padding=1, dilation=2),
        _naive_conv1d(x, w, b, stride=2, padding=1, dilation=2),
        rtol=1e-5,
        atol=1e-5,
    )
    # Depthwise conv
    w_dw = rng.standard_normal((6, 1, 7)).astype(np.float32)
    b_dw = rng.standard_normal(6).astype(np.float32)
    np.testing.assert_allclose(
        conv1d_im2col(x, w_dw, b_dw, stride=1, padding=3, groups=6),
        _naive_conv1d(x, w_dw, b_dw, stride=1, padding=3, groups=6),
        rtol=1e-5,
        atol=1e-5,
    )
    # Grouped conv (groups=2)
    w_g = rng.standard_normal((4, 3, 5)).astype(np.float32)
    np.testing.assert_allclose(
        conv1d_im2col(x, w_g, b, stride=1, padding=2, groups=2),
        _naive_conv1d(x, w_g, b, stride=1, padding=2, groups=2),
        rtol=1e-5,
        atol=1e-5,
    )


def test_istft_roundtrip_sine() -> None:
    sr = 24000
    n_fft = 256
    hop = 64
    length = 2048
    t = np.arange(length, dtype=np.float32) / sr
    sig = (0.6 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Center-padded STFT
    pad = n_fft // 2
    sig_pad = np.pad(sig, (pad, pad), mode="reflect")
    win = hann_window_periodic(n_fft)
    n_frames = 1 + (sig_pad.shape[0] - n_fft) // hop
    frames = np.stack(
        [sig_pad[i * hop : i * hop + n_fft] * win for i in range(n_frames)], axis=1
    )
    spec = np.fft.rfft(frames, n=n_fft, axis=0)
    mag = np.abs(spec).astype(np.float32)
    phase = np.angle(spec).astype(np.float32)

    rec = istft(mag, phase, n_fft=n_fft, hop_length=hop, center=True)
    # Interior (away from reflect boundaries) matches tightly
    n = min(len(sig), len(rec))
    np.testing.assert_allclose(rec[n_fft : n - n_fft], sig[n_fft : n - n_fft], atol=1e-4)


def test_vocos_decoder_and_wav() -> None:
    rng = np.random.default_rng(7)
    vocab, d_in, c, h, n_fft, hop = 64, 8, 12, 24, 64, 16
    blk = ConvNeXtBlock1D(
        dwconv_weight=(rng.standard_normal((c, 1, 7)) * 0.05).astype(np.float32),
        dwconv_bias=np.zeros(c, dtype=np.float32),
        norm_weight=np.ones(c, dtype=np.float32),
        norm_bias=np.zeros(c, dtype=np.float32),
        pwconv1_weight=(rng.standard_normal((h, c)) * 0.05).astype(np.float32),
        pwconv1_bias=np.zeros(h, dtype=np.float32),
        pwconv2_weight=(rng.standard_normal((c, h)) * 0.05).astype(np.float32),
        pwconv2_bias=np.zeros(c, dtype=np.float32),
        gamma=np.full(c, 0.1, dtype=np.float32),
    )
    dec = VocosCodecDecoder(
        codebook=(rng.standard_normal((vocab, d_in)) * 0.1).astype(np.float32),
        embed_weight=(rng.standard_normal((c, d_in, 7)) * 0.05).astype(np.float32),
        embed_bias=np.zeros(c, dtype=np.float32),
        norm_in_weight=np.ones(c, dtype=np.float32),
        norm_in_bias=np.zeros(c, dtype=np.float32),
        blocks=[blk],
        norm_out_weight=np.ones(c, dtype=np.float32),
        norm_out_bias=np.zeros(c, dtype=np.float32),
        head_weight=(rng.standard_normal((n_fft + 2, c)) * 0.02).astype(np.float32),
        head_bias=np.full(n_fft + 2, -2.0, dtype=np.float32),
        n_fft=n_fft,
        hop_length=hop,
        sample_rate=24000,
    )

    lm_ids = [10, 1000, 1005, 1063, 99, 1012, 1020, 1030]
    audio_idx = extract_audio_tokens(lm_ids, audio_token_start=1000, codebook_size=vocab)
    assert audio_idx == [0, 5, 63, 12, 20, 30]

    audio = dec.decode_tokens(audio_idx)
    assert audio.dtype == np.float32
    assert audio.ndim == 1 and audio.size > 0
    assert np.all(np.isfinite(audio))
    assert float(np.max(np.abs(audio))) <= 1.0

    wav_bytes = write_wav_pcm16(audio, sample_rate=24000)
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert w.getnframes() == audio.size
