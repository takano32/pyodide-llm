"""Unit tests for T3119: pure-NumPy discrete audio codec registry & RVQ helpers."""
from __future__ import annotations

import numpy as np
import pytest
from engine.audio_codecs import (
    AUDIO_CODECS,
    AudioCodecSpec,
    align_multiscale_tokens,
    decode_rvq_tokens,
    init_synthetic_codebooks,
    list_audio_codecs,
    lookup_codebook,
    resolve_audio_codec_spec,
    upsample_snac_tokens,
    validate_codebook,
    validate_token_ids,
)


def test_registry_contains_all_four_codecs() -> None:
    assert list_audio_codecs() == ("dac", "encodec", "mimi", "snac")
    assert set(AUDIO_CODECS.keys()) == {"mimi", "snac", "encodec", "dac"}

    mimi = AUDIO_CODECS["mimi"]
    assert (mimi.sample_rate, mimi.num_codebooks, mimi.codebook_size, mimi.codebook_dim) == (
        24_000,
        8,
        2048,
        256,
    )
    assert mimi.frame_rate == pytest.approx(12.5)
    assert mimi.hop_length == pytest.approx(1920.0)
    assert not mimi.hierarchical

    snac = AUDIO_CODECS["snac"]
    assert (snac.sample_rate, snac.num_codebooks, snac.codebook_size, snac.codebook_dim) == (
        24_000,
        3,
        4096,
        64,
    )
    assert snac.scale_ratios == (1, 2, 4)
    assert snac.max_scale_ratio == 4
    assert snac.hierarchical

    encodec = AUDIO_CODECS["encodec"]
    assert (encodec.sample_rate, encodec.num_codebooks, encodec.codebook_size, encodec.codebook_dim) == (
        24_000,
        8,
        1024,
        128,
    )
    assert encodec.frame_rate == pytest.approx(75.0)
    assert not encodec.hierarchical

    dac = AUDIO_CODECS["dac"]
    assert (dac.sample_rate, dac.num_codebooks, dac.codebook_size, dac.codebook_dim) == (
        44_100,
        9,
        1024,
        8,
    )
    assert dac.hop_length == pytest.approx(512.0)
    assert not dac.hierarchical


def test_resolve_audio_codec_spec_aliases_and_unknown() -> None:
    assert resolve_audio_codec_spec("kyutai_mimi") is AUDIO_CODECS["mimi"]
    assert resolve_audio_codec_spec("Moshi Mimi") is AUDIO_CODECS["mimi"]
    assert resolve_audio_codec_spec("orpheus-snac") is AUDIO_CODECS["snac"]
    assert resolve_audio_codec_spec("meta-encodec") is AUDIO_CODECS["encodec"]
    assert resolve_audio_codec_spec("descript-audio-codec") is AUDIO_CODECS["dac"]
    spec = AUDIO_CODECS["dac"]
    assert resolve_audio_codec_spec(spec) is spec

    with pytest.raises(KeyError, match="Unknown audio codec"):
        resolve_audio_codec_spec("nonexistent-codec")


def test_codec_spec_validation_errors() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        AudioCodecSpec("bad", 0, 12.5, 4, 16, 8)
    with pytest.raises(ValueError, match="frame_rate"):
        AudioCodecSpec("bad", 24_000, -1.0, 4, 16, 8)
    with pytest.raises(ValueError, match="num_codebooks"):
        AudioCodecSpec("bad", 24_000, 12.5, 0, 16, 8)
    with pytest.raises(ValueError, match="codebook_size"):
        AudioCodecSpec("bad", 24_000, 12.5, 4, 0, 8)
    with pytest.raises(ValueError, match="codebook_dim"):
        AudioCodecSpec("bad", 24_000, 12.5, 4, 16, 0)
    with pytest.raises(ValueError, match="scale_ratios length"):
        AudioCodecSpec("bad", 24_000, 12.5, 4, 16, 8, scale_ratios=(1, 2))
    with pytest.raises(ValueError, match="positive"):
        AudioCodecSpec("bad", 24_000, 12.5, 2, 16, 8, scale_ratios=(1, 0))


def test_lookup_codebook_and_rvq_summation_all_uniform_codecs() -> None:
    rng = np.random.default_rng(42)
    for name in ("mimi", "encodec", "dac"):
        spec = AUDIO_CODECS[name]
        codebooks = init_synthetic_codebooks(spec, seed=7)
        assert len(codebooks) == spec.num_codebooks
        assert codebooks[0].shape == (spec.codebook_size, spec.codebook_dim)

        n_frames = 11
        tokens = rng.integers(0, spec.codebook_size, size=(spec.num_codebooks, n_frames), dtype=np.int64)

        # Single codebook lookup
        first = lookup_codebook(tokens[0], codebooks[0])
        assert first.shape == (n_frames, spec.codebook_dim)
        assert first.dtype == np.float32
        assert first.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(first, codebooks[0][tokens[0]], rtol=0.0, atol=0.0)

        # Full RVQ summation with both list and 3D ndarray codebooks
        decoded_list = decode_rvq_tokens(tokens, codebooks, spec=name)
        decoded_arr = decode_rvq_tokens(tokens, np.stack(codebooks, axis=0), spec=spec)
        expected = np.sum(
            np.stack([codebooks[q][tokens[q]].astype(np.float64) for q in range(spec.num_codebooks)], axis=0),
            axis=0,
        ).astype(np.float32)

        assert decoded_list.shape == (n_frames, spec.codebook_dim)
        assert decoded_list.dtype == np.float32
        assert decoded_list.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(decoded_list, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(decoded_arr, expected, rtol=1e-6, atol=1e-6)


def test_decode_rvq_partial_subset_weights_and_projection() -> None:
    rng = np.random.default_rng(123)
    codebooks = init_synthetic_codebooks("dac", seed=19)
    n_q = 4
    n_frames = 6
    tokens = rng.integers(0, 1024, size=(n_q, n_frames), dtype=np.int64)
    weights = np.array([1.0, 0.5, 0.25, 0.125], dtype=np.float32)
    proj = rng.standard_normal((16, 8)).astype(np.float32)
    bias = rng.standard_normal((16,)).astype(np.float32)

    out = decode_rvq_tokens(
        tokens,
        codebooks,
        spec="dac",
        weights=weights,
        output_proj=proj,
        output_bias=bias,
    )
    expected_sum = sum(
        codebooks[q][tokens[q]].astype(np.float64) * float(weights[q]) for q in range(n_q)
    )
    expected = expected_sum.astype(np.float32) @ proj.T + bias

    assert out.shape == (n_frames, 16)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)


def test_snac_multiscale_upsampling_and_decode() -> None:
    l0 = [1, 2]
    l1 = [10, 11, 12, 13]
    l2 = [100, 101, 102, 103, 104, 105, 106, 107]

    aligned = upsample_snac_tokens([l0, l1, l2])
    assert aligned.shape == (3, 8)
    assert aligned.dtype == np.int64
    np.testing.assert_array_equal(aligned[0], [1, 1, 1, 1, 2, 2, 2, 2])
    np.testing.assert_array_equal(aligned[1], [10, 10, 11, 11, 12, 12, 13, 13])
    np.testing.assert_array_equal(aligned[2], l2)

    codebooks = init_synthetic_codebooks("snac", seed=5)
    decoded = decode_rvq_tokens([l0, l1, l2], codebooks, spec="snac")
    expected = (
        codebooks[0][aligned[0]].astype(np.float64)
        + codebooks[1][aligned[1]].astype(np.float64)
        + codebooks[2][aligned[2]].astype(np.float64)
    ).astype(np.float32)

    assert decoded.shape == (8, AUDIO_CODECS["snac"].codebook_dim)
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, expected, rtol=1e-6, atol=1e-6)


def test_align_multiscale_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        align_multiscale_tokens([], scale_ratios=())
    with pytest.raises(ValueError, match="length"):
        align_multiscale_tokens([[0], [0, 1]], scale_ratios=(1, 2, 4))
    with pytest.raises(ValueError, match="evenly divide"):
        align_multiscale_tokens([[0], [0, 1], [0, 1, 2]], scale_ratios=(1, 2, 3))
    with pytest.raises(ValueError, match="not divisible"):
        upsample_snac_tokens([[0], [0, 1, 2], [0, 1, 2, 3]])
    with pytest.raises(ValueError, match="frame mismatch"):
        upsample_snac_tokens([[0, 1], [0, 1], [0, 1, 2, 3]])
    with pytest.raises(ValueError, match="out-of-bounds"):
        upsample_snac_tokens([[4096], [0, 1], [0, 1, 2, 3]])


def test_invalid_token_ids_and_shapes() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_token_ids([], codebook_size=16)
    with pytest.raises(TypeError, match="integer"):
        validate_token_ids([0.5, 1.0], codebook_size=16)
    with pytest.raises(TypeError, match="integer"):
        validate_token_ids([True, False], codebook_size=16)
    with pytest.raises(ValueError, match="negative"):
        validate_token_ids([0, -1], codebook_size=16)
    with pytest.raises(ValueError, match="out-of-bounds"):
        validate_token_ids([0, 16], codebook_size=16)
    with pytest.raises(ValueError, match="2D"):
        validate_token_ids([0, 1], codebook_size=16, expected_ndim=2)

    cb = np.zeros((16, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="non-empty 2D"):
        validate_codebook(np.zeros((16,), dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        bad_cb = cb.copy()
        bad_cb[0, 0] = np.nan
        validate_codebook(bad_cb)
    with pytest.raises(ValueError, match="codebook_size mismatch"):
        validate_codebook(cb, expected_size=32)
    with pytest.raises(ValueError, match="embedding dim mismatch"):
        validate_codebook(cb, expected_dim=8)

    with pytest.raises(ValueError, match="exceeds available codebooks"):
        decode_rvq_tokens(np.zeros((3, 4), dtype=np.int64), [cb, cb])
    with pytest.raises(ValueError, match="Non-uniform scale_ratios"):
        decode_rvq_tokens(
            np.zeros((2, 4), dtype=np.int64),
            [cb, cb],
            scale_ratios=(1, 2),
        )
    with pytest.raises(ValueError, match="weights must be 1D"):
        decode_rvq_tokens(np.zeros((2, 4), dtype=np.int64), [cb, cb], weights=[1.0])
    with pytest.raises(ValueError, match="output_proj"):
        decode_rvq_tokens(
            np.zeros((2, 4), dtype=np.int64),
            [cb, cb],
            output_proj=np.zeros((8, 5), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="output_bias"):
        decode_rvq_tokens(
            np.zeros((2, 4), dtype=np.int64),
            [cb, cb],
            output_bias=np.zeros((5,), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="Too many codebooks"):
        decode_rvq_tokens(
            np.zeros((1, 2), dtype=np.int64),
            init_synthetic_codebooks("snac", num_codebooks=4),
            spec="snac",
        )
