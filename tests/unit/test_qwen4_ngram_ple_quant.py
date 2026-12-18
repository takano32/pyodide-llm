"""Unit tests for T3127: Qwen4 `ngram_ple.quant` metadata normalization and validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from convert.families.qwen4 import (
    NGRAM_PLE_GGML_ID_MAP,
    NGRAM_PLE_QUANT_MAP,
    VALID_NGRAM_PLE_QUANTS,
    normalize_ngram_ple_quant,
    qwen4_gguf_config,
)


def _make_key(overrides: Mapping[str, Any] | None = None) -> Any:
    base: dict[str, Any] = {
        "block_count": 4,
        "embedding_length": 64,
        "feed_forward_length": 128,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 16,
        "attention.value_length": 16,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "rope.freq_base": 10000.0,
        "ngram_ple.buckets": 1024,
    }
    if overrides:
        base.update(overrides)

    def _key(name: str, default: Any = None) -> Any:
        return base.get(name, default)

    return _key


@pytest.mark.parametrize(
    ("raw_quant", "expected"),
    [
        ("int8", "int8"),
        ("int4", "int4"),
        ("INT8", "int8"),
        ("  Int4  ", "int4"),
        ("f32", "int8"),
        ("F32", "int8"),
        ("f16", "int8"),
        ("F16", "int8"),
        ("bf16", "int8"),
        ("BF16", "int8"),
        ("q8_0", "int8"),
        ("Q8_0", "int8"),
        ("q4_0", "int4"),
        ("Q4_0", "int4"),
        ("q4_k", "int4"),
        ("  Q4_K ", "int4"),
        ("iq4_xs", "int4"),
        ("IQ4_XS", "int4"),
        ("tq1_0", "int4"),
        ("TQ1_0", "int4"),
        ("tq2_0", "int4"),
        ("TQ2_0", "int4"),
    ],
)
def test_normalize_ngram_ple_quant_names(raw_quant: str, expected: str) -> None:
    assert normalize_ngram_ple_quant(raw_quant) == expected
    cfg = qwen4_gguf_config(_make_key({"ngram_ple.quant": raw_quant}), {})
    assert cfg["ngram_ple"]["quant"] == expected


@pytest.mark.parametrize(
    ("ggml_id", "expected"),
    [
        (0, "int8"),  # F32
        (1, "int8"),  # F16
        (2, "int4"),  # Q4_0
        (8, "int8"),  # Q8_0
        (12, "int4"),  # Q4_K
        (23, "int4"),  # IQ4_XS
        (30, "int8"),  # BF16
        (34, "int4"),  # TQ1_0
        (35, "int4"),  # TQ2_0
        (np.int32(8), "int8"),
        (np.uint32(12), "int4"),
        (np.int64(30), "int8"),
    ],
)
def test_normalize_ngram_ple_quant_ggml_ids(ggml_id: Any, expected: str) -> None:
    assert normalize_ngram_ple_quant(ggml_id) == expected
    cfg = qwen4_gguf_config(_make_key({"ngram_ple.quant": ggml_id}), {})
    assert cfg["ngram_ple"]["quant"] == expected


def test_ngram_ple_quant_maps_are_consistent() -> None:
    assert set(NGRAM_PLE_QUANT_MAP.values()) <= VALID_NGRAM_PLE_QUANTS
    for name in NGRAM_PLE_GGML_ID_MAP.values():
        assert name in NGRAM_PLE_QUANT_MAP
    cfg = qwen4_gguf_config(_make_key(), {})
    assert cfg["ngram_ple"]["quant"] == "int8"


@pytest.mark.parametrize(
    "bad_quant",
    [
        "",
        "   ",
        "float32",
        "q2_k",
        "unknown",
        "8",
        -1,
        99,
        999,
        8.0,
        True,
        False,
        None,
        ["int8"],
    ],
)
def test_normalize_ngram_ple_quant_rejects_invalid(bad_quant: Any) -> None:
    with pytest.raises(ValueError, match=r"ngram_ple\.quant.*expected one of"):
        normalize_ngram_ple_quant(bad_quant)
    with pytest.raises(ValueError, match=r"ngram_ple\.quant.*expected one of"):
        qwen4_gguf_config(_make_key({"ngram_ple.quant": bad_quant}), {})
