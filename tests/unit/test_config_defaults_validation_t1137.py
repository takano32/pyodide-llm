"""T1137: Comprehensive HF config.json missing/null/malformed field fallback and validation tests."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.config import check_config, normalize, resolved_config_defaults


def _base_llama_cfg(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "model_type": "llama",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 4096,
    }
    cfg.update(overrides)
    return cfg


def test_missing_and_null_optional_fields_fall_back_cleanly() -> None:
    # Completely omitted rope_theta, head_dim, rms_norm_eps
    d1 = resolved_config_defaults(_base_llama_cfg())
    assert d1 == {"rope_theta": 10000.0, "head_dim": 64, "rms_norm_eps": 1e-5}

    # Explicit null (None) values in config.json (e.g. CAT-Translate-7b style head_dim: null)
    d2 = resolved_config_defaults(_base_llama_cfg(rope_theta=None, head_dim=None, rms_norm_eps=None))
    assert d2 == {"rope_theta": 10000.0, "head_dim": 64, "rms_norm_eps": 1e-5}

    # transformers 5 rope_parameters with explicit rope_theta: null falls back to 10000.0
    d3 = resolved_config_defaults(_base_llama_cfg(rope_parameters={"rope_theta": None, "rope_type": "default"}))
    assert d3["rope_theta"] == 10000.0

    # transformers 5 rope_parameters overrides rope_theta cleanly
    d4 = resolved_config_defaults(_base_llama_cfg(rope_parameters={"rope_theta": 1000000.0, "rope_type": "default"}))
    assert d4["rope_theta"] == 1000000.0

    # Explicit non-default head_dim (free_heads family like qwen3) and custom rms_norm_eps
    d5 = resolved_config_defaults(
        _base_llama_cfg(model_type="qwen3", hidden_size=1024, num_attention_heads=8, head_dim=128, rms_norm_eps=1e-6)
    )
    assert d5 == {"rope_theta": 10000.0, "head_dim": 128, "rms_norm_eps": 1e-6}


@pytest.mark.parametrize("bad_theta", [0, -10000.0, math.nan, math.inf, -math.inf, True, False, "10000"])
def test_invalid_rope_theta_rejected(bad_theta: object) -> None:
    cfg = normalize(_base_llama_cfg(rope_theta=bad_theta))
    with pytest.raises(ValueError, match="rope_theta"):
        check_config(cfg)


@pytest.mark.parametrize("bad_eps", [0, 0.0, -1e-5, math.nan, math.inf, True, False, "1e-5"])
def test_invalid_rms_norm_eps_rejected(bad_eps: object) -> None:
    cfg = normalize(_base_llama_cfg(rms_norm_eps=bad_eps))
    with pytest.raises(ValueError, match="rms_norm_eps"):
        check_config(cfg)


@pytest.mark.parametrize("bad_hd", [0, -64, 63, 64.5, True, False, "64"])
def test_invalid_head_dim_rejected(bad_hd: object) -> None:
    cfg = normalize(_base_llama_cfg(head_dim=bad_hd))
    with pytest.raises(ValueError, match="head_dim"):
        check_config(cfg)


@pytest.mark.parametrize("req_key", ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size", "max_position_embeddings"])
def test_bool_and_non_positive_required_ints_rejected(req_key: str) -> None:
    for bad in (True, False, 0, -1, None):
        cfg = _base_llama_cfg(**{req_key: bad})
        with pytest.raises(ValueError, match=req_key):
            check_config(cfg)


def test_normalize_is_idempotent_with_yarn_and_rope_parameters() -> None:
    cfg = _base_llama_cfg(
        rope_parameters={
            "rope_theta": 500000.0,
            "rope_type": "yarn",
            "factor": None,
            "original_max_position_embeddings": 1024,
        },
        max_position_embeddings=4096,
    )
    once = normalize(cfg)
    twice = normalize(once)
    assert once == twice
    assert once["rope_theta"] == 500000.0
    assert once["rope_scaling"]["factor"] == 4.0
    check_config(once)
