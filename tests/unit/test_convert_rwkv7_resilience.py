"""Resilience, boundary, and malformed-input unit tests for convert/families/rwkv7.py (T1529)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from convert.families.rwkv7 import (
    DEFAULT_GROUP_NORM_EPS,
    DEFAULT_LAYER_NORM_EPS,
    MAX_LAYERS,
    RWKV7,
    convert_rwkv7_checkpoint,
    convert_rwkv7_layer_weights,
    extract_rwkv7_config,
)


def _valid_config(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "rwkv7",
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "head_dim": 4,
        "num_attention_heads": 4,
        "vocab_size": 32,
        "intermediate_size": 32,
        "decay_low_rank_dim": 8,
        "a_low_rank_dim": 8,
        "gate_low_rank_dim": 8,
    }
    cfg.update(overrides)
    return cfg


def _valid_layer_tensors(
    *,
    layer_idx: int = 0,
    dim: int = 16,
    ffn_dim: int = 32,
    lora: int = 8,
    alt_names: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(100 + layer_idx)
    if alt_names:
        p = f"model.layers.{layer_idx}."
        return {
            f"{p}attn.r_proj.weight": rng.standard_normal((dim, dim)).astype(np.float32),
            f"{p}attn.k_proj.weight": rng.standard_normal((dim, dim)).astype(np.float32),
            f"{p}attn.v_proj.weight": rng.standard_normal((dim, dim)).astype(np.float32),
            f"{p}attn.o_proj.weight": rng.standard_normal((dim, dim)).astype(np.float32),
            f"{p}attn.w1": rng.standard_normal((lora, dim)).astype(np.float32),
            f"{p}attn.w2": rng.standard_normal((dim, lora)).astype(np.float32),
            f"{p}attn.a1": rng.standard_normal((lora, dim)).astype(np.float32),
            f"{p}attn.a2": rng.standard_normal((dim, lora)).astype(np.float32),
            f"{p}attn.g1": rng.standard_normal((lora, dim)).astype(np.float32),
            f"{p}attn.g2": rng.standard_normal((dim, lora)).astype(np.float32),
            f"{p}ffn.key.weight": rng.standard_normal((ffn_dim, dim)).astype(np.float32),
            f"{p}ffn.value.weight": rng.standard_normal((dim, ffn_dim)).astype(np.float32),
        }
    p = f"blocks.{layer_idx}."
    return {
        f"{p}att.receptance.weight": rng.standard_normal((dim, dim)).astype(np.float32),
        f"{p}att.key.weight": rng.standard_normal((dim, dim)).astype(np.float32),
        f"{p}att.value.weight": rng.standard_normal((dim, dim)).astype(np.float32),
        f"{p}att.output.weight": rng.standard_normal((dim, dim)).astype(np.float32),
        f"{p}att.w1": rng.standard_normal((lora, dim)).astype(np.float32),
        f"{p}att.w2": rng.standard_normal((dim, lora)).astype(np.float32),
        f"{p}att.a1": rng.standard_normal((lora, dim)).astype(np.float32),
        f"{p}att.a2": rng.standard_normal((dim, lora)).astype(np.float32),
        f"{p}att.g1": rng.standard_normal((lora, dim)).astype(np.float32),
        f"{p}att.g2": rng.standard_normal((dim, lora)).astype(np.float32),
        f"{p}ffn.key.weight": rng.standard_normal((ffn_dim, dim)).astype(np.float32),
        f"{p}ffn.value.weight": rng.standard_normal((dim, ffn_dim)).astype(np.float32),
    }


def _valid_checkpoint_tensors(
    *,
    n_layers: int = 2,
    dim: int = 16,
    vocab_size: int = 32,
    ffn_dim: int = 32,
    lora: int = 8,
    alt_names: bool = False,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        ("model.embed_tokens.weight" if alt_names else "emb.weight"): rng.standard_normal((vocab_size, dim)).astype(
            np.float32
        ),
    }
    for i in range(n_layers):
        tensors.update(_valid_layer_tensors(layer_idx=i, dim=dim, ffn_dim=ffn_dim, lora=lora, alt_names=alt_names))
    return tensors


class TestExtractRwkv7Config:
    def test_valid_hf_and_legacy_alias_keys(self) -> None:
        cfg = extract_rwkv7_config(_valid_config())
        assert cfg["dim"] == 16
        assert cfg["n_layers"] == 2
        assert cfg["n_heads"] == 4
        assert cfg["head_dim"] == 4
        assert cfg["kv_cache_bytes"] == 0
        assert cfg["state_bytes"] == 2 * (2 * 16 + 4 * 4 * 4) * 4
        assert cfg["rewindable"] is False
        assert cfg["layer_norm_eps"] == DEFAULT_LAYER_NORM_EPS
        assert cfg["group_norm_eps"] == DEFAULT_GROUP_NORM_EPS

        legacy = extract_rwkv7_config({"n_embd": 16, "n_layer": 1, "head_size": 4, "hidden_size_ffn": 48})
        assert legacy["dim"] == 16
        assert legacy["n_layers"] == 1
        assert legacy["n_heads"] == 4
        assert legacy["ffn_dim"] == 48
        assert legacy["vocab_size"] == 0

    def test_rejects_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="config must be a mapping"):
            extract_rwkv7_config(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "override",
        [
            {"hidden_size": 0},
            {"hidden_size": -16},
            {"hidden_size": True},
            {"hidden_size": None},
            {"hidden_size": "16"},
            {"num_hidden_layers": 0},
            {"num_hidden_layers": -1},
            {"num_hidden_layers": MAX_LAYERS + 1},
            {"head_dim": 0},
            {"num_attention_heads": 3},  # 3 * 4 != 16
            {"vocab_size": -1},
            {"intermediate_size": 0},
            {"decay_low_rank_dim": 0},
            {"a_low_rank_dim": -4},
            {"gate_low_rank_dim": False},
        ],
    )
    def test_rejects_invalid_integer_dimensions(self, override: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="This model cannot be converted"):
            extract_rwkv7_config(_valid_config(**override))

    @pytest.mark.parametrize("bad_eps", [0.0, -1e-5, float("nan"), float("inf"), True, None, "1e-5"])
    def test_rejects_invalid_norm_epsilons(self, bad_eps: Any) -> None:
        with pytest.raises(ValueError, match="layer_norm_eps"):
            extract_rwkv7_config(_valid_config(layer_norm_eps=bad_eps))
        with pytest.raises(ValueError, match="group_norm_eps"):
            extract_rwkv7_config(_valid_config(group_norm_eps=bad_eps))

    def test_family_record_contract(self) -> None:
        assert RWKV7.title == "RWKV-7"
        assert RWKV7.gguf == "rwkv7"


class TestLayerWeightsResilience:
    def test_normal_hf_and_alt_naming_with_optional_defaults(self) -> None:
        cfg = extract_rwkv7_config(_valid_config())
        out_hf = convert_rwkv7_layer_weights(_valid_layer_tensors(layer_idx=0), cfg, layer_idx=0)
        out_alt = convert_rwkv7_layer_weights(_valid_layer_tensors(layer_idx=1, alt_names=True), cfg, layer_idx=1)
        assert out_hf["w_r"].shape == (16, 16)
        assert out_hf["ln1_w"].dtype == np.float32
        assert np.allclose(out_hf["ln1_w"], 1.0)
        assert np.allclose(out_hf["x_r"], 0.5)
        assert out_alt["r_k"].shape == (4, 4)

    def test_rejects_non_mapping_or_bad_layer_idx(self) -> None:
        cfg = extract_rwkv7_config(_valid_config())
        tensors = _valid_layer_tensors()
        with pytest.raises(TypeError, match="tensors must be a mapping"):
            convert_rwkv7_layer_weights(None, cfg)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="rwkv_cfg must be a mapping"):
            convert_rwkv7_layer_weights(tensors, None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="layer_idx must be int"):
            convert_rwkv7_layer_weights(tensors, cfg, layer_idx=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="layer_idx must be non-negative"):
            convert_rwkv7_layer_weights(tensors, cfg, layer_idx=-1)

    def test_rejects_missing_cfg_field_or_inconsistent_dims(self) -> None:
        cfg = extract_rwkv7_config(_valid_config())
        missing = dict(cfg)
        del missing["g_lora"]
        with pytest.raises(KeyError, match="g_lora"):
            convert_rwkv7_layer_weights(_valid_layer_tensors(), missing)
        bad_dims = {**cfg, "n_heads": 3}
        with pytest.raises(ValueError, match="n_heads"):
            convert_rwkv7_layer_weights(_valid_layer_tensors(), bad_dims)

    def test_rejects_missing_wrong_shape_and_corrupted_tensors(self) -> None:
        cfg = extract_rwkv7_config(_valid_config())
        tensors = _valid_layer_tensors()
        del tensors["blocks.0.att.key.weight"]
        with pytest.raises(KeyError, match="Missing RWKV-7 tensor"):
            convert_rwkv7_layer_weights(tensors, cfg)

        bad_shape = _valid_layer_tensors()
        bad_shape["blocks.0.att.key.weight"] = np.zeros((16, 8), dtype=np.float32)
        with pytest.raises(ValueError, match="shape"):
            convert_rwkv7_layer_weights(bad_shape, cfg)

        bad_opt_shape = _valid_layer_tensors()
        bad_opt_shape["blocks.0.ln1.weight"] = np.ones((8,), dtype=np.float32)
        with pytest.raises(ValueError, match="shape"):
            convert_rwkv7_layer_weights(bad_opt_shape, cfg)

        nan_tensors = _valid_layer_tensors()
        nan_tensors["blocks.0.att.w1"][0, 0] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            convert_rwkv7_layer_weights(nan_tensors, cfg)

        corrupt_type = dict(_valid_layer_tensors())
        corrupt_type["blocks.0.att.w1"] = "not-an-array"  # type: ignore[assignment]
        with pytest.raises(ValueError, match="not a numeric array"):
            convert_rwkv7_layer_weights(corrupt_type, cfg)


class TestCheckpointResilience:
    def test_normal_checkpoint_with_tied_and_untied_head(self) -> None:
        cfg_in = _valid_config()
        tensors = _valid_checkpoint_tensors(alt_names=True)
        cfg_out, weights = convert_rwkv7_checkpoint(cfg_in, tensors)
        assert cfg_out["n_layers"] == 2
        assert weights["head"] is weights["embed_tokens"]
        assert len(weights["layers"]) == 2

        tensors_untied = _valid_checkpoint_tensors()
        tensors_untied["head.weight"] = np.zeros((32, 16), dtype=np.float32)
        _, weights_untied = convert_rwkv7_checkpoint(cfg_in, tensors_untied)
        assert weights_untied["head"].shape == (32, 16)
        assert weights_untied["head"] is not weights_untied["embed_tokens"]

    def test_rejects_corrupted_checkpoint_tensors(self) -> None:
        cfg_in = _valid_config()

        with pytest.raises(TypeError, match="tensors must be a mapping"):
            convert_rwkv7_checkpoint(cfg_in, None)  # type: ignore[arg-type]

        # Wrong embedding shape when vocab_size == 0 (inferred)
        bad_emb_inferred = _valid_checkpoint_tensors()
        bad_emb_inferred["emb.weight"] = np.zeros((16,), dtype=np.float32)
        with pytest.raises(ValueError, match="emb.weight shape"):
            convert_rwkv7_checkpoint(_valid_config(vocab_size=0), bad_emb_inferred)

        # Wrong ln_out shape
        bad_ln = _valid_checkpoint_tensors()
        bad_ln["ln_out.weight"] = np.ones((8,), dtype=np.float32)
        with pytest.raises(ValueError, match="ln_out.weight shape"):
            convert_rwkv7_checkpoint(cfg_in, bad_ln)

        bad_ln_b = _valid_checkpoint_tensors()
        bad_ln_b["ln_out.bias"] = np.zeros((8,), dtype=np.float32)
        with pytest.raises(ValueError, match="ln_out.bias shape"):
            convert_rwkv7_checkpoint(cfg_in, bad_ln_b)

        # Wrong head shape
        bad_head = _valid_checkpoint_tensors()
        bad_head["head.weight"] = np.zeros((10, 16), dtype=np.float32)
        with pytest.raises(ValueError, match="head.weight shape"):
            convert_rwkv7_checkpoint(cfg_in, bad_head)

        # Non-finite embedding
        inf_emb = _valid_checkpoint_tensors()
        inf_emb["emb.weight"][0, 0] = np.inf
        with pytest.raises(ValueError, match="non-finite"):
            convert_rwkv7_checkpoint(cfg_in, inf_emb)
