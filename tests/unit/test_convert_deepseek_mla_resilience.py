"""T1511: Resilience, boundary-value, and malformed/corrupted-input unit tests for DeepSeek MLA conversion."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from convert.families.deepseek_mla import DEEPSEEK_MLA, convert_mla_weights, extract_mla_config


def _valid_raw_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "hidden_size": 16,
        "num_attention_heads": 2,
        "kv_lora_rank": 4,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "q_lora_rank": 6,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
    }
    cfg.update(overrides)
    return cfg


def _valid_tensors(
    mla_cfg: dict[str, Any],
    *,
    layer_idx: int = 0,
    style: str = "hf",
    include_norms: bool = True,
) -> dict[str, np.ndarray]:
    dim = int(mla_cfg["dim"])
    n_heads = int(mla_cfg["n_heads"])
    kv_rank = int(mla_cfg["kv_lora_rank"])
    d_nope = int(mla_cfg["qk_nope_head_dim"])
    d_rope = int(mla_cfg["qk_rope_head_dim"])
    d_v = int(mla_cfg["v_head_dim"])
    q_rank = mla_cfg.get("q_lora_rank")
    q_head_dim = d_nope + d_rope

    if style == "hf":
        p = f"model.layers.{layer_idx}.self_attn."
        names = {
            "kv_a": f"{p}kv_a_proj_with_mqa.weight",
            "kv_norm": f"{p}kv_a_layernorm.weight",
            "kv_b": f"{p}kv_b_proj.weight",
            "o": f"{p}o_proj.weight",
            "q": f"{p}q_proj.weight",
            "q_a": f"{p}q_a_proj.weight",
            "q_b": f"{p}q_b_proj.weight",
            "q_norm": f"{p}q_a_layernorm.weight",
        }
    elif style == "gguf":
        p = f"blk.{layer_idx}."
        names = {
            "kv_a": f"{p}attn_kv_a_mqa.weight",
            "kv_norm": f"{p}attn_kv_a_norm.weight",
            "kv_b": f"{p}attn_kv_b.weight",
            "o": f"{p}attn_output.weight",
            "q": f"{p}attn_q.weight",
            "q_a": f"{p}attn_q_a.weight",
            "q_b": f"{p}attn_q_b.weight",
            "q_norm": f"{p}attn_q_a_norm.weight",
        }
    else:
        names = {
            "kv_a": "kv_a_proj_with_mqa.weight",
            "kv_norm": "kv_a_layernorm.weight",
            "kv_b": "kv_b_proj.weight",
            "o": "o_proj.weight",
            "q": "q_proj.weight",
            "q_a": "q_a_proj.weight",
            "q_b": "q_b_proj.weight",
            "q_norm": "q_a_layernorm.weight",
        }

    tensors: dict[str, np.ndarray] = {
        names["kv_a"]: np.full((kv_rank + d_rope, dim), 0.25, dtype=np.float32),
        names["kv_b"]: np.full((n_heads * (d_nope + d_v), kv_rank), 0.5, dtype=np.float32),
        names["o"]: np.full((dim, n_heads * d_v), 0.125, dtype=np.float32),
    }
    if include_norms:
        tensors[names["kv_norm"]] = np.ones((kv_rank,), dtype=np.float32)

    if q_rank is not None:
        tensors[names["q_a"]] = np.full((int(q_rank), dim), 0.2, dtype=np.float32)
        tensors[names["q_b"]] = np.full((n_heads * q_head_dim, int(q_rank)), 0.3, dtype=np.float32)
        if include_norms:
            tensors[names["q_norm"]] = np.ones((int(q_rank),), dtype=np.float32)
    else:
        tensors[names["q"]] = np.full((n_heads * q_head_dim, dim), 0.4, dtype=np.float32)

    return tensors


# ---------------------------------------------------------------------------
# extract_mla_config: boundary & malformed inputs
# ---------------------------------------------------------------------------


def test_extract_mla_config_minimal_boundaries_and_defaults() -> None:
    assert DEEPSEEK_MLA.gguf == "deepseek2"
    minimal = extract_mla_config(
        {
            "hidden_size": 1,
            "num_attention_heads": 1,
            "kv_lora_rank": 1,
            "qk_nope_head_dim": 1,
            "qk_rope_head_dim": 2,
            "v_head_dim": 1,
        }
    )
    assert minimal == {
        "dim": 1,
        "n_heads": 1,
        "kv_lora_rank": 1,
        "qk_nope_head_dim": 1,
        "qk_rope_head_dim": 2,
        "v_head_dim": 1,
        "q_lora_rank": None,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "max_seq_len": 4096,
    }


def test_extract_mla_config_accepts_numpy_scalars() -> None:
    cfg = extract_mla_config(
        _valid_raw_cfg(
            hidden_size=np.int64(16),
            q_lora_rank=np.int32(6),
            rope_theta=np.float32(50000.0),
            rms_norm_eps=np.float64(1e-5),
            max_position_embeddings=np.int64(256),
        )
    )
    assert cfg["dim"] == 16
    assert cfg["q_lora_rank"] == 6
    assert cfg["max_seq_len"] == 256
    assert isinstance(cfg["rope_theta"], float)


@pytest.mark.parametrize("bad_cfg", [None, [], "invalid", 42])
def test_extract_mla_config_rejects_non_mapping(bad_cfg: Any) -> None:
    with pytest.raises(ValueError, match="mapping"):
        extract_mla_config(bad_cfg)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", 0),
        ("hidden_size", -16),
        ("num_attention_heads", 0),
        ("num_attention_heads", -2),
        ("kv_lora_rank", 0),
        ("kv_lora_rank", -4),
        ("qk_nope_head_dim", 0),
        ("qk_rope_head_dim", 0),
        ("qk_rope_head_dim", 3),
        ("qk_rope_head_dim", -2),
        ("v_head_dim", 0),
        ("q_lora_rank", 0),
        ("q_lora_rank", -1),
        ("max_position_embeddings", 0),
        ("max_position_embeddings", -64),
    ],
)
def test_extract_mla_config_rejects_invalid_dimensions(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        extract_mla_config(_valid_raw_cfg(**{field: value}))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hidden_size", True),
        ("num_attention_heads", False),
        ("kv_lora_rank", "4"),
        ("qk_nope_head_dim", 4.5),
        ("qk_rope_head_dim", None),
        ("v_head_dim", []),
        ("q_lora_rank", True),
        ("q_lora_rank", "bad"),
        ("max_position_embeddings", True),
        ("max_position_embeddings", None),
        ("rope_theta", 0.0),
        ("rope_theta", -10000.0),
        ("rope_theta", float("nan")),
        ("rope_theta", float("inf")),
        ("rope_theta", float("-inf")),
        ("rope_theta", True),
        ("rope_theta", None),
        ("rope_theta", "10000"),
        ("rms_norm_eps", 0.0),
        ("rms_norm_eps", -1e-6),
        ("rms_norm_eps", float("nan")),
        ("rms_norm_eps", float("inf")),
        ("rms_norm_eps", False),
        ("rms_norm_eps", None),
    ],
)
def test_extract_mla_config_rejects_malformed_types_and_nonfinite_floats(field: str, value: Any) -> None:
    with pytest.raises(ValueError):
        extract_mla_config(_valid_raw_cfg(**{field: value}))


# ---------------------------------------------------------------------------
# convert_mla_weights: compatibility, styles, defaults, contiguity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["hf", "gguf", "bare"])
@pytest.mark.parametrize("q_lora_rank", [None, 6])
def test_convert_mla_weights_all_naming_styles_and_optional_norms(
    style: str,
    q_lora_rank: int | None,
) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg(q_lora_rank=q_lora_rank)))
    tensors = _valid_tensors(cfg, layer_idx=3, style=style, include_norms=False)
    out = convert_mla_weights(tensors, cfg, layer_idx=3)

    assert np.array_equal(out["kv_a_norm"], np.ones((4,), dtype=np.float32))
    if q_lora_rank is not None:
        assert np.array_equal(out["q_a_norm"], np.ones((6,), dtype=np.float32))
        assert "w_dq" in out and "w_uq" in out and "w_q" not in out
    else:
        assert "w_q" in out and "w_dq" not in out

    for arr in out.values():
        assert arr.dtype == np.float32
        assert arr.flags.c_contiguous


def test_convert_mla_weights_minimal_1x1_boundary_and_noncontiguous_inputs() -> None:
    cfg = dict(
        extract_mla_config(
            {
                "hidden_size": 1,
                "num_attention_heads": 1,
                "kv_lora_rank": 1,
                "qk_nope_head_dim": 1,
                "qk_rope_head_dim": 2,
                "v_head_dim": 1,
                "q_lora_rank": 1,
            }
        )
    )
    tensors = _valid_tensors(cfg, layer_idx=0, style="hf")
    # Convert to float16 and non-contiguous Fortran-order inputs
    tensors = {k: np.asfortranarray(v.astype(np.float16)) for k, v in tensors.items()}
    out = convert_mla_weights(tensors, cfg, layer_idx=0)
    assert out["w_dkv"].shape == (1, 1)
    assert out["w_kr"].shape == (2, 1)
    assert out["w_uk"].shape == (1, 1, 1)
    assert out["w_uv"].shape == (1, 1, 1)
    assert out["w_dq"].shape == (1, 1)
    assert out["w_uq"].shape == (3, 1)
    assert out["w_o"].shape == (1, 1)
    assert all(a.flags.c_contiguous and a.dtype == np.float32 for a in out.values())


# ---------------------------------------------------------------------------
# convert_mla_weights: malformed config, missing tensors, shape & corruption
# ---------------------------------------------------------------------------


def test_convert_mla_weights_rejects_non_mappings() -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg()))
    tensors = _valid_tensors(cfg)
    with pytest.raises(TypeError, match="tensors"):
        convert_mla_weights([], cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mla_cfg"):
        convert_mla_weights(tensors, [])  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_layer_idx", [-1, True, False, 1.5, "0"])
def test_convert_mla_weights_rejects_invalid_layer_idx(bad_layer_idx: Any) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg()))
    tensors = _valid_tensors(cfg)
    with pytest.raises(ValueError, match="layer_idx"):
        convert_mla_weights(tensors, cfg, layer_idx=bad_layer_idx)


@pytest.mark.parametrize("missing_key", ["dim", "n_heads", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"])
def test_convert_mla_weights_rejects_missing_cfg_keys(missing_key: str) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg()))
    tensors = _valid_tensors(cfg)
    del cfg[missing_key]
    with pytest.raises(KeyError, match=missing_key):
        convert_mla_weights(tensors, cfg)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dim", 0),
        ("n_heads", -1),
        ("kv_lora_rank", 0),
        ("qk_nope_head_dim", -2),
        ("qk_rope_head_dim", 3),
        ("v_head_dim", 0),
        ("q_lora_rank", 0),
        ("dim", True),
    ],
)
def test_convert_mla_weights_validates_cfg_dimensions_directly(field: str, value: Any) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg()))
    tensors = _valid_tensors(cfg)
    cfg[field] = value
    with pytest.raises(ValueError):
        convert_mla_weights(tensors, cfg)


@pytest.mark.parametrize(
    ("q_lora_rank", "missing_tensor"),
    [
        (6, "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
        (6, "model.layers.0.self_attn.kv_b_proj.weight"),
        (6, "model.layers.0.self_attn.o_proj.weight"),
        (6, "model.layers.0.self_attn.q_a_proj.weight"),
        (6, "model.layers.0.self_attn.q_b_proj.weight"),
        (None, "model.layers.0.self_attn.q_proj.weight"),
    ],
)
def test_convert_mla_weights_rejects_missing_required_tensors(
    q_lora_rank: int | None,
    missing_tensor: str,
) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg(q_lora_rank=q_lora_rank)))
    tensors = _valid_tensors(cfg, layer_idx=0)
    del tensors[missing_tensor]
    with pytest.raises(KeyError):
        convert_mla_weights(tensors, cfg, layer_idx=0)


@pytest.mark.parametrize(
    ("q_lora_rank", "tensor_name", "bad_shape"),
    [
        (6, "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", (5, 16)),
        (6, "model.layers.0.self_attn.kv_a_layernorm.weight", (5,)),
        (6, "model.layers.0.self_attn.kv_b_proj.weight", (15, 4)),
        (6, "model.layers.0.self_attn.o_proj.weight", (16, 7)),
        (6, "model.layers.0.self_attn.q_a_proj.weight", (5, 16)),
        (6, "model.layers.0.self_attn.q_b_proj.weight", (12, 5)),
        (6, "model.layers.0.self_attn.q_a_layernorm.weight", (5,)),
        (None, "model.layers.0.self_attn.q_proj.weight", (11, 16)),
    ],
)
def test_convert_mla_weights_rejects_mismatched_shapes(
    q_lora_rank: int | None,
    tensor_name: str,
    bad_shape: tuple[int, ...],
) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg(q_lora_rank=q_lora_rank)))
    tensors = _valid_tensors(cfg, layer_idx=0)
    tensors[tensor_name] = np.zeros(bad_shape, dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        convert_mla_weights(tensors, cfg, layer_idx=0)


@pytest.mark.parametrize(
    "corrupted_value",
    [
        None,
        np.full((6, 16), np.nan, dtype=np.float32),
        np.full((6, 16), np.inf, dtype=np.float32),
        np.full((6, 16), -np.inf, dtype=np.float32),
        np.full((6, 16), 1e308, dtype=np.float64),  # overflows float32 -> inf
        np.full((6, 16), "bad", dtype=object),
        np.full((6, 16), True, dtype=np.bool_),
        np.full((6, 16), 1 + 2j, dtype=np.complex64),
    ],
)
def test_convert_mla_weights_rejects_corrupted_tensor_values(corrupted_value: Any) -> None:
    cfg = dict(extract_mla_config(_valid_raw_cfg()))
    tensors: dict[str, Any] = dict(_valid_tensors(cfg, layer_idx=0))
    tensors["model.layers.0.self_attn.kv_a_proj_with_mqa.weight"] = corrupted_value
    with pytest.raises(ValueError):
        convert_mla_weights(tensors, cfg, layer_idx=0)
