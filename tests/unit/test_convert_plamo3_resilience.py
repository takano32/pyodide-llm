"""T1525: Resilience, boundary-value, and malformed/corrupted-input unit tests for PLaMo 3 family conversion."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from convert.families.local import FULL, SLIDING
from convert.families.plamo3 import (
    BEHIND_ATTENTION,
    BEHIND_FFN,
    BETA_FAST,
    BETA_SLOW,
    LOCAL_THETA,
    PATTERN,
    PLAMO3,
    PLAMO3_NORMS,
    THETA,
    WINDOW,
    padded,
    plamo3_agrees,
    plamo3_check,
    plamo3_config,
    plamo3_gguf_config,
    plamo3_gguf_marks,
    plamo3_sources,
)


def _valid_raw_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "plamo3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "vocab_size": 320,
        "window_size": 256,
        "sliding_window_pattern": 4,
        "rope_theta": 150000.0,
        "rope_local_theta": 10000.0,
        "rope_scaling_factor": 1.0,
        "initial_context_length": 4096,
        "linear_type": "normal",
        "scale_embedding": False,
    }
    cfg.update(overrides)
    return cfg


def _valid_dims(**overrides: Any) -> SimpleNamespace:
    dims: dict[str, Any] = {
        "q_dim": 128,
        "kv_dim": 32,
        "hidden_dim": 256,
        "n_heads": 4,
        "n_kv_heads": 1,
        "vocab_size": 320,
    }
    dims.update(overrides)
    return SimpleNamespace(**dims)


def _fake_gguf_key(values: dict[str, Any]):
    def _lookup(name: str, default: Any = None) -> Any:
        return values.get(name, default)

    return _lookup


def _base_gguf_meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "embedding_length": 64,
        "feed_forward_length": 128,
        "block_count": 4,
        "attention.head_count": 4,
        "attention.head_count_kv": 1,
        "attention.key_length": 32,
        "attention.layer_norm_rms_epsilon": 1e-6,
        "context_length": 512,
        "rope.freq_base": 150000.0,
        "rope.freq_base_swa": 10000.0,
        "attention.sliding_window_pattern": 4,
        "attention.sliding_window": 256,
    }
    meta.update(overrides)
    return meta


def _base_gguf_tensors() -> dict[str, Any]:
    return {
        "token_embd.weight": SimpleNamespace(shape=(320, 64)),
        "output.weight": SimpleNamespace(shape=(320, 64)),
    }


# ---------------------------------------------------------------------------
# padded()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("vocab", "expected"),
    [
        (1, 16),
        (15, 16),
        (16, 16),
        (17, 32),
        (320, 320),
        (107520, 107520),
    ],
)
def test_padded_boundaries(vocab: int, expected: int) -> None:
    assert padded(vocab) == expected


@pytest.mark.parametrize("bad_vocab", [0, -1, -16, True, False, 16.0, "16", None])
def test_padded_rejects_invalid_vocab(bad_vocab: Any) -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        padded(bad_vocab)


# ---------------------------------------------------------------------------
# plamo3_config()
# ---------------------------------------------------------------------------


def test_plamo3_config_defaults_and_idempotence() -> None:
    assert PLAMO3.arch == "plamo3"
    out = plamo3_config({"num_hidden_layers": 8})
    assert out["layer_types"] == [SLIDING] * 7 + [FULL]
    assert out["sliding_window"] == WINDOW
    assert out["rope_theta"] == THETA
    assert out["rope_local_base_freq"] == LOCAL_THETA
    assert "rope_scaling" not in out
    assert plamo3_config(out) == out


def test_plamo3_config_single_layer_and_yarn_scaling() -> None:
    single_full = plamo3_config({"num_hidden_layers": 1, "sliding_window_pattern": 1})
    assert single_full["layer_types"] == [FULL]

    single_sliding = plamo3_config({"num_hidden_layers": 1, "sliding_window_pattern": 8})
    assert single_sliding["layer_types"] == [SLIDING]

    scaled = plamo3_config(_valid_raw_cfg(rope_scaling_factor=4.0, initial_context_length=2048))
    assert scaled["rope_scaling"] == {
        "rope_type": "yarn",
        "factor": 4.0,
        "beta_fast": BETA_FAST,
        "beta_slow": BETA_SLOW,
        "original_max_position_embeddings": 2048,
        "truncate": False,
    }


@pytest.mark.parametrize("bad_cfg", [None, [], "invalid", 123])
def test_plamo3_config_rejects_non_mapping(bad_cfg: Any) -> None:
    with pytest.raises(ValueError, match="mapping"):
        plamo3_config(bad_cfg)


@pytest.mark.parametrize(
    ("layers", "pattern"),
    [
        (0, PATTERN),
        (-4, PATTERN),
        (True, PATTERN),
        (False, PATTERN),
        ("8", PATTERN),
        (None, PATTERN),
        (8, 0),
        (8, -2),
        (8, True),
        (8, False),
        (8, "4"),
    ],
)
def test_plamo3_config_invalid_layers_or_pattern_yields_none_layer_types(layers: Any, pattern: Any) -> None:
    out = plamo3_config({"num_hidden_layers": layers, "sliding_window_pattern": pattern})
    assert out["layer_types"] is None


@pytest.mark.parametrize("bad_factor", [0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, None, "4"])
def test_plamo3_config_rejects_invalid_rope_scaling_factor(bad_factor: Any) -> None:
    with pytest.raises(ValueError, match="rope_scaling_factor"):
        plamo3_config(_valid_raw_cfg(rope_scaling_factor=bad_factor))


# ---------------------------------------------------------------------------
# plamo3_check()
# ---------------------------------------------------------------------------


def test_plamo3_check_accepts_valid_config() -> None:
    plamo3_check(plamo3_config(_valid_raw_cfg()))


@pytest.mark.parametrize("bad_cfg", [None, [], "bad", 0])
def test_plamo3_check_rejects_non_mapping(bad_cfg: Any) -> None:
    with pytest.raises(ValueError, match="mapping"):
        plamo3_check(bad_cfg)


def test_plamo3_check_rejects_scale_embedding_and_linear_type() -> None:
    with pytest.raises(ValueError, match="multiplies its embedding"):
        plamo3_check(plamo3_config(_valid_raw_cfg(scale_embedding=True)))
    with pytest.raises(ValueError, match="of the fp8 kind"):
        plamo3_check(plamo3_config(_valid_raw_cfg(linear_type="fp8")))


@pytest.mark.parametrize("bad_layers", [None, 0, -2, True, "8"])
def test_plamo3_check_rejects_missing_or_invalid_num_hidden_layers(bad_layers: Any) -> None:
    cfg = plamo3_config(_valid_raw_cfg())
    if bad_layers is None:
        del cfg["num_hidden_layers"]
    else:
        cfg["num_hidden_layers"] = bad_layers
    with pytest.raises(ValueError, match="num_hidden_layers"):
        plamo3_check(cfg)


# ---------------------------------------------------------------------------
# plamo3_sources()
# ---------------------------------------------------------------------------


def test_plamo3_sources_aligned_and_unaligned_vocab() -> None:
    aligned = plamo3_sources(_valid_dims(vocab_size=320), "", None)
    assert aligned["wcls"] == ("lm_head.weight", None)
    assert aligned["rms_att_post_weight"] == ("model.layers.layers.{}.post_mixer_norm.weight", ("plus", BEHIND_ATTENTION))
    assert aligned["rms_ffn_post_weight"] == ("model.layers.layers.{}.post_mlp_norm.weight", ("plus", BEHIND_FFN))

    unaligned = plamo3_sources(_valid_dims(vocab_size=321), "", None)
    assert unaligned["wcls"] == ("lm_head.weight", ("rows", 0, 321, 336))


@pytest.mark.parametrize("field", ["q_dim", "kv_dim", "hidden_dim", "n_heads", "n_kv_heads", "vocab_size"])
@pytest.mark.parametrize("bad_value", [0, -8, True, None, "32"])
def test_plamo3_sources_rejects_invalid_dimensions(field: str, bad_value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        plamo3_sources(_valid_dims(**{field: bad_value}), "", None)


# ---------------------------------------------------------------------------
# plamo3_gguf_config(), plamo3_gguf_marks(), plamo3_agrees()
# ---------------------------------------------------------------------------


def test_plamo3_gguf_config_rejects_bad_container_types() -> None:
    with pytest.raises(TypeError, match="callable"):
        plamo3_gguf_config("not-callable", _base_gguf_tensors())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mapping"):
        plamo3_gguf_config(_fake_gguf_key(_base_gguf_meta()), [])  # type: ignore[arg-type]


def test_plamo3_gguf_config_valid_plain_and_yarn() -> None:
    plain = plamo3_gguf_config(_fake_gguf_key(_base_gguf_meta()), _base_gguf_tensors())
    assert plain["rope_scaling_factor"] == 1
    assert plain["rope_local_theta"] == 10000.0
    assert plain["sliding_window_pattern"] == 4

    yarn_meta = _base_gguf_meta(
        **{
            "rope.scaling.type": "yarn",
            "rope.scaling.factor": 4.0,
            "rope.scaling.original_context_length": 2048,
            "rope.scaling.yarn_beta_fast": BETA_FAST,
            "rope.scaling.yarn_beta_slow": BETA_SLOW,
            "rope.scaling.yarn_truncate": False,
        }
    )
    yarn = plamo3_gguf_config(_fake_gguf_key(yarn_meta), _base_gguf_tensors())
    assert yarn["rope_scaling_factor"] == 4.0
    assert yarn["initial_context_length"] == 2048


@pytest.mark.parametrize(
    "overrides",
    [
        {"rope.scaling.type": "linear", "rope.scaling.factor": 2.0},
        {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.yarn_beta_fast": 16.0},
        {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.yarn_beta_slow": 2.0},
        {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.yarn_beta_fast": float("nan")},
        {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.yarn_beta_slow": True},
        {"rope.scaling.type": "yarn", "rope.scaling.factor": 4.0, "rope.scaling.yarn_truncate": True},
    ],
)
def test_plamo3_gguf_config_rejects_unsupported_or_corrupted_scaling(overrides: dict[str, Any]) -> None:
    meta = _base_gguf_meta(**overrides)
    with pytest.raises(ValueError, match="otherwise than a PLaMo 3"):
        plamo3_gguf_config(_fake_gguf_key(meta), _base_gguf_tensors())


@pytest.mark.parametrize("bad_swa_theta", [0.0, -1000.0, float("nan"), float("inf"), True, "bad", None])
def test_plamo3_gguf_config_rejects_corrupted_local_theta(bad_swa_theta: Any) -> None:
    meta = _base_gguf_meta(**{"rope.freq_base_swa": bad_swa_theta})
    with pytest.raises(ValueError, match="rope.freq_base_swa"):
        plamo3_gguf_config(_fake_gguf_key(meta), _base_gguf_tensors())


def test_plamo3_gguf_marks_and_agrees_validation() -> None:
    marks = plamo3_gguf_marks({})
    for norm in PLAMO3_NORMS:
        assert marks[norm] == {"done": "one"}
    assert marks["post_attention_norm"] == {"done": "plus"}
    assert marks["post_ffw_norm"] == {"done": "plus"}

    with pytest.raises(TypeError, match="mapping"):
        plamo3_gguf_marks([])  # type: ignore[arg-type]

    cfg = plamo3_config(_valid_raw_cfg())
    assert len(plamo3_agrees(cfg, cfg)) == 1
    with pytest.raises(TypeError, match="mappings"):
        plamo3_agrees([], cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="mappings"):
        plamo3_agrees(cfg, [])  # type: ignore[arg-type]
