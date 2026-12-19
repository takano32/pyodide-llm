"""T3161.3.1: Verify extracted shared converter helpers, parity, hygiene, and zero circular imports."""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from convert import _shared_helpers, config, gguf_tokenizer, readers, superblocks
from convert.families import (
    _common,
    audio_models,
    classic,
    classic_extra,
    encoders,
    frontier,
    frontier2,
    hybrid_ssm,
    qwen4,
    regional,
    seq2seq,
    ssm_recurrent,
    tts_models,
    vision,
)

ROOT = Path(__file__).resolve().parents[2]
CONVERT_DIR = ROOT / "src" / "python" / "convert"

NEW_MODULES: tuple[str, ...] = (
    "_shared_helpers.py",
    "families/_common.py",
)

REFACTORED_MODULES: tuple[str, ...] = (
    "config.py",
    "gguf_tokenizer.py",
    "readers.py",
    "superblocks.py",
    "families/audio_models.py",
    "families/classic.py",
    "families/classic_extra.py",
    "families/encoders.py",
    "families/frontier.py",
    "families/frontier2.py",
    "families/hybrid_ssm.py",
    "families/qwen4.py",
    "families/regional.py",
    "families/seq2seq.py",
    "families/ssm_recurrent.py",
    "families/tts_models.py",
    "families/vision.py",
)


def test_shared_primitive_validators() -> None:
    assert _shared_helpers.is_int(0) is True
    assert _shared_helpers.is_int(-5) is True
    assert _shared_helpers.is_int(True) is False
    assert _shared_helpers.is_int(False) is False
    assert _shared_helpers.is_int(1.0) is False
    assert _shared_helpers.is_int("1") is False

    assert _shared_helpers.is_positive_int(1) is True
    assert _shared_helpers.is_positive_int(0) is False
    assert _shared_helpers.is_positive_int(-1) is False
    assert _shared_helpers.is_positive_int(True) is False

    assert _shared_helpers.is_non_negative_int(0) is True
    assert _shared_helpers.is_non_negative_int(4) is True
    assert _shared_helpers.is_non_negative_int(-1) is False
    assert _shared_helpers.is_non_negative_int(False) is False

    assert _shared_helpers.is_finite_number(0) is True
    assert _shared_helpers.is_finite_number(1.5) is True
    assert _shared_helpers.is_finite_number(True) is False
    assert _shared_helpers.is_finite_number(math.nan) is False
    assert _shared_helpers.is_finite_number(math.inf) is False
    assert _shared_helpers.is_finite_number(-math.inf) is False


def test_family_common_lookup_and_validation() -> None:
    cfg = {"a": None, "b": 0, "c": 42}
    assert _common.lookup_first(cfg, ("a", "b", "c")) == 0
    assert _common.lookup_first(cfg, ("missing",), "fallback") == "fallback"

    nested = ({"x": None}, {"x": 7, "y": 9}, {"y": 1})
    assert _common.lookup_first_in_configs(nested, ("x",)) == 7
    assert _common.lookup_first_in_configs(nested, ("y",)) == 9
    assert _common.lookup_first_in_configs(nested, ("z",), -1) == -1

    assert _common.require_pos_int(3, "hidden_size", "bert") == 3
    with pytest.raises(ValueError, match="bert requires positive integer hidden_size"):
        _common.require_pos_int(0, "hidden_size", "bert")
    with pytest.raises(ValueError, match="bert requires positive integer hidden_size"):
        _common.require_pos_int(True, "hidden_size", "bert")

    assert _common.require_non_neg_int(0, "pad_token_id", "t5") == 0
    with pytest.raises(ValueError, match="t5 requires non-negative integer pad_token_id"):
        _common.require_non_neg_int(-1, "pad_token_id", "t5")

    assert _common.require_pos_float(1e-5, "eps", "xverse") == 1e-5
    with pytest.raises(ValueError, match="yuan2 requires positive float eps"):
        _common.require_pos_float(0.0, "eps", "yuan2", kind="float")

    assert _common.require_mapping({"k": "v"}) == {"k": "v"}
    with pytest.raises(ValueError, match="is not a mapping"):
        _common.require_mapping(["not", "a", "dict"])

    assert _common.strict_int(np.int64(4), "n_layers", min_value=1) == 4
    with pytest.raises(ValueError, match="must be >= 1"):
        _common.strict_int(0, "n_layers", min_value=1)
    with pytest.raises(ValueError, match="must be an integer"):
        _common.strict_int(False, "n_layers")

    assert _common.optional_positive_int({"k": None}, "k", 8) == 8
    assert _common.optional_positive_int({"k": 16}, "k", 8) == 16
    assert _common.optional_positive_float({}, "scale", 1.25) == 1.25
    assert _common.optional_positive_float({"scale": 2}, "scale", 1.25) == 2.0
    with pytest.raises(ValueError, match="must be finite and > 0"):
        _common.optional_positive_float({"scale": float("inf")}, "scale", 1.0)


def test_family_common_tensors_rope_moe_and_maps() -> None:
    arr = _common.pick_tensor(
        {"b": np.array([1.0, 2.0], dtype=np.float64)},
        ("a", "b"),
    )
    assert arr is not None
    assert arr.dtype == np.float32
    assert arr.flags.c_contiguous
    assert np.allclose(arr, [1.0, 2.0])
    assert _common.pick_tensor({}, ("a", "b")) is None
    with pytest.raises(ValueError, match="non-finite"):
        _common.pick_tensor({"a": np.array([np.nan])}, ("a",))

    defaulted = _common.default_rope_and_eps({"rms_norm_eps": None}, rope_theta=50000.0, rms_norm_eps=1e-5)
    assert defaulted["rms_norm_eps"] == 1e-5
    assert defaulted["rope_theta"] == 50000.0

    def _fake_base(key: Any, tensors: Any) -> dict[str, Any]:
        return {"layers": key("block_count"), "n_tensors": len(tensors)}

    meta = {"block_count": 2, "expert_count": 8, "expert_used_count": 2, "expert_shared_count": 1, "expert_feed_forward_length": 64}
    moe_cfg = _common.moe_gguf_base(meta.get, {"t": 1}, base_config_fn=_fake_base)
    assert moe_cfg == {
        "layers": 2,
        "n_tensors": 1,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": 64,
    }

    hf = _common.llama_hf_map("custom.{i}.")
    gg = _common.llama_gguf_map()
    assert hf["q_proj"] == "custom.{i}.self_attn.q_proj.weight"
    assert gg["q_proj"] == "blk.{i}.attn_q.weight"
    assert set(hf.keys()) == set(gg.keys())


def test_base3_trits_parity_between_superblocks_and_readers() -> None:
    packed = np.arange(0, 256, dtype=np.uint8).reshape(4, 64)
    out_sb = superblocks.base3_trits(packed, 5)
    out_sb_alias = superblocks._base3_trits(packed, 5)
    out_readers = readers.base3(packed, 5)
    assert readers.base3 is superblocks.base3_trits
    assert superblocks._base3_trits is superblocks.base3_trits
    assert np.array_equal(out_sb, out_sb_alias)
    assert np.array_equal(out_sb, out_readers)
    assert out_sb.shape == (4, 5, 64)
    assert out_sb.dtype == np.uint8


def test_refactored_modules_bind_shared_helpers() -> None:
    assert config._is_positive_int is _shared_helpers.is_positive_int
    assert config._is_finite_number is _shared_helpers.is_finite_number
    assert gguf_tokenizer._is_int is _shared_helpers.is_int
    assert gguf_tokenizer._is_positive_int is _shared_helpers.is_positive_int
    assert gguf_tokenizer._is_finite_number is _shared_helpers.is_finite_number

    for mod in (encoders, seq2seq, vision, tts_models, classic, classic_extra, regional, hybrid_ssm, ssm_recurrent):
        assert mod._lookup_first is _common.lookup_first
        assert mod._require_pos_int is _common.require_pos_int
    assert audio_models._lookup_first is _common.lookup_first_in_configs
    assert audio_models._require_pos_int is _common.require_pos_int
    assert audio_models._require_nonneg_int is _common.require_non_neg_int
    assert tts_models._require_nonneg_int is _common.require_non_neg_int
    assert encoders._require_non_neg_int is _common.require_non_neg_int
    assert seq2seq._require_non_neg_int is _common.require_non_neg_int
    assert vision._require_non_neg_int is _common.require_non_neg_int

    for mod in (frontier, frontier2):
        assert mod._require_mapping is _common.require_mapping
        assert mod._strict_int is _common.strict_int
        assert mod._optional_positive_int is _common.optional_positive_int
        assert mod._pick_tensor is _common.pick_tensor
        assert mod._default_rope_and_eps is _common.default_rope_and_eps
    assert frontier2._optional_positive_float is _common.optional_positive_float

    for mod in (classic, classic_extra):
        assert mod._llama_hf_map is _common.llama_hf_map
        assert mod._llama_gguf_map is _common.llama_gguf_map
    assert classic_extra._require_pos_float is _common.require_pos_float
    assert qwen4.is_mtp_tensor("blk.40.attn_q.weight", num_hidden_layers=40) is True
    assert qwen4.is_mtp_tensor("blk.39.attn_q.weight", num_hidden_layers=40) is False
    assert qwen4.is_mtp_tensor("blk.40.attn_q.weight", num_hidden_layers=True) is False


def test_modules_import_without_cycles_and_no_suppressions_or_asserts() -> None:
    forbidden = ("# noqa", "# type: ignore", "# pyright: ignore")
    for rel_path in NEW_MODULES + REFACTORED_MODULES:
        mod_name = "convert." + rel_path[:-3].replace("/", ".")
        mod = importlib.import_module(mod_name)
        assert mod is not None
        text = (CONVERT_DIR / rel_path).read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"Forbidden suppression {marker!r} in {rel_path}"
        for lineno, line in enumerate(text.splitlines(), start=1):
            assert not line.lstrip().startswith("assert "), f"Runtime assert in {rel_path}:{lineno}"
