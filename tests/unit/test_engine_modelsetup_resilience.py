"""T1651: Resilience, boundary, and memory-limit unit tests for engine/modelsetup.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from engine import modelsetup as ms
from engine.modelsetup import (
    KV_START,
    MAX_CACHE_ELEMENTS,
    MAX_LAYERS,
    MAX_STATE_ELEMENTS,
    OPTIONS,
    STATEFUL_LAYERS,
    SWITCHES,
    backend_text,
    convolution_states,
    linear_states,
    numpy_caches,
    numpy_states,
    suited,
    switches,
    turned_by,
    turned_heads,
)
from engine.plan import ATTENTION


def _linear_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {"key_heads": 2, "value_heads": 4, "key_dim": 8, "value_dim": 8, "conv": 4}
    cfg.update(overrides)
    return cfg


def _dims(**overrides: Any) -> SimpleNamespace:
    base: dict[str, Any] = {
        "dim": 64,
        "q_dim": 64,
        "kv_dim": 32,
        "hidden_dim": 128,
        "n_layers": 2,
        "n_kv_heads": 2,
        "head_size": 16,
        "seq_len": 128,
        "wide": None,
        "sharing": None,
        "linear": None,
        "convolution": None,
        "stateful_kind": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class TestStateFactories:
    def test_linear_states_normal_and_conv1_boundary(self) -> None:
        st = linear_states(_linear_cfg(), layers=2, dim=64)
        assert st["delta_state"].shape == (2, 4, 8, 8)
        assert st["conv_state"].shape == (2, 3, 64)
        assert st["delta_state"].dtype == np.float32

        # conv == 1 -> zero-length history buffer is valid
        st_min = linear_states(_linear_cfg(conv=1), layers=0, dim=32)
        assert st_min["delta_state"].shape == (0, 4, 8, 8)
        assert st_min["conv_state"].shape == (0, 0, 64)

    def test_linear_states_guards_and_memory_budget(self) -> None:
        with pytest.raises(TypeError, match="linear must be a mapping"):
            linear_states(None, 2, 64)  # type: ignore[arg-type]
        with pytest.raises(KeyError, match="missing required key"):
            linear_states({"value_heads": 2}, 2, 64)
        with pytest.raises(ValueError, match="layers must be >= 0"):
            linear_states(_linear_cfg(), -1, 64)
        with pytest.raises(ValueError, match="layers must be <="):
            linear_states(_linear_cfg(), MAX_LAYERS + 1, 64)
        with pytest.raises(ValueError, match="conv"):
            linear_states(_linear_cfg(conv=0), 2, 64)
        with pytest.raises(ValueError, match="exceeds maximum"):
            linear_states(_linear_cfg(value_heads=1024, key_dim=512, value_dim=512), 2, 64)

    def test_convolution_states_normal_and_guards(self) -> None:
        st = convolution_states({"taps": 4}, layers=3, dim=32)
        assert st["conv_state"].shape == (3, 3, 32)
        assert st["conv_state"].dtype == np.float32

        with pytest.raises(TypeError, match="convolution must be a mapping"):
            convolution_states("bad", 1, 32)  # type: ignore[arg-type]
        with pytest.raises(KeyError, match="taps"):
            convolution_states({}, 1, 32)
        with pytest.raises(ValueError, match="taps"):
            convolution_states({"taps": 0}, 1, 32)
        with pytest.raises(ValueError, match="exceeds maximum"):
            convolution_states({"taps": MAX_STATE_ELEMENTS}, 2, 64)


class TestTurnedHeadsAndRotation:
    def test_turned_heads_no_rope_full_rope_and_partial_rope(self) -> None:
        v = np.arange(16, dtype=np.float32)
        out_plain = turned_heads(v, None, None, {"rope": False, "head": 8, "local": False}, partly=False)
        assert out_plain.shape == (2, 8)

        cos = np.ones((4,), dtype=np.float32)
        sin = np.zeros((4,), dtype=np.float32)
        out_full = turned_heads(v, cos, sin, {"rope": True, "head": 8, "local": False}, partly=False)
        assert np.allclose(out_full.reshape(-1), v)

        cos_p = np.ones((2,), dtype=np.float32)
        sin_p = np.zeros((2,), dtype=np.float32)
        out_part = turned_heads(v, cos_p, sin_p, {"rope": True, "head": 8, "local": False, "rotary": 4}, partly=True)
        assert out_part.shape == (2, 8)
        assert np.allclose(out_part.reshape(-1), v)

    def test_turned_heads_rejects_malformed_and_non_finite_inputs(self) -> None:
        v = np.ones((16,), dtype=np.float32)
        cos = np.ones((4,), dtype=np.float32)
        sin = np.zeros((4,), dtype=np.float32)

        with pytest.raises(TypeError, match="v must be numpy.ndarray"):
            turned_heads([1.0, 2.0], cos, sin, {"rope": False, "head": 2}, False)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty"):
            turned_heads(np.array([], dtype=np.float32), cos, sin, {"rope": False, "head": 2}, False)
        with pytest.raises(ValueError, match="non-finite"):
            turned_heads(np.array([1.0, np.nan, 2.0, 3.0], dtype=np.float32), cos, sin, {"rope": False, "head": 2}, False)
        with pytest.raises(ValueError, match="not divisible"):
            turned_heads(np.ones((5,), dtype=np.float32), cos, sin, {"rope": False, "head": 4}, False)
        with pytest.raises(ValueError, match="cos and sin must be provided"):
            turned_heads(v, None, sin, {"rope": True, "head": 8}, False)
        with pytest.raises(ValueError, match="finite"):
            turned_heads(v, np.array([np.inf, 1.0, 1.0, 1.0], dtype=np.float32), sin, {"rope": True, "head": 8}, False)

    def test_turned_by_identity_and_validation(self) -> None:
        ident = turned_by(None)
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        assert ident(arr) is arr

        with pytest.raises(TypeError, match="rotated must be a mapping"):
            turned_by("bad")  # type: ignore[arg-type]
        with pytest.raises(KeyError, match="'signs' and 'block'"):
            turned_by({"signs": {}})
        with pytest.raises(ValueError, match="block"):
            turned_by({"signs": {}, "block": 0})

        rot = turned_by({"signs": {4: np.ones((4,), dtype=np.float32)}, "block": 4})
        with pytest.raises(KeyError, match="no rotation signs registered for width 8"):
            rot(np.ones((8,), dtype=np.float32))


class TestSwitchesSuitedAndBackendText:
    def test_switches_valid_and_invalid(self) -> None:
        assert switches([]) == ()
        assert switches(["int8", "sampler"]) == ("int8", "sampler")
        with pytest.raises(TypeError, match="iterable of switch names"):
            switches("int8")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="There is no optimization called 'typo'"):
            switches(["typo"])

    def test_suited_and_invalid_dims(self) -> None:
        assert suited(_dims(), quantized=False) is True
        assert suited(_dims(), quantized=True) is True
        assert suited(_dims(dim=48), quantized=True) is False
        assert suited(_dims(dim=48), quantized=False) is True
        with pytest.raises(ValueError, match="dims.dim"):
            suited(_dims(dim=0), quantized=True)

    def test_backend_text_normal_and_guards(self) -> None:
        assert backend_text("NumPy", (), False) == "NumPy"
        assert backend_text("WebGPU", ("sampler", "int8"), True) == "WebGPU, NumPy sampling (without int8, sampler)"
        with pytest.raises(TypeError, match="backend must be str"):
            backend_text(123, (), False)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="iterable of switch names"):
            backend_text("NumPy", "sampler", True)  # type: ignore[arg-type]


class TestCachesStatesAndExports:
    def test_numpy_caches_uniform_per_layer_and_memory_guards(self) -> None:
        layers = [{"kind": ATTENTION}, {"kind": "linear"}, {"kind": ATTENTION}]
        k, v = numpy_caches(_dims(seq_len=64), layers, kv_start=KV_START)
        assert k.shape == (2, 2, 64, 16) and v.shape == k.shape

        # Per-layer cache with shared layer (kept < 0 -> None)
        per_layer = [
            {"kind": ATTENTION, "kept": 0, "kv_heads": 2, "head": 16},
            {"kind": ATTENTION, "kept": -1, "kv_heads": 2, "head": 16},
        ]
        k_list, v_list = numpy_caches(_dims(sharing=True, seq_len=32), per_layer, kv_start=16)
        assert isinstance(k_list, list) and len(k_list) == 2
        assert k_list[0].shape == (2, 16, 16) and k_list[1] is None and v_list[1] is None

        with pytest.raises(ValueError, match="kv_start"):
            numpy_caches(_dims(), layers, kv_start=0)
        with pytest.raises(TypeError, match="layers must be an iterable"):
            numpy_caches(_dims(), "bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="exceeds maximum"):
            numpy_caches(_dims(n_kv_heads=64, head_size=256, seq_len=MAX_CACHE_ELEMENTS), layers, kv_start=16384)

    def test_numpy_states_normal_and_guards(self) -> None:
        assert numpy_states(_dims(), [{"kind": ATTENTION}]) == (None, {})

        d_lin = _dims(stateful_kind="linear", linear=_linear_cfg(), n_layers=3)
        step, st = numpy_states(d_lin, [{"kind": ATTENTION}, {"kind": "linear"}, {"kind": "linear"}])
        assert step == "linear_attention"
        assert st["delta_state"].shape == (2, 4, 8, 8)

        with pytest.raises(ValueError, match="Unknown stateful layer kind"):
            numpy_states(_dims(stateful_kind="bogus"), [])
        with pytest.raises(ValueError, match="exceeds dims.n_layers"):
            numpy_states(
                _dims(stateful_kind="convolution", convolution={"taps": 4}, n_layers=1),
                [{"kind": ATTENTION}, {"kind": ATTENTION}],
            )

    def test_public_all_and_constants(self) -> None:
        assert set(STATEFUL_LAYERS) == {"linear", "convolution"}
        assert len(OPTIONS) > len(SWITCHES)
        for name in ms.__all__:
            assert hasattr(ms, name)
