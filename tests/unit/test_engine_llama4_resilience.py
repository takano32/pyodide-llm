"""T1641: Comprehensive resilience, boundary, memory-limit, and malformed-input tests for engine.llama4."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from engine.llama4 import (
    MAX_KV_CACHE_ELEMENTS,
    Llama4Config,
    Llama4KvCache,
    llama4_forward_step,
    llama4_layer_forward_step,
)


def _tiny_cfg(**overrides: Any) -> Llama4Config:
    base: dict[str, Any] = {
        "dim": 8,
        "n_layers": 2,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 4,
        "vocab_size": 12,
        "max_seq_len": 8,
        "attention_chunk_size": 4,
        "nope_layers": (False, True),
        "moe_layers": (False, True),
        "use_qk_norm": True,
        "n_experts": 2,
        "top_k": 1,
        "expert_dim": 6,
        "shared_dim": 6,
        "dense_dim": 10,
    }
    base.update(overrides)
    return Llama4Config(**base)


def _tiny_weights(cfg: Llama4Config, seed: int = 1641) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    def mat(r: int, c: int) -> np.ndarray[Any, np.dtype[np.float32]]:
        return (rng.standard_normal((r, c)) * 0.05).astype(np.float32)

    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    layers: list[dict[str, Any]] = []
    for idx in range(cfg.n_layers):
        layer: dict[str, Any] = {
            "att_norm": np.ones(cfg.dim, dtype=np.float32),
            "wq": mat(q_dim, cfg.dim),
            "wk": mat(kv_dim, cfg.dim),
            "wv": mat(kv_dim, cfg.dim),
            "wo": mat(cfg.dim, q_dim),
            "ffn_norm": np.ones(cfg.dim, dtype=np.float32),
        }
        if cfg.moe_layers[idx]:
            layer.update(
                {
                    "router_weight": mat(cfg.n_experts, cfg.dim),
                    "expert_w1": np.stack([mat(cfg.expert_dim, cfg.dim) for _ in range(cfg.n_experts)]),
                    "expert_w2": np.stack([mat(cfg.dim, cfg.expert_dim) for _ in range(cfg.n_experts)]),
                    "expert_w3": np.stack([mat(cfg.expert_dim, cfg.dim) for _ in range(cfg.n_experts)]),
                    "shared_w1": mat(cfg.shared_dim, cfg.dim),
                    "shared_w2": mat(cfg.dim, cfg.shared_dim),
                    "shared_w3": mat(cfg.shared_dim, cfg.dim),
                }
            )
        else:
            layer.update(
                {
                    "w1": mat(cfg.dense_dim, cfg.dim),
                    "w2": mat(cfg.dim, cfg.dense_dim),
                    "w3": mat(cfg.dense_dim, cfg.dim),
                }
            )
        layers.append(layer)
    return {
        "embed_tokens": mat(cfg.vocab_size, cfg.dim),
        "layers": layers,
        "final_norm": np.ones(cfg.dim, dtype=np.float32),
        "lm_head": mat(cfg.vocab_size, cfg.dim),
    }


class TestLlama4ConfigValidation:
    def test_from_dict_happy_path_and_invalid_containers(self) -> None:
        cfg = Llama4Config.from_dict(
            {
                "dim": 8,
                "n_layers": 2,
                "n_heads": 2,
                "n_kv_heads": 1,
                "head_dim": 4,
                "vocab_size": 12,
                "nope_layers": [False, True],
                "moe_layers": [0, 1],
                "router_act": "softmax",
            }
        )
        assert cfg.nope_layers == (False, True)
        assert cfg.moe_layers == (False, True)
        assert cfg.router_act == "softmax"

        with pytest.raises(TypeError, match="expected mapping"):
            Llama4Config.from_dict("not-a-dict")  # type: ignore[arg-type]
        with pytest.raises(KeyError):
            Llama4Config.from_dict({"dim": 8})

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"dim": 0}, "dim"),
            ({"dim": True}, "dim"),
            ({"n_layers": 0}, "n_layers"),
            ({"n_heads": 3, "n_kv_heads": 2}, "divisible"),
            ({"head_dim": 3}, "even for RoPE"),
            ({"vocab_size": -1}, "vocab_size"),
            ({"max_seq_len": 0}, "max_seq_len"),
            ({"attention_chunk_size": 0}, "attention_chunk_size"),
            ({"rope_theta": 0.0}, "rope_theta"),
            ({"rope_theta": float("nan")}, "rope_theta"),
            ({"rms_norm_eps": -1e-5}, "rms_norm_eps"),
            ({"floor_scale": float("inf")}, "floor_scale"),
            ({"attn_scale": float("nan")}, "attn_scale"),
            ({"n_experts": 0}, "n_experts"),
            ({"n_experts": 2, "top_k": 3}, "cannot exceed n_experts"),
            ({"router_act": "relu"}, "Unsupported router_act"),
            ({"nope_layers": (True,)}, "nope_layers length"),
            ({"moe_layers": (False, False, False)}, "moe_layers length"),
        ],
    )
    def test_config_rejects_invalid_bounds_and_invariants(self, overrides: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            _tiny_cfg(**overrides)

    def test_from_dict_rejects_string_or_dict_layer_masks(self) -> None:
        base = {
            "dim": 8,
            "n_layers": 2,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 4,
            "nope_layers": "01",
            "moe_layers": [False, True],
        }
        with pytest.raises(ValueError, match="nope_layers"):
            Llama4Config.from_dict(base)


class TestLlama4KvCacheValidation:
    def test_valid_allocation_and_reset(self) -> None:
        cache = Llama4KvCache(2, 4, 1, 4)
        cache.k.fill(1.0)
        cache.v.fill(2.0)
        cache.reset()
        assert float(np.max(np.abs(cache.k))) == 0.0
        assert float(np.max(np.abs(cache.v))) == 0.0

    @pytest.mark.parametrize("args", [(0, 4, 1, 4), (2, 0, 1, 4), (2, 4, -1, 4), (2, 4, 1, True)])
    def test_rejects_invalid_dimensions(self, args: tuple[Any, Any, Any, Any]) -> None:
        with pytest.raises(ValueError):
            Llama4KvCache(*args)

    def test_rejects_oversized_memory_allocation(self) -> None:
        with pytest.raises(ValueError, match=f"MAX_KV_CACHE_ELEMENTS \\({MAX_KV_CACHE_ELEMENTS}\\)"):
            Llama4KvCache(64, 65536, 16, 128)


class TestLlama4ForwardResilience:
    def test_end_to_end_forward_and_layer_happy_path(self) -> None:
        cfg = _tiny_cfg()
        weights = _tiny_weights(cfg)
        cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
        logits0 = llama4_forward_step(0, 0, cfg, weights, cache)
        logits1 = llama4_forward_step(3, 1, cfg, weights, cache)
        assert logits0.shape == (cfg.vocab_size,) and logits0.dtype == np.float32
        assert np.all(np.isfinite(logits0))
        assert np.all(np.isfinite(logits1))

    def test_layer_forward_rejects_bad_types_indices_and_shapes(self) -> None:
        cfg = _tiny_cfg()
        weights = _tiny_weights(cfg)
        cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
        x = np.ones(cfg.dim, dtype=np.float32)

        with pytest.raises(TypeError, match="Llama4Config"):
            llama4_layer_forward_step(x, 0, 0, {}, weights["layers"][0], cache)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="Llama4KvCache"):
            llama4_layer_forward_step(x, 0, 0, cfg, weights["layers"][0], None)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="mapping"):
            llama4_layer_forward_step(x, 0, 0, cfg, [], cache)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="pos"):
            llama4_layer_forward_step(x, -1, 0, cfg, weights["layers"][0], cache)
        with pytest.raises(IndexError, match="max_seq_len"):
            llama4_layer_forward_step(x, cfg.max_seq_len, 0, cfg, weights["layers"][0], cache)
        with pytest.raises(IndexError, match="layer_idx"):
            llama4_layer_forward_step(x, 0, cfg.n_layers, cfg, weights["layers"][0], cache)

        wrong_cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads + 1, cfg.head_dim)
        with pytest.raises(ValueError, match="does not match cfg"):
            llama4_layer_forward_step(x, 0, 0, cfg, weights["layers"][0], wrong_cache)

        with pytest.raises(ValueError, match="1-D activation vector"):
            llama4_layer_forward_step(np.ones((1, cfg.dim), dtype=np.float32), 0, 0, cfg, weights["layers"][0], cache)

        nan_x = x.copy()
        nan_x[0] = np.nan
        with pytest.raises(ValueError, match="finite values"):
            llama4_layer_forward_step(nan_x, 0, 0, cfg, weights["layers"][0], cache)

        missing_dense = dict(weights["layers"][0])
        del missing_dense["w1"]
        with pytest.raises(KeyError, match="w1"):
            llama4_layer_forward_step(x, 0, 0, cfg, missing_dense, cache)

        missing_moe = dict(weights["layers"][1])
        del missing_moe["router_weight"]
        with pytest.raises(KeyError, match="router_weight"):
            llama4_layer_forward_step(x, 0, 1, cfg, missing_moe, cache)

    def test_forward_step_rejects_negative_or_oob_token_id_and_bad_weights(self) -> None:
        cfg = _tiny_cfg()
        weights = _tiny_weights(cfg)
        cache = Llama4KvCache(cfg.n_layers, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)

        with pytest.raises(ValueError, match="token_id"):
            llama4_forward_step(-1, 0, cfg, weights, cache)
        with pytest.raises(ValueError, match="token_id"):
            llama4_forward_step(True, 0, cfg, weights, cache)
        with pytest.raises(IndexError, match="token_id"):
            llama4_forward_step(cfg.vocab_size, 0, cfg, weights, cache)

        bad_embed = dict(weights)
        bad_embed["embed_tokens"] = np.zeros((cfg.vocab_size, cfg.dim + 1), dtype=np.float32)
        with pytest.raises(ValueError, match="embed_tokens must have shape"):
            llama4_forward_step(0, 0, cfg, bad_embed, cache)

        short_layers = dict(weights)
        short_layers["layers"] = weights["layers"][:1]
        with pytest.raises(ValueError, match="at least 2 layers"):
            llama4_forward_step(0, 0, cfg, short_layers, cache)
