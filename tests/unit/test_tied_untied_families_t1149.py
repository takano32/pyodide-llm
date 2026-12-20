"""tests/unit/test_tied_untied_families_t1149.py (T1149): Cross-family conversion tests for
tied embeddings (`tie_word_embeddings=True`) and untied embeddings (`tie_word_embeddings=False`).
"""

from __future__ import annotations

import struct

import numpy as np
import pytest
from convert.config import checkpoint_header, normalize
from convert.families import FAMILIES
from convert.plan import checkpoint_form, model_plan
from convert.stream import convert_weights
from llm import dtype_of, file_size, tensor_rows


class _DictSource:
    """Minimal in-memory Source mapping tensor names to float32 numpy arrays."""

    def __init__(self, tensors: dict[str, np.ndarray]) -> None:
        self._tensors = tensors

    def __contains__(self, name: str) -> bool:
        return name in self._tensors

    def shape(self, name: str) -> tuple[int, ...] | None:
        arr = self._tensors.get(name)
        return tuple(arr.shape) if arr is not None else None

    def rows(self, name: str, start: int, stop: int) -> np.ndarray:
        arr = self._tensors[name]
        return arr[start:stop]


@pytest.mark.parametrize("model_type", sorted(FAMILIES.keys()))
def test_all_families_checkpoint_header_tied_and_untied_sign(model_type: str) -> None:
    """Every registered family in FAMILIES must emit +vocab_size when tied (or classifier absent)
    and -vocab_size when untied with its classifier tensor present.
    """
    family = FAMILIES[model_type]
    vocab_size = 64
    base_cfg: dict[str, object] = {
        "model_type": model_type,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab_size,
        "max_position_embeddings": 128,
    }
    if model_type == "gpt2":
        base_cfg.update({"n_embd": 32, "n_inner": 64, "n_layer": 1, "n_head": 4, "n_positions": 128})
    source_with_cls = {family.classifier: True}
    source_without_cls: dict[str, bool] = {}

    if family.arch == "muse_glimmer":
        # Muse Glimmer folds row-wise RMSNorm into token_embedding_table while lm_head stays un-normed,
        # so the runtime checkpoint always keeps wcls separate (-vocab_size).
        for tie_flag, src in ((True, source_with_cls), (False, source_with_cls), (False, source_without_cls)):
            hdr = checkpoint_header({**base_cfg, "tie_word_embeddings": tie_flag}, src, 128)
            assert hdr[5] == -vocab_size
        return

    # 1. tie_word_embeddings=True -> +vocab_size even if classifier tensor exists
    hdr_tied = checkpoint_header({**base_cfg, "tie_word_embeddings": True}, source_with_cls, 128)
    assert hdr_tied[5] == vocab_size

    # 2. tie_word_embeddings=False + classifier present -> -vocab_size (separate wcls)
    hdr_untied = checkpoint_header({**base_cfg, "tie_word_embeddings": False}, source_with_cls, 128)
    assert hdr_untied[5] == -vocab_size

    # 3. tie_word_embeddings=False + classifier absent -> safe fallback to +vocab_size
    hdr_fallback = checkpoint_header({**base_cfg, "tie_word_embeddings": False}, source_without_cls, 128)
    assert hdr_fallback[5] == vocab_size


def _make_llama_like_tensors(
    *,
    vocab_size: int = 64,
    dim: int = 32,
    hidden: int = 64,
    n_layers: int = 2,
    include_lm_head: bool = True,
    with_qkv_bias: bool = False,
    with_qk_norm: bool = False,
    seed: int = 1149,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.05, size=(vocab_size, dim)).astype(np.float32),
        "model.norm.weight": np.ones((dim,), dtype=np.float32),
    }
    for i in range(n_layers):
        t[f"model.layers.{i}.input_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        t[f"model.layers.{i}.post_attention_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        t[f"model.layers.{i}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        t[f"model.layers.{i}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        t[f"model.layers.{i}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        t[f"model.layers.{i}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        t[f"model.layers.{i}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(hidden, dim)).astype(np.float32)
        t[f"model.layers.{i}.mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(hidden, dim)).astype(np.float32)
        t[f"model.layers.{i}.mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, hidden)).astype(np.float32)
        if with_qkv_bias:
            for proj in ("q_proj", "k_proj", "v_proj"):
                t[f"model.layers.{i}.self_attn.{proj}.bias"] = np.zeros((dim,), dtype=np.float32)
        if with_qk_norm:
            head_dim = dim // 4
            t[f"model.layers.{i}.self_attn.q_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
            t[f"model.layers.{i}.self_attn.k_norm.weight"] = np.ones((head_dim,), dtype=np.float32)
    if include_lm_head:
        t["lm_head.weight"] = rng.normal(0.0, 0.05, size=(vocab_size, dim)).astype(np.float32)
    return t


@pytest.mark.parametrize(
    "model_type,extra_cfg,with_bias,with_qk_norm",
    [
        ("llama", {"hidden_act": "silu"}, False, False),
        ("qwen2", {"hidden_act": "silu"}, True, False),
        ("qwen3", {"hidden_act": "silu", "head_dim": 8}, False, True),
        ("granite", {"hidden_act": "silu", "attention_multiplier": 0.125}, False, False),
        ("smollm3", {"hidden_act": "silu", "no_rope_layers": [1, 1]}, False, False),
    ],
)
def test_end_to_end_tied_vs_untied_conversion_bytes_and_plan(
    model_type: str,
    extra_cfg: dict[str, object],
    with_bias: bool,
    with_qk_norm: bool,
) -> None:
    vocab_size, dim, hidden = 64, 32, 64
    base_cfg = {
        "model_type": model_type,
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab_size,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        **extra_cfg,
    }
    tensors = _make_llama_like_tensors(
        vocab_size=vocab_size,
        dim=dim,
        hidden=hidden,
        include_lm_head=True,
        with_qkv_bias=with_bias,
        with_qk_norm=with_qk_norm,
    )
    src = _DictSource(tensors)

    # Tied conversion
    cfg_tied = normalize({**base_cfg, "tie_word_embeddings": True})
    hdr_tied = checkpoint_header(cfg_tied, src, 128)
    form_tied = checkpoint_form(cfg_tied, src)
    size_tied = file_size(tensor_rows(hdr_tied, form_tied), dtype_of("float32"))
    buf_tied = bytearray(size_tied)
    convert_weights(src, cfg_tied, "float32", 128, buf_tied)
    assert struct.unpack_from("<7i", buf_tied, 0)[5] == vocab_size

    # Untied conversion
    cfg_untied = normalize({**base_cfg, "tie_word_embeddings": False})
    hdr_untied = checkpoint_header(cfg_untied, src, 128)
    form_untied = checkpoint_form(cfg_untied, src)
    size_untied = file_size(tensor_rows(hdr_untied, form_untied), dtype_of("float32"))
    buf_untied = bytearray(size_untied)
    convert_weights(src, cfg_untied, "float32", 128, buf_untied)
    assert struct.unpack_from("<7i", buf_untied, 0)[5] == -vocab_size

    # Untied float32 checkpoint must be larger by exactly vocab_size * dim * 4 bytes (wcls)
    assert size_untied - size_tied == vocab_size * dim * 4

    # Plan verification: untied has one extra tensor entry (wcls)
    plan_tied, _ = model_plan(cfg_tied, src, hdr_tied, form_tied)
    plan_untied, _ = model_plan(cfg_untied, src, hdr_untied, form_untied)
    assert len(plan_untied) == len(plan_tied) + 1
