"""T3082: Integration unit tests verifying classic_ops wiring in engine.layers and engine.modelforward."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/python"))

from engine import classic_ops, layers
from engine.modelforward import _LlamaForwardMixin
from engine.plan import ATTENTION


class _MiniForwardModel(_LlamaForwardMixin):
    """Minimal single-layer _LlamaForwardMixin harness for testing wiring without checkpoint I/O."""

    def __init__(
        self,
        *,
        activation: Any = layers.silu,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        head_size: int = 4,
        hidden_dim: int = 8,
        seq_len: int = 8,
        window: int = 0,
        vocab_size: int = 6,
        gated_ffn: bool = True,
        seed: int = 3082,
    ) -> None:
        rng = np.random.default_rng(seed)
        dim = n_heads * head_size
        kv_dim = n_kv_heads * head_size

        self.dim = dim
        self.n_layers = 1
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_size = head_size
        self.seq_len = seq_len
        self.rms_norm_eps = 1e-5
        self.layer_norm = False
        self.gated_ffn = gated_ffn
        self.activation = activation
        self.stateful = None
        self.partly = False
        self.turned = lambda x: x
        self.rotated = None
        self.positions = None
        self.per_layer_table = None
        self.gated_residual = None
        self.hc_attn_norm = None
        self.parallel_residual = False
        self.clip_qkv = 0.0
        self.value_norm = False
        self.sparse_attn = None
        self.indexer_q = None
        self.indexer_k = None
        self.indexer_k_cache = None
        self.score_softcap = 0.0
        self.attn_sinks = None
        self.wg = None
        self.head_gate = None
        self.rms_att_sub_weight = None
        self.rms_att_post_weight = None
        self.rms_ffn_sub_weight = None
        self.rms_ffn_post_weight = None
        self.bo = None
        self.bq = None
        self.bk = None
        self.bv = None
        self.b1 = np.zeros((1, hidden_dim), dtype=np.float32) if not gated_ffn else None
        self.b2 = np.zeros((1, dim), dtype=np.float32) if not gated_ffn else None
        self.ln_att_bias = None
        self.ln_ffn_bias = None
        self.ln_final_bias = None
        self.moe = None
        self.ngram_ple = None
        self.ngram_ple_table = None
        self.ple_conv_state = None
        self._ple_layer_map: dict[int, int] = {}
        self._forward_tokens: list[int] = []
        self.layer_scale = None
        self.logit_scale = 1.0
        self.softcap = 0.0
        self.local_cis = None
        self.q_norm = None
        self.k_norm = None

        self.token_embedding_table = (rng.standard_normal((vocab_size, dim)) * 0.2).astype(np.float32)
        self.embedding = lambda tok: self.token_embedding_table[int(tok)].copy()
        self.freq_cis_real = np.ones((seq_len, head_size // 2), dtype=np.float32)
        self.freq_cis_imag = np.zeros((seq_len, head_size // 2), dtype=np.float32)

        self.rms_att_weight = np.ones((1, dim), dtype=np.float32)
        self.rms_ffn_weight = np.ones((1, dim), dtype=np.float32)
        self.rms_final_weight = np.ones((dim,), dtype=np.float32)

        self.wq = (rng.standard_normal((1, dim, dim)) * 0.15).astype(np.float32)
        self.wk = (rng.standard_normal((1, kv_dim, dim)) * 0.15).astype(np.float32)
        self.wv = (rng.standard_normal((1, kv_dim, dim)) * 0.15).astype(np.float32)
        self.wo = (rng.standard_normal((1, dim, dim)) * 0.15).astype(np.float32)

        self.w1 = (rng.standard_normal((1, hidden_dim, dim)) * 0.15).astype(np.float32)
        self.w2 = (rng.standard_normal((1, dim, hidden_dim)) * 0.15).astype(np.float32)
        self.w3 = (rng.standard_normal((1, hidden_dim, dim)) * 0.15).astype(np.float32) if gated_ffn else None
        self.wcls = (rng.standard_normal((vocab_size, dim)) * 0.15).astype(np.float32)

        self.key_cache = [np.zeros((n_kv_heads, seq_len, head_size), dtype=np.float32)]
        self.value_cache = [np.zeros((n_kv_heads, seq_len, head_size), dtype=np.float32)]
        self.layers = [
            {
                "kind": ATTENTION,
                "place": 0,
                "wide": False,
                "stack": 0,
                "head": head_size,
                "kept": 0,
                "reads": 0,
                "rope": False,
                "local": False,
                "window": window,
                "rotary": head_size,
                "kv_heads": n_kv_heads,
                "double": False,
                "ffn": 0,
            }
        ]


def _manual_forward(
    model: _MiniForwardModel,
    tokens: list[int],
    *,
    act_fn: Any,
    alibi_bias_tensor: np.ndarray | None = None,
) -> np.ndarray:
    """Reference single-layer forward pass using classic_ops directly."""
    k_cache = np.zeros_like(model.key_cache[0])
    v_cache = np.zeros_like(model.value_cache[0])
    n_kv = model.n_kv_heads
    kv_mul = model.n_heads // n_kv
    size = model.head_size
    window = model.layers[0]["window"]
    assert model.w3 is not None

    logits = np.zeros((model.wcls.shape[0],), dtype=np.float32)
    for pos, tok in enumerate(tokens):
        x = model.token_embedding_table[tok].copy()
        xb = layers.rmsnorm(x, model.rms_att_weight[0], model.rms_norm_eps)
        q = (model.wq[0] @ xb).reshape(n_kv, kv_mul, size)
        k = (model.wk[0] @ xb).reshape(n_kv, size)
        v = (model.wv[0] @ xb).reshape(n_kv, size)
        k_cache[:, pos] = k
        v_cache[:, pos] = v

        first = max(0, pos + 1 - window) if window else 0
        keys = k_cache[:, first : pos + 1]
        values = v_cache[:, first : pos + 1]
        att = (q @ keys.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(size))
        if alibi_bias_tensor is not None:
            att = att + alibi_bias_tensor[:, pos, first : pos + 1].reshape(n_kv, kv_mul, -1)
        att = np.exp(att - att.max(axis=-1, keepdims=True))
        att /= att.sum(axis=-1, keepdims=True)
        attended = model.wo[0] @ (att @ values).reshape(-1)
        x = x + attended

        xn = layers.rmsnorm(x, model.rms_ffn_weight[0], model.rms_norm_eps)
        hb = act_fn(model.w1[0] @ xn) * (model.w3[0] @ xn)
        x = x + model.w2[0] @ hb
        logits = model.wcls @ layers.rmsnorm(x, model.rms_final_weight, model.rms_norm_eps)
    return logits


def test_layers_reexports_classic_ops_identically() -> None:
    assert layers.alibi_slopes is classic_ops.alibi_slopes
    assert layers.alibi_bias is classic_ops.alibi_bias
    assert layers.relu2 is classic_ops.relu2
    assert layers.xielu is classic_ops.xielu
    assert layers.DEFAULT_ALIBI_BIAS_MAX == classic_ops.DEFAULT_ALIBI_BIAS_MAX
    assert layers.DEFAULT_XIELU_ALPHA_P == classic_ops.DEFAULT_XIELU_ALPHA_P
    assert layers.DEFAULT_XIELU_ALPHA_N == classic_ops.DEFAULT_XIELU_ALPHA_N
    assert layers.DEFAULT_XIELU_BETA == classic_ops.DEFAULT_XIELU_BETA
    assert layers.DEFAULT_XIELU_EPS == classic_ops.DEFAULT_XIELU_EPS


def test_default_forward_unchanged_without_classic_ops() -> None:
    tokens = [1, 3, 2, 5]
    model = _MiniForwardModel(activation=layers.silu)
    ref = _manual_forward(model, tokens, act_fn=layers.silu, alibi_bias_tensor=None)
    got = None
    for pos, tok in enumerate(tokens):
        got = model.forward(tok, pos, need_logits=(pos == len(tokens) - 1))
    assert got is not None
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


def test_modelforward_alibi_modes_match_classic_ops_exactly() -> None:
    tokens = [0, 2, 4, 1]
    ref_bias = classic_ops.alibi_bias(4, len(tokens), causal=True, bias_max=8.0)

    base = _MiniForwardModel(activation=layers.silu)
    ref = _manual_forward(base, tokens, act_fn=layers.silu, alibi_bias_tensor=ref_bias)

    # 1. Explicit precomputed alibi_bias tensor
    m_bias = _MiniForwardModel(activation=layers.silu)
    m_bias.alibi_bias = ref_bias
    out_bias = [m_bias.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_bias, ref, rtol=1e-6, atol=1e-6)

    # 2. Explicit alibi_slopes array
    m_slopes = _MiniForwardModel(activation=layers.silu)
    m_slopes.alibi_slopes = classic_ops.alibi_slopes(4, bias_max=8.0)
    out_slopes = [m_slopes.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_slopes, ref, rtol=1e-6, atol=1e-6)

    # 3. alibi_slopes=True flag
    m_slopes_flag = _MiniForwardModel(activation=layers.silu)
    m_slopes_flag.alibi_slopes = True
    m_slopes_flag.alibi_bias_max = 8.0
    out_slopes_flag = [m_slopes_flag.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_slopes_flag, ref, rtol=1e-6, atol=1e-6)

    # 4. use_alibi=True flag with custom bias_max
    custom_bias = classic_ops.alibi_bias(4, len(tokens), causal=True, bias_max=4.0)
    ref_custom = _manual_forward(base, tokens, act_fn=layers.silu, alibi_bias_tensor=custom_bias)
    m_flag = _MiniForwardModel(activation=layers.silu)
    m_flag.use_alibi = True
    m_flag.alibi_bias_max = 4.0
    out_flag = [m_flag.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_flag, ref_custom, rtol=1e-6, atol=1e-6)


def test_modelforward_alibi_with_sliding_window() -> None:
    tokens = [1, 4, 3, 2, 0]
    ref_bias = classic_ops.alibi_bias(4, len(tokens), causal=True, bias_max=8.0)
    model = _MiniForwardModel(activation=layers.silu, window=2)
    ref = _manual_forward(model, tokens, act_fn=layers.silu, alibi_bias_tensor=ref_bias)

    model.use_alibi = True
    out = [model.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)


def test_modelforward_relu2_matches_classic_ops_exactly() -> None:
    tokens = [2, 1, 5]
    base = _MiniForwardModel(activation=classic_ops.relu2)
    ref = _manual_forward(base, tokens, act_fn=classic_ops.relu2)

    m_str = _MiniForwardModel(activation="relu2")
    out_str = [m_str.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_str, ref, rtol=1e-6, atol=1e-6)

    m_fn = _MiniForwardModel(activation=layers.relu2)
    out_fn = [m_fn.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_fn, ref, rtol=1e-6, atol=1e-6)


def test_modelforward_xielu_matches_classic_ops_exactly() -> None:
    tokens = [3, 0, 4]
    # Default xIELU params
    base = _MiniForwardModel(activation=classic_ops.xielu)
    ref_default = _manual_forward(base, tokens, act_fn=classic_ops.xielu)

    m_default = _MiniForwardModel(activation="xielu")
    out_default = [m_default.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_default, ref_default, rtol=1e-6, atol=1e-6)

    # Custom xIELU params
    params = {"alpha_p": 0.5, "alpha_n": 1.1, "beta": 0.25, "eps": -1e-4}
    ref_custom = _manual_forward(base, tokens, act_fn=lambda v: classic_ops.xielu(v, **params))

    m_custom = _MiniForwardModel(activation="xielu")
    m_custom.xielu_params = params
    out_custom = [m_custom.forward(tok, pos) for pos, tok in enumerate(tokens)][-1]
    np.testing.assert_allclose(out_custom, ref_custom, rtol=1e-6, atol=1e-6)
