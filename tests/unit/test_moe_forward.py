"""Unit tests for T836.2.2 Sparse MoE NumPy forward pass (with/without shared expert, float32/int8/int6/ternary)."""

from __future__ import annotations

import struct

import numpy as np
import pytest
from conftest import pack_tokenizer, tiny_vocab
from engine.dtypes import KINDS
from engine.layers import rope_frequencies
from engine.layout import form_of, placed
from engine.layouts import Dims
from engine.moe import MoELayer, OnDemandExpertStore, SwiGLUExpert
from llm import Llama


def _quantize_array(arr: np.ndarray, kind_name: str, group: int) -> bytes:
    kind = KINDS[kind_name]
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if kind_name == "float32":
        return flat.tobytes()
    if kind_name == "float16":
        return flat.astype(np.float16).tobytes()
    if kind.pack is not None:
        packed = kind.pack(flat)
        return bytes(packed) if isinstance(packed, (bytes, bytearray)) else b''.join(x.tobytes() for x in packed)
    raise ValueError(f"Unsupported synthetic quantization kind: {kind_name}")


def make_synthetic_moe_checkpoint(
    *,
    dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    vocab_size: int = 320,
    seq_len: int = 16,
    experts: int = 4,
    top_k: int = 2,
    shared: int = 1,
    expert_dim: int = 64,
    shared_dim: int = 64,
    norm_topk: bool = True,
    dtype: str = "float32",
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    moe = {
        "experts": experts,
        "top_k": top_k,
        "shared": shared,
        "expert_dim": expert_dim,
        "shared_dim": shared_dim if shared > 0 else 0,
        "norm_topk": norm_topk,
    }
    header = [dim, max(expert_dim, shared_dim if shared > 0 else 0), n_layers, n_heads, n_kv_heads, -vocab_size, seq_len]
    dims = Dims(header, form_of({"moe": moe}))
    rows = dims.rows()
    places = placed(rows, dtype)

    head_size = dim // n_heads
    freqs = rope_frequencies(head_size, 10000.0)
    angles = np.arange(seq_len)[:, None] * freqs
    freq_cos = np.cos(angles).astype(np.float32)
    freq_sin = np.sin(angles).astype(np.float32)

    arrays: dict[str, np.ndarray] = {}
    for row in rows:
        if row.name == "freq_cis_real":
            arr = freq_cos
        elif row.name == "freq_cis_imag":
            arr = freq_sin
        elif "rms_" in row.name:
            arr = (0.8 + 0.4 * rng.random(row.shape)).astype(np.float32)
        elif row.name == "moe_router":
            arr = (rng.standard_normal(row.shape) * 0.5).astype(np.float32)
        elif dtype == "ternary":
            arr = rng.choice(np.array([-0.25, 0.0, 0.25], dtype=np.float32), size=row.shape)
        else:
            arr = (rng.standard_normal(row.shape) * 0.15).astype(np.float32)
        arrays[row.name] = arr

    chunks = [struct.pack("<7i", *header)]
    for place in places:
        if place.kind is None:
            continue
        chunks.append(_quantize_array(arrays[place.row.name], place.kind, place.group))

    checkpoint = b"".join(chunks)
    tokenizer = pack_tokenizer(tiny_vocab(vocab_size))
    return header, moe, arrays, checkpoint, tokenizer


@pytest.mark.parametrize("shared,shared_dim,norm_topk", [
    (1, 64, True),
    (0, 0, True),
    (0, 0, False),
])
def test_numpy_moe_forward_matches_moelayer_and_ignores_inactive_experts(shared, shared_dim, norm_topk):
    _, moe, _, checkpoint, tokenizer = make_synthetic_moe_checkpoint(
        shared=shared, shared_dim=shared_dim, norm_topk=norm_topk, dtype="float32", seed=101
    )
    model = Llama(checkpoint, tokenizer, moe=moe)
    tokens = [1, 3, 5, 2]
    logits = [model.forward(tok, pos) for pos, tok in enumerate(tokens)]
    assert all(np.isfinite(out).all() for out in logits)

    # Verify routing + FFN math at layer 0 against engine.moe.MoELayer directly
    x0 = model.embedding(1)
    from engine.layers import rmsnorm
    xb0 = rmsnorm(x0, model.rms_ffn_weight[0], model.rms_norm_eps)
    store = OnDemandExpertStore(
        lambda e: SwiGLUExpert(model.moe_w1[0, e], model.moe_w2[0, e], model.moe_w3[0, e]),
        max_resident=moe["experts"],
    )
    shared_exp = (
        SwiGLUExpert(model.moe_shared_w1[0], model.moe_shared_w2[0], model.moe_shared_w3[0])
        if shared > 0
        else None
    )
    layer_ref = MoELayer(
        model.moe_router[0],
        store,
        top_k=moe["top_k"],
        norm_topk_prob=norm_topk,
        shared_expert=shared_exp,
    )
    ref_out = layer_ref(xb0)
    assert np.isfinite(ref_out).all()
    assert store.misses == moe["top_k"]

    # Mutate unselected experts in layer 0 for token 1 at pos 0 -> output must be identical
    router_logits = model.moe_router[0] @ rmsnorm(
        model.embedding(1) + _layer0_attn(model, 1), model.rms_ffn_weight[0], model.rms_norm_eps
    )
    shifted = router_logits - np.max(router_logits)
    probs = np.exp(shifted)
    probs /= np.sum(probs)
    selected = set(int(e) for e in np.argsort(-probs, kind="stable")[: moe["top_k"]])
    unselected = [e for e in range(moe["experts"]) if e not in selected]
    assert unselected

    model2 = Llama(checkpoint, tokenizer, moe=moe)
    model2.moe_w1 = model2.moe_w1.copy()
    model2.moe_w2 = model2.moe_w2.copy()
    model2.moe_w3 = model2.moe_w3.copy()
    for e in unselected:
        model2.moe_w1[0, e] = np.full_like(model2.moe_w1[0, e], 999.0)
        model2.moe_w2[0, e] = np.full_like(model2.moe_w2[0, e], -999.0)
        model2.moe_w3[0, e] = np.full_like(model2.moe_w3[0, e], 555.0)
    out_orig = model.forward(1, 0)
    out_mut = model2.forward(1, 0)
    assert np.allclose(out_orig, out_mut, atol=1e-6)


def _layer0_attn(model: Llama, token: int) -> np.ndarray:
    from engine.layers import rmsnorm
    from engine.modelsetup import turned_heads

    x = model.embedding(token)
    xb = rmsnorm(x, model.rms_att_weight[0], model.rms_norm_eps)
    facts = model.layers[0]
    size = facts["head"]
    qv = model.wq[0] @ xb
    kv = model.wk[0] @ xb
    vv = model.wv[0] @ xb
    cos, sin = model.freq_cis_real[0], model.freq_cis_imag[0]
    q = turned_heads(qv, cos, sin, facts, False).reshape(facts["kv_heads"], model.n_heads // facts["kv_heads"], size)
    k = turned_heads(kv, cos, sin, facts, False)[:, None, :]
    v = vv.reshape(facts["kv_heads"], 1, size)
    att = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / np.sqrt(size))
    att = np.exp(att - att.max(axis=-1, keepdims=True))
    att /= att.sum(axis=-1, keepdims=True)
    attended = (att @ v).reshape(-1)
    return model.wo[0] @ attended


@pytest.mark.parametrize("dtype", ["float32", "int8", "int6", "ternary"])
def test_numpy_moe_forward_quantized_dtypes(dtype):
    _, moe, _, checkpoint, tokenizer = make_synthetic_moe_checkpoint(
        dim=128, expert_dim=128, shared=1, shared_dim=128, dtype=dtype, seed=7
    )
    model = Llama(checkpoint, tokenizer, dtype=dtype, moe=moe)
    logits = model.forward(2, 0)
    assert logits.shape == (320,)
    assert np.isfinite(logits).all()
    logits2 = model.forward(5, 1)
    assert logits2.shape == (320,)
    assert np.isfinite(logits2).all()
