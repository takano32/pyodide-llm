"""T3070: Classic, code-specialized, and multilingual LLM families and pure-NumPy ops."""

from __future__ import annotations

import math

import numpy as np
import pytest
from convert.families import (
    FAMILIES,
    GGUF,
    KNOWN_ARCHITECTURES,
    family_of,
    resolve_gguf_arch,
)
from convert.families.classic import (
    CLASSIC_FAMILY_SPECS,
    classic_tensor_map,
    normalize_classic_config,
)
from convert.gguf_mapping import gguf_model
from engine.classic_ops import alibi_bias, alibi_slopes, relu2, xielu

EXPECTED_CLASSIC_FAMILIES = (
    "gemma",
    "falcon",
    "starcoder2",
    "baichuan",
    "mpt",
    "bloom",
    "opt",
    "arcee",
    "apertus",
    "dbrx",
    "arctic",
)


def _f32_tensor(shape: list[int], offset: int = 0) -> dict[str, object]:
    return {"type": 0, "shape": shape, "offset": offset}


@pytest.mark.parametrize("model_type", EXPECTED_CLASSIC_FAMILIES)
def test_classic_family_registered_in_all_tables(model_type: str) -> None:
    assert model_type in CLASSIC_FAMILY_SPECS
    spec = CLASSIC_FAMILY_SPECS[model_type]

    assert model_type in FAMILIES
    fam = FAMILIES[model_type]
    assert family_of({"model_type": model_type}) is fam
    assert fam.title == spec.title
    assert fam.gguf == spec.gguf_arch
    assert spec.gguf_arch in GGUF
    assert KNOWN_ARCHITECTURES[spec.hf_architecture] == model_type
    assert resolve_gguf_arch(spec.gguf_arch) == spec.gguf_arch


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("gemma1", "gemma"),
        ("gemma-1", "gemma"),
        ("gemma-v1", "gemma"),
        ("falcon-7b", "falcon"),
        ("falcon-40b", "falcon"),
        ("falcon-180b", "falcon"),
        ("starcoder-2", "starcoder2"),
        ("baichuan2", "baichuan"),
        ("baichuan-2", "baichuan"),
        ("bloomz", "bloom"),
        ("arcee-ai", "arcee"),
        ("snowflake-arctic", "arctic"),
    ],
)
def test_classic_gguf_aliases(alias: str, expected: str) -> None:
    assert resolve_gguf_arch(alias) == expected


@pytest.mark.parametrize("model_type", EXPECTED_CLASSIC_FAMILIES)
def test_classic_tensor_map_formats_layer_indices(model_type: str) -> None:
    hf, gguf = classic_tensor_map(model_type, 3)
    assert set(hf) == set(CLASSIC_FAMILY_SPECS[model_type].hf_tensors)
    assert set(gguf) == set(CLASSIC_FAMILY_SPECS[model_type].gguf_tensors)
    for val in hf.values():
        assert "{i}" not in val
    for val in gguf.values():
        assert "{i}" not in val
    assert any(".3." in val for val in hf.values())
    assert any(val.startswith("blk.3.") for val in gguf.values())


def test_classic_tensor_map_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="unknown classic model_type"):
        classic_tensor_map("not_a_family", 0)
    with pytest.raises(ValueError, match="layer_idx"):
        classic_tensor_map("gemma", -1)
    with pytest.raises(ValueError, match="layer_idx"):
        classic_tensor_map("gemma", True)  # type: ignore[arg-type]


def test_normalize_classic_configs_across_variants() -> None:
    # Gemma v1
    gemma = normalize_classic_config(
        {
            "model_type": "gemma",
            "hidden_size": 2048,
            "intermediate_size": 16384,
            "num_hidden_layers": 18,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "max_position_embeddings": 8192,
        }
    )
    assert gemma["activation"] if "activation" in gemma else gemma["hidden_act"] == "gelu_pytorch_tanh"
    assert gemma["tie_word_embeddings"] is True
    assert gemma["norm_eps"] == pytest.approx(1e-6)
    assert gemma["head_dim"] == 256
    assert gemma["num_key_value_heads"] == 1

    # Falcon with multi_query
    falcon = normalize_classic_config(
        {
            "model_type": "falcon",
            "hidden_size": 4544,
            "num_hidden_layers": 32,
            "num_attention_heads": 71,
            "multi_query": True,
        }
    )
    assert falcon["num_key_value_heads"] == 1
    assert falcon["intermediate_size"] == 4 * 4544
    assert falcon["norm_kind"] == "layernorm"

    # MPT with d_model / n_heads / expansion_ratio / max_seq_len
    mpt = normalize_classic_config(
        {
            "model_type": "mpt",
            "d_model": 4096,
            "n_layers": 32,
            "n_heads": 32,
            "expansion_ratio": 4,
            "max_seq_len": 2048,
        }
    )
    assert mpt["hidden_size"] == 4096
    assert mpt["num_hidden_layers"] == 32
    assert mpt["intermediate_size"] == 16384
    assert mpt["max_position_embeddings"] == 2048
    assert mpt["pos_encoding"] == "alibi"

    # DBRX with nested attn_config / ffn_config
    dbrx = normalize_classic_config(
        {
            "model_type": "dbrx",
            "d_model": 6144,
            "n_layers": 40,
            "n_heads": 48,
            "max_seq_len": 32768,
            "attn_config": {"kv_n_heads": 8, "rope_theta": 500000.0},
            "ffn_config": {"ffn_hidden_size": 10752, "moe_num_experts": 16, "moe_top_k": 4},
        }
    )
    assert dbrx["num_key_value_heads"] == 8
    assert dbrx["rope_theta"] == pytest.approx(500000.0)
    assert dbrx["intermediate_size"] == 10752
    assert dbrx["uses_moe"] is True
    assert dbrx["num_experts"] == 16
    assert dbrx["num_experts_per_tok"] == 4

    # Arcee & Apertus activations
    arcee = normalize_classic_config(
        {
            "model_type": "arcee",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
        }
    )
    assert arcee["hidden_act"] == "relu2"

    apertus = normalize_classic_config(
        {
            "model_type": "apertus",
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
        }
    )
    assert apertus["hidden_act"] == "xielu"


def test_normalize_classic_config_validation_errors() -> None:
    with pytest.raises(TypeError, match="mapping"):
        normalize_classic_config("invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown classic model_type"):
        normalize_classic_config({"model_type": "llama"})
    with pytest.raises(ValueError, match="hidden_size"):
        normalize_classic_config(
            {"model_type": "opt", "hidden_size": 0, "num_hidden_layers": 2, "num_attention_heads": 4}
        )
    with pytest.raises(ValueError, match="divisible"):
        normalize_classic_config(
            {"model_type": "bloom", "hidden_size": 100, "num_hidden_layers": 2, "num_attention_heads": 8}
        )


@pytest.mark.parametrize("arch", ["gemma", "starcoder2", "baichuan", "arcee", "apertus", "arctic"])
def test_classic_gguf_synthetic_header_mapping(arch: str) -> None:
    dim, ffn, vocab, n_heads, n_kv, head_dim = 64, 128, 256, 4, 2, 16
    metadata = {
        "general.architecture": arch,
        f"{arch}.block_count": 2,
        f"{arch}.embedding_length": dim,
        f"{arch}.feed_forward_length": ffn,
        f"{arch}.attention.head_count": n_heads,
        f"{arch}.attention.head_count_kv": n_kv,
        f"{arch}.attention.key_length": head_dim,
        f"{arch}.context_length": 128,
        f"{arch}.rope.freq_base": 10000.0,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
    }
    tensors = {
        "token_embd.weight": _f32_tensor([vocab, dim]),
        "output_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_norm.weight": _f32_tensor([dim]),
        "blk.0.ffn_norm.weight": _f32_tensor([dim]),
        "blk.0.attn_q.weight": _f32_tensor([n_heads * head_dim, dim]),
        "blk.0.attn_k.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_v.weight": _f32_tensor([n_kv * head_dim, dim]),
        "blk.0.attn_output.weight": _f32_tensor([dim, n_heads * head_dim]),
        "blk.0.ffn_gate.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_up.weight": _f32_tensor([ffn, dim]),
        "blk.0.ffn_down.weight": _f32_tensor([dim, ffn]),
    }
    header, config = gguf_model(metadata, tensors, 0)
    assert config["model_type"] == arch
    if arch == "starcoder2":
        assert "wte.weight" in header
        assert "ln_f.weight" in header
    else:
        assert "model.embed_tokens.weight" in header
        assert "model.layers.0.self_attn.q_proj.weight" in header
        assert header["model.layers.0.self_attn.q_proj.weight"]["turned"] == n_heads
        assert header["model.layers.0.self_attn.k_proj.weight"]["turned"] == n_kv


def test_alibi_slopes_power_of_two_and_non_power_of_two() -> None:
    s8 = alibi_slopes(8)
    expected_8 = np.array([2.0 ** (-k) for k in range(1, 9)], dtype=np.float32)
    assert s8.dtype == np.float32
    assert s8.shape == (8,)
    np.testing.assert_allclose(s8, expected_8, rtol=1e-6, atol=1e-7)

    # Non-power-of-2: 6 heads -> closest pow2 is 4, plus first 2 odd slopes of 8
    s6 = alibi_slopes(6)
    expected_6 = np.array(
        [2.0**-2, 2.0**-4, 2.0**-6, 2.0**-8, 2.0**-1, 2.0**-3],
        dtype=np.float32,
    )
    assert s6.shape == (6,)
    np.testing.assert_allclose(s6, expected_6, rtol=1e-6, atol=1e-7)

    with pytest.raises(ValueError, match="positive integer"):
        alibi_slopes(0)
    with pytest.raises(ValueError, match="positive integer"):
        alibi_slopes(True)  # type: ignore[arg-type]


def test_alibi_bias_causal_and_non_causal() -> None:
    bias = alibi_bias(4, 5, causal=True)
    assert bias.dtype == np.float32
    assert bias.shape == (4, 5, 5)
    # Diagonal is 0 for all heads
    for h in range(4):
        np.testing.assert_allclose(np.diag(bias[h]), 0.0, atol=1e-7)
    # Upper triangle strictly masked to -inf
    upper = np.triu_indices(5, k=1)
    assert np.all(np.isneginf(bias[:, upper[0], upper[1]]))
    # Past keys are negative and linear in distance
    slopes = alibi_slopes(4)
    np.testing.assert_allclose(bias[:, 4, 2], -2.0 * slopes, rtol=1e-6)

    non_causal = alibi_bias(4, 4, causal=False)
    assert np.all(np.isfinite(non_causal))
    np.testing.assert_allclose(non_causal[:, 1, 3], 2.0 * slopes, rtol=1e-6)

    with pytest.raises(ValueError, match="seq_len"):
        alibi_bias(4, 0)
    with pytest.raises(ValueError, match="offset"):
        alibi_bias(4, 4, offset=-1)


def test_relu2_numerical_accuracy_and_validation() -> None:
    x = np.array([-3.0, -0.5, 0.0, 0.5, 2.0, 3.0], dtype=np.float32)
    out = relu2(x)
    expected = np.array([0.0, 0.0, 0.0, 0.25, 4.0, 9.0], dtype=np.float32)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-7)

    with pytest.raises(ValueError, match="non-finite"):
        relu2(np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(TypeError, match="numeric"):
        relu2(np.array([True, False]))


def test_xielu_numerical_accuracy_and_continuity() -> None:
    x = np.array([-2.0, -1.0, -1e-7, 0.0, 1e-7, 1.0, 2.0], dtype=np.float32)
    ap, an, beta, eps = 0.8, 0.8, 0.5, -1e-6
    out = xielu(x, alpha_p=ap, alpha_n=an, beta=beta, eps=eps)
    assert out.dtype == np.float32

    sp_p = math.log1p(math.exp(ap))
    sp_n = math.log1p(math.exp(an))
    expected = np.array(
        [
            sp_n * (math.exp(min(float(v), eps)) - 1.0 - float(v)) + beta * float(v)
            if v <= 0.0
            else sp_p * float(v) * float(v) + beta * float(v)
            for v in x
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)
    # Near zero should be close to 0
    assert abs(float(out[3])) < 1e-5
    assert abs(float(out[4])) < 1e-5

    with pytest.raises(ValueError, match="non-finite"):
        xielu(np.array([np.inf], dtype=np.float32))
