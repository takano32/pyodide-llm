"""T1131: Japanese + code mixed calibration evaluation for imatrix.py and calc_imatrix.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

from calc_imatrix import collect_from_model_corpus
from convert.imatrix import (
    DEFAULT_JA_CODE_CORPUS,
    ImatrixCollector,
    classify_calibration_domains,
    evaluate_imatrix_shift,
    merge_imatrix,
    quantize_binary_imatrix,
    quantize_ternary_imatrix,
    read_imatrix,
    weighted_quantization_mse,
    write_imatrix,
)
from engine.packing import unpack_binary, unpack_ternary


class _DomainSplitDummyModel:
    """Synthetic model whose activation channels specialize by UTF-8 script / code tokens."""

    def __init__(self, dim: int = 128, n_layers: int = 2) -> None:
        self.dim = dim
        self.hidden_dim = dim
        self.n_layers = n_layers
        self.embed_tokens = np.zeros((256, dim), dtype=np.float32)
        # Partition channels into 3 domain subspaces:
        #   [0..41]   ASCII prose tokens (a-z, A-Z, space)
        #   [42..83]  Code symbols ({ } ( ) ; : = _)
        #   [84..127] Japanese / high-codepoint tokens (ord >= 128)
        for tok in range(256):
            vec = np.full((dim,), 0.05, dtype=np.float32)
            if tok >= 128:
                vec[84:128] = 4.5
            elif chr(tok) in "{}();:=_[]<>":
                vec[42:84] = 4.0
            else:
                vec[0:42] = 4.0
            self.embed_tokens[tok] = vec

        class _Tok:
            def encode(self, text: str) -> list[int]:
                out: list[int] = []
                for ch in text:
                    cp = ord(ch)
                    out.append(cp if cp < 128 else 128 + (cp % 128))
                return out

        self.tokenizer = _Tok()


def test_collector_rejects_non_finite_activations() -> None:
    collector = ImatrixCollector(dataset_name="bad")
    with pytest.raises(ValueError, match="non-finite"):
        collector.observe("blk.0.attn_q.weight", np.array([[1.0, np.nan, 2.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        collector.observe("blk.0.attn_q.weight", np.array([[1.0, np.inf, 2.0]], dtype=np.float32))


def test_classify_calibration_domains_detects_balance_and_warnings() -> None:
    mixed = classify_calibration_domains(DEFAULT_JA_CODE_CORPUS)
    assert mixed["line_count"] == len(DEFAULT_JA_CODE_CORPUS)
    assert mixed["ratios"]["japanese"] > 0.10
    assert mixed["ratios"]["code"] > 0.15
    assert mixed["ratios"]["latin_prose"] > 0.15
    assert mixed["warnings"] == []

    en_only = classify_calibration_domains(["The quick brown fox jumps over the lazy dog."] * 4)
    assert "missing_japanese_domain" in en_only["warnings"]
    assert "missing_code_domain" in en_only["warnings"]
    assert "domain_imbalance:latin_prose" in en_only["warnings"]

    empty = classify_calibration_domains(["   ", ""])
    assert empty["warnings"] == ["empty_corpus"]


def test_balanced_corpus_collection_prevents_early_line_starvation() -> None:
    model = _DomainSplitDummyModel(dim=128, n_layers=1)
    # Long English prefix followed by Japanese and code lines
    corpus = [
        "English prose " * 40,
        "日本語の自然言語処理と量子化モデルの品質評価を行う。",
        "def f(x): return {k: v for k, v in x.items() if v != 0};",
    ]
    unbalanced = collect_from_model_corpus(model, corpus, max_tokens=60, balanced=False)
    balanced = collect_from_model_corpus(model, corpus, max_tokens=60, balanced=True)

    unbal_vec = unbalanced.entries["blk.0.attn_q.weight"].mean_sq
    bal_vec = balanced.entries["blk.0.attn_q.weight"].mean_sq

    # Unbalanced only saw the first English line, starving Japanese channels [84:128]
    assert float(np.mean(unbal_vec[84:128])) < 0.1
    # Balanced sampled all 3 lines so Japanese and code channels carry strong E[x^2]
    assert float(np.mean(bal_vec[84:128])) > 2.0
    assert float(np.mean(bal_vec[42:84])) > 0.5


def test_merge_imatrix_and_utf8_roundtrip(tmp_path: Path) -> None:
    c_en = ImatrixCollector(dataset_name="en")
    c_ja = ImatrixCollector(dataset_name="ja")
    c_en.observe("model.layers.0.self_attn.q_proj.weight", np.array([[2.0, 0.0, 0.0, 0.0]], dtype=np.float32))
    c_ja.observe("blk.0.attn_q.weight", np.array([[0.0, 0.0, 4.0, 0.0]], dtype=np.float32))

    merged = merge_imatrix([c_en.build(), c_ja.build()], weights=[0.25, 0.75], dataset_name="日本語_code_mix")
    entry = merged.entries["blk.0.attn_q.weight"]
    # Expected E[x^2]: 0.25 * [4, 0, 0, 0] + 0.75 * [0, 0, 16, 0] = [1.0, 0.0, 12.0, 0.0]
    np.testing.assert_allclose(entry.mean_sq, np.array([1.0, 0.0, 12.0, 0.0], dtype=np.float32), atol=1e-5)

    out_path = tmp_path / "ja_code.imatrix"
    write_imatrix(out_path, merged)
    reloaded = read_imatrix(out_path)
    assert reloaded.dataset_name == "日本語_code_mix"
    np.testing.assert_allclose(reloaded.entries["blk.0.attn_q.weight"].mean_sq, entry.mean_sq, atol=1e-5)

    with pytest.raises(ValueError, match="positive"):
        merge_imatrix([c_en.build()], weights=[0.0])


def test_ja_code_imatrix_improves_multilingual_quantization_mse_and_shift_metrics() -> None:
    model = _DomainSplitDummyModel(dim=128, n_layers=1)
    en_corpus = [
        "Machine learning systems optimize throughput and latency on modern hardware.",
        "Distributed training scales across accelerators with gradient synchronization.",
    ]
    en_imatrix = collect_from_model_corpus(model, en_corpus, max_tokens=160, dataset_name="en_only", balanced=True)
    ja_code_imatrix = collect_from_model_corpus(
        model, DEFAULT_JA_CODE_CORPUS, max_tokens=160, dataset_name="ja_code", balanced=True
    )

    shift = evaluate_imatrix_shift(en_imatrix, ja_code_imatrix, top_k=16)
    assert shift["shared_layers"] >= 7
    assert shift["mean_tv_distance"] > 0.20
    assert shift["mean_cosine_similarity"] < 0.95
    self_shift = evaluate_imatrix_shift(en_imatrix, en_imatrix, top_k=16)
    assert self_shift["mean_cosine_similarity"] == pytest.approx(1.0, abs=1e-6)
    assert self_shift["mean_tv_distance"] == pytest.approx(0.0, abs=1e-6)

    # Construct weights with different scales across English [0:42], Code [42:84], and Japanese [84:128]
    rng = np.random.default_rng(1131)
    w = rng.normal(0.0, 0.25, size=(16, 128)).astype(np.float32)
    w[:, 0:42] *= 0.5
    w[:, 84:128] *= 3.5

    imp_en = en_imatrix.entries["blk.0.attn_q.weight"].mean_sq
    imp_ja = ja_code_imatrix.entries["blk.0.attn_q.weight"].mean_sq

    # Ternary (PQ2_0)
    p_en, s_en = quantize_ternary_imatrix(w, imp_en)
    p_ja, s_ja = quantize_ternary_imatrix(w, imp_ja)
    rec_en = unpack_ternary(p_en).reshape(16, 128) * s_en.astype(np.float32).reshape(16, 1)
    rec_ja = unpack_ternary(p_ja).reshape(16, 128) * s_ja.astype(np.float32).reshape(16, 1)
    assert weighted_quantization_mse(w, rec_ja, imp_ja) < weighted_quantization_mse(w, rec_en, imp_ja)

    # Binary (Q1_0)
    bp_en, bs_en = quantize_binary_imatrix(w, imp_en)
    bp_ja, bs_ja = quantize_binary_imatrix(w, imp_ja)
    brec_en = unpack_binary(bp_en).reshape(16, 128) * bs_en.astype(np.float32).reshape(16, 1)
    brec_ja = unpack_binary(bp_ja).reshape(16, 128) * bs_ja.astype(np.float32).reshape(16, 1)
    assert weighted_quantization_mse(w, brec_ja, imp_ja) < weighted_quantization_mse(w, brec_en, imp_ja)
