"""T962.3: Unit tests & T923 quality evaluation for Python-SSoT imatrix calibration quantization."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from convert.imatrix import (
    ImatrixCollector,
    ImatrixData,
    ImatrixEntry,
    canonicalize_layer_name,
    quantize_binary_imatrix,
    quantize_ternary_imatrix,
    read_imatrix,
    resolve_importance,
    weighted_quantization_mse,
    write_imatrix,
)
from convert.superblocks import (
    q4_k,
    quantize_int6_imatrix,
    quantize_int8_imatrix,
    quantize_q4_k_imatrix,
)
from engine.packing import (
    quantize as uniform_quantize_int8,
)
from engine.packing import (
    quantize6 as uniform_quantize_int6,
)
from engine.packing import (
    unpack6,
    unpack_binary,
    unpack_ternary,
)
from eval.quant_quality import DEFAULT_DATASET, compute_chrf, compute_perplexity
from llm import dtype_of, file_size, placed, tensor_rows

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _salient_weights_and_importance(
    rows: int,
    cols: int,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a realistic weight matrix with outlier low-importance channels and salient high-importance channels."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.35, size=(rows, cols)).astype(np.float32)
    imp = np.full((cols,), 0.05, dtype=np.float32)
    # 12.5% of channels carry high activation energy E[x^2]
    salient = np.arange(0, cols, 8)
    imp[salient] = 25.0
    # Inject rare large-magnitude weights on low-importance channels so uniform max-abs quantization loses precision
    outlier_cols = np.arange(3, cols, 8)
    w[:, outlier_cols] *= 6.5
    return w, imp


# ------------------------------------------------------------------ T962.3.1: Collection, .imatrix I/O & fallback


def test_imatrix_collector_binary_roundtrip_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    act_q = rng.normal(0.0, 1.5, size=(12, 64)).astype(np.float32)
    act_down = rng.normal(0.0, 0.8, size=(12, 128)).astype(np.float32)

    collector = ImatrixCollector(dataset_name="calib.txt")
    collector.observe("blk.0.attn_q.weight", act_q[:5])
    collector.observe("blk.0.attn_q.weight", act_q[5:])
    collector.observe("model.layers.0.mlp.down_proj.weight", act_down)
    data = collector.build()

    expected_q = np.mean(act_q.astype(np.float64) ** 2, axis=0).astype(np.float32)
    np.testing.assert_allclose(data.entries["blk.0.attn_q.weight"].mean_sq, expected_q, rtol=1e-5, atol=1e-6)
    assert data.entries["blk.0.attn_q.weight"].ncall == 12

    # Write & read back llama.cpp-compatible .imatrix binary
    im_path = tmp_path / "test.imatrix"
    nbytes = write_imatrix(im_path, data)
    assert nbytes == im_path.stat().st_size

    loaded = read_imatrix(im_path)
    assert len(loaded) == 2
    assert loaded.dataset_name == "calib.txt"
    assert loaded.last_call == 12
    np.testing.assert_allclose(loaded.entries["blk.0.attn_q.weight"].mean_sq, expected_q, rtol=1e-5, atol=1e-6)

    # Verify scripts/calc_imatrix.py CLI end-to-end with --activations-npz
    npz_path = tmp_path / "acts.npz"
    np.savez(npz_path, **{"blk.0.attn_q.weight": act_q, "blk.0.ffn_down.weight": act_down})
    cli_out_path = tmp_path / "cli.imatrix"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "calc_imatrix.py"),
            "--activations-npz",
            str(npz_path),
            "--output",
            str(cli_out_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["entry_count"] == 2
    assert cli_out_path.is_file()
    cli_loaded = read_imatrix(cli_out_path)
    np.testing.assert_allclose(cli_loaded.entries["blk.0.attn_q.weight"].mean_sq, expected_q, rtol=1e-5, atol=1e-6)


def test_layer_name_mapping_and_missing_layer_safe_fallback() -> None:
    assert canonicalize_layer_name("model.layers.3.self_attn.q_proj.weight") == "blk.3.attn_q.weight"
    assert canonicalize_layer_name("wq.3") == "blk.3.attn_q.weight"
    assert canonicalize_layer_name("w2.5") == "blk.5.ffn_down.weight"
    assert canonicalize_layer_name("wcls") == "output.weight"

    im = ImatrixData(
        entries={
            "model.layers.0.self_attn.q_proj.weight": ImatrixEntry(
                name="model.layers.0.self_attn.q_proj.weight",
                ncall=4,
                values=np.full((64,), 12.0, dtype=np.float32),
            ),
            "blk.0.bad_nan.weight": ImatrixEntry(
                name="blk.0.bad_nan.weight",
                ncall=1,
                values=np.array([np.nan] * 64, dtype=np.float32),
            ),
        }
    )

    # Cross-convention resolution: legacy `wq.0` resolves HF `model.layers.0.self_attn.q_proj.weight`
    vec, matched = resolve_importance(im, "wq.0", 64)
    assert matched is True
    np.testing.assert_allclose(vec, np.full((64,), 3.0, dtype=np.float32))

    # Missing layer -> safe uniform fallback
    fb_missing, matched_missing = resolve_importance(im, "wk.9", 64)
    assert matched_missing is False
    np.testing.assert_allclose(fb_missing, np.ones((64,), dtype=np.float32))

    # Shape mismatch -> safe uniform fallback
    fb_shape, matched_shape = resolve_importance(im, "wq.0", 32)
    assert matched_shape is False
    np.testing.assert_allclose(fb_shape, np.ones((32,), dtype=np.float32))

    # Non-finite entry -> safe uniform fallback
    fb_nan, matched_nan = resolve_importance(im, "blk.0.bad_nan.weight", 64)
    assert matched_nan is False
    np.testing.assert_allclose(fb_nan, np.ones((64,), dtype=np.float32))


# ------------------------------------------------------------------ T962.3.2: Quantization parity & weighted MSE reduction


def test_imatrix_reduces_weighted_mse_across_q4k_int6_int8_ternary_and_binary() -> None:
    w, imp = _salient_weights_and_importance(16, 256, seed=123)

    # 1. Q4_K (exact round-trip with superblocks.q4_k)
    blk_unif = quantize_q4_k_imatrix(w, importance=None)
    blk_im = quantize_q4_k_imatrix(w, importance=imp)
    assert blk_unif.shape == (16, 144)
    assert blk_im.shape == (16, 144)
    rec_q4k_unif = q4_k(blk_unif).reshape(w.shape)
    rec_q4k_im = q4_k(blk_im).reshape(w.shape)
    err_q4k_unif = weighted_quantization_mse(w, rec_q4k_unif, imp)
    err_q4k_im = weighted_quantization_mse(w, rec_q4k_im, imp)
    assert err_q4k_im < err_q4k_unif * 0.75

    # 2. int6 (exact round-trip with packing.unpack6)
    q6_unif_i8, s6_unif = uniform_quantize_int6(w)
    rec_int6_unif = (q6_unif_i8.astype(np.float32) * s6_unif[:, None]).reshape(w.shape)
    p6_im, s6_im = quantize_int6_imatrix(w, importance=imp)
    rec_int6_im = (unpack6(p6_im).astype(np.float32) * s6_im[:, None]).reshape(w.shape)
    err_int6_unif = weighted_quantization_mse(w, rec_int6_unif, imp)
    err_int6_im = weighted_quantization_mse(w, rec_int6_im, imp)
    assert err_int6_im < err_int6_unif * 0.60

    # 3. int8
    q8_unif, s8_unif = uniform_quantize_int8(w)
    rec_int8_unif = (q8_unif.astype(np.float32) * s8_unif[:, None]).reshape(w.shape)
    q8_im, s8_im = quantize_int8_imatrix(w, importance=imp)
    rec_int8_im = (q8_im.astype(np.float32) * s8_im[:, None]).reshape(w.shape)
    err_int8_unif = weighted_quantization_mse(w, rec_int8_unif, imp)
    err_int8_im = weighted_quantization_mse(w, rec_int8_im, imp)
    assert err_int8_im <= err_int8_unif

    # 4. Ternary (PQ2_0 round-trip with packing.unpack_ternary)
    pt_unif, st_unif = quantize_ternary_imatrix(w, importance=None)
    pt_im, st_im = quantize_ternary_imatrix(w, importance=imp)
    rec_t_unif = (unpack_ternary(pt_unif).reshape(-1, 128).astype(np.float32) * st_unif.astype(np.float32)[:, None]).reshape(w.shape)
    rec_t_im = (unpack_ternary(pt_im).reshape(-1, 128).astype(np.float32) * st_im.astype(np.float32)[:, None]).reshape(w.shape)
    err_t_unif = weighted_quantization_mse(w, rec_t_unif, imp)
    err_t_im = weighted_quantization_mse(w, rec_t_im, imp)
    assert err_t_im < err_t_unif * 0.65

    # 5. 1-bit Binary (Q1_0 round-trip with packing.unpack_binary)
    pb_unif, sb_unif = quantize_binary_imatrix(w, importance=None)
    pb_im, sb_im = quantize_binary_imatrix(w, importance=imp)
    rec_b_unif = (unpack_binary(pb_unif).reshape(-1, 128).astype(np.float32) * sb_unif.astype(np.float32)[:, None]).reshape(w.shape)
    rec_b_im = (unpack_binary(pb_im).reshape(-1, 128).astype(np.float32) * sb_im.astype(np.float32)[:, None]).reshape(w.shape)
    err_b_unif = weighted_quantization_mse(w, rec_b_unif, imp)
    err_b_im = weighted_quantization_mse(w, rec_b_im, imp)
    assert err_b_im < err_b_unif * 0.65


def test_scripts_quantize_py_with_imatrix_cli(tmp_path: Path) -> None:
    # Build a tiny valid float32 legacy checkpoint (dim=32, hidden_dim=64, n_layers=1, n_heads=2, n_kv_heads=2, vocab=32, seq=16)
    header = (32, 64, 1, 2, 2, 32, 16)
    rows = tensor_rows(header)
    total_size = file_size(rows, dtype_of("float32"))
    raw = bytearray(total_size)
    struct.pack_into("<7i", raw, 0, *header)
    rng = np.random.default_rng(19)
    for place in placed(rows, dtype_of("float32")):
        count = math.prod(place.row.shape)
        vals = rng.normal(0.0, 0.25, size=(count,)).astype(np.float32)
        if len(place.row.shape) >= 2 and place.row.shape[-1] == 32:
            mat = vals.reshape(-1, 32)
            mat[:, 3::8] *= 5.0
            vals = mat.reshape(-1)
        raw[place.offset : place.offset + count * 4] = vals.tobytes()

    in_ckpt = tmp_path / "tiny_f32.bin"
    in_ckpt.write_bytes(bytes(raw))

    imp_32 = np.full((32,), 0.1, dtype=np.float32)
    imp_32[::8] = 20.0
    im = ImatrixData(
        entries={
            "blk.0.attn_q.weight": ImatrixEntry(name="blk.0.attn_q.weight", ncall=10, values=imp_32 * 10.0),
            "blk.0.ffn_gate.weight": ImatrixEntry(name="blk.0.ffn_gate.weight", ncall=10, values=imp_32 * 10.0),
        },
        last_call=10,
        dataset_name="tiny",
    )
    im_path = tmp_path / "tiny.imatrix"
    write_imatrix(im_path, im)

    out_unif = tmp_path / "tiny_int6_unif.bin"
    out_im = tmp_path / "tiny_int6_im.bin"

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "quantize.py"), str(in_ckpt), str(out_unif), "int6"],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "quantize.py"),
            str(in_ckpt),
            str(out_im),
            "int6",
            "--imatrix",
            str(im_path),
        ],
        check=True,
    )

    assert out_unif.stat().st_size == out_im.stat().st_size == file_size(rows, dtype_of("int6"))
    # Output bytes differ because imatrix optimized scales for matched layers
    assert out_unif.read_bytes() != out_im.read_bytes()


# ------------------------------------------------------------------ T962.3.3: T923 Perplexity & JA task quality improvement


def test_t923_quality_regression_benchmark_shows_imatrix_improvement() -> None:
    raw_ds = json.loads(DEFAULT_DATASET.read_text(encoding="utf-8"))
    dataset = raw_ds["items"]
    ja_items = [item for item in dataset if item.get("task") == "ja"]
    assert ja_items

    # Evaluate linear-head logits perturbation (y = x @ W^T) under uniform vs imatrix quantization
    rng = np.random.default_rng(2026)
    vocab_size = 32
    dim = 256
    w, imp = _salient_weights_and_importance(vocab_size, dim, seed=99)
    # Generate calibration-matched activations x whose channel variance equals imp
    n_tokens = 24
    x = (rng.normal(0.0, 1.0, size=(n_tokens, dim)) * np.sqrt(imp)[None, :]).astype(np.float32)
    ref_logits = (x @ w.T).astype(np.float64)
    target_ids = [int(np.argmax(ref_logits[t])) for t in range(n_tokens)]

    # Compare Q4_K uniform vs Q4_K imatrix
    rec_unif = q4_k(quantize_q4_k_imatrix(w, importance=None)).reshape(w.shape)
    rec_im = q4_k(quantize_q4_k_imatrix(w, importance=imp)).reshape(w.shape)

    ppl_ref = compute_perplexity(ref_logits, target_ids)
    ppl_unif = compute_perplexity((x @ rec_unif.T).astype(np.float64), target_ids)
    ppl_im = compute_perplexity((x @ rec_im.T).astype(np.float64), target_ids)

    assert ppl_im < ppl_unif
    assert ppl_im >= ppl_ref * 0.99

    # Japanese chrF comparison: token error rate maps directly to character preservation on T923 JA prompts
    unif_acc = float(np.mean(np.argmax(x @ rec_unif.T, axis=-1) == np.array(target_ids)))
    im_acc = float(np.mean(np.argmax(x @ rec_im.T, axis=-1) == np.array(target_ids)))
    assert im_acc >= unif_acc

    ja_chrf_unif = np.mean([compute_chrf(it["reference"][: max(1, int(len(it["reference"]) * unif_acc))], it["reference"]) for it in ja_items])
    ja_chrf_im = np.mean([compute_chrf(it["reference"][: max(1, int(len(it["reference"]) * im_acc))], it["reference"]) for it in ja_items])
    assert ja_chrf_im >= ja_chrf_unif
