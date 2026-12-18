"""T3137.2.3: Unit and end-to-end tests for standardized automatic mixed-precision quantization profiles
connecting `convert.imatrix`, `scripts/calc_imatrix.py`, and `scripts/quantize.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, pack_checkpoint, pack_tokenizer, synthetic_weights, tiny_vocab
from llm import Llama

for _p in (str(ROOT / "scripts"), str(ROOT / "src" / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import calc_imatrix
import quantize as quantize_script
from convert.imatrix import (
    MIXED_PRECISION_PLAN_VERSION,
    MIXED_PRECISION_PROFILES,
    ImatrixCollector,
    build_mixed_precision_plan,
    get_mixed_precision_profile,
    read_mixed_precision_plan,
    resolve_layer_precision,
    validate_mixed_precision_plan,
    write_mixed_precision_plan,
)


def _build_varied_imatrix():
    """Create an ImatrixData with distinct per-layer activation scales across 2 transformer blocks."""
    collector = ImatrixCollector(dataset_name="synthetic_calib")
    scales = {
        "token_embd.weight": 1.0,
        "output.weight": 1.2,
        "blk.0.attn_q.weight": 4.0,
        "blk.0.attn_k.weight": 0.4,
        "blk.0.attn_v.weight": 0.5,
        "blk.0.attn_output.weight": 0.6,
        "blk.0.ffn_gate.weight": 2.5,
        "blk.0.ffn_up.weight": 0.2,
        "blk.0.ffn_down.weight": 3.5,
        "blk.1.attn_q.weight": 1.5,
        "blk.1.attn_k.weight": 0.1,
        "blk.1.attn_v.weight": 0.3,
        "blk.1.attn_output.weight": 0.35,
        "blk.1.ffn_gate.weight": 1.8,
        "blk.1.ffn_up.weight": 0.15,
        "blk.1.ffn_down.weight": 2.2,
    }
    base = np.linspace(0.5, 1.5, 32, dtype=np.float32)[None, :]
    for name, sc in scales.items():
        collector.observe(name, base * np.float32(sc))
    return collector.build()


@pytest.mark.parametrize("profile_name", sorted(MIXED_PRECISION_PROFILES))
def test_all_standardized_profiles_build_valid_plans(profile_name: str):
    im = _build_varied_imatrix()
    prof = get_mixed_precision_profile(profile_name.upper())
    assert prof.name == profile_name

    plan = build_mixed_precision_plan(im, profile=profile_name)
    assert plan["version"] == MIXED_PRECISION_PLAN_VERSION
    assert plan["profile"] == profile_name
    assert plan["layer_count"] == len(im.entries)
    assert sum(plan["dtype_counts"].values()) == plan["layer_count"]
    assert 4.0 <= plan["estimated_bits_per_weight"] <= 9.0

    # Protected embeddings / head stay at high_precision_dtype when protect_embeddings=True
    if prof.protect_embeddings:
        assert plan["layers"]["token_embd.weight"]["dtype"] == prof.high_precision_dtype
        assert plan["layers"]["output.weight"]["dtype"] == prof.high_precision_dtype
    if prof.protect_attention_v_o:
        assert plan["layers"]["blk.0.attn_v.weight"]["dtype"] == prof.high_precision_dtype
        assert plan["layers"]["blk.0.attn_output.weight"]["dtype"] == prof.high_precision_dtype


def test_profile_bits_per_weight_ordering_and_overrides():
    im = _build_varied_imatrix()
    compact = build_mixed_precision_plan(im, profile="compact")
    balanced = build_mixed_precision_plan(im, profile="balanced")
    quality = build_mixed_precision_plan(im, profile="quality")

    assert compact["estimated_bits_per_weight"] < balanced["estimated_bits_per_weight"] < quality["estimated_bits_per_weight"]
    # Most sensitive rankable layer (blk.0.attn_q.weight) gets promoted, least sensitive (blk.1.attn_k.weight) gets demoted
    assert balanced["layers"]["blk.0.attn_q.weight"]["dtype"] == "int8"
    assert balanced["layers"]["blk.0.attn_q.weight"]["reason"] == "high_sensitivity"
    assert balanced["layers"]["blk.1.attn_k.weight"]["dtype"] == "q4_k"
    assert balanced["layers"]["blk.1.attn_k.weight"]["reason"] == "low_sensitivity"

    overridden = build_mixed_precision_plan(
        im,
        profile="balanced",
        layer_overrides={"model.layers.1.self_attn.k_proj.weight": "int8"},
    )
    assert overridden["layers"]["blk.1.attn_k.weight"]["dtype"] == "int8"
    assert overridden["layers"]["blk.1.attn_k.weight"]["reason"] == "manual_override"


def test_plan_json_roundtrip_resolve_aliases_and_validation_errors(tmp_path: Path):
    im = _build_varied_imatrix()
    plan = build_mixed_precision_plan(im, profile="balanced")
    plan_path = tmp_path / "plan.json"
    nbytes = write_mixed_precision_plan(plan_path, plan)
    assert nbytes > 0

    loaded = read_mixed_precision_plan(plan_path)
    assert loaded == plan

    # Alias resolution across GGUF, HF, legacy llama2.c, and tiny-LM naming
    dt_gguf, ok1 = resolve_layer_precision(loaded, "blk.0.attn_q.weight")
    dt_hf, ok2 = resolve_layer_precision(loaded, "model.layers.0.self_attn.q_proj.weight")
    dt_legacy, ok3 = resolve_layer_precision(loaded, "wq.0")
    dt_tiny, ok4 = resolve_layer_precision(loaded, "l0.wq")
    assert (dt_gguf, ok1) == ("int8", True)
    assert (dt_hf, ok2) == ("int8", True)
    assert (dt_legacy, ok3) == ("int8", True)
    assert (dt_tiny, ok4) == ("int8", True)

    dt_head, ok_head = resolve_layer_precision(loaded, "lm_head")
    assert (dt_head, ok_head) == ("int8", True)

    dt_miss, ok_miss = resolve_layer_precision(loaded, "blk.99.attn_q.weight")
    assert (dt_miss, ok_miss) == (loaded["default_dtype"], False)

    # Error handling
    with pytest.raises(ValueError, match="Unknown mixed-precision profile"):
        get_mixed_precision_profile("nonexistent")
    with pytest.raises(ValueError, match="Unsupported mixed-precision plan version"):
        validate_mixed_precision_plan({"version": 999, "profile": "balanced", "default_dtype": "int6", "layers": {}})
    with pytest.raises(ValueError, match="Unsupported dtype"):
        validate_mixed_precision_plan(
            {"version": 1, "profile": "balanced", "default_dtype": "int6", "layers": {"blk.0.attn_q.weight": "fp99"}}
        )
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_mixed_precision_plan(bad_json)


def test_e2e_calc_imatrix_to_quantize_checkpoint_and_bench_ppl(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    # 1. Build a synthetic float32 legacy checkpoint
    config, weights = synthetic_weights()
    src_ckpt = tmp_path / "model.f32"
    src_ckpt.write_bytes(pack_checkpoint(config, weights))

    # 2. Generate activation .npz matching checkpoint dimensions
    dim = config["dim"]
    hidden_dim = config["hidden_dim"]
    n_layers = config["n_layers"]
    rng = np.random.default_rng(3137)
    acts: dict[str, np.ndarray] = {
        "token_embd.weight": rng.normal(0.0, 1.0, size=(8, dim)).astype(np.float32),
        "output.weight": rng.normal(0.0, 1.5, size=(8, dim)).astype(np.float32),
    }
    for layer in range(n_layers):
        acts[f"blk.{layer}.attn_q.weight"] = rng.normal(0.0, 2.0 + layer, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.attn_k.weight"] = rng.normal(0.0, 0.3, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.attn_v.weight"] = rng.normal(0.0, 0.8, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.attn_output.weight"] = rng.normal(0.0, 0.9, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.ffn_gate.weight"] = rng.normal(0.0, 1.1, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.ffn_up.weight"] = rng.normal(0.0, 0.25, size=(8, dim)).astype(np.float32)
        acts[f"blk.{layer}.ffn_down.weight"] = rng.normal(0.0, 1.4, size=(8, hidden_dim)).astype(np.float32)
    npz_path = tmp_path / "acts.npz"
    np.savez(npz_path, **acts)

    # 3. Run calc_imatrix.py with --mixed-precision-profile balanced --plan-output ... --json
    imatrix_path = tmp_path / "model.imatrix"
    plan_path = tmp_path / "model.plan.json"
    rc_im = calc_imatrix.main(
        [
            "--output",
            str(imatrix_path),
            "--activations-npz",
            str(npz_path),
            "--mixed-precision-profile",
            "balanced",
            "--plan-output",
            str(plan_path),
            "--json",
        ]
    )
    assert rc_im == 0
    im_summary = json.loads(capsys.readouterr().out)
    assert im_summary["mixed_precision_plan"]["profile"] == "balanced"
    assert plan_path.is_file()

    # 4. Run quantize.py consuming both --imatrix and --mixed-precision-plan
    out_ckpt = tmp_path / "model.int8.bin"
    rc_q = quantize_script.main(
        [
            str(src_ckpt),
            str(out_ckpt),
            "int8",
            "--imatrix",
            str(imatrix_path),
            "--mixed-precision-plan",
            str(plan_path),
            "--json",
        ]
    )
    assert rc_q == 0
    q_stats = json.loads(capsys.readouterr().out)
    assert q_stats["mixed_precision_profile"] == "balanced"
    assert q_stats["matched_layers"] > 0
    assert q_stats["planned_matched_layers"] > 0
    assert sum(q_stats["planned_dtype_counts"].values()) >= q_stats["planned_matched_layers"]

    # Verify quantized checkpoint loads and runs forward cleanly
    tok = pack_tokenizer(tiny_vocab(config["vocab_size"]))
    llama = Llama(out_ckpt.read_bytes(), tok, dtype="int8")
    logits = llama.forward(1, 0)
    assert np.all(np.isfinite(logits))

    # 5. Also verify --bench-ppl --mixed-precision-profile balanced --json
    rc_bench = quantize_script.main(
        [
            "--bench-ppl",
            "--bench-formats",
            "int8,q4_k",
            "--mixed-precision-profile",
            "balanced",
            "--json",
        ]
    )
    assert rc_bench == 0
    bench_report = json.loads(capsys.readouterr().out)
    assert bench_report["passed"] is True
    assert "mixed_precision" in bench_report
    assert bench_report["mixed_precision"]["format"] == "mixed:balanced"
    assert set(bench_report["mixed_precision"]["dtype_counts"]).issubset({"int8", "int6", "q4_k", "q6_k"})


def test_quantize_mixed_precision_cli_error_cases(tmp_path: Path):
    config, weights = synthetic_weights()
    src_ckpt = tmp_path / "model.f32"
    src_ckpt.write_bytes(pack_checkpoint(config, weights))
    out_ckpt = tmp_path / "out.bin"

    # --mixed-precision-profile without --imatrix in checkpoint mode fails cleanly
    with pytest.raises(ValueError, match="requires --imatrix"):
        quantize_script.quantize_checkpoint(src_ckpt, out_ckpt, "int8", mixed_precision_profile="balanced")

    # Combining profile and plan fails cleanly
    with pytest.raises(ValueError, match="Cannot combine"):
        quantize_script.quantize_checkpoint(
            src_ckpt,
            out_ckpt,
            "int8",
            mixed_precision_profile="balanced",
            mixed_precision_plan=tmp_path / "plan.json",
        )
