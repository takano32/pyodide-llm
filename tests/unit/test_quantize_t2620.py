"""T2620: Audit & regression tests for scripts/quantize.py CLI argument validation,
error handling, deterministic output, and idempotency.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from conftest import pack_checkpoint, synthetic_weights
from convert.imatrix import ImatrixCollector, write_imatrix

from scripts import quantize as quantize_script


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_f32(tmp_path: Path, name: str = "model.f32", **overrides: object) -> tuple[Path, dict[str, object]]:
    config, weights = synthetic_weights(**overrides)
    src = tmp_path / name
    src.write_bytes(pack_checkpoint(config, weights))
    return src, config


def test_cli_validation_rejects_missing_or_invalid_arguments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Missing positional input/output without --bench-ppl
    with pytest.raises(SystemExit) as exc_missing:
        quantize_script.main([])
    assert exc_missing.value.code == 2
    assert "input, output" in capsys.readouterr().err

    # Missing output only
    src, _ = _write_synthetic_f32(tmp_path)
    with pytest.raises(SystemExit) as exc_no_out:
        quantize_script.main([str(src)])
    assert exc_no_out.value.code == 2

    # Unsupported dtype choice
    with pytest.raises(SystemExit) as exc_bad_dtype:
        quantize_script.main([str(src), str(tmp_path / "out.bin"), "fp16"])
    assert exc_bad_dtype.value.code == 2

    # Non-existent input checkpoint
    with pytest.raises(SystemExit) as exc_no_input:
        quantize_script.main([str(tmp_path / "does_not_exist.f32"), str(tmp_path / "out.bin")])
    assert exc_no_input.value.code == 2
    assert "not found" in capsys.readouterr().err

    # Non-existent --imatrix path
    with pytest.raises(SystemExit) as exc_no_imatrix:
        quantize_script.main([str(src), str(tmp_path / "out.bin"), "--imatrix", str(tmp_path / "missing.imatrix")])
    assert exc_no_imatrix.value.code == 2
    assert "imatrix" in capsys.readouterr().err.lower()

    # Identical input and output paths must be rejected without modifying input
    orig_hash = _sha256(src)
    with pytest.raises(SystemExit) as exc_same:
        quantize_script.main([str(src), str(src)])
    assert exc_same.value.code == 2
    assert _sha256(src) == orig_hash


def test_cli_bench_ppl_validation_errors(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_empty_fmt:
        quantize_script.main(["--bench-ppl", "--bench-formats", " , "])
    assert exc_empty_fmt.value.code == 2
    assert "At least one quantization format" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_bad_fmt:
        quantize_script.main(["--bench-ppl", "--bench-formats", "int8,bogus"])
    assert exc_bad_fmt.value.code == 2
    assert "Unsupported format" in capsys.readouterr().err

    for bad_delta in ("nan", "inf", "-inf"):
        with pytest.raises(SystemExit) as exc_nonfinite:
            quantize_script.main(["--bench-ppl", "--bench-formats", "int8", f"--max-ppl-delta={bad_delta}"])
        assert exc_nonfinite.value.code == 2
        assert "finite" in capsys.readouterr().err


def test_quantize_checkpoint_error_handling_and_cleanup(tmp_path: Path) -> None:
    out = tmp_path / "out.bin"

    with pytest.raises(ValueError, match="Unsupported target dtype"):
        quantize_script.quantize_checkpoint(tmp_path / "in.f32", out, dtype="q4_k")

    with pytest.raises(FileNotFoundError, match="Input checkpoint not found"):
        quantize_script.quantize_checkpoint(tmp_path / "missing.f32", out)

    # Empty / truncated file (< 28-byte header)
    tiny = tmp_path / "tiny.f32"
    tiny.write_bytes(b"\x00" * 12)
    with pytest.raises(ValueError, match="shorter than 28-byte header"):
        quantize_script.quantize_checkpoint(tiny, out)
    assert not out.exists()

    # Valid header but truncated payload -> rejected and no partial output left behind
    src, _ = _write_synthetic_f32(tmp_path, "valid.f32")
    truncated = tmp_path / "truncated.f32"
    truncated.write_bytes(src.read_bytes()[:-64])
    with pytest.raises(ValueError, match="not a float32 legacy checkpoint"):
        quantize_script.quantize_checkpoint(truncated, out)
    assert not out.exists()

    # Same-path guard in direct API call
    with pytest.raises(ValueError, match="must be different"):
        quantize_script.quantize_checkpoint(src, src)


def test_helper_validation_errors() -> None:
    with pytest.raises(ValueError, match="Expected 2D matrix"):
        quantize_script.quantize_dequantize_matrix(np.zeros((32,), dtype=np.float32), "int8")
    with pytest.raises(ValueError, match="Unsupported benchmark quantization format"):
        quantize_script.quantize_dequantize_matrix(np.zeros((2, 32), dtype=np.float32), "fp8")
    with pytest.raises(ValueError, match="target_ids must be non-empty"):
        quantize_script.compute_perplexity(np.zeros((1, 8), dtype=np.float32), [])
    with pytest.raises(ValueError, match="logits length"):
        quantize_script.compute_perplexity(np.zeros((2, 8), dtype=np.float32), [0])


@pytest.mark.parametrize("dtype", ["int8", "int6"])
def test_quantize_checkpoint_is_deterministic_and_idempotent(tmp_path: Path, dtype: str) -> None:
    # dim=64, hidden_dim=64 ensures whole groups of 32 for both int8 and int6
    src, _ = _write_synthetic_f32(tmp_path, "model.f32", dim=64, hidden_dim=64, n_heads=4, n_kv_heads=4)
    out_a = tmp_path / f"out_a_{dtype}.bin"
    out_b = tmp_path / f"out_b_{dtype}.bin"

    rc_a = quantize_script.main([str(src), str(out_a), dtype])
    rc_b = quantize_script.main([str(src), str(out_b), dtype])
    assert rc_a == 0
    assert rc_b == 0
    assert out_a.stat().st_size > 0
    assert _sha256(out_a) == _sha256(out_b)

    # Idempotency: re-running to the same output path overwrites cleanly with identical bytes
    hash_before = _sha256(out_a)
    rc_repeat = quantize_script.main([str(src), str(out_a), dtype])
    assert rc_repeat == 0
    assert _sha256(out_a) == hash_before


def test_quantize_checkpoint_with_imatrix_is_deterministic(tmp_path: Path) -> None:
    src, config = _write_synthetic_f32(tmp_path, "model.f32", dim=64, hidden_dim=64, n_heads=4, n_kv_heads=4)
    dim = int(config["dim"])

    rng = np.random.default_rng(2620)
    collector = ImatrixCollector(dataset_name="t2620_synth")
    collector.observe("blk.0.attn_q.weight", rng.normal(size=(8, dim)).astype(np.float32))
    collector.observe("blk.0.ffn_gate.weight", rng.normal(size=(8, dim)).astype(np.float32))
    imatrix_path = tmp_path / "calib.imatrix"
    write_imatrix(imatrix_path, collector.build())

    out_1 = tmp_path / "im_1.bin"
    out_2 = tmp_path / "im_2.bin"
    stats_1 = quantize_script.quantize_checkpoint(src, out_1, "int8", imatrix_path=imatrix_path)
    stats_2 = quantize_script.quantize_checkpoint(src, out_2, "int8", imatrix_path=imatrix_path)

    assert stats_1 == stats_2
    assert stats_1["matched_layers"] >= 2
    assert stats_1["fallback_layers"] >= 1
    assert _sha256(out_1) == _sha256(out_2)


def test_bench_ppl_cli_json_is_deterministic_for_fixed_seed(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = quantize_script.main(["--bench-ppl", "--json", "--bench-formats", "int8,int6", "--seed", "2620"])
    payload1 = json.loads(capsys.readouterr().out)
    rc2 = quantize_script.main(["--bench-ppl", "--json", "--bench-formats", "int8,int6", "--seed", "2620"])
    payload2 = json.loads(capsys.readouterr().out)

    assert rc1 == 0
    assert rc2 == 0
    assert payload1["ppl_fp32"] == payload2["ppl_fp32"]
    assert payload1["passed"] is True
    assert payload2["passed"] is True

    rows1 = [{k: v for k, v in r.items() if k != "elapsed_ms"} for r in payload1["results"]]
    rows2 = [{k: v for k, v in r.items() if k != "elapsed_ms"} for r in payload2["results"]]
    assert rows1 == rows2
