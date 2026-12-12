"""tests/unit/test_convert_hf_dry_run_t1150.py (T1150): Unit tests for scripts/convert_hf.py --dry-run and --json."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import convert_hf
import numpy as np
import pytest


def _write_minimal_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, object] = {}
    body = bytearray()
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [start, len(body)],
        }
    head_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(head_bytes)) + head_bytes + bytes(body))


def _make_tiny_llama_dir(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    dim, hidden, vocab = 32, 64, 64
    cfg = {
        "model_type": "llama",
        "hidden_size": dim,
        "intermediate_size": hidden,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": vocab,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    rng = np.random.default_rng(1150)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.05, size=(vocab, dim)).astype(np.float32),
        "model.norm.weight": np.ones((dim,), dtype=np.float32),
    }
    for i in range(2):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = rng.normal(0.0, 0.05, size=(hidden, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = rng.normal(0.0, 0.05, size=(hidden, dim)).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = rng.normal(0.0, 0.05, size=(dim, hidden)).astype(np.float32)
    _write_minimal_safetensors(tmp_path / "model.safetensors", tensors)
    (tmp_path / "tokenizer.json").write_text("{}")
    return tmp_path


@pytest.mark.parametrize("dtype", ["float32", "float16", "int8"])
def test_dry_run_matches_actual_convert_output_size(tmp_path: Path, dtype: str) -> None:
    model_dir = _make_tiny_llama_dir(tmp_path / "model")
    report = convert_hf.dry_run(model_dir, dtype=dtype, max_seq_len=128)

    out_bin = tmp_path / f"actual_{dtype}.bin"
    convert_hf.convert(model_dir, out_bin, np.dtype(dtype), 128)
    assert report["output_bytes"] == out_bin.stat().st_size
    assert report["quantization"] == dtype
    assert report["dtype"] == dtype
    assert report["estimated_seconds"] >= 0.01
    assert report["model_type"] == "llama"
    assert report["tied_embeddings"] is True
    assert "tokenizer.json" in report["tokenizer_candidates"]


def test_cli_dry_run_json_outputs_valid_json_and_writes_no_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = _make_tiny_llama_dir(tmp_path / "model")
    out_prefix = tmp_path / "should_not_exist"
    rc = convert_hf.main(["--dry-run", "--json", str(model_dir), "--dtype", "int8", "--max-seq-len", "64"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["quantization"] == "int8"
    assert payload["max_seq_len"] == 64
    assert payload["output_bytes"] > 0
    assert payload["estimated_seconds"] >= 0.01
    assert not Path(f"{out_prefix}.bin").exists()


def test_cli_dry_run_human_output_and_missing_out_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = _make_tiny_llama_dir(tmp_path / "model")
    rc = convert_hf.main(["--dry-run", str(model_dir), "--dtype", "float16"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert "float16" in out
    assert "bytes" in out

    with pytest.raises(SystemExit) as exc:
        convert_hf.main([str(model_dir)])
    assert exc.value.code == 2
