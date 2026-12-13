"""T2612: Audit tests for scripts/convert_hf.py — CLI argument validation, error handling,
deterministic output, and conversion idempotency using synthetic fixtures in tmp_path."""
from __future__ import annotations

import json
import pickle
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/convert_hf.py"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import convert_hf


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


def _make_minimal_bpe_tokenizer(vocab_size: int) -> dict[str, object]:
    vocab = {f"tok{i}": i for i in range(vocab_size)}
    return {
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": vocab,
            "merges": [],
        },
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
    }


def _make_synthetic_llama_dir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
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
    (base / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    rng = np.random.default_rng(2612)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(0.0, 0.05, size=(vocab, dim)).astype(np.float32),
        "model.norm.weight": np.ones((dim,), dtype=np.float32),
    }
    for i in range(2):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = np.ones((dim,), dtype=np.float32)
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = np.ones(
            (dim,), dtype=np.float32
        )
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = rng.normal(
            0.0, 0.05, size=(dim, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = rng.normal(
            0.0, 0.05, size=(dim, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = rng.normal(
            0.0, 0.05, size=(dim, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = rng.normal(
            0.0, 0.05, size=(dim, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = rng.normal(
            0.0, 0.05, size=(hidden, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = rng.normal(
            0.0, 0.05, size=(hidden, dim)
        ).astype(np.float32)
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = rng.normal(
            0.0, 0.05, size=(dim, hidden)
        ).astype(np.float32)
    _write_minimal_safetensors(base / "model.safetensors", tensors)
    (base / "tokenizer.json").write_text(
        json.dumps(_make_minimal_bpe_tokenizer(vocab)), encoding="utf-8"
    )
    return base


def test_dry_run_json_is_deterministic_and_writes_no_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_dir = _make_synthetic_llama_dir(tmp_path / "model")
    before = sorted(p.name for p in model_dir.iterdir())

    rc1 = convert_hf.main(["--dry-run", "--json", str(model_dir), "--dtype", "int8", "--max-seq-len", "64"])
    out1 = capsys.readouterr().out
    rc2 = convert_hf.main(["--dry-run", "--json", str(model_dir), "--dtype", "int8", "--max-seq-len", "64"])
    out2 = capsys.readouterr().out

    assert rc1 == 0
    assert rc2 == 0
    assert out1 == out2
    assert sorted(p.name for p in model_dir.iterdir()) == before

    parsed = json.loads(out1)
    assert parsed["dtype"] == "int8"
    assert parsed["max_seq_len"] == 64
    assert parsed["vocab_size"] == 64
    assert parsed["output_bytes"] > 0
    assert parsed["estimated_seconds"] == convert_hf.estimate_conversion_seconds(
        parsed["output_bytes"], "int8"
    )


def test_conversion_and_manifest_are_deterministic_and_idempotent(tmp_path: Path) -> None:
    model_dir = _make_synthetic_llama_dir(tmp_path / "model")
    out_a = tmp_path / "run_a" / "tiny"
    out_b = tmp_path / "run_b" / "tiny"
    out_a.parent.mkdir()
    out_b.parent.mkdir()

    rc_a = convert_hf.main(
        [str(model_dir), str(out_a), "int8", "64", "--manifest", "--manifest-chunk-bytes", "4096"]
    )
    rc_b = convert_hf.main(
        [str(model_dir), str(out_b), "int8", "64", "--manifest", "--manifest-chunk-bytes", "4096"]
    )
    assert rc_a == 0
    assert rc_b == 0

    bin_a = Path(f"{out_a}.bin").read_bytes()
    bin_b = Path(f"{out_b}.bin").read_bytes()
    tok_a = Path(f"{out_a}.tokenizer.bin").read_bytes()
    tok_b = Path(f"{out_b}.tokenizer.bin").read_bytes()
    assert bin_a == bin_b
    assert tok_a == tok_b

    # Repeated conversion to the same target path produces byte-identical artifacts
    rc_repeat = convert_hf.main([str(model_dir), str(out_a), "int8", "64"])
    assert rc_repeat == 0
    assert Path(f"{out_a}.bin").read_bytes() == bin_a
    assert Path(f"{out_a}.tokenizer.bin").read_bytes() == tok_a

    # --verify-manifest passes on valid files and fails on tampered bytes
    manifest_path = Path(f"{out_a}.manifest.json")
    assert convert_hf.main(["--verify-manifest", str(manifest_path), "--json"]) == 0

    tampered = bytearray(bin_a)
    tampered[-1] ^= 0xFF
    Path(f"{out_a}.bin").write_bytes(bytes(tampered))
    assert convert_hf.main(["--verify-manifest", str(manifest_path)]) == 1


def test_cli_argument_validation_rejects_invalid_flags_and_values(tmp_path: Path) -> None:
    model_dir = _make_synthetic_llama_dir(tmp_path / "model")

    bad_invocations = [
        ([], "required: directory"),
        ([str(model_dir)], "required: out"),
        ([str(model_dir), "--dry-run", "--dtype", "int32"], "invalid dtype"),
        ([str(model_dir), "--dry-run", "--max-seq-len", "0"], "positive integer"),
        ([str(model_dir), "--dry-run", "--max-seq-len", "-16"], "positive integer"),
        ([str(model_dir), "--dry-run", "--manifest-chunk-bytes", "0"], "positive integer"),
        (["--unknown-flag"], "unrecognized arguments"),
    ]
    for argv, expected_err in bad_invocations:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"expected exit 2 for {argv}, got {proc.returncode}"
        assert expected_err in proc.stderr


def test_cli_error_handling_for_missing_dirs_configs_weights_and_manifests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing input directory
    assert convert_hf.main(["--dry-run", str(tmp_path / "no-such-dir")]) == 1
    assert "input directory does not exist" in capsys.readouterr().err

    # Directory without config.json
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert convert_hf.main(["--dry-run", str(empty_dir)]) == 1
    assert "missing config.json" in capsys.readouterr().err

    # Directory with config.json but no weight files
    no_weights = tmp_path / "no-weights"
    no_weights.mkdir()
    (no_weights / "config.json").write_text('{"model_type": "llama", "vocab_size": 64}', encoding="utf-8")
    assert convert_hf.main(["--dry-run", str(no_weights)]) == 1
    assert "has no weight files" in capsys.readouterr().err

    # Missing manifest file
    assert convert_hf.main(["--verify-manifest", str(tmp_path / "missing.manifest.json")]) == 1
    assert "manifest file not found" in capsys.readouterr().err


def test_load_torch_pickle_blocks_unsafe_globals(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.bin"
    payload = b"cos\nsystem\n(S'echo pwned'\ntR."
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("archive/data.pkl", payload)

    with pytest.raises(pickle.UnpicklingError, match="refusing to load os.system"):
        convert_hf.load_torch_pickle(evil_zip)
