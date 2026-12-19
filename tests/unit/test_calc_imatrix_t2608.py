"""T2608: Unit tests for scripts/calc_imatrix.py covering CLI argument validation,
error handling for missing/invalid inputs, deterministic output, and idempotency.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]

for p in (str(ROOT / "scripts"), str(ROOT / "src" / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

import calc_imatrix
from convert.imatrix import read_imatrix


def _run_cli(*args: str) -> SimpleNamespace:
    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = 0
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = calc_imatrix.main(list(args))
            rc = 0 if result is None else int(result)
        except SystemExit as exc:
            code = exc.code
            if code is None:
                rc = 0
            elif isinstance(code, int):
                rc = code
            else:
                print(code, file=stderr)
                rc = 1
    return SimpleNamespace(returncode=rc, stdout=stdout.getvalue(), stderr=stderr.getvalue())


class _StubModel:
    """Minimal duck-typed model exposing embed_tokens for corpus calibration tests."""

    def __init__(self, *, vocab_size: int = 64, dim: int = 8, n_layers: int = 2) -> None:
        self.dim = dim
        self.hidden_dim = dim
        self.n_layers = n_layers
        rng = np.random.default_rng(42)
        self.embed_tokens = rng.standard_normal((vocab_size, dim)).astype(np.float32)


def _save_activations(path: Path, layers: dict[str, np.ndarray]) -> Path:
    np.savez(path, **layers)
    return path


def test_cli_validation_rejects_missing_mode_conflicting_modes_and_nonpositive_max_tokens(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out.imatrix"

    # Missing both --activations-npz and --model
    with pytest.raises(SystemExit) as exc1:
        calc_imatrix.main(["--output", str(out)])
    assert exc1.value.code == 2

    # --model without --corpus or --preset-ja-code
    with pytest.raises(SystemExit) as exc2:
        calc_imatrix.main(["--output", str(out), "--model", str(tmp_path / "m.bin")])
    assert exc2.value.code == 2

    # Conflicting --activations-npz and --model
    with pytest.raises(SystemExit) as exc3:
        calc_imatrix.main(
            [
                "--output",
                str(out),
                "--activations-npz",
                str(tmp_path / "a.npz"),
                "--model",
                str(tmp_path / "m.bin"),
                "--preset-ja-code",
            ]
        )
    assert exc3.value.code == 2

    # Non-positive --max-tokens
    for bad in ("0", "-10"):
        with pytest.raises(SystemExit) as exc_mt:
            calc_imatrix.main(
                [
                    "--output",
                    str(out),
                    "--activations-npz",
                    str(tmp_path / "a.npz"),
                    f"--max-tokens={bad}",
                ]
            )
        assert exc_mt.value.code == 2


def test_cli_handles_missing_corrupt_empty_and_non_archive_npz_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.imatrix"

    # Missing .npz file
    rc_missing = calc_imatrix.main(["--output", str(out), "--activations-npz", str(tmp_path / "nope.npz")])
    assert rc_missing == 2
    assert "ERROR" in capsys.readouterr().err

    # Corrupt .npz file
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a zip archive")
    rc_corrupt = calc_imatrix.main(["--output", str(out), "--activations-npz", str(corrupt)])
    assert rc_corrupt == 2
    assert "ERROR" in capsys.readouterr().err

    # Empty .npz archive
    empty = tmp_path / "empty.npz"
    np.savez(empty)
    rc_empty = calc_imatrix.main(["--output", str(out), "--activations-npz", str(empty)])
    assert rc_empty == 2
    assert "zero arrays" in capsys.readouterr().err

    # Plain .npy instead of .npz
    npy_file = tmp_path / "single.npy"
    np.save(npy_file, np.ones((4, 4), dtype=np.float32))
    rc_npy = calc_imatrix.main(["--output", str(out), "--activations-npz", str(npy_file)])
    assert rc_npy == 2
    assert "ERROR" in capsys.readouterr().err


def test_cli_handles_missing_model_and_directory_output_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.imatrix"
    rc_model = calc_imatrix.main(
        ["--output", str(out), "--model", str(tmp_path / "missing.bin"), "--preset-ja-code"]
    )
    assert rc_model == 2
    assert "not found" in capsys.readouterr().err

    npz = _save_activations(
        tmp_path / "acts.npz",
        {"blk.0.attn_q.weight": np.ones((4, 8), dtype=np.float32)},
    )
    rc_dir_out = calc_imatrix.main(["--output", str(tmp_path), "--activations-npz", str(npz)])
    assert rc_dir_out == 2
    assert "directory" in capsys.readouterr().err


def test_collect_from_npz_and_cli_are_deterministic_regardless_of_archive_key_order(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    arr_a = rng.standard_normal((6, 8)).astype(np.float32)
    arr_b = rng.standard_normal((6, 8)).astype(np.float32)

    npz1 = _save_activations(
        tmp_path / "order_a.npz",
        {"blk.1.ffn_up.weight": arr_b, "blk.0.attn_q.weight": arr_a},
    )
    npz2 = _save_activations(
        tmp_path / "order_b.npz",
        {"blk.0.attn_q.weight": arr_a, "blk.1.ffn_up.weight": arr_b},
    )

    out1 = tmp_path / "nested1" / "m1.imatrix"
    out2 = tmp_path / "nested2" / "m2.imatrix"
    assert calc_imatrix.main(["--output", str(out1), "--activations-npz", str(npz1), "--json"]) == 0
    assert calc_imatrix.main(["--output", str(out2), "--activations-npz", str(npz2), "--json"]) == 0

    data1 = read_imatrix(out1)
    data2 = read_imatrix(out2)
    assert list(data1.entries.keys()) == ["blk.0.attn_q.weight", "blk.1.ffn_up.weight"]
    assert list(data2.entries.keys()) == ["blk.0.attn_q.weight", "blk.1.ffn_up.weight"]
    for name in data1.entries:
        np.testing.assert_allclose(data1.entries[name].values, data2.entries[name].values)


def test_subprocess_cli_idempotent_binary_and_json_output(tmp_path: Path) -> None:
    npz = _save_activations(
        tmp_path / "acts.npz",
        {
            "blk.0.attn_q.weight": np.full((4, 8), 2.0, dtype=np.float32),
            "output.weight": np.full((4, 8), 0.5, dtype=np.float32),
        },
    )
    out = tmp_path / "repeat.imatrix"

    run1 = _run_cli("--output", str(out), "--activations-npz", str(npz), "--json")
    bytes1 = out.read_bytes()

    run2 = _run_cli("--output", str(out), "--activations-npz", str(npz), "--json")
    bytes2 = out.read_bytes()

    assert run1.returncode == 0
    assert run2.returncode == 0
    assert run1.stderr == ""
    assert run2.stderr == ""
    assert run1.stdout == run2.stdout
    assert bytes1 == bytes2
    parsed = json.loads(run1.stdout)
    assert parsed["entry_count"] == 2
    assert parsed["bytes"] == len(bytes1)


def test_collect_from_model_corpus_validation_and_determinism() -> None:
    model = _StubModel(vocab_size=64, dim=8, n_layers=2)

    with pytest.raises(ValueError, match="positive integer"):
        calc_imatrix.collect_from_model_corpus(model, ["hello world"], max_tokens=0)

    with pytest.raises(ValueError, match="zero tokens"):
        calc_imatrix.collect_from_model_corpus(model, ["   ", ""], max_tokens=16)

    d1 = calc_imatrix.collect_from_model_corpus(model, ["Hello world", "def f(x): return x"], max_tokens=16, balanced=True)
    d2 = calc_imatrix.collect_from_model_corpus(model, ["Hello world", "def f(x): return x"], max_tokens=16, balanced=True)
    assert list(d1.entries.keys()) == list(d2.entries.keys())
    for k in d1.entries:
        np.testing.assert_array_equal(d1.entries[k].values, d2.entries[k].values)
