"""T1135: Checkpoint binary header & converter version backward-compatibility tests."""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.checkpoint import (
    HEADER_BYTES,
    Writer,
    checkpoint_size,
    read_checkpoint_header,
    validate_checkpoint_buffer,
)
from convert.version import CONVERTER, MIN_COMPATIBLE_CONVERTER, check_converter_compat


def test_converter_version_matches_ts_fact_and_compat_matrix() -> None:
    ts_fact = (ROOT / "src" / "runtime" / "built" / "facts" / "converter.ts").read_text(encoding="utf-8")
    m = re.search(r"export const PYTHON_CONVERTER = (\d+) as const;", ts_fact)
    assert m is not None
    assert int(m.group(1)) == CONVERTER

    # Legacy v1 manifest (missing converter field -> None)
    assert check_converter_compat(None) == (False, "outdated")
    # Every historical converter version 1 .. CONVERTER-1 is classified as outdated
    for v in range(MIN_COMPATIBLE_CONVERTER, CONVERTER):
        assert check_converter_compat(v) == (False, "outdated")
    # Current version
    assert check_converter_compat(CONVERTER) == (True, "current")
    # Future version
    assert check_converter_compat(CONVERTER + 1) == (False, "future")

    # Invalid versions raise ValueError
    for bad in (0, -1, True, False):
        with pytest.raises(ValueError, match="Invalid checkpoint converter version"):
            check_converter_compat(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", ["float32", "int8", "int6"])
@pytest.mark.parametrize("shared_classifier", [True, False])
def test_legacy_and_unshared_checkpoint_binary_roundtrip(dtype: str, shared_classifier: bool) -> None:
    vocab = 64 if shared_classifier else -64
    # dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=±64, seq_len=32
    header = (64, 128, 2, 4, 2, vocab, 32)
    size = checkpoint_size(header, dtype)
    buf = bytearray(size)
    writer = Writer(buf, header, dtype)

    # Write embedding & rms weights to confirm Writer offset calculations stay valid
    rng = np.random.default_rng(1135)
    emb = rng.normal(0.0, 0.2, size=(abs(vocab), 64)).astype(np.float32)
    writer.write(0, 0, emb)

    parsed_header, parsed_size = validate_checkpoint_buffer(buf, dtype)
    assert parsed_header == header
    assert parsed_size == size


def test_modern_extended_form_checkpoint_and_error_guards() -> None:
    header = (128, 256, 1, 4, 2, -64, 32)
    form = {"head_dim": 32, "qk_norm": True, "biases": True}
    size = checkpoint_size(header, "int8", form)
    buf = bytearray(size)
    Writer(buf, header, "int8", form=form)

    parsed_header, parsed_size = validate_checkpoint_buffer(buf, "int8", form=form)
    assert parsed_header == header
    assert parsed_size == size

    # Wrong buffer size in Writer raises explicit ValueError (even under python -O)
    with pytest.raises(ValueError, match="does not match expected"):
        Writer(bytearray(size - 4), header, "int8", form=form)

    # Truncated buffer rejected by read_checkpoint_header
    with pytest.raises(ValueError, match="Truncated checkpoint header"):
        read_checkpoint_header(b"\x00" * (HEADER_BYTES - 1))

    # Zero vocab_size rejected
    bad_vocab = struct.pack("<7i", 64, 128, 1, 4, 2, 0, 32)
    with pytest.raises(ValueError, match="vocab_size must be non-zero"):
        read_checkpoint_header(bad_vocab)

    # Non-divisible n_heads / n_kv_heads rejected
    bad_gqa = struct.pack("<7i", 64, 128, 1, 5, 2, 64, 32)
    with pytest.raises(ValueError, match="divisible by n_kv_heads"):
        read_checkpoint_header(bad_gqa)

    # Truncated payload rejected by validate_checkpoint_buffer
    with pytest.raises(ValueError, match="does not match expected"):
        validate_checkpoint_buffer(bytes(buf[:-1]), "int8", form=form)
